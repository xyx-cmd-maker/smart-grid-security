"""Overhead of the actual Transformer frontend on real IEEE-57 rows.

Differences from `tt_overhead_57.py` (which the 33rd audit rejected as synthetic):
* ids come from the real `sparse` array, not a uniform draw;
* the dense reference is the **per-column** frontend the Transformer actually uses;
* the TT arm uses `ColumnOffsetFrontend`, i.e. the same offset contract the pair
  experiment will use, so local ids cannot alias across columns;
* raw per-step times are recorded, three independent trials are run, and the JSON
  carries argv/cwd/data SHA/script SHA/seed.

Usage:
    python code/analysis/tt_overhead_actual_57.py [--out PATH] [--steps 5] [--trials 3]

Exit 0 on success.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.recad_update_schema import atomic_write_json  # noqa: E402
from tt_frontend import ColumnOffsetFrontend, PerColumnDenseFrontend  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
DEFAULT_OUT = ROOT / "code/results_tt_ablation/tt_overhead_actual_57.json"
DIM = 64
BATCH = 512


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bench(model, sparse, steps: int, warmup: int) -> list:
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    times = []
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = model(sparse).pow(2).mean()
        loss.backward()
        opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return times


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with np.load(DATA) as z:
        sparse_np = z["sparse"]
    cards = (sparse_np.max(axis=0).astype(np.int64) + 1).tolist()
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(sparse_np.shape[0], size=BATCH, replace=False)
    ids = torch.from_numpy(np.ascontiguousarray(sparse_np[rows])).long().to(dev)

    arms = {
        "per_column_dense": PerColumnDenseFrontend(cards, DIM).to(dev),
        "offset_dense": ColumnOffsetFrontend(cards, DIM, impl="dense").to(dev),
        "offset_tt": ColumnOffsetFrontend(cards, DIM, impl="tt", rank=args.rank).to(dev),
    }
    results = {}
    for name, model in arms.items():
        trials = [bench(model, ids, args.steps, args.warmup) for _ in range(args.trials)]
        flat = [t for tr in trials for t in tr]
        results[name] = {
            "trials": trials,
            "median_ms": float(statistics.median(flat)),
            "mean_ms": float(statistics.mean(flat)),
            "p90_ms": float(np.percentile(flat, 90)),
            "n_timed_steps": len(flat),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "footprint_bytes": int(model.footprint_bytes()),
        }
    tt_ratio = results["offset_tt"]["median_ms"] / results["per_column_dense"]["median_ms"]
    payload = {
        "question": "what does the real Transformer embedding frontend cost with and without TT?",
        "schema_version": "recad.tt_overhead_actual/1",
        "data_file": str(DATA.relative_to(ROOT)),
        "data_sha256": sha256_of(DATA),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_of(Path(__file__).resolve()),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "seed": args.seed,
        "batch": BATCH,
        "dim": DIM,
        "rank": args.rank,
        "sparse_columns": len(cards),
        "cardinalities": cards,
        "total_rows": int(sum(cards)),
        "steps_per_trial": args.steps,
        "warmup": args.warmup,
        "trials": args.trials,
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "results": results,
        "tt_vs_per_column_ratio_median": float(tt_ratio),
        "note": ("real-row ids; dense reference is the per-column frontend; TT arm uses the "
                 "same column-offset contract the pair experiment will use"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out = Path(args.out)
    atomic_write_json(out, payload)
    print(f"  rows={payload['total_rows']} cols={len(cards)} batch={BATCH} device={dev} trials={args.trials}")
    for name, r in results.items():
        print(f"  {name:<18} median={r['median_ms']:10.3f} ms  params={r['parameters']:,}")
    print(f"  ratio tt/per_column = {tt_ratio:.2f}x")
    print(f"  written {out.relative_to(ROOT)} ({out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
