"""Measure the cost of a TT embedding bag against a dense bag on IEEE-57.

Why this exists
---------------
The project has an unexplained 101x training-time ratio between TT and dense runs on
IEEE-57 (1141-1389 s vs 8-15 s per fit), while the same implementation is only 1.7x on
IEEE-118. Before a TT/no-TT pair on a detect-capable model is worth its GPU hours, the
cost has to be localised. This script isolates the embedding layer: identical rows,
identical batch, identical forward+backward, only the table implementation differs.

It is a component benchmark, not a training run. It answers "what does one TT lookup
cost relative to one dense lookup at this table size", and reports the table-level
compression ratio that the pair experiment would carry.

Usage:
    python code/analysis/tt_overhead_57.py [--out PATH] [--steps 30] [--batch 512]

Exit code 0 on success; the JSON contains device, sizes, timings and ratios.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from recad.tt_table import TTEmbeddingBag  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
DEFAULT_OUT = ROOT / "code/results_tt_ablation/tt_overhead_57.json"


class DenseBag(nn.Module):
    """Reference frontend: one dense embedding bag over the concatenated rows."""

    def __init__(self, total_rows: int, dim: int) -> None:
        super().__init__()
        self.bag = nn.EmbeddingBag(total_rows, dim, mode="mean")
        nn.init.normal_(self.bag.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.bag(ids)


class TTBag(nn.Module):
    """Drop-in frontend: same rows, same mean pooling, TT-compressed table."""

    def __init__(self, total_rows: int, dim: int, rank: int = 32) -> None:
        super().__init__()
        self.bag = TTEmbeddingBag(num_rows=total_rows, dim=dim, rank=rank, mode="mean",
                                  reuse=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.bag(ids)

    def footprint_bytes(self) -> int:
        return self.bag.footprint_bytes()

    def compression_ratio(self) -> float:
        return self.bag.compression_ratio()


def cardinalities() -> np.ndarray:
    with np.load(DATA) as z:
        sparse = z["sparse"]
    return (sparse.max(axis=0).astype(np.int64) + 1)


def bench(model: nn.Module, ids: torch.Tensor, steps: int, warmup: int = 5) -> dict:
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    times = []
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(ids)
        loss = out.pow(2).mean()
        loss.backward()
        opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            times.append(dt)
    return {
        "steps": steps,
        "median_ms": float(statistics.median(times)),
        "mean_ms": float(statistics.mean(times)),
        "p90_ms": float(np.percentile(times, 90)),
        "min_ms": float(min(times)),
        "max_ms": float(max(times)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cards = cardinalities()
    total_rows = int(cards.sum())
    k = int(cards.size)
    dense_params = total_rows * args.dim
    tt_params = None

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    hi = torch.tensor(cards, dtype=torch.long)
    ids = (torch.rand(args.batch, k, generator=gen) * hi).long().to(device)

    dense = DenseBag(total_rows, args.dim).to(device)
    tt = TTBag(total_rows, args.dim, rank=args.rank).to(device)
    tt_params = sum(p.numel() for p in tt.parameters())

    dense_stats = bench(dense, ids, args.steps)
    tt_stats = bench(tt, ids, args.steps)

    payload = {
        "question": "what does one TT embedding lookup cost against a dense one on IEEE-57?",
        "data_file": str(DATA.relative_to(ROOT)),
        "schema_version": "recad.tt_overhead/1",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "batch": args.batch,
        "sparse_columns": k,
        "table_rows": total_rows,
        "embedding_dim": args.dim,
        "tt_rank": args.rank,
        "dense_parameters": int(dense_params),
        "tt_parameters": int(tt_params),
        "table_compression_ratio": float(tt.compression_ratio()),
        "dense": dense_stats,
        "tt": tt_stats,
        "ratio_median": float(tt_stats["median_ms"] / dense_stats["median_ms"]),
        "ratio_mean": float(tt_stats["mean_ms"] / dense_stats["mean_ms"]),
        "note": (
            "component benchmark: forward+backward+SGD step on the embedding alone; "
            "not a training run and not evidence about detection"
        ),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  rows={total_rows} cols={k} dim={args.dim} rank={args.rank} device={device}")
    print(f"  dense median={dense_stats['median_ms']:.3f} ms | tt median={tt_stats['median_ms']:.3f} ms "
          f"| ratio={payload['ratio_median']:.2f}x")
    print(f"  table compression={payload['table_compression_ratio']:.2f}x "
          f"(dense params {dense_params:,} -> tt params {tt_params:,})")
    print(f"  written {out.relative_to(ROOT)} ({out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
