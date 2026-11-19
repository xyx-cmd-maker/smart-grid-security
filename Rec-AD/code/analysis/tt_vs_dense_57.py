"""Focused TT-vs-dense comparison on one system, for the seeds still missing.

`run_ablation.py` walks eight cells; only two of them answer the question this needs --
`none` (dense table) and `only:eff_tt` (TT table, everything else off). Running the other
six would cost hours for cells nothing here reads, and the TT cells dominate that cost:
measured 1,141 s per TT fit on IEEE-57 against 5-15 s for the dense one.

So this script runs exactly those two cells, and only for the seeds not already on disk.
It writes to its own file rather than appending to the interrupted sweep, so that run
stays readable as what it was.

Usage:
    python code/analysis/tt_vs_dense_57.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from data.contract import load_contract  # noqa: E402
from data.dataset import build_spec  # noqa: E402
from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402


class Args:
    data = str(ROOT / "code/data_cache/ieee57_fix001.npz")
    config = None
    tier = "local"
    seeds = "1,2"
    results_dir = str(ROOT / "code/results_tt_ablation")
    epochs = 20
    batch_size = 4096
    num_workers = 0
    measure_iters = 50
    no_energy = True
    no_resource_profile = True
    quick = False
    quiet = False
    tag = "tt57_dense_vs_tt"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False


def main() -> int:
    args = Args()
    ctx = ExperimentContext(args)
    ctx.describe_once()

    lr_by = (ctx.cfg.get("ablation", {}) or {}).get("lr_by_embedding", {}) or {}
    base_lr = float((ctx.cfg.get("train", {}) or {}).get("lr", 1e-3))
    seeds = [int(s) for s in args.seeds.split(",")]

    cells = [("none", False), ("only:eff_tt", True)]
    rows = []

    for name, use_tt in cells:
        lr = float(lr_by.get("eff_tt" if use_tt else "dense", base_lr))
        ctx.cfg.setdefault("train", {})["lr"] = lr
        for seed in seeds:
            print(f"  [{name}] seed={seed} lr={lr:.0e} ...", flush=True)
            recad = RecADConfig.from_cfg(
                ctx.cfg, use_eff_tt=use_tt, use_reorder=False, use_pipeline=False
            )
            model = ctx.build_model(recad, ordering="identity", seed=seed)
            row = {
                "cell": name,
                "variant": "oat",
                "lr": lr,
                "flag_eff_tt": float(use_tt),
                "flag_reorder": 0.0,
                "flag_pipeline": 0.0,
            }
            out = ctx.run_one(model, seed, row, measure=False)
            if out is not None:
                out.setdefault("cell", name)
                rows.append(out)
                print(
                    f"  {name:<14} seed={seed}"
                    f" auc={out.get('auc', float('nan')):.4f}"
                    f" stealthy={out.get('detect_rate_stealthy', float('nan')):.4f}"
                    f" comp={out.get('compression_ratio', float('nan')):.1f}x"
                    f" fit={out.get('fit_seconds', float('nan')):.0f}s",
                    flush=True,
                )

    out_path = Path(args.results_dir) / "tt57_dense_vs_tt_seeds12.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "question": "does the TT embedding table change detection on IEEE-57?",
                "data_file": args.data,
                "cells": ["none", "only:eff_tt"],
                "seeds": seeds,
                "note": (
                    "seed 0 for both cells comes from the interrupted "
                    "ablation_ieee57_fix001_local_tt57 run; this file holds seeds 1 and 2"
                ),
                "records": rows,
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    print(f"  written {out_path.relative_to(ROOT)} ({out_path.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
