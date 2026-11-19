"""Dense positive control: can Rec-AD learn at all once the budget and preprocessing are real?

The four-system probe left Rec-AD at chance and the first reading of that was "the model
cannot detect". The audit against the original paper makes that reading unsafe. Two of the
gaps are cheap to close and both point the same way:

  * the runs early-stopped after 5-11 epochs, which at batch 4096 over 21,000 training rows
    is 30-66 optimizer steps for a 65.8M-parameter model;
  * the paper's Algorithm 1 fits dense features with max-min scaling on the training rows,
    and the current path feeds raw measurements whose span reaches about +/-1600.

So this runs the dense arm as a factorial over training budget and dense preprocessing,
without touching the TT arm, the loss, the architecture or the reorder flag. If any cell
learns, the null is an implementation or budget defect and the framework is not refuted.
If none does, that is the state of this evidence, still short of an architectural claim.

Max-min is fitted on training rows only. Fitting it on the full array would leak the test
range into training and make the positive control optimistic in the direction that matters
least here, but wrong is wrong.

Usage:
    python code/analysis/recad_dense_positive_control.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from data.contract import load_contract  # noqa: E402
from data.dataset import build_loaders, SPLIT_TRAIN  # noqa: E402
from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
OUT = ROOT / "code/results_tt_ablation/recad_dense_positive_control_57.json"

# budget x preprocessing. `steps` is what the earlier runs never had.
CELLS = [
    ("batch4096_ep20_raw",      4096, 20,  "raw"),
    ("batch512_ep20_raw",        512, 20,  "raw"),
    ("batch512_ep60_raw",        512, 60,  "raw"),
    ("batch4096_ep20_minmax",   4096, 20,  "minmax"),
    ("batch512_ep20_minmax",     512, 20,  "minmax"),
    ("batch512_ep60_minmax",     512, 60,  "minmax"),
]


class Args:
    data = str(DATA)
    config = None
    tier = "local"
    seeds = "0"
    results_dir = str(ROOT / "code/results_tt_ablation")
    epochs = 20
    batch_size = 4096
    num_workers = 0
    measure_iters = 50
    no_energy = True
    no_resource_profile = True
    quick = False
    quiet = False
    tag = "recad_dense_positive_control"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False


def minmax_on_train_rows(data: dict) -> dict:
    """Scale dense to [0, 1] using training rows only."""
    dense = np.array(data["dense"], dtype=np.float32, copy=True)
    split = data["split"]
    train_rows = dense[split == SPLIT_TRAIN]
    lo = train_rows.min(axis=0)
    hi = train_rows.max(axis=0)
    span = hi - lo
    span = np.where(span > 0, span, 1.0)
    dense = (dense - lo) / span
    out = dict(data)
    out["dense"] = dense.astype(np.float32)
    return out


def main() -> int:
    raw = load_contract(str(DATA))
    print(f"  dense raw range: [{raw['dense'].min():.1f}, {raw['dense'].max():.1f}]", flush=True)

    rows = []
    for name, batch, epochs, prep in CELLS:
        data = minmax_on_train_rows(raw) if prep == "minmax" else raw

        args = Args()
        args.data = str(DATA)
        args.batch_size = batch
        args.epochs = epochs
        ctx = ExperimentContext(args)
        ctx.cfg.setdefault("train", {})["epochs"] = epochs
        ctx.cfg.setdefault("train", {})["lr"] = 3e-3
        # build_loaders is called by the harness from ctx.data; swap in the prepared copy
        ctx.data = data

        recad = RecADConfig.from_cfg(
            ctx.cfg, use_eff_tt=False, use_reorder=False, use_pipeline=False
        )
        model = ctx.build_model(recad, ordering="identity", seed=0)
        row = {"cell": name, "batch_size": batch, "epochs": epochs,
               "preprocessing": prep, "lr": 3e-3, "flag_eff_tt": 0.0}
        out = ctx.run_one(model, 0, row, measure=False)
        if out is None:
            print(f"  {name:<26} no record", flush=True)
            continue
        steps = int(np.ceil(21000 / batch)) * int(out.get("n_epochs_run", 0) or 0)
        out.update({"cell": name, "batch_size": batch, "epochs": epochs,
                    "preprocessing": prep, "optimizer_steps": steps})
        rows.append(out)
        print(
            f"  {name:<26} ep={out.get('n_epochs_run')!s:<3} steps={steps:<5}"
            f" auc={out.get('auc', float('nan')):.4f}"
            f" random={out.get('detect_rate_random', float('nan')):.4f}"
            f" stealthy={out.get('detect_rate_stealthy', float('nan')):.4f}"
            f" load_redist={out.get('detect_rate_load_redist', float('nan')):.4f}"
            f" fpr={out.get('fpr', float('nan')):.4f}",
            flush=True,
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "question": (
                    "does the dense arm show any detectable signal once the training "
                    "budget and the paper's dense max-min scaling are in place?"
                ),
                "data_file": str(DATA.relative_to(ROOT)),
                "arm": "dense (use_eff_tt=False), reorder and pipeline off",
                "cells": [c[0] for c in CELLS],
                "records": rows,
                "note": (
                    "max-min is fitted on training rows only; optimizer_steps is "
                    "ceil(21000/batch) x epochs_run, an estimate of parameter updates"
                ),
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    print(f"  written {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
