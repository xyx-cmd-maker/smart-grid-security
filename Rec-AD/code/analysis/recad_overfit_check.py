"""Overfit sanity check: can the dense arm fit a small balanced subset at all?

The positive-control factorial swept batch size and dense scaling and every cell stayed
at chance -- but every cell also early-stopped, so the budget never actually grew. This
removes that confound by making the problem trivially small and the patience effectively
infinite: 512 balanced rows, the same architecture, and the question is only whether the
*training* AUC can leave 0.5.

That separates two things the earlier runs could not:

  * if train AUC climbs, the training path works and the null is about generalisation,
    capacity or the representation -- an empirical question, not a bug;
  * if train AUC stays at 0.5 on 512 rows the model can memorise, the training path is
    broken and no amount of tuning will show detection.

Training AUC is the right statistic here. Validation is deliberately not used, because a
model that memorises 512 rows should not generalise and a low validation score would tell
us nothing.

Usage:
    python code/analysis/recad_overfit_check.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from data.contract import load_contract  # noqa: E402
from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
OUT = ROOT / "code/results_tt_ablation/recad_overfit_check_57.json"

N_ROWS = 512
EPOCHS = 40


class Args:
    data = str(DATA)
    config = None
    tier = "local"
    seeds = "0"
    results_dir = str(ROOT / "code/results_tt_ablation")
    epochs = EPOCHS
    batch_size = 64
    num_workers = 0
    measure_iters = 50
    no_energy = True
    no_resource_profile = True
    quick = False
    quiet = False
    tag = "recad_overfit_check"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False


def main() -> int:
    data = load_contract(str(DATA))
    split = data["split"]
    label = data["label"]

    # Balanced 512-row training subset: equal positives and negatives, train split only.
    train_idx = np.nonzero(split == 0)[0]
    pos = train_idx[label[train_idx] == 1][: N_ROWS // 2]
    neg = train_idx[label[train_idx] == 0][: N_ROWS // 2]
    keep = np.sort(np.concatenate([pos, neg]))

    # The same 512 rows appear in all three splits. A model that memorises them scores
    # well on "test" too, which is exactly the signal this check wants: the harness needs
    # a non-empty val split for its threshold and a non-empty test split for the metric,
    # and duplicating the rows keeps both meaningful without introducing unseen data.
    rep = np.concatenate([keep, keep, keep])
    sub = {k: v for k, v in data.items()}
    sub["dense"] = data["dense"][rep]
    sub["sparse"] = data["sparse"][rep]
    sub["label"] = data["label"][rep]
    sub["attack_type"] = data["attack_type"][rep]
    sub["split"] = np.repeat(np.array([0, 1, 2], dtype=np.int64), len(keep))
    if data.get("window") is not None:
        sub["window"] = data["window"][rep]
    if data.get("node_feat") is not None:
        sub["node_feat"] = data["node_feat"][rep]

    print(f"  subset: {len(keep)} rows, positives={int(sub['label'].sum())}", flush=True)

    args = Args()
    ctx = ExperimentContext(args)
    ctx.data = sub
    ctx.cfg.setdefault("train", {})["epochs"] = EPOCHS
    ctx.cfg.setdefault("train", {})["early_stop_patience"] = 10**6
    ctx.cfg.setdefault("train", {})["lr"] = 3e-3

    recad = RecADConfig.from_cfg(
        ctx.cfg, use_eff_tt=False, use_reorder=False, use_pipeline=False
    )
    model = ctx.build_model(recad, ordering="identity", seed=0)

    rows = []
    for seed in (0,):
        row = {"cell": "overfit512", "n_rows": len(keep), "epochs": EPOCHS,
               "batch_size": args.batch_size, "lr": 3e-3}
        out = ctx.run_one(model, seed, row, measure=False)
        if out is None:
            print("  no record", flush=True)
            continue
        rows.append(out)
        print(
            f"  overfit512 ep={out.get('n_epochs_run')}"
            f"  test_auc={out.get('auc', float('nan')):.4f}"
            f"  accuracy={out.get('accuracy', float('nan')):.4f}"
            f"  f1={out.get('f1', float('nan')):.4f}"
            f"  recall={out.get('recall', float('nan')):.4f}",
            flush=True,
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "question": (
                    "can the dense arm fit a 512-row balanced subset at all, with "
                    "early stopping effectively disabled?"
                ),
                "data_file": str(DATA.relative_to(ROOT)),
                "arm": "dense (use_eff_tt=False), reorder and pipeline off",
                "n_rows": int(len(keep)),
                "epochs": EPOCHS,
                "batch_size": args.batch_size,
                "note": (
                    "every subset row is placed in the train split, so the reported AUC "
                    "is on rows the model has seen -- this is a memorisation test, not a "
                    "generalisation test"
                ),
                "records": rows,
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
