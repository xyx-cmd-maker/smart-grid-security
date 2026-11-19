"""Does Rec-AD's dense arm detect anything if the learning rate is swept?

The four-system record shows Rec-AD at chance on every attack family in every
ablation cell, including `random`, which BDD detects at 1.0000 on the same data.
A model that cannot separate random injections from clean samples is not a detector,
whatever its embedding table looks like -- so either the architecture cannot learn
this task, or it is being trained at a rate that never gets it there.

This script sweeps the learning rate on the dense arm only. The dense arm fits in
seconds; the TT arm needs about twenty minutes per fit, so the sweep is done once
on the cheap arm and the answer decides whether the expensive arm is worth running.
Detection here means the `random` family at the 1% operating point, because that is
the family any supervised model on these features should be able to separate.

Usage:
    python code/analysis/recad_lr_probe.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402

LRS = [3e-3, 1e-2, 3e-2, 1e-1]


class Args:
    data = str(ROOT / "code/data_cache/ieee57_fix001.npz")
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
    tag = "recad_lr_probe"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False


def main() -> int:
    args = Args()
    ctx = ExperimentContext(args)
    ctx.describe_once()

    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []

    for lr in LRS:
        ctx.cfg.setdefault("train", {})["lr"] = lr
        for seed in seeds:
            recad = RecADConfig.from_cfg(
                ctx.cfg, use_eff_tt=False, use_reorder=False, use_pipeline=False
            )
            model = ctx.build_model(recad, ordering="identity", seed=seed)
            row = {"cell": "none", "lr": lr, "flag_eff_tt": 0.0}
            out = ctx.run_one(model, seed, row, measure=False)
            if out is None:
                print(f"  lr={lr:.0e} seed={seed}  no record", flush=True)
                continue
            out["lr"] = lr
            rows.append(out)
            print(
                f"  lr={lr:<7.0e} seed={seed}"
                f"  auc={out.get('auc', float('nan')):.4f}"
                f"  random={out.get('detect_rate_random', float('nan')):.4f}"
                f"  stealthy={out.get('detect_rate_stealthy', float('nan')):.4f}"
                f"  load_redist={out.get('detect_rate_load_redist', float('nan')):.4f}"
                f"  fpr={out.get('fpr', float('nan')):.4f}",
                flush=True,
            )

    out_path = Path(args.results_dir) / "recad_lr_probe_57.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "question": (
                    "does Rec-AD's dense arm separate any attack family from clean "
                    "samples at the 1% operating point, as the learning rate varies?"
                ),
                "data_file": args.data,
                "arm": "dense (use_eff_tt=False), reorder and pipeline off",
                "lrs": LRS,
                "seeds": seeds,
                "records": rows,
                "context": (
                    "In the four-system record every Rec-AD cell sits at the false-alarm "
                    "level on all three families, while BDD reaches detect_rate_random "
                    "1.0000 on the same data."
                ),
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
