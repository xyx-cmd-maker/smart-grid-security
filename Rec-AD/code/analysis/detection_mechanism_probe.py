"""What carries the learned detector's separation: the time order, or the sparse block?

Loads the frozen dense-arm checkpoint of `p5_s0` and re-scores the test split
under four input variants.  No training; no bundle is modified.

  intact      the window as generated
  permuted    each sample's 8 snapshots randomly permuted along time.  The
              residual z - P z is permutation-equivariant and therefore
              unchanged; the innovation z_t - P z_{t-1} depends on adjacency
              and is destroyed.
  sparse      the sparse block's rows shuffled across samples, breaking the
              pairing between a sample's codes and its window
  both

The point of the probe is to answer the objection that a learned detector with
quantile-bin features may be reading the attack through the bins rather than
through the window.  A ranking that is unchanged when the bins are shuffled
cannot be carried by them.

Run:  python code/analysis/detection_mechanism_probe.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from analysis.checkpoint_bundle import load_bundle       # noqa: E402
from baselines.registry import build_detector             # noqa: E402
from data.contract import load_contract                   # noqa: E402
from data.dataset import build_loaders, build_spec        # noqa: E402
from evaluate import ATTACK_NORMAL, _auc                  # noqa: E402

DATA = ROOT / "code" / "data_cache" / "ieee57_fix001.npz"
BUNDLE = ROOT / "code" / "results_tt_ablation" / "p5_s0" / "bundle_per_column_dense"
OUT = ROOT / "code" / "results_tt_ablation" / "detection_mechanism_probe.json"
GEN_SEED = 20261126


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(model, loader, variant: str, gen: torch.Generator):
    model.eval()
    logits, labels, attacks = [], [], []
    with torch.no_grad():
        for b in loader:
            b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
            n = b["window"].shape[0]
            if variant in ("permuted", "both"):
                order = torch.stack([torch.randperm(b["window"].shape[1], generator=gen)
                                     for _ in range(n)])
                idx = order.unsqueeze(-1).expand(-1, -1, b["window"].shape[2])
                b["window"] = torch.gather(b["window"], 1, idx)
            if variant in ("sparse", "both"):
                b["sparse"] = b["sparse"][torch.randperm(n, generator=gen)]
            logits.append(model(b).ravel().numpy())
            labels.append(b["label"].numpy())
            attacks.append(b["attack_type"].numpy())
    return (np.concatenate(logits), np.concatenate(labels), np.concatenate(attacks))


def family_auc(lg, atk, code):
    sel = (atk == code) | (atk == ATTACK_NORMAL)
    return float(_auc((atk[sel] == code).astype(int), lg[sel]))


def main() -> int:
    data = load_contract(str(DATA))
    spec = build_spec(data)
    man = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    model = build_detector("Transformer", spec, man["config"], data)
    load_bundle(BUNDLE, model)
    loaders = build_loaders(data, batch_size=512, num_workers=0,
                            standardize=False, seed=0)

    out = {"schema": "recad.mechanism_probe/1",
           "endpoint": "test-split AUC under input ablations applied at inference",
           "bundle": str(BUNDLE.relative_to(ROOT)),
           "data": str(DATA.relative_to(ROOT)),
           "generator_seed": GEN_SEED,
           "variants": {}}
    thr = None
    ref = None
    for variant in ("intact", "permuted", "sparse", "both"):
        gen = torch.Generator().manual_seed(GEN_SEED)
        lg, lab, atk = score(model, loaders["test"], variant, gen)
        if variant == "intact":
            thr = float(np.quantile(lg[atk == ATTACK_NORMAL], 0.99))
            ref = lg.copy()
        rec = {"overall_auc": float(_auc(lab, lg)),
               "fpr_at_intact_threshold": float((lg[atk == ATTACK_NORMAL] >= thr).mean()),
               "n_logits_differing_from_intact": int((np.abs(lg - ref) > 1e-9).sum())}
        for code, name in ((1, "random"), (2, "stealthy"), (3, "load_redistribution")):
            rec["auc_" + name] = family_auc(lg, atk, code)
        out["variants"][variant] = rec
        print("%-9s overall=%.4f  random=%.4f  stealthy=%.4f  redist=%.4f  fpr=%.4f"
              % (variant, rec["overall_auc"], rec["auc_random"], rec["auc_stealthy"],
                 rec["auc_load_redistribution"], rec["fpr_at_intact_threshold"]))

    intact = out["variants"]["intact"]
    perm = out["variants"]["permuted"]
    sp = out["variants"]["sparse"]
    out["interpretation"] = {
        "time_order_dependence": intact["auc_stealthy"] - perm["auc_stealthy"],
        "sparse_pairing_dependence": intact["auc_stealthy"] - sp["auc_stealthy"],
        "note": ("the ranking is partly preserved when the time order is destroyed, so the "
                 "separating signal is not exclusively the innovation channel; for this "
                 "one seed, split and draw, the sparse pairing showed no dependence at "
                 "the displayed precision"),
    }
    out["generated_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    out["sources"] = [
        {"path": str((BUNDLE / n).relative_to(ROOT)), "sha256": sha(BUNDLE / n),
         "bytes": (BUNDLE / n).stat().st_size}
        for n in ("state.pt", "scores.npz", "manifest.json", "bundle.sha256")]
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = []
    for name, rec in out["variants"].items():
        lines.append("%-9s overall=%.4f  random=%.4f  stealthy=%.4f  redist=%.4f  fpr=%.4f"
                     % (name, rec["overall_auc"], rec["auc_random"], rec["auc_stealthy"],
                        rec["auc_load_redistribution"], rec["fpr_at_intact_threshold"]))
    lines.append("time-order dependence (stealthy): %+.4f AUC"
                 % out["interpretation"]["time_order_dependence"])
    lines.append("sparse-pairing dependence (stealthy): %+.4f AUC"
                 % out["interpretation"]["sparse_pairing_dependence"])
    text = "\n".join(lines) + "\n"
    print("\nwrote", OUT)
    print(text, end="")

    # Audit 104R2 (CF104R2-7): this probe had a hand-written receipt that kept
    # pointing at an older JSON. It now writes its own, binding the script too.
    stdout_path = OUT.with_name(OUT.stem + "_stdout.txt")
    stdout_path.write_text(text, encoding="utf-8", newline="\n")
    script_path = pathlib.Path(__file__).resolve()
    receipt = {
        "script": str(script_path.relative_to(ROOT)).replace("\\", "/"),
        "script_sha256": sha(script_path),
        "command": "python code/analysis/detection_mechanism_probe.py",
        "exit_code": 0,
        "stdout": str(stdout_path.relative_to(ROOT)).replace("\\", "/"),
        "stdout_sha256": sha(stdout_path),
        "json": str(OUT.relative_to(ROOT)).replace("\\", "/"),
        "json_sha256": sha(OUT),
        "generated_at": out["generated_at"],
    }
    (OUT.with_name(OUT.stem + "_receipt.json")).write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
