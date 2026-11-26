"""Is the sparse block's *pairing* load-bearing? Global and family-stratified test.

Codex audit 104 (CF104-5) pointed out that `detection_mechanism_probe.py` permutes
the sparse rows **within each batch** only:

    b["sparse"] = b["sparse"][torch.randperm(n, generator=gen)]      # n = batch size

and that `data/dataset.py` builds the test loader with `shuffle=False`
(`shuffle=(name == "train" and shuffle_train)`), so a batch can be family-blocked.
Under family-blocked batches a within-batch permutation is close to a *within-family*
permutation and therefore cannot speak to a global window-to-bins leak.

This script re-scores the same frozen dense arm with the permutation applied at three
scopes, all at inference only, on the whole test split at once:

    intact               the window as generated
    sparse_batch         within-batch rows shuffled      (reproduces the old probe)
    sparse_global        one permutation over all test rows
    sparse_within_family permutation restricted to rows of the same attack family

If the ranking survives a global permutation, the strong sentence in the paper is
supported by a stronger test. If it does not, the paper has to be downgraded to the
batch-level statement.

Writes `code/results_tt_ablation/sparse_pairing_probe.json`.

Run:  python code/analysis/sparse_pairing_probe.py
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
OUT = ROOT / "code" / "results_tt_ablation" / "sparse_pairing_probe.json"
GEN_SEED = 20261126
BATCH = 512
FAMILIES = ((0, "benign"), (1, "random"), (2, "stealthy"), (3, "load_redistribution"))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gather(loader) -> dict:
    """Concatenate the whole split, keeping every tensor key the model may read."""
    acc: dict = {}
    scalars: dict = {}
    for b in loader:
        for k, v in b.items():
            if torch.is_tensor(v) and v.dim() > 0:
                acc.setdefault(k, []).append(v)
            else:
                scalars.setdefault(k, v)
    out = {k: torch.cat(v) for k, v in acc.items()}
    out.update({k: v for k, v in scalars.items() if k not in out})
    return out


def score(model, d: dict) -> np.ndarray:
    model.eval()
    n = d["window"].shape[0]
    outs = []
    with torch.no_grad():
        for i in range(0, n, BATCH):
            j = min(i + BATCH, n)
            outs.append(model({k: (v[i:j] if torch.is_tensor(v) and v.dim() > 0
                                   and v.shape[0] == n else v)
                               for k, v in d.items()}).ravel().numpy())
    return np.concatenate(outs)


def family_auc(lg, atk, code):
    sel = (atk == code) | (atk == ATTACK_NORMAL)
    return float(_auc((atk[sel] == code).astype(int), lg[sel]))


def main() -> int:
    torch.manual_seed(GEN_SEED)
    data = load_contract(str(DATA))
    spec = build_spec(data)
    man = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    model = build_detector("Transformer", spec, man["config"], data)
    load_bundle(BUNDLE, model)
    loaders = build_loaders(data, batch_size=BATCH, num_workers=0, standardize=False, seed=0)

    ref = gather(loaders["test"])
    n = ref["window"].shape[0]
    atk_all = ref["attack_type"].numpy()
    fam_n = {name: int((atk_all == code).sum()) for code, name in FAMILIES}
    print(f"test split: {n} windows  " + "  ".join(f"{k}={v}" for k, v in fam_n.items()))

    # one permutation per scope, drawn once so the scopes are comparable
    gen = torch.Generator().manual_seed(GEN_SEED)
    perm_global = torch.randperm(n, generator=gen)
    perm_batch = torch.cat([torch.randperm(min(BATCH, n - i), generator=gen) + i
                            for i in range(0, n, BATCH)])
    perm_family = torch.arange(n)
    for code, _name in FAMILIES:
        sel = torch.from_numpy(np.where(atk_all == code)[0])
        if sel.numel() > 1:
            perm_family[sel] = sel[torch.randperm(sel.numel(), generator=gen)]

    variants = {
        "intact": torch.arange(n),
        "sparse_batch": perm_batch,
        "sparse_global": perm_global,
        "sparse_within_family": perm_family,
    }
    out = {
        "schema": "recad.sparse_pairing_probe/1",
        "question": ("does the window-to-sparse-row pairing carry the learned ranking, "
                     "when the permutation is applied at global or family scope?"),
        "endpoint": "test-split AUC under input ablations applied at inference",
        "bundle": str(BUNDLE.relative_to(ROOT)),
        "data": str(DATA.relative_to(ROOT)),
        "generator_seed": GEN_SEED,
        "batch_size": BATCH,
        "test_rows": int(n),
        "family_rows": fam_n,
        "variants": {},
    }
    thr, lg_intact = None, None
    for name, perm in variants.items():
        # ONLY the sparse block is permuted. Rotating window/label with it would
        # leave the window-to-bins pairing intact and test nothing.
        d = dict(ref) if name == "intact" else {**ref, "sparse": ref["sparse"][perm]}
        lg = score(model, d)
        if name == "intact":
            thr = float(np.quantile(lg[atk_all == ATTACK_NORMAL], 0.99))
            lg_intact = lg.copy()
        rec = {
            "overall_auc": float(_auc(ref["label"].numpy(), lg)),
            "fpr_at_intact_threshold": float((lg[atk_all == ATTACK_NORMAL] >= thr).mean()),
            "n_logits_differing_from_intact": int((np.abs(lg - lg_intact) > 1e-9).sum()),
        }
        for code, fname in FAMILIES[1:]:
            rec["auc_" + fname] = family_auc(lg, atk_all, code)
        out["variants"][name] = rec
        print("%-22s overall=%.4f  stealthy=%.4f  random=%.4f  redist=%.4f  diff_rows=%d"
              % (name, rec["overall_auc"], rec["auc_stealthy"], rec["auc_random"],
                 rec["auc_load_redistribution"], rec["n_logits_differing_from_intact"]))

    base = out["variants"]["intact"]["auc_stealthy"]
    out["interpretation"] = {
        "pairing_dependence_batch": base - out["variants"]["sparse_batch"]["auc_stealthy"],
        "pairing_dependence_global": base - out["variants"]["sparse_global"]["auc_stealthy"],
        "pairing_dependence_within_family":
            base - out["variants"]["sparse_within_family"]["auc_stealthy"],
        "note": ("a dependence of 0.0000 at global scope means no dependence was observed at "
                 "the displayed precision, for this frozen model, this split and this one "
                 "draw; a non-zero value would bound how much of the ranking the pairing "
                 "could carry"),
    }
    out["generated_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    out["sources"] = [
        {"path": str((BUNDLE / f).relative_to(ROOT)), "sha256": sha(BUNDLE / f),
         "bytes": (BUNDLE / f).stat().st_size}
        for f in ("state.pt", "scores.npz", "manifest.json", "bundle.sha256")
    ]
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    for k, v in out["interpretation"].items():
        if k != "note":
            print(f"  {k:<34} {v:+.4f} AUC")
    print("wrote", OUT.relative_to(ROOT))

    # Audit 104R2 (CF104R2-7): this probe had no receipt at all, so nothing bound
    # the JSON to the script that produced it. It now writes its own, in the same
    # shape the other probes use.
    stdout_path = OUT.with_name(OUT.stem + "_stdout.txt")
    lines = [f"test split: {n} windows  " + "  ".join(f"{k}={v}" for k, v in fam_n.items())]
    for name in variants:
        rec = out["variants"][name]
        lines.append("%-22s overall=%.4f  stealthy=%.4f  random=%.4f  redist=%.4f  diff_rows=%d"
                     % (name, rec["overall_auc"], rec["auc_stealthy"], rec["auc_random"],
                        rec["auc_load_redistribution"], rec["n_logits_differing_from_intact"]))
    for k, v in out["interpretation"].items():
        if k != "note":
            lines.append(f"  {k:<34} {v:+.4f} AUC")
    text = "\n".join(lines) + "\n"
    stdout_path.write_text(text, encoding="utf-8", newline="\n")
    script_path = pathlib.Path(__file__).resolve()
    receipt = {
        "script": str(script_path.relative_to(ROOT)).replace("\\", "/"),
        "script_sha256": sha(script_path),
        "command": "python code/analysis/sparse_pairing_probe.py",
        "exit_code": 0,
        "stdout": str(stdout_path.relative_to(ROOT)).replace("\\", "/"),
        "stdout_sha256": sha(stdout_path),
        "json": str(OUT.relative_to(ROOT)).replace("\\", "/"),
        "json_sha256": sha(OUT),
        "test_rows": int(n),
        "generated_at": out["generated_at"],
    }
    (OUT.with_name(OUT.stem + "_receipt.json")).write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
