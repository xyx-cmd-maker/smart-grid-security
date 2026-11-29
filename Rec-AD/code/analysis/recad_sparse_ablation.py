"""Which sparse column block carries the training-set memorisation?

At the same final checkpoint the sparse-only arm reached AUC 0.9994 on training rows and
0.5038 on test rows. That says the sparse block can memorise; it does not say which part
of it does. The block is eight columns and they are not alike:

  0 time_bucket          random integers, no physical meaning
  1 measurement_point    random integers, no physical meaning
  2 bus_id               random integers, no physical meaning
  3..6 bin_0..bin_3      quantile bins of real measurements
  7 bin_cross            mixed-radix product, cardinality 32^4 = 1,048,576

The audit asked for a column-wise ablation instead of a claim about "random ids". This
runs it: each arm removes or perturbs one block and trains the same plain-embedding
detector on the same split, seed and budget. Removing a column means pinning it to index
zero, which leaves a single learned embedding per column -- a bias, not a feature.

Two dense arms ride along because the previous reports could not separate "dense carries
no signal" from "dense was never given a fair scale": raw versus max-min fitted on training
rows only, which is what the paper's Algorithm 1 specifies.

The manifest carries what Gate A asks for: hashes of the script and of every module that
affects the numbers, the split index hash, and a state-dict hash for the final weights.
Per-sample scores are written beside the JSON so a reader can recompute any AUC without
re-running the model.

`best_checkpoint_updates` is `steps_per_epoch * (best_epoch + 1)`: `train.py` counts
`epoch` from zero, so the previous report under-counted every best checkpoint by one
epoch.

Usage:
    python code/analysis/recad_sparse_ablation.py
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from data.contract import load_contract  # noqa: E402
from data.dataset import build_loaders, SPLIT_TRAIN  # noqa: E402
from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
OUT = ROOT / "code/results_tt_ablation/recad_sparse_ablation_57.json"
SCORES = ROOT / "code/results_tt_ablation/recad_sparse_ablation_57_scores.npz"

EPOCHS = 40
BATCH = 512
LR = 3e-3
SEED = 0
FAMILIES = {"random": 1, "stealthy": 2, "load_redist": 3}

# arm -> (columns to pin to zero, columns to shuffle, dense mode)
RANDOM_ID = [0, 1, 2]
BINS = [3, 4, 5, 6]
CROSS = [7]
ALL_SPARSE = RANDOM_ID + BINS + CROSS

# Third field is the forward path kept:
#   "full"   both branches
#   "sparse" bottom MLP output forced to zero -> only the sparse embedding contributes
#   "dense"  sparse embedding output forced to zero -> only the bottom MLP contributes
ARMS = [
    # name, columns pinned to index 0, columns shuffled, forward path, dense preprocessing
    ("full",              [],                [],         "full",   "raw"),
    ("sparse_only",       [],                [],         "sparse", "raw"),
    ("random_only",       BINS + CROSS,      [],         "sparse", "raw"),
    ("bins_only",         RANDOM_ID + CROSS, [],         "sparse", "raw"),
    ("cross_only",        RANDOM_ID + BINS,  [],         "sparse", "raw"),
    ("no_random",         RANDOM_ID,         [],         "sparse", "raw"),
    ("no_cross",          CROSS,             [],         "sparse", "raw"),
    ("shuffled_random",   [],                RANDOM_ID,  "sparse", "raw"),
    ("dense_only_raw",    ALL_SPARSE,        [],         "dense",  "raw"),
    ("dense_only_minmax", ALL_SPARSE,        [],         "dense",  "minmax"),
]

HASHED_MODULES = [
    "code/analysis/recad_sparse_ablation.py",
    "code/train.py",
    "code/evaluate.py",
    "code/data/dataset.py",
    "code/experiments/_harness.py",
    "code/recad/model.py",
    "code/recad/tt_table.py",
]


class Args:
    data = str(DATA)
    config = None
    tier = "local"
    seeds = str(SEED)
    results_dir = str(ROOT / "code/results_tt_ablation")
    epochs = EPOCHS
    batch_size = BATCH
    num_workers = 0
    measure_iters = 50
    no_energy = True
    no_resource_profile = True
    quick = False
    quiet = False
    tag = "recad_sparse_ablation"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False


def sha_file(rel: str) -> str:
    p = ROOT / rel
    if not p.exists():
        return "MISSING"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git(*a) -> str:
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
    except Exception:
        return "UNKNOWN"


def auc(y, s) -> float:
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def scores(model, loader, device):
    model.eval()
    ys, ss, ats = [], [], []
    with torch.no_grad():
        for batch in loader:
            ys.append(batch["label"].cpu().numpy())
            ats.append(batch["attack_type"].cpu().numpy())
            ss.append(torch.sigmoid(model({k: v.to(device) for k, v in batch.items()})).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(ats)


def family_auc(at, s) -> dict:
    out, normal = {}, at == 0
    for name, code in FAMILIES.items():
        fam = at == code
        if not (fam.sum() and normal.sum()):
            continue
        y = np.concatenate([np.zeros(int(normal.sum())), np.ones(int(fam.sum()))])
        sc = np.concatenate([s[normal], s[fam]])
        pred = np.concatenate([np.zeros(int(normal.sum())), np.ones(int(fam.sum()))])
        out[name] = {"auc": auc(pred, sc), "n_pos": int(fam.sum()), "n_neg": int(normal.sum())}
    return out


def minmax_dense(data: dict) -> dict:
    dense = np.array(data["dense"], dtype=np.float32, copy=True)
    tr = data["split"] == SPLIT_TRAIN
    lo, hi = dense[tr].min(axis=0), dense[tr].max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    out = dict(data)
    out["dense"] = ((dense - lo) / span).astype(np.float32)
    return out


def main() -> int:
    base = load_contract(str(DATA))
    args = Args()
    ratios = None

    # Optional: name the arms to run, so a single arm can be re-run without repeating
    # the whole sweep (e.g. to fill a cell after a schema fix).
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    arms = [a for a in ARMS if only is None or a[0] in only]
    print(f"  arms: {[a[0] for a in arms]}", flush=True)

    rows, score_store = [], {}
    for name, pin, shuffle, path, prep in arms:
        ctx = ExperimentContext(args)
        ratios = (ctx.cfg.get("data", {}) or {}).get("split_ratios")
        ctx.cfg.setdefault("train", {})["epochs"] = EPOCHS
        ctx.cfg.setdefault("train", {})["early_stop_patience"] = 10**6
        ctx.cfg.setdefault("train", {})["lr"] = LR

        data = minmax_dense(base) if prep == "minmax" else base
        loaders = build_loaders(data, batch_size=BATCH, num_workers=0,
                                standardize=False, ratios=ratios, seed=SEED)
        spe = int(np.ceil(len(loaders["train"].dataset) / BATCH))

        recad = RecADConfig.from_cfg(ctx.cfg, use_eff_tt=False, use_reorder=False, use_pipeline=False)
        model = ctx.build_model(recad, ordering="identity", seed=SEED)

        if path == "sparse":
            # keep the embedding, drop the dense branch
            zd = torch.zeros(1, model.recad.hidden, device=ctx.device)
            model.bottom.forward = lambda x, _z=zd: _z.expand(x.shape[0], -1).clone()
        elif path == "dense":
            # keep the dense branch, drop the embedding
            ze = torch.zeros(1, model.emb_dim, device=ctx.device)
            model.embedding.forward = lambda ids, _z=ze: _z.expand(ids.shape[0], -1).clone()

        if pin or shuffle:
            pin_t = torch.tensor(pin, dtype=torch.long)
            shuf_t = torch.tensor(shuffle, dtype=torch.long)
            orig_fwd = model.forward

            def patched(batch, _pf=orig_fwd, _pin=pin_t, _shuf=shuf_t):
                b = dict(batch)
                sp = b["sparse"].clone()
                dev = sp.device
                if _pin.numel():
                    sp[:, _pin.to(dev)] = 0
                for c in _shuf.tolist():
                    sp[:, c] = sp[torch.randperm(sp.shape[0], device=dev), c]
                b["sparse"] = sp
                return _pf(b)

            model.forward = patched

        captured = {}
        orig_load = model.load_state_dict
        the_model = model

        def patched_load(sd, *a, **k):
            # train.py restores best_state right before fit() returns; the weights present
            # at that moment are the last-epoch weights, which is what this captures.
            if "final" not in captured:
                captured["final"] = {n: v.detach().clone()
                                     for n, v in the_model.state_dict().items()}
            return orig_load(sd, *a, **k)

        model.load_state_dict = patched_load

        t0 = time.perf_counter()
        hist = model.fit(loaders["train"], loaders["val"], device=ctx.device)
        fit_s = time.perf_counter() - t0

        best_ep0 = hist.get("best_epoch")
        epochs_run = len(hist.get("epochs", []) or [])

        ytr, str_, _ = scores(model, loaders["train"], ctx.device)
        yte, ste, ate = scores(model, loaders["test"], ctx.device)
        best_sd = sha_bytes(json.dumps({k: float(v.float().sum()) for k, v in model.state_dict().items()},
                                       sort_keys=True).encode())

        final = None
        if "final" in captured:
            model.load_state_dict(captured["final"])
            ytr2, str2, _ = scores(model, loaders["train"], ctx.device)
            yte2, ste2, ate2 = scores(model, loaders["test"], ctx.device)
            final = {
                "train_auc": auc(ytr2, str2), "test_auc": auc(yte2, ste2),
                "test_family": family_auc(ate2, ste2),
                "state_hash": sha_bytes(json.dumps({k: float(v.float().sum()) for k, v in model.state_dict().items()},
                                                   sort_keys=True).encode()),
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            score_store[f"{name}_final"] = np.stack([yte2, ste2, ate2.astype(np.float32)])

        rows.append({
            "arm": name, "pinned_columns": pin, "shuffled_columns": shuffle,
            "forward_path": path, "dense_preprocessing": prep,
            "epochs_run": epochs_run, "steps_per_epoch": spe,
            "executed_updates": spe * epochs_run,
            # train.py counts epoch from zero; the checkpoint taken at index k is epoch k+1
            "best_epoch_zero_based": best_ep0,
            "best_epoch_one_based": (best_ep0 + 1) if best_ep0 is not None else None,
            "best_checkpoint_updates": (spe * (int(best_ep0) + 1)) if best_ep0 is not None else None,
            "final_updates": spe * epochs_run,
            "fit_seconds": fit_s,
            "best_checkpoint": {"train_auc": auc(ytr, str_), "test_auc": auc(yte, ste),
                                "test_family": family_auc(ate, ste), "state_hash": best_sd},
            "final_checkpoint": {k: v for k, v in (final or {}).items() if k != "state"} or None,
            "curve": {"train_loss": [float(x) for x in (hist.get("train_loss") or [])],
                      "val_auc": [float(x) for x in (hist.get("val_auc") or [])]},
        })
        f = final or {}
        print(f"  {name:<20} best_ep={best_ep0!s:<3} upd={rows[-1]['best_checkpoint_updates']!s:<5}"
              f" BEST test={rows[-1]['best_checkpoint']['test_auc']:.4f}"
              f" FINAL test={f.get('test_auc', float('nan')):.4f}"
              f" FINAL train={f.get('train_auc', float('nan')):.4f}", flush=True)

    split = np.asarray(base["split"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # Merge with whatever is already on disk so a partial re-run of one arm cannot
    # shrink the sweep to the arms it happened to run.
    previous = {}
    if OUT.exists():
        try:
            for r in json.loads(OUT.read_text(encoding="utf-8")).get("records", []):
                if r.get("arm"):
                    previous[r["arm"]] = r
        except json.JSONDecodeError:
            previous = {}
    for r in rows:
        previous[r["arm"]] = r
    merged = [previous[a[0]] for a in ARMS if a[0] in previous]
    OUT.write_text(json.dumps({
        "question": "which sparse column block carries the training-set memorisation?",
        "manifest": {
            "git_head": git("rev-parse", "HEAD"),
            "worktree_dirty": bool(git("status", "--porcelain")),
            "data_file": str(DATA.relative_to(ROOT)),
            "data_sha256": sha_file(str(DATA.relative_to(ROOT))),
            "split_sha256": sha_bytes(split.tobytes()),
            "module_sha256": {m: sha_file(m) for m in HASHED_MODULES},
            "command": "python code/analysis/recad_sparse_ablation.py",
            "epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "seed": SEED,
            "early_stop_patience": 10**6,
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "scores_file": str(SCORES.relative_to(ROOT)),
        },
        "columns": {"0": "time_bucket", "1": "measurement_point", "2": "bus_id",
                    "3-6": "bin_0..bin_3", "7": "bin_cross"},
        "family_definition": "normal (attack_type 0) vs one family; other families excluded",
        "records": merged,
    }, indent=2, default=float), encoding="utf-8")
    np.savez_compressed(SCORES, **score_store)
    print(f"  written {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} B)")
    print(f"  written {SCORES.relative_to(ROOT)} ({SCORES.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
