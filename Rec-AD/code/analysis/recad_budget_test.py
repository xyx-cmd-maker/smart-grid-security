"""A real fixed-budget run, with the signal path split into its two branches.

The previous factorial could not test the training budget: early stopping fired at 5 and
10 epochs, so the 20- and 60-epoch cells are the same run twice, and the largest cell
reached about 420 parameter updates. This one removes that confound and answers a second
question the earlier controls could not, because `use_eff_tt=False` switches off the TT
table and nothing else -- the sparse embedding is still trained, so a "dense" result at
AUC 1.0 does not say which branch did the memorising.

Four arms on the same data, split and seed:

  full          both branches, as the harness builds it
  dense_only    the sparse embedding output is forced to zero
  sparse_only   the dense bottom output is forced to zero
  logreg_dense  a linear model on the dense features, no embeddings at all

Early stopping is disabled by setting patience far above the epoch count, so the run
reaches the budget it claims. Per-epoch train and validation AUC and loss are kept: a
flat train curve and a chance validation curve mean something different from a rising
train curve with chance validation, and the earlier reports could not tell them apart.

The manifest carries what Gate 0 asks for: data SHA256, commit, command, the effective
configuration and the library versions. Without those the JSON is only a claim about
itself.

Usage:
    python code/analysis/recad_budget_test.py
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

from data.contract import load_contract  # noqa: E402
from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
OUT = ROOT / "code/results_tt_ablation/recad_budget_test_57.json"

EPOCHS = 60
BATCH = 512
LR = 3e-3
SEED = 0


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
    tag = "recad_budget_test"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(ROOT))
        return r.stdout.strip() or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def auc_of(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    if len(set(np.asarray(y).tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def scores_of(model, loader, device):
    model.eval()
    ys, ss = [], []
    with torch.no_grad():
        for batch in loader:
            y = batch["label"].cpu().numpy()
            logits = model({k: v.to(device) for k, v in batch.items()})
            ys.append(y)
            ss.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ss)


def main() -> int:
    args = Args()
    ctx = ExperimentContext(args)
    ctx.cfg.setdefault("train", {})["epochs"] = EPOCHS
    ctx.cfg.setdefault("train", {})["early_stop_patience"] = 10**6
    ctx.cfg.setdefault("train", {})["lr"] = LR

    loaders = ctx.loaders(SEED)
    n_train = len(loaders["train"].dataset)
    steps_per_epoch = int(np.ceil(n_train / BATCH))

    rows = []
    for arm in ("full", "dense_only", "sparse_only"):
        recad = RecADConfig.from_cfg(
            ctx.cfg, use_eff_tt=False, use_reorder=False, use_pipeline=False
        )
        model = ctx.build_model(recad, ordering="identity", seed=SEED)

        if arm == "dense_only":
            # Constant embedding output: the head sees the dense path only.
            zero = torch.zeros(1, model.emb_dim, device=ctx.device)
            model.embedding.forward = lambda ids, _z=zero: _z.expand(ids.shape[0], -1).clone()
        elif arm == "sparse_only":
            zero_dense = torch.zeros(1, model.recad.hidden, device=ctx.device)
            model.bottom.forward = lambda x, _z=zero_dense: _z.expand(x.shape[0], -1).clone()

        t0 = time.perf_counter()
        hist = model.fit(loaders["train"], loaders["val"], device=ctx.device)
        fit_s = time.perf_counter() - t0

        epochs_run = len(hist.get("train_loss", []) or [])
        ytr, str_ = scores_of(model, loaders["train"], ctx.device)
        yva, sva = scores_of(model, loaders["val"], ctx.device)
        yte, ste = scores_of(model, loaders["test"], ctx.device)

        row = {
            "arm": arm,
            "epochs_run": epochs_run,
            "steps_per_epoch": steps_per_epoch,
            "optimizer_steps": steps_per_epoch * epochs_run,
            "fit_seconds": fit_s,
            "train_auc": auc_of(ytr, str_),
            "val_auc": auc_of(yva, sva),
            "test_auc": auc_of(yte, ste),
            "curve": {
                "train_loss": [float(x) for x in (hist.get("train_loss") or [])],
                "val_auc": [float(x) for x in (hist.get("val_auc") or [])],
            },
        }
        # per-family test AUC
        at = loaders["test"].dataset.attack_type[loaders["test"].dataset.index]
        for name, code in (("random", 1), ("stealthy", 2), ("load_redist", 3)):
            m = (np.asarray(at) == code)
            if m.any() and (~m).any():
                row[f"test_auc_{name}"] = auc_of(
                    np.concatenate([np.zeros(int((~m).sum())), np.ones(int(m.sum()))]),
                    np.concatenate([ste[~m], ste[m]]),
                )
        rows.append(row)
        print(
            f"  {arm:<12} ep={epochs_run:<3} steps={row['optimizer_steps']:<5}"
            f" train_auc={row['train_auc']:.4f} val_auc={row['val_auc']:.4f}"
            f" test_auc={row['test_auc']:.4f} fit={fit_s:.0f}s",
            flush=True,
        )

    # linear reference on dense features only
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ds = loaders["train"].dataset
    tr_i, va_i, te_i = ds.index, loaders["val"].dataset.index, loaders["test"].dataset.index
    dense = loaders["train"].dataset.dense
    sc = StandardScaler().fit(dense[tr_i])
    clf = LogisticRegression(max_iter=2000).fit(
        sc.transform(dense[tr_i]), loaders["train"].dataset.label[tr_i]
    )
    lr_row = {
        "arm": "logreg_dense",
        "train_auc": auc_of(ds.label[tr_i], clf.predict_proba(sc.transform(dense[tr_i]))[:, 1]),
        "test_auc": auc_of(ds.label[te_i], clf.predict_proba(sc.transform(dense[te_i]))[:, 1]),
        "note": "no embeddings; dense features, standardised on training rows",
    }
    rows.append(lr_row)
    print(f"  logreg_dense train_auc={lr_row['train_auc']:.4f} test_auc={lr_row['test_auc']:.4f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "question": (
                    "with early stopping disabled and a real budget, does any signal "
                    "path learn -- and which branch carries it?"
                ),
                "manifest": {
                    "git_head": git_head(),
                    "data_file": str(DATA.relative_to(ROOT)),
                    "data_sha256": sha256_of(DATA),
                    "command": "python code/analysis/recad_budget_test.py",
                    "epochs": EPOCHS,
                    "batch_size": BATCH,
                    "lr": LR,
                    "seed": SEED,
                    "early_stop_patience": 10**6,
                    "steps_per_epoch": steps_per_epoch,
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "cuda": bool(torch.cuda.is_available()),
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                },
                "arms": ["full", "dense_only", "sparse_only", "logreg_dense"],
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
