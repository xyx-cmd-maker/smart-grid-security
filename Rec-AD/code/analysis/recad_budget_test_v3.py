"""Budget test, corrected for the two ways the last one was not measuring what it claimed.

Two defects in the previous run, both found in audit and both confirmed in the source:

1. `train.py:123` calls `model.load_state_dict(best_state)` unconditionally at the end of
   training. Whatever AUC is computed after `fit()` returns therefore belongs to the
   BEST-validation epoch, not to the last one. On 60 epochs with the observed curves the
   selected checkpoints were epochs 7, 15 and 17 -- 294 to 714 updates, not 2,520. So the
   earlier claim "2,520 steps and still at chance" described a model that may have taken
   a fifth of those steps. This version captures the pre-restore weights and reports both.

2. `dataset.py:260` builds one `torch.Generator` per loader at construction, and the
   training generator keeps advancing across epochs. Reusing one `loaders` object for three
   arms gives each arm a different batch order at the same seed. This version rebuilds the
   loaders per arm so every arm sees the same order.

Family AUCs are also computed the way the project's evaluation defines them -- normal rows
against one attack family, with the other families excluded -- rather than one-vs-rest.

Usage:
    python code/analysis/recad_budget_test_v3.py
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
from data.dataset import build_loaders  # noqa: E402
from experiments._harness import ExperimentContext  # noqa: E402
from recad.model import RecADConfig  # noqa: E402
from analysis.recad_update_schema import (  # noqa: E402
    atomic_write_json,
    ensure_output_available,
    schema_block,
    split_hash,
    update_fields,
)
import sklearn  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
# v2 wrote this file directly. It is now a historical artefact: v3 never writes it.
SUPERSEDES = ROOT / "code/results_tt_ablation/recad_budget_test_v2_57.json"
# v3 writes a schema-versioned file, so re-running never overwrites evidence.
OUT = ROOT / "code/results_tt_ablation/recad_budget_test_v3_57.json"

EPOCHS = 60
BATCH = 512
LR = 3e-3
SEED = 0
FAMILIES = {"random": 1, "stealthy": 2, "load_redist": 3}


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
    tag = "recad_budget_test_v3"
    orderings = "identity"
    target_fpr = 0.01
    check_backend = False
    force = False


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


def git_dirty() -> bool:
    try:
        r = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=str(ROOT))
        return bool(r.stdout.strip())
    except Exception:
        return True


def module_hashes() -> dict:
    paths = [
        "code/analysis/recad_budget_test_v3.py",
        "code/analysis/recad_update_schema.py",
        "code/train.py",
        "code/data/dataset.py",
        "code/recad/model.py",
        "code/experiments/_harness.py",
        "code/evaluate.py",
    ]
    out = {}
    for rel in paths:
        p = ROOT / rel
        out[rel] = sha256_of(p) if p.exists() else None
    return out


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha(path: Path):
    return sha256_of(path) if path.exists() else None


def _git_capture(args) -> str:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=str(ROOT))
        return r.stdout
    except Exception:
        return ""


def split_sha256(loaders):
    """Hash the membership indices actually used by this run.

    FDIADataset keeps them in ``self.index`` (code/data/dataset.py:54). Any other
    attribute silently degrades this into a size hash.
    """
    try:
        parts = {}
        for key in ("train", "val", "test"):
            ds = loaders[key].dataset
            idx = getattr(ds, "index", None)
            if idx is None:
                return None
            parts[key] = np.asarray(idx, dtype=np.int64).ravel().tolist()
        return split_hash(parts)
    except Exception:
        return None


def _requirements_path():
    for rel in ("code/requirements.txt", "requirements.txt"):
        p = ROOT / rel
        if p.exists():
            return p
    return None


def _untracked_tree_sha256() -> str:
    """Hash path + bytes of every untracked, non-ignored file (stable order)."""
    listing = _git_capture(["ls-files", "--others", "--exclude-standard"])
    paths = sorted(p.strip() for p in listing.splitlines() if p.strip())
    h = hashlib.sha256()
    for rel in paths:
        p = ROOT / rel
        h.update(rel.encode("utf-8"))
        if p.is_file():
            h.update(sha256_of(p).encode("ascii"))
        else:
            h.update(b"<missing>")
    return h.hexdigest()


def _actual_config(ctx, args) -> dict:
    """The configuration that this process actually used.

    `ctx.cfg` is the config file as loaded; it names a different dataset, batch size,
    tier and seed set than this script passes at runtime, so serialising it as
    "effective" would describe an experiment that never ran. The dict below records the
    runtime values explicitly and keeps the raw file only as `raw_cfg` (labelled).
    """
    return {
        "data_path": str(DATA),
        "data_sha256": sha256_of(DATA),
        "tier": args.tier,
        "batch_size": BATCH,
        "epochs": EPOCHS,
        "lr": LR,
        "seed": SEED,
        "early_stop_patience": 10 ** 6,
        "target_fpr": args.target_fpr,
        "use_eff_tt": False,
        "use_reorder": False,
        "use_pipeline": False,
        "splits": {"train": 0, "val": 1, "test": 2},
        "standardize": False,
        "raw_cfg": ctx.cfg,
        "raw_cfg_note": "the config file as loaded; NOT the values used by this run",
    }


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
            logits = model({k: v.to(device) for k, v in batch.items()})
            ss.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(ats)


def family_auc(y, s, at) -> dict:
    """normal (attack_type 0) against one family, other families excluded."""
    out = {}
    normal = at == 0
    for name, code in FAMILIES.items():
        fam = at == code
        m = normal | fam
        if fam.sum() and normal.sum():
            out[name] = {"auc": auc(np.concatenate([np.zeros(normal.sum()), np.ones(fam.sum())]),
                                    np.concatenate([s[normal], s[fam]])),
                         "n_pos": int(fam.sum()), "n_neg": int(normal.sum())}
    return out


def main() -> int:
    t_start = time.time()
    args = Args()
    args.force = "--allow-overwrite" in sys.argv[1:]
    ensure_output_available(OUT, force=args.force)
    ctx = ExperimentContext(args)
    ctx.cfg.setdefault("train", {})["epochs"] = EPOCHS
    ctx.cfg.setdefault("train", {})["early_stop_patience"] = 10**6
    ctx.cfg.setdefault("train", {})["lr"] = LR

    data = ctx.data
    ratios = (ctx.cfg.get("data", {}) or {}).get("split_ratios")

    rows = []
    split_sha = None
    split_parts = None
    for arm in ("full", "dense_only", "sparse_only"):
        # Fresh loaders per arm: the training generator advances with every epoch, and a
        # shared object would hand each arm a different batch order at the same seed.
        loaders = build_loaders(data, batch_size=BATCH, num_workers=0,
                                standardize=False, ratios=ratios, seed=SEED)
        if split_sha is None:
            split_parts = {}
            for _k in ("train", "val", "test"):
                _ds = loaders[_k].dataset
                _idx = getattr(_ds, "index", None)
                if _idx is None:
                    raise SystemExit("cannot compute split hash: dataset has no .index")
                split_parts[_k] = np.asarray(_idx, dtype=np.int64).ravel().tolist()
            split_sha = split_hash(split_parts)
        n_train = len(loaders["train"].dataset)
        spe = int(np.ceil(n_train / BATCH))

        recad = RecADConfig.from_cfg(ctx.cfg, use_eff_tt=False, use_reorder=False, use_pipeline=False)
        model = ctx.build_model(recad, ordering="identity", seed=SEED)

        if arm == "dense_only":
            zero = torch.zeros(1, model.emb_dim, device=ctx.device)
            model.embedding.forward = lambda ids, _z=zero: _z.expand(ids.shape[0], -1).clone()
        elif arm == "sparse_only":
            zd = torch.zeros(1, model.recad.hidden, device=ctx.device)
            model.bottom.forward = lambda x, _z=zd: _z.expand(x.shape[0], -1).clone()

        # Capture the weights that exist immediately before train.py restores best_state.
        captured = {}
        orig_load = model.load_state_dict

        def patched(sd, *a, **k):
            # Capture only the FIRST restore (the one train.py performs after fit()).
            # Our own reload of the captured weights below also goes through here; without
            # this guard that second call would overwrite the record with the best weights.
            if "final" not in captured:
                captured["final"] = {n: v.detach().clone() for n, v in model.state_dict().items()}
            return orig_load(sd, *a, **k)

        model.load_state_dict = patched

        t0 = time.perf_counter()
        hist = model.fit(loaders["train"], loaders["val"], device=ctx.device)
        fit_s = time.perf_counter() - t0

        best_ep = hist.get("best_epoch")
        epochs_run = len(hist.get("epochs", []) or [])

        ytr, str_, _ = scores(model, loaders["train"], ctx.device)
        yva, sva, _ = scores(model, loaders["val"], ctx.device)
        yte, ste, ate = scores(model, loaders["test"], ctx.device)
        best = {
            "train_auc": auc(ytr, str_),
            "val_auc": auc(yva, sva),
            "test_auc": auc(yte, ste),
            "test_family": family_auc(yte, ste, ate),
        }

        final = None
        if "final" in captured:
            model.load_state_dict(captured["final"])
            ytr2, str2, _ = scores(model, loaders["train"], ctx.device)
            yva2, sva2, _ = scores(model, loaders["val"], ctx.device)
            yte2, ste2, ate2 = scores(model, loaders["test"], ctx.device)
            final = {
                "train_auc": auc(ytr2, str2),
                "val_auc": auc(yva2, sva2),
                "test_auc": auc(yte2, ste2),
                "test_family": family_auc(yte2, ste2, ate2),
            }

        upd = update_fields(spe, best_ep, epochs_run)
        rows.append({
            "arm": arm,
            "best_epoch": best_ep,  # legacy alias of best_epoch_zero_based; see schema_note
            **upd,
            "fit_seconds": fit_s,
            "best_checkpoint": best,
            "final_checkpoint": final,
            "curve": {
                "train_loss": [float(x) for x in (hist.get("train_loss") or [])],
                "val_auc": [float(x) for x in (hist.get("val_auc") or [])],
                "val_auc_by_family": hist.get("val_auc_by_family") or [],
            },
        })
        b, f = best, (final or {})
        print(f"  {arm:<12} ep={epochs_run:<3} best_ep={best_ep!s:<4} "
              f"BEST test={b['test_auc']:.4f} FINAL test={f.get('test_auc', float('nan')):.4f} "
              f"| BEST train={b['train_auc']:.4f} FINAL train={f.get('train_auc', float('nan')):.4f}",
              flush=True)


    actual_cfg = _actual_config(ctx, args)
    side_split = OUT.with_name(OUT.stem + ".split_indices.json")
    side_cfg = OUT.with_name(OUT.stem + ".effective_config.json")
    atomic_write_json(side_split, split_parts or {})
    atomic_write_json(side_cfg, actual_cfg)
    payload = {
        "question": (
            "with the best-checkpoint restore captured and per-arm loader state reset, "
            "what do the best and final checkpoints each score?"
        ),
        "manifest": {
            "git_head": git_head(),
            "worktree_dirty": git_dirty(),
            "data_file": str(DATA.relative_to(ROOT)),
            "data_sha256": sha256_of(DATA),
            "split_sha256": split_sha,
            "effective_config": actual_cfg,
            "effective_config_sha256": sha256_of(side_cfg),
            "effective_config_canonical_sha256": _sha256_text(json.dumps(actual_cfg, sort_keys=True, default=str)),
            "split_indices_sha256": sha256_of(side_split),
            "requirements_sha256": _file_sha(ROOT / "requirements.txt") or _file_sha(ROOT / "code/requirements.txt"),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "git_status_porcelain": _git_capture(["status", "--porcelain"])[:20000],
            "git_status_sha256": _sha256_text(_git_capture(["status", "--porcelain"])),
            "git_diff_sha256": _sha256_text(_git_capture(["diff"])),
            "stdout_path": None,
            "stdout_capture_note": "capture with shell Tee-Object; receipts live in literature/A-revision/audit/receipts/",
            "stderr_path": None,
            "npz_sha256": sha256_of(DATA),
            "split_indices_path": str(side_split.relative_to(ROOT)),
            "effective_config_path": str(side_cfg.relative_to(ROOT)),
            "requirements_path": (str(_requirements_path()) if _requirements_path() else None),
            "requirements_status": "PRESENT" if _requirements_path() else "MISSING",
            "git_status_truncated": len(_git_capture(["status", "--porcelain"])) > 20000,
            "git_diff_cached_sha256": _sha256_text(_git_capture(["diff", "--cached"])),
            "git_diff_unstaged_sha256": _sha256_text(_git_capture(["diff"])),
            "untracked_tree_sha256": _untracked_tree_sha256(),
            "untracked_file_count": len([x for x in _git_capture(["ls-files", "--others", "--exclude-standard"]).splitlines() if x.strip()]),
            "overwrite_allowed": bool(args.force),
            "script": "code/analysis/recad_budget_test_v3.py",
            "script_sha256": sha256_of(Path(__file__).resolve()),
            "command": "python code/analysis/recad_budget_test_v3.py",
            "supersedes": str(SUPERSEDES.relative_to(ROOT)),
            "supersedes_sha256": sha256_of(SUPERSEDES) if SUPERSEDES.exists() else None,
            "module_sha256": module_hashes(),
            "epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "seed": SEED,
            "early_stop_patience": 10**6,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t_start)),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            **schema_block(),
        },
        "family_definition": "normal (attack_type 0) vs one family; other families excluded",
        "records": rows,
    }
    atomic_write_json(OUT, payload, force=args.force)
    print(f"  written {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
