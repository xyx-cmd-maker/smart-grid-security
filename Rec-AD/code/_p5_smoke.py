"""P5 engineering smoke: paired dense vs TT Transformer at a small epoch budget.

This is NOT the confirmatory P5 run (20 epochs, 3 seeds). It exists to produce the
first paired detection numbers on the production path, with validation-only
thresholds, per-family rates and realised test FPR, plus a persisted bundle per arm.

Usage: python code/_p5_smoke.py --epochs 3 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.checkpoint_bundle import save_bundle  # noqa: E402
from baselines.registry import build_detector  # noqa: E402
from data.contract import load_contract  # noqa: E402
from data.dataset import build_loaders, build_spec  # noqa: E402
from evaluate import ATTACK_NORMAL, _auc  # noqa: E402
from recad.common import load_config  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
OUT = ROOT / "code/results_tt_ablation/p5_smoke"


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scores_of(model, loader, device):
    try:
        return np.asarray(model.predict_proba(loader, device=device)).ravel()
    except Exception:
        model.eval()
        vals = []
        with torch.no_grad():
            for batch in loader:
                b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                vals.append(model(b).detach().cpu().numpy())
        return np.concatenate(vals).ravel()


def arrays_of(loader):
    labels, attacks, rows = [], [], []
    for b in loader:
        labels.append(b["label"].numpy())
        attacks.append(b["attack_type"].numpy())
        rows.append(b["row_index"].numpy())
    return (np.concatenate(labels).astype(int), np.concatenate(attacks).astype(int),
            np.concatenate(rows).astype(np.int64))


def run_arm(impl, cfg, data, spec, loaders, device, target_fpr=0.01):
    c = json.loads(json.dumps(cfg))
    c.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = impl
    model = build_detector("Transformer", spec, c, data)
    t0 = time.perf_counter()
    hist = model.fit(loaders["train"], loaders["val"], device=device)
    fit_s = time.perf_counter() - t0
    sv = scores_of(model, loaders["val"], device)
    st = scores_of(model, loaders["test"], device)
    yv, av, rv = arrays_of(loaders["val"])
    yt, at, rt = arrays_of(loaders["test"])
    benign_v = sv[av == ATTACK_NORMAL]
    thr = float(np.quantile(benign_v, 1.0 - target_fpr))
    res = {
        "impl": impl,
        "fit_seconds": round(fit_s, 2),
        "history": {k: hist.get(k) for k in ("epochs", "val_auc") if isinstance(hist, dict) and k in hist},
        "threshold": thr,
        "val_auc": float(_auc(yv, sv)),
        "test_auc": float(_auc(yt, st)),
        "test_benign_fpr": float((st[at == ATTACK_NORMAL] >= thr).mean()),
        "families": {},
    }
    for code, name in ((1, "random"), (2, "stealthy"), (3, "load_redist")):
        sel = at == code
        res["families"][name] = {
            "n": int(sel.sum()),
            "detect_rate": float((st[sel] >= thr).mean()) if sel.any() else None,
        }
    bundle = OUT / f"bundle_{impl}"
    if bundle.exists():
        import shutil
        shutil.rmtree(bundle)
    save_bundle(bundle, model, config=c, data_path=DATA, data_sha256=sha(DATA),
                split_sha256=sha(ROOT / "code/_p5_smoke.py"),
                source_commit=__import__("subprocess").run(
                    ["git", "-C", str(ROOT.parent), "rev-parse", "HEAD"],
                    capture_output=True, text=True).stdout.strip(),
                scores={"val_logits": sv, "test_logits": st, "val_label": yv,
                        "val_attack": av, "test_label": yt, "test_attack": at,
                        "test_row": rt},
                extra={"n_rows": int(np.asarray(data["label"]).shape[0])})
    return res, str(bundle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config()
    cfg.setdefault("data", {})["standardize"] = False
    cfg.setdefault("train", {})["epochs"] = args.epochs
    cfg.setdefault("train", {})["seed"] = args.seed
    data = load_contract(str(DATA))
    spec = build_spec(data)
    loaders = build_loaders(data, batch_size=512, num_workers=0, standardize=False,
                            seed=args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for impl in ("per_column_dense", "tt_offset"):
        print(f"  arm={impl} epochs={args.epochs} seed={args.seed} device={device}")
        res, bdir = run_arm(impl, cfg, data, spec, loaders, device)
        out[impl] = {"result": res, "bundle_dir": str(Path(bdir).relative_to(ROOT))}
        print(f"    test_auc={res['test_auc']:.4f} fpr={res['test_benign_fpr']:.4f} "
              f"families={ {k: v['detect_rate'] for k, v in res['families'].items()} }")
    summary = {
        "schema": "recad.p5_smoke/1",
        "claim": "ENGINEERING SMOKE / NON-CLAIM",
        "epochs": args.epochs, "seed": args.seed, "device": device,
        "data": str(DATA.relative_to(ROOT)), "data_sha256": sha(DATA),
        "target_fpr": 0.01, "threshold_source": "validation_benign",
        "arms": out, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  summary={OUT / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
