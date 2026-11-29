"""P5 paired smoke v2: seeded arms, per-arm loaders, validation threshold, matched FPR.

ENGINEERING SMOKE / NON-CLAIM. Fixes over v1:
* set_seed before model construction for each arm;
* a fresh loader per arm so batch order is identical;
* split_sha256 is a real split fingerprint from row_index arrays;
* core_source_sha256 pins model/loader/frontend/eval code;
* scores keys match load_bundle (logits/label/attack_type/row);
* reports both the validation-threshold point and a matched-FPR point (post-hoc).
"""
import argparse
import hashlib
import json
import subprocess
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
from recad.common import load_config, set_seed  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
REPO = ROOT.parent
OUT = ROOT / "code/results_tt_ablation/p5_smoke_v2"
CORE = ("code/baselines/_common.py", "code/baselines/_sequence.py",
        "code/baselines/transformer.py", "code/baselines/registry.py",
        "code/data/dataset.py", "code/data/contract.py", "code/recad/tt_table.py",
        "code/evaluate.py", "code/_p5_smoke.py")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arrays(loader):
    y, a, r = [], [], []
    for b in loader:
        y.append(b["label"].numpy()); a.append(b["attack_type"].numpy()); r.append(b["row_index"].numpy())
    return np.concatenate(y).astype(int), np.concatenate(a).astype(int), np.concatenate(r).astype(np.int64)


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for b in loader:
            out.append(model({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}).cpu().numpy())
    return np.concatenate(out).ravel()


def split_fp(data, seed):
    h = hashlib.sha256()
    for split in ("train", "val", "test"):
        lo = build_loaders(data, batch_size=4096, num_workers=0, standardize=False, seed=seed)
        y, a, r = arrays(lo[split])
        h.update(f"|{split}:{len(y)}".encode()); h.update(np.ascontiguousarray(r).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config()
    cfg.setdefault("data", {})["standardize"] = False
    cfg.setdefault("train", {})["epochs"] = args.epochs
    cfg.setdefault("train", {})["seed"] = args.seed
    data = load_contract(str(DATA)); spec = build_spec(data)
    fp = split_fp(data, args.seed)
    core = {p: sha(ROOT / p) for p in CORE if (ROOT / p).exists()}
    global OUT
    OUT = ROOT / "code/results_tt_ablation" / f"p5_s{args.seed}"
    if OUT.exists():
        if not args.force:
            print(f"REFUSING to overwrite {OUT}; pass --force to archive and replace a finished run")
            return 2
        archive = OUT.parent / "archive" / f"{OUT.name}-{time.strftime('%Y%m%dT%H%M%S')}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        pre_move = {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob("*") if p.is_file()}
        _rec = ROOT / "literature/A-revision/audit/receipts"
        _rec.mkdir(parents=True, exist_ok=True)
        (_rec / f"p5-archive-{OUT.name}-{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(
            json.dumps({"run": OUT.name, "archived_to": str(archive),
                        "pre_move_sha256": pre_move,
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                       indent=2), encoding="utf-8")
        OUT.rename(archive)
        (archive / "ARCHIVED.json").write_text(
            json.dumps({"archived_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "reason": "replaced by --force run", "new_dir": str(OUT),
                        "pre_move_sha256": pre_move,
                        "cmd": " ".join(sys.argv)}, indent=2), encoding="utf-8")
        print(f"  archived previous run to {archive}")
    OUT.mkdir(parents=True, exist_ok=True)
    run_state = {"seed": args.seed, "epochs": args.epochs, "phase": "running",
                 "cmd": " ".join(sys.argv), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "pid": __import__("os").getpid(),
                 "log_path": __import__("os").environ.get("P5_LOG", ""),
                 "arm": "pending", "backfilled": False}
    (OUT / "run-state.json").write_text(json.dumps(run_state, indent=2), encoding="utf-8")
    results = {}
    for impl in ("per_column_dense", "tt_offset"):
        set_seed(args.seed)
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        c = json.loads(json.dumps(cfg))
        c.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = impl
        c.setdefault("data", {})["path"] = str(DATA.relative_to(ROOT))
        c.setdefault("train", {})["batch_size"] = 512
        c.setdefault("train", {})["epochs"] = args.epochs
        run_state["arm"] = impl
        (OUT / "run-state.json").write_text(json.dumps(run_state, indent=2), encoding="utf-8")
        model = build_detector("Transformer", spec, c, data)
        loaders = build_loaders(data, batch_size=512, num_workers=0, standardize=False, seed=args.seed)
        t0 = time.perf_counter(); hist = model.fit(loaders["train"], loaders["val"], device=device)
        fit_s = time.perf_counter() - t0
        sv = predict(model, loaders["val"], device); st = predict(model, loaders["test"], device)
        yv, av, _ = arrays(loaders["val"]); yt, at, rt = arrays(loaders["test"])
        thr = float(np.quantile(sv[av == ATTACK_NORMAL], 0.99))
        res = {"impl": impl, "fit_seconds": round(fit_s, 2), "threshold": thr,
               "val_auc": float(_auc(yv, sv)), "test_auc": float(_auc(yt, st)),
               "test_benign_fpr": float((st[at == ATTACK_NORMAL] >= thr).mean()),
               "families": {}}
        for code, name in ((1, "random"), (2, "stealthy"), (3, "load_redist")):
            sel = at == code
            res["families"][name] = float((st[sel] >= thr).mean()) if sel.any() else None
        bdir = OUT / f"bundle_{impl}"
        import shutil
        if bdir.exists(): shutil.rmtree(bdir)
        save_bundle(bdir, model, config=c, data_path=DATA, data_sha256=sha(DATA),
                    split_sha256=fp, core_source_sha256=core,
                    source_commit=subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                                 capture_output=True, text=True).stdout.strip(),
                    scores={"logits": st, "label": yt, "attack_type": at, "row": rt,
                            "val_logits": sv, "val_label": yv, "val_attack": av},
                    extra={"n_rows": int(np.asarray(data["label"]).shape[0])})
        results[impl] = {"result": res, "bundle_dir": str(bdir.relative_to(ROOT)),
                         "_st": st, "_at": at}
        run_state.setdefault("arms", {})[impl] = {
            "phase": "done", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (OUT / "run-state.json").write_text(json.dumps(run_state, indent=2), encoding="utf-8")
        print(f"  {impl}: auc={res['test_auc']:.4f} fpr={res['test_benign_fpr']:.4f} "
              f"stealthy={res['families']['stealthy']:.4f} redist={res['families']['load_redist']:.4f}")

    # post-hoc matched-FPR point: common rate = dense arm realized FPR
    base = results["per_column_dense"]["result"]["test_benign_fpr"]
    for _impl, _rec in results.items():
        _st = _rec.pop("_st"); _at = _rec.pop("_at")
        _benign = _st[_at == ATTACK_NORMAL]
        _thr = float(np.quantile(_benign, 1.0 - base))
        _rec["result"]["matched_fpr_point"] = {
            "target_fpr": base, "threshold": _thr,
            "families": {name: (float((_st[_at == code] >= _thr).mean())
                         if (_at == code).any() else None)
                         for code, name in ((1, "random"), (2, "stealthy"), (3, "load_redist"))},
        }
    summary = {"schema": "recad.p5_smoke/2", "claim": "ENGINEERING SMOKE / NON-CLAIM",
               "epochs": args.epochs,
               "n_epochs_run": (len(hist["epochs"]) if isinstance(hist, dict)
                                and isinstance(hist.get("epochs"), (list, tuple))
                                else args.epochs),
               "steps_per_epoch": len(loaders["train"]),
               "seed": args.seed, "device": device, "batch_size": 512,
               "data": str(DATA.relative_to(ROOT)), "data_sha256": sha(DATA),
               "split_sha256": fp, "core_source_sha256": core,
               "threshold_source": "validation_benign_q99", "matched_fpr_target": base,
               "arms": results, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run_state.update({"phase": "done", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    (OUT / "run-state.json").write_text(json.dumps(run_state, indent=2), encoding="utf-8")
    print(f"  summary={OUT / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
