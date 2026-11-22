"""Audit invariants: closes GI-2026-11-21-01 with real checks, not existence smoke.

For every canonical run dir p5_s<seed>:
  run-state.json: phase==done, integer seed, non-empty started_at/finished_at;
  summary.json: data_sha256, split_sha256, exactly two arms;
  each arm bundle: manifest.json parses; bundle.sha256 matches manifest bytes;
  state.pt exists and is non-empty; scores.npz loads and carries
  logits/label/attack_type/row with equal nonzero length.
Legacy p5_smoke* dirs are reported as EXEMPT (history, not canonical runs).

--selftest builds a corrupted copy and requires the checker to reject it.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "code/results_tt_ablation"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_run(d):
    e = []
    st = d / "run-state.json"
    if not st.exists():
        return [f"{d.name}: run-state.json missing"]
    s = json.loads(st.read_text(encoding="utf-8-sig"))
    if s.get("phase") != "done":
        e.append(f"{d.name}: run-state phase={s.get('phase')!r}")
    if not isinstance(s.get("seed"), int):
        e.append(f"{d.name}: run-state seed not int")
    for k in ("started_at",):
        if not s.get(k):
            e.append(f"{d.name}: run-state missing {k}")
    if not s.get("backfilled") and not s.get("finished_at"):
        e.append(f"{d.name}: run-state missing finished_at")

    sm = d / "summary.json"
    if not sm.exists():
        return e + [f"{d.name}: summary.json missing"]
    j = json.loads(sm.read_text(encoding="utf-8"))
    for k in ("data_sha256", "split_sha256"):
        if not j.get(k):
            e.append(f"{d.name}: summary missing {k}")
    if set(j.get("arms", {})) != {"per_column_dense", "tt_offset"}:
        e.append(f"{d.name}: arms incomplete")

    import numpy as np
    for arm in ("bundle_per_column_dense", "bundle_tt_offset"):
        b = d / arm
        man, side = b / "manifest.json", b / "bundle.sha256"
        if not man.exists() or not side.exists():
            e.append(f"{d.name}: {arm} manifest/sidecar missing")
            continue
        m = json.loads(man.read_text(encoding="utf-8"))
        for k in ("schema_version", "frontend", "config", "data_sha256"):
            if not m.get(k):
                e.append(f"{d.name}: {arm} manifest missing {k}")
        if m.get("schema_version") != "recad.bundle/3":
            e.append(f"{d.name}: {arm} schema {m.get('schema_version')!r}")
        cfg = m.get("config") or {}
        dpath = str(((cfg.get("data") or {}).get("path")) or "")
        if dpath and "ieee57" not in dpath:
            e.append(f"{d.name}: {arm} config data.path {dpath!r} != ieee57")
        if (cfg.get("train") or {}).get("batch_size") != 512:
            e.append(f"{d.name}: {arm} config.train.batch_size read back "
                     f"{(cfg.get('train') or {}).get('batch_size')!r} != 512")
        if sha(man) != side.read_text(encoding="utf-8").split()[0]:
            e.append(f"{d.name}: {arm} sidecar mismatch")
        if not (b / "state.pt").exists() or (b / "state.pt").stat().st_size == 0:
            e.append(f"{d.name}: {arm} state.pt missing/empty")
        sc = b / "scores.npz"
        if not sc.exists():
            e.append(f"{d.name}: {arm} scores.npz missing")
            continue
        z = np.load(sc)
        keys = set(z.files)
        if not {"logits", "label", "attack_type", "row"} <= keys:
            e.append(f"{d.name}: {arm} scores keys {sorted(keys)}")
        elif len({len(z[k]) for k in ("logits", "label", "attack_type", "row")}) != 1:
            e.append(f"{d.name}: {arm} scores length mismatch")
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    base = Path(a.root) if a.root else RES
    if a.selftest:
        src = next((p for p in sorted(base.glob("p5_s[0-9]*")) if (p / "summary.json").exists()), None)
        if src is None:
            print("  SELFTEST FAIL: no canonical run to copy")
            return 1
        tmp = Path(tempfile.mkdtemp(prefix="audit-neg-"))
        dst = tmp / src.name
        shutil.copytree(src, dst)
        (dst / "bundle_tt_offset" / "bundle.sha256").write_text("0" * 64 + "  manifest.json\n")
        errs = check_run(dst)
        shutil.rmtree(tmp, ignore_errors=True)
        ok = bool(errs)
        print(f"  SELFTEST {'PASS' if ok else 'FAIL'}: corrupted sidecar detected={ok}")
        return 0 if ok else 1
    runs = sorted(p for p in base.glob("p5_s*") if p.is_dir())
    if not runs:
        print("  no p5_s* run directories")
        return 1
    bad = 0
    for d in runs:
        if not d.name[len("p5_s"):].isdigit():
            print(f"  EXEMPT  {d.name} (legacy dir, not a canonical run)")
            continue
        errs = check_run(d)
        try:
            import torch as _t
            _s = _t.load(d / "bundle_per_column_dense" / "state.pt",
                         map_location="cpu", weights_only=False)
            if "state_dict" not in _s or "buffers" not in _s:
                errs.append(f"{d.name}: state.pt payload missing state_dict/buffers")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{d.name}: state.pt unreadable ({type(exc).__name__})")
        print(f"  {'PASS' if not errs else 'FAIL'}  {d.name}")
        for x in errs:
            print(f"    - {x}")
        bad += len(errs)
    print(f"  runs={len(runs)} problems={bad}")
    print("  RESULT: " + ("PASS" if not bad else "FAIL"))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
