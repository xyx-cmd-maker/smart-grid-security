"""Build a file-level SHA manifest for work-history snapshot and verify a restore.

Why this exists
---------------
A manifest that contains its own hash is self-referential: regenerating it changes the
file it just hashed, so the entry is stale by construction (this was observed as a
1-file mismatch on 2026-11-21). This builder therefore **excludes** the manifest and its
`.sha256` sidecar from `entries`, and records the manifest's own digest in the sidecar.

Usage
-----
    python code/_build_work_history_manifest.py            # write manifest + sidecar
    python code/_build_work_history_manifest.py --restore  # copy snapshot to temp,
                                                           # re-hash, import helper

Exit code 0 = manifest written and (with --restore) every entry matched.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "work-history"
SNAP = WH / "snapshot"
AUDIT = ROOT / "literature" / "A-revision" / "audit"
MANIFEST = AUDIT / "work-history-manifest.json"
SIDECAR = AUDIT / "work-history-manifest.sha256"
REL_MANIFEST = "literature/A-revision/audit/work-history-manifest.json"
REL_SIDECAR = "literature/A-revision/audit/work-history-manifest.sha256"
EXCLUDE = {REL_MANIFEST, REL_SIDECAR}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build() -> dict:
    entries = []
    for p in sorted(SNAP.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(SNAP)).replace("\\", "/")
        if rel in EXCLUDE:
            continue
        src = ROOT / rel
        entries.append({
            "path": rel,
            "snapshot_sha256": sha(p),
            "snapshot_bytes": p.stat().st_size,
            "source_sha256": sha(src) if src.exists() else None,
            "source_matches_snapshot": (sha(src) == sha(p)) if src.exists() else None,
        })
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(WH)).stdout.strip()
    return {
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "work_history_head": head,
        "snapshot_root": str(SNAP),
        "files": len(entries),
        "matching_sources": sum(1 for e in entries if e["source_matches_snapshot"] is True),
        "snapshot_only": sum(1 for e in entries if e["source_sha256"] is None),
        "excluded_self": sorted(EXCLUDE),
        "entries": entries,
    }


def restore() -> tuple:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="recad-restore-"))
    shutil.copytree(SNAP, tmp / "snapshot")
    root = tmp / "snapshot"
    mismatched, missing = [], []
    for e in manifest["entries"]:
        p = root / e["path"]
        if not p.exists():
            missing.append(e["path"])
            continue
        if sha(p) != e["snapshot_sha256"]:
            mismatched.append(e["path"])
    # import smoke: load the helper from the restored tree, no training
    sys.path.insert(0, str(root / "code" / "analysis"))
    import recad_update_schema as m  # noqa: E402
    ok = m.update_fields(42, 14, 60)["best_checkpoint_updates"] == 630
    shutil.rmtree(tmp, ignore_errors=True)
    return mismatched, missing, ok


def main() -> int:
    if "--restore" in sys.argv[1:]:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        mismatched, missing, ok = restore()
        print(f"  restore files={len(manifest['entries'])} "
              f"mismatch={len(mismatched)} missing={len(missing)} import_ok={ok}")
        for x in mismatched[:5]:
            print(f"  MISMATCH {x}")
        for x in missing[:5]:
            print(f"  MISSING {x}")
        rec_path = None
        argv = sys.argv[1:]
        if "--receipt" in argv:
            i = argv.index("--receipt")
            if i + 1 < len(argv):
                rec_path = Path(argv[i + 1])
        if rec_path is not None:
            receipt = {
                "receipt_type": "work_history_restore_test",
                "tested_at": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
                "files_checked": len(manifest["entries"]),
                "mismatches": len(mismatched),
                "missing": len(missing),
                "import_smoke_ok": ok,
                "manifest_sha256": sha(MANIFEST),
                "manifest_bytes": MANIFEST.stat().st_size,
                "work_history_head": manifest.get("work_history_head"),
                "restored_to": "temporary copy of work-history/snapshot (deleted after hashing)",
                "executor": "DSH lead session",
            }
            rec_path.parent.mkdir(parents=True, exist_ok=True)
            rec_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  receipt={rec_path}")
        print("  RESULT: " + ("PASS" if not mismatched and not missing and ok else "FAIL"))
        return 0 if not mismatched and not missing and ok else 1

    man = build()
    MANIFEST.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    digest = sha(MANIFEST)
    SIDECAR.write_text(f"{digest}  work-history-manifest.json\n", encoding="utf-8")
    # keep the snapshot copies in step with the freshly written files
    (SNAP / REL_MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MANIFEST, SNAP / REL_MANIFEST)
    shutil.copy2(SIDECAR, SNAP / REL_SIDECAR)
    print(f"  files={man['files']} matching={man['matching_sources']} snapshot_only={man['snapshot_only']} "
          f"manifest_sha256={digest[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
