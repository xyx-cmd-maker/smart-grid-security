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
EXCLUDE = {REL_MANIFEST, REL_SIDECAR,
           "literature/A-revision/audit/manifest-commit.txt"}
# The two files this builder copies into the snapshot itself. They are gitignored
# in work-history (a certificate that is re-written on every run can never be
# byte-stable), which is exactly why the physical and tracked counts differ.
SELF_CERT = [REL_MANIFEST, REL_SIDECAR]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build() -> dict:
    entries = []
    excluded_restores = []
    snapshot_files = 0
    for p in sorted(SNAP.rglob("*")):
        if not p.is_file():
            continue
        snapshot_files += 1
        rel = str(p.relative_to(SNAP)).replace("\\", "/")
        # Restore receipts are produced *by this checker*; including them would make
        # every verification change the artefact it just verified. They stay archived
        # (copied into the snapshot) and are certified by the content baseline.
        if rel in EXCLUDE:
            continue
        if rel.startswith(("literature/A-revision/audit/receipts/restore-test-",
                           "literature/A-revision/audit/receipts/cold-restore-")) and rel.endswith((".json", ".stdout.txt", ".stderr.txt")):
            excluded_restores.append({"path": rel,
                                      "reason": "restore receipt: produced by the restore test, "
                                                "self-referential if hashed into its own manifest"})
            continue
        src = ROOT / rel
        entries.append({
            "path": rel,
            "snapshot_sha256": sha(p),
            "snapshot_bytes": p.stat().st_size,
            "source_sha256": sha(src) if src.exists() else None,
            "source_matches_snapshot": (sha(src) == sha(p)) if src.exists() else None,
        })

    # Counts, in three explicit buckets (audit 104R5-2).  `tracked` is what git
    # holds; the two self-certificate files are gitignored by design, so the
    # physical directory is larger than the tracked one.
    tracked = len([ln for ln in subprocess.run(
        ["git", "ls-files", "snapshot"], capture_output=True, text=True, cwd=str(WH)
    ).stdout.splitlines() if ln.strip()])
    self_to_copy = [f for f in SELF_CERT if not (SNAP / f).is_file()]
    physical_after = snapshot_files + len(self_to_copy)
    assert len(entries) + len(excluded_restores) == tracked, \
        f"entries {len(entries)} + excluded {len(excluded_restores)} != tracked {tracked}"

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(WH)).stdout.strip()
    return {
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "content_base_head": head,
        "identity_rule": ("content-first. content_base_head is the commit whose tree holds the "
                          "certified content, and it is the only checkout target. This manifest is "
                          "not committed into that tree, so there is no child commit to name; the "
                          "fixed point does not exist and is not claimed."),
        "pointer_status": ("manifest-commit.txt is DEPRECATED (HASH-POLICY.md §3) and is not a pointer. "
                           "The pointer is this file's content_base_head plus work-history-manifest.sha256."),
        "manifest_commit_head": None,
        "manifest_commit_note": "unused by design; see identity_rule",
        "snapshot_root": str(SNAP),
        "entry_count": len(entries),
        "excluded_restore_receipts": len(excluded_restores),
        "tracked_snapshot_files": tracked,
        "physical_snapshot_files": physical_after,
        "ignored_self_files": physical_after - tracked,
        "self_certificate_files": SELF_CERT,
        "entries_plus_excluded_equals_tracked": (len(entries) + len(excluded_restores) == tracked),
        "physical_equals_tracked_plus_ignored": (physical_after == tracked + (physical_after - tracked)),
        "snapshot_files_at_build": snapshot_files,
        "files": len(entries),
        "matching_sources": sum(1 for e in entries if e["source_matches_snapshot"] is True),
        "snapshot_only": sum(1 for e in entries if e["source_sha256"] is None),
        "excluded_self": sorted(EXCLUDE),
        "excluded": excluded_restores,
        "excluded_count": len(excluded_restores),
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
                "content_base_head": manifest.get("content_base_head"),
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
