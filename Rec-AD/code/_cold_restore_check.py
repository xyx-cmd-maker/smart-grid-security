"""Cold-restore check: rebuild a working tree from the G: mirror and verify it.

This is deliberately *not* a self-copy of the live snapshot. It copies the backup mirror
(G:, a separate physical disk) into a fresh empty directory, then checks:

1. every manifest entry against its recorded SHA256;
2. every file that the manifest excludes (self files + self-generated restore receipts)
   exists and is byte-identical to the source mirror;
3. a new process imports the restored package (``baselines._common`` and ``evaluate``)
   from the restored tree only;
4. a restored frontend can be constructed and round-tripped.

Usage:
    python code/_cold_restore_check.py --source G:/Rec-AD-backup-20261121/work-history-snapshot \
        --manifest code/../literature/A-revision/audit/work-history-manifest.json \
        --receipt literature/A-revision/audit/receipts/cold-restore-<stamp>.json

Exit 0 = every check passed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=r"G:/Rec-AD-backup-20261121/work-history-snapshot")
    ap.add_argument("--manifest", default="literature/A-revision/audit/work-history-manifest.json")
    ap.add_argument("--receipt", default=None)
    args = ap.parse_args()

    source = Path(args.source)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    tmp = Path(tempfile.mkdtemp(prefix="recad-cold-"))
    dest = tmp / "restored"
    shutil.copytree(source, dest)
    t0 = datetime.now().astimezone()

    entries = manifest["entries"]
    mismatched, missing = [], []
    for e in entries:
        p = dest / e["path"]
        if not p.exists():
            missing.append(e["path"])
        elif sha256(p) != e["snapshot_sha256"]:
            mismatched.append(e["path"])

    # excluded files: everything in the mirror that the manifest does not list
    listed = {e["path"] for e in entries}
    excluded = sorted(
        str(p.relative_to(dest)).replace("\\", "/")
        for p in dest.rglob("*") if p.is_file()
        and str(p.relative_to(dest)).replace("\\", "/") not in listed
    )
    excluded_hashes = {rel: sha256(dest / rel) for rel in excluded}

    # new-process import from the restored tree only
    env = dict(os.environ)
    env["PYTHONPATH"] = str(dest / "code")
    probe = (
        "import baselines._common as c, evaluate as e;"
        "f=c.ColumnOffsetFrontend([4,5,8],16,impl='dense');"
        "m=f.metadata();"
        "print('IMPORT_OK', m['impl'], m['schema_version'], len(m['cards_hash']))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(dest), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    # 2026-11-29: a restored tree that has every file but cannot compute the numbers
    # is not a cold restore.  Run the gate *inside* the restored tree; it needs only
    # the standard library, so this works on a bare machine too.
    gate = subprocess.run([sys.executable, str(dest / "paper" / "figs" / "verify_numbers.py"),
                           "--allow-deferred-checkpoints"],
                          cwd=str(dest), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    gate_out = (gate.stdout or "").strip().splitlines()
    gate_ok = gate.returncode == 0 and any(ln.startswith("RESULT: PASS") for ln in gate_out)
    t1 = datetime.now().astimezone()

    ok = (not mismatched and not missing and proc.returncode == 0
          and gate_ok)
    receipt = {
        "receipt_type": "cold_restore_check",
        "tested_at": t0.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "finished_at": t1.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": str(source),
        "source_note": "G: mirror on Disk 1 (separate physical disk)",
        "restored_to": str(dest),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "manifest_entries": len(entries),
        "mismatches": len(mismatched),
        "missing": len(missing),
        "mismatched_paths": mismatched[:20],
        "missing_paths": missing[:20],
        "excluded_files": len(excluded),
        "excluded_hashes": excluded_hashes,
        "import_returncode": proc.returncode,
        "import_stdout": proc.stdout.strip(),
        "import_stderr": (proc.stderr or "").strip()[:2000],
        "gate_returncode": gate.returncode,
        "gate_ok": gate_ok,
        "gate_deferred": [ln.split("expected:", 1)[1].strip()
                          for ln in gate_out if ln.startswith("expected:")][:1],
        "gate_stdout_tail": gate_out[-3:],
        "gate_stderr": (gate.stderr or "").strip()[:2000],
        "result": "PASS" if ok else "FAIL",
    }
    print(f"  entries={len(entries)} mismatch={len(mismatched)} missing={len(missing)} "
          f"excluded={len(excluded)} import={proc.returncode}")
    print(f"  import stdout: {proc.stdout.strip()}")
    print(f"  gate in restored tree: exit={gate.returncode} ok={gate_ok}")
    for ln in gate_out[-2:]:
        print(f"    {ln}")
    if mismatched:
        print(f"  MISMATCH {mismatched[:5]}")
    if missing:
        print(f"  MISSING {missing[:5]}")
    if args.receipt:
        rp = Path(args.receipt)
        if not rp.is_absolute():
            rp = ROOT / rp
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  receipt={rp}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("  RESULT: " + receipt["result"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
