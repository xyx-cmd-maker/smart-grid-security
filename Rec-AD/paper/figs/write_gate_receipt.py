"""Run the manuscript gate and archive a receipt for the run.

The gate prints one line per literal it checks.  A run without a receipt is not
evidence, so this script captures the exact stdout, hashes the inputs that
determine the result, and writes both beside the audit trail:

    literature/A-revision/audit/receipts/verify-numbers.stdout.txt
    literature/A-revision/audit/receipts/verify-numbers.meta.json

Run:  python paper/figs/write_gate_receipt.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
GATE = ROOT / "paper" / "figs" / "verify_numbers.py"
OUT = ROOT / "literature" / "A-revision" / "audit" / "receipts"
STDOUT = OUT / "verify-numbers.stdout.txt"
META = OUT / "verify-numbers.meta.json"
FIGURE_DATA = ROOT / "paper" / "figs" / "figure-data.json"
SIDECAR = ROOT / "code" / "results_tt_ablation" / "p5_s0" / "bundle_tt_offset.effective-config.json"
TEX = ROOT / "paper" / "main.tex"
LEDGER = ROOT / "literature" / "A-revision" / "audit" / "C1-LEDGER.md"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, str(GATE)], capture_output=True)
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    STDOUT.write_text(stdout, encoding="utf-8")

    lines = stdout.splitlines()
    ok = sum(1 for ln in lines if ln.startswith("  ok "))
    fail = sum(1 for ln in lines if ln.startswith("  FAIL "))
    last = lines[-1] if lines else ""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        subject = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%s"],
                                 capture_output=True, text=True).stdout.strip()
    except OSError:
        head, subject = "", ""

    meta = {
        "gate": "paper/figs/verify_numbers.py",
        "gate_sha256": sha(GATE),
        "main_tex_sha256": sha(TEX),
        "figure_data_sha256": sha(FIGURE_DATA),
        "sidecar_sha256": sha(SIDECAR),
        "ledger_sha256": sha(LEDGER),
        "repo_root": str(REPO).replace("\\", "/"),
        "source_commit": head,
        "source_commit_subject": subject,
        "exit_code": proc.returncode,
        "checks_ok": ok,
        "checks_fail": fail,
        "result": last,
        "stdout_sha256": sha(STDOUT),
        "stdout_bytes": STDOUT.stat().st_size,
        "stderr_bytes": len(proc.stderr),
        "python": "%d.%d.%d" % sys.version_info[:3],
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "kind": "positive run",
    }
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": ok, "fail": fail, "result": last,
                      "meta": str(META), "stdout": str(STDOUT)}, indent=2))
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
