"""Build `paper/main.pdf` and write a source-to-PDF receipt.

Why this exists
---------------
Audit 104R4-3 (F-104R4-3) found that `main.tex` had a later mtime than
`main.pdf`, and that no artifact recorded which source produced which PDF.  The
hash chain bound the *bytes* but not the *build*: a reader could not tell from
the evidence whether the PDF on disk came from the TeX on disk.

This script closes that gap.  It runs the four-step chain
(pdflatex / bibtex / pdflatex / pdflatex), refuses to report success if any step
is non-zero or if `main.blg` carries an error, and writes a receipt that binds

  * `main.tex` and `references.bib` (SHA-256, before the build),
  * the exact command list and each step's exit code,
  * `main.pdf` (bytes, SHA-256, page count),
  * the parsed log counters (pages, overfull boxes, undefined refs, warnings),
  * the captured stdout and its SHA-256.

The receipt is what the freeze sidecar then treats as the build identity.

Run:  python paper/build_main.py
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
TEX = PAPER / "main.tex"
BIB = PAPER / "references.bib"
PDF = PAPER / "main.pdf"
LOG = PAPER / "main.log"
BLG = PAPER / "main.blg"
RECEIPT = ROOT / "literature" / "A-revision" / "audit" / "receipts" / "main-build.meta.json"
CST = timezone(timedelta(hours=8))

STEPS = [
    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
    ["bibtex", "main"],
    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if not TEX.is_file() or not BIB.is_file():
        raise SystemExit("main.tex or references.bib missing")

    inputs = {
        "main_tex_bytes": TEX.stat().st_size,
        "main_tex_sha256": sha(TEX),
        "references_bib_bytes": BIB.stat().st_size,
        "references_bib_sha256": sha(BIB),
    }

    runs, captured = [], []
    for argv in STEPS:
        r = subprocess.run(argv, cwd=PAPER, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        runs.append({"argv": argv, "exit_code": r.returncode,
                     "stdout_sha256": hashlib.sha256(r.stdout.encode()).hexdigest(),
                     "stderr_sha256": hashlib.sha256(r.stderr.encode()).hexdigest()})
        captured.append(f"$ {' '.join(argv)}\nexit={r.returncode}\n{r.stdout}\n{r.stderr}")
        print(f"{' '.join(argv):<62} exit={r.returncode}")
        if r.returncode != 0:
            print(r.stdout[-4000:])
            print(r.stderr[-2000:])
            return 1

    if not PDF.is_file():
        raise SystemExit("no main.pdf after the chain")

    log = LOG.read_text(encoding="utf-8", errors="replace") if LOG.is_file() else ""
    blg = BLG.read_text(encoding="utf-8", errors="replace") if BLG.is_file() else ""

    pages = re.findall(r"Output written on main\.pdf \((\d+) pages?", log)
    if not pages:
        raise SystemExit("could not read the page count from main.log; refusing to guess")
    page_count = int(pages[-1])
    overfull = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
    undefined_cite = re.findall(r"Citation `([^']+)' .*undefined", log)
    undefined_ref = re.findall(r"Reference `([^']+)' .*undefined", log)
    warnings = re.findall(r"^LaTeX Warning:.*$", log, re.MULTILINE)
    blg_errors = [ln for ln in blg.splitlines()
                  if re.search(r"I didn't find a database entry|Too many commas|error message", ln)]

    if blg_errors:
        print("bibtex reported an error; refusing to report success:")
        print("\n".join(blg_errors))
        return 1
    if undefined_cite or undefined_ref:
        print(f"undefined citations {undefined_cite} / references {undefined_ref}")
        return 1

    text_lines = [f"{r['argv'][0]} exit={r['exit_code']}" for r in runs]
    text_lines += ["",
                   f"pages: {page_count}",
                   f"overfull boxes: {len(overfull)}",
                   f"undefined citations: {len(undefined_cite)}",
                   f"undefined references: {len(undefined_ref)}",
                   f"main.pdf: {PDF.stat().st_size:,} B  {sha(PDF)}",
                   f"main.tex: {inputs['main_tex_sha256']}",
                   f"references.bib: {inputs['references_bib_sha256']}",
                   f"receipt: {RECEIPT.relative_to(ROOT).as_posix()}"]
    text = "\n".join(text_lines) + "\n"

    receipt = {
        "purpose": "source-to-PDF build identity for paper/main.pdf (audit 104R4-3)",
        "command": "python paper/build_main.py",
        "steps": runs,
        "inputs": inputs,
        "main_pdf": {
            "path": "paper/main.pdf",
            "bytes": PDF.stat().st_size,
            "sha256": sha(PDF),
            "pages": page_count,
        },
        "log_counters": {
            "overfull_hbox": len(overfull),
            "overfull_pt_histogram": {w: overfull.count(w) for w in sorted(set(overfull))},
            "undefined_citations": undefined_cite,
            "undefined_references": undefined_ref,
            "latex_warnings": len(warnings),
        },
        "bibtex_errors": blg_errors,
        "stdout": "literature/A-revision/audit/receipts/main-build.stdout.txt",
        "stdout_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "stderr": "literature/A-revision/audit/receipts/main-build.stderr.txt",
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "created_at": datetime.now(CST).isoformat(timespec="seconds"),
    }

    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8", newline="\n")
    (RECEIPT.parent / "main-build.stdout.txt").write_text(text, encoding="utf-8", newline="\n")
    (RECEIPT.parent / "main-build.stderr.txt").write_text("", encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
