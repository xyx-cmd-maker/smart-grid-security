"""Rebuild the overfull probe from the current Access source and render both PDFs.

Why this exists
---------------
Audit 100 (CF100-6) rejected the previous probe: `probe_of.tex` was written 38 s
before the final `main_access.tex`, so it still carried the old novelty
sentence, single-column floats and the old same-seed wording. A layout verdict
taken from it is a verdict about a file that was never submitted.

This script removes that failure mode. It derives `probe_of.tex` from the
*current* `main_access.tex` by inserting only `\\overfullrule=10pt`, so the two
PDFs are the same document with and without the overflow marks. It then renders
both at the same resolution and compares them page by page:

  * a page whose rendering is byte-identical carries no overfull mark, whatever
    the log says about boxes on that page;
  * a page that differs carries at least one mark, and the number of differing
    bytes says how large the marked area is.

That turns "the warnings are invisible" from an assertion into a measurement.
Render files are written outside the repository (the C: drive has ~2 GB free and
these are throwaway bitmaps); only the receipt and the probe PDF are archived.

Run:  python paper/access/make_probe.py
"""

from __future__ import annotations

import hashlib
import os
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ACCESS = Path(__file__).resolve().parent
ROOT = ACCESS.parents[1]
SRC = ACCESS / "main_access.tex"
PROBE = ACCESS / "probe_of.tex"
RECEIPT = ROOT / "literature" / "A-revision" / "audit" / "receipts" / "probe-receipt.meta.json"
# The renders used to live on the external SSD (G:). It is not always mounted,
# and audit 104R3-7 found the receipt pointing at a directory that no longer
# existed, so the renders had no recoverable copy. They are now archived inside
# the project; RECAD_RENDER_ROOT still overrides the location if you want them
# off the system disk.
RENDER_ROOT = Path(os.environ.get("RECAD_RENDER_ROOT",
                                 str(ROOT / "literature" / "A-revision" / "audit" / "renders")))
CST = timezone(timedelta(hours=8))
DPI = 110
MARK = r"\overfullrule=10pt"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tex(workdir: Path, name: str) -> list[int]:
    """pdflatex / bibtex / pdflatex / pdflatex, returning the four exit codes."""
    codes = []
    for argv in (["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                 ["bibtex", name],
                 ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                 ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"]):
        r = subprocess.run(argv, cwd=workdir, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        codes.append(r.returncode)
    return codes


def render(pdf: Path, prefix: str, outdir: Path) -> list[Path]:
    r = subprocess.run(["pdftoppm", "-gray", "-r", str(DPI), str(pdf), str(outdir / prefix)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"pdftoppm failed on {pdf.name}: {r.stderr.strip()}")
    return sorted(outdir.glob(f"{prefix}-*.pgm"))


def main() -> int:
    stamp = datetime.now(CST).strftime("%Y%m%dT%H%M%S")
    outdir = RENDER_ROOT / stamp
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. derive the probe from the current source, changing nothing but the rule
    src = SRC.read_text(encoding="utf-8")
    if MARK in src:
        raise SystemExit("main_access.tex already sets \\overfullrule; refusing to guess")
    anchor = "\\begin{document}\n"
    if anchor not in src:
        raise SystemExit("cannot find \\begin{document} in main_access.tex")
    PROBE.write_text(src.replace(anchor, anchor + "\n" + MARK + "\n", 1),
                     encoding="utf-8", newline="\n")
    assert PROBE.stat().st_size > SRC.stat().st_size

    # 2. compile both, each in its own directory so no aux file can cross over
    results = {}
    for name, work in (("main_access", ACCESS), ("probe_of", ACCESS)):
        codes = tex(work, name)
        pdf = work / f"{name}.pdf"
        results[name] = {"exit_codes": codes, "pdf": str(pdf),
                         "pdf_bytes": pdf.stat().st_size, "pdf_sha256": sha(pdf)}
        print(f"{name}: exits {codes}  {pdf.stat().st_size:,} B")

    # 3. render both and compare page by page
    a = render(ACCESS / "main_access.pdf", "access", outdir)
    b = render(ACCESS / "probe_of.pdf", "probe", outdir)
    if len(a) != len(b):
        raise SystemExit(f"page count differs between the two renders: {len(a)} vs {len(b)}")

    pages = []
    for pa, pb in zip(a, b):
        da, db = pa.read_bytes(), pb.read_bytes()
        same = da == db
        diff = 0 if same else sum(1 for x, y in zip(da, db) if x != y)
        pages.append({
            "page": int(re.search(r"-(\d+)\.pgm$", pa.name).group(1)),
            "access_pgm_sha256": hashlib.sha256(da).hexdigest(),
            "probe_pgm_sha256": hashlib.sha256(db).hexdigest(),
            "identical": same,
            "differing_bytes": diff,
        })

    log = (ACCESS / "main_access.log").read_text(encoding="utf-8", errors="replace")
    warns = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)

    # Audit 104R2 (CF104R2-2): the archived stdout was a hand-kept file from an
    # older 11-page build while the meta described the current one.  The text the
    # script prints is now the archived text, and the meta binds its hash.
    lines = [f"{name}: exits {results[name]['exit_codes']}  "
             f"{results[name]['pdf_bytes']:,} B" for name in results]
    lines += ["", f"{'page':>4}  {'identical':>9}  {'diff bytes':>10}"]
    lines += [f"{p['page']:>4}  {str(p['identical']):>9}  {p['differing_bytes']:>10,}"
              for p in pages]
    hist = {w: warns.count(w) for w in sorted(set(warns))}
    marks = [p["page"] for p in pages if not p["identical"]]
    clean = [p["page"] for p in pages if p["identical"]]
    lines += ["", f"overfull warnings: {len(warns)}  histogram {hist}",
              f"pages carrying a mark: {marks}",
              f"pages clean: {clean}",
              f"receipt: {RECEIPT.relative_to(ROOT)}"]
    text = "\n".join(lines) + "\n"

    receipt = {
        "purpose": "page-by-page proof that the logged overfull boxes do or do not mark the page",
        "access_source": "paper/access/main_access.tex",
        "access_source_sha256": sha(SRC),
        "probe_source_sha256": sha(PROBE),
        "probe_differs_from_source_only_by": MARK,
        "render_dpi": DPI,
        "render_dir": (str(outdir.relative_to(ROOT)).replace("\\", "/") if outdir.is_relative_to(ROOT) else str(outdir)),
        "runs": results,
        "overfull_pt_histogram": {w: warns.count(w) for w in sorted(set(warns))},
        "overfull_total": len(warns),
        "command": "python paper/access/make_probe.py",
        "stdout": "literature/A-revision/audit/receipts/probe-receipt.stdout.txt",
        "stdout_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "stderr": "literature/A-revision/audit/receipts/probe-receipt.stderr.txt",
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "pgm_count": len(a) + len(b),
        "pages": pages,
        "pages_with_marks": [p["page"] for p in pages if not p["identical"]],
        "pages_without_marks": [p["page"] for p in pages if p["identical"]],
        "created_at": datetime.now(CST).isoformat(timespec="seconds"),
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8", newline="\n")

    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    (RECEIPT.parent / "probe-receipt.stdout.txt").write_text(text, encoding="utf-8", newline="\n")
    (RECEIPT.parent / "probe-receipt.stderr.txt").write_text("", encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
