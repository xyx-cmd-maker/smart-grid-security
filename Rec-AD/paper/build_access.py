"""Generate the IEEE Access build from `paper/main.tex`.

`paper/main.tex` stays the single source of the text. This script wraps its
body in the official IEEE Access preamble (class `ieeeaccess`, from
`paper/template/ACCESS_latex_template_20260513`) so the submission can be
compiled with the publisher's class without maintaining two copies of the
manuscript.

Authority for the preamble: the template's own `access.tex` (document class,
`\\history`, `\\doi`, `\\author`/`\\address`, `\\tfootnote`, `\\markboth`,
`\\corresp`, `abstract`, `keywords`, `\\titlepgskip`, `\\maketitle`, `\\EOD`).

Run:  python paper/build_access.py
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

PAPER = Path(__file__).resolve().parent
TPL = PAPER / "template" / "ACCESS_latex_template_20260513"
OUTDIR = PAPER / "access"
SRC = PAPER / "main.tex"

# Files the class needs next to the document (class, bib style, the Formata
# Type1 fonts it maps, and the small logos it may typeset).
KEEP = ["ieeeaccess.cls", "IEEEtran.bst", "spotcolor.sty", "logo.png",
        "notaglinelogo.png", "bullet.png"]

PREAMBLE = r"""%% AUTO-GENERATED from paper/main.tex by paper/build_access.py
%% Class and preamble follow the publisher's own access.tex.
\documentclass{ieeeaccess}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{url}

\makeatletter
\AtBeginDocument{\DeclareMathVersion{bold}
\SetSymbolFont{operators}{bold}{T1}{times}{b}{n}
\SetSymbolFont{NewLetters}{bold}{T1}{times}{b}{it}
\SetMathAlphabet{\mathrm}{bold}{T1}{times}{b}{n}
\SetMathAlphabet{\mathit}{bold}{T1}{times}{b}{it}
\SetMathAlphabet{\mathbf}{bold}{T1}{times}{b}{n}
\SetMathAlphabet{\mathtt}{bold}{OT1}{pcr}{b}{n}
\SetSymbolFont{symbols}{bold}{OMS}{cmsy}{b}{n}
\renewcommand\boldmath{\@nomath\boldmath\mathversion{bold}}}
\makeatother

\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em
    T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}

\graphicspath{{../figs/}}

\setlength{\emergencystretch}{6em}
\begin{document}

\history{Date of publication xxxx 00, 0000, date of current version xxxx 00, 0000.}
\doi{10.1109/ACCESS.2026.XXXXXXX}

\title{TT-Former: Tensor-Train Compressed Embeddings for False Data Injection
Detection in Smart Grids}

\author{\uppercase{Yuxuan Xia}\authorrefmark{1}, AND
\uppercase{Yunfeng Li}\authorrefmark{1}}

\address[1]{Shenzhen Polytechnic University, Shenzhen, China
(e-mail: xxx@szpu.edu.cn)}

\tfootnote{Manuscript received XX Month 2026; revised XX Month 2026; accepted
XX Month 2026. Date of publication XX Month 2026; date of current version
XX Month 2026. (Placeholder: funding, membership grades and the e-mail
addresses are to be completed before submission.)}

\markboth{Author \headeretal: TT-Former for FDI Detection}
{Author \headeretal: TT-Former for FDI Detection}

\corresp{Corresponding author: Yunfeng Li (e-mail: xxx@szpu.edu.cn).}

"""


def block(text: str, env: str) -> str:
    m = re.search(rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", text, re.S)
    if not m:
        raise SystemExit(f"cannot find {env} in main.tex")
    return m.group(0)


def main() -> int:
    OUTDIR.mkdir(exist_ok=True)
    copied = []
    for name in KEEP:
        src = TPL / name
        if src.exists():
            shutil.copy2(src, OUTDIR / name)
            copied.append(name)
    for f in sorted(TPL.glob("t1*")):
        shutil.copy2(f, OUTDIR / f.name)
        copied.append(f.name)
    # References are shared with the IEEEtran build.
    shutil.copy2(PAPER / "references.bib", OUTDIR / "references.bib")

    text = SRC.read_text(encoding="utf-8")
    abstract = block(text, "abstract")
    keywords = block(text, "IEEEkeywords").replace(
        r"\begin{IEEEkeywords}", r"\begin{keywords}").replace(
        r"\end{IEEEkeywords}", r"\end{keywords}")

    m = re.search(r"\\section\{Introduction\}", text)
    e = re.search(r"\\bibliographystyle\{IEEEtran\}", text)
    if not m or not e:
        raise SystemExit("cannot locate body boundaries in main.tex")
    body = text[m.start():e.start()]

    # The Access class defines \PARstart, not \IEEEPARstart.
    body = body.replace(r"\IEEEPARstart{S}{tate}", r"\PARstart{S}{tate}")
    if "IEEEPARstart" in body:
        raise SystemExit("unexpected \\IEEEPARstart left in body")
    if "IEEEkeywords" in keywords:
        raise SystemExit("unexpected IEEEkeywords")



    out = PREAMBLE + abstract + "\n\n" + keywords + "\n\n\\titlepgskip=-21pt\n\n\\maketitle\n\n"
    out += body.rstrip() + "\n\n\\bibliographystyle{IEEEtran}\n\\bibliography{references}\n\n\\EOD\n\n\\end{document}\n"
    dst = OUTDIR / "main_access.tex"
    dst.write_text(out, encoding="utf-8", newline="\n")

    # The Access title is hard-coded in PREAMBLE, so it can drift away from the
    # IEEEtran one (audit 104, CF104-9: it did).  Compare them here instead of
    # trusting the next reader to notice.
    def _title_norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.replace("\\\\", " ")).strip()

    m_ieee = re.search(r"\\title\{(.*?)\}\s*\n", text, re.S)
    m_acc = re.search(r"\\title\{(.*?)\}\s*\n", out, re.S)
    if not m_ieee or not m_acc:
        raise SystemExit("cannot locate a title in one of the two builds")
    if _title_norm(m_ieee.group(1)) != _title_norm(m_acc.group(1)):
        raise SystemExit("title drift between main.tex and the Access preamble:\n"
                         f"  main.tex : {_title_norm(m_ieee.group(1))}\n"
                         f"  access   : {_title_norm(m_acc.group(1))}")

    print(f"copied {len(copied)} class/font files into {OUTDIR.relative_to(PAPER)}")
    print(f"abstract {len(abstract)} B, keywords {len(keywords)} B, body {len(body)} B")
    print(f"wrote {dst.relative_to(PAPER)} ({dst.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
