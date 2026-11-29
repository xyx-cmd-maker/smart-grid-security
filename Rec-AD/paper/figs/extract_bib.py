"""Extract the reference entries used by paper/main.tex verbatim from the project bib.

Copying rather than retyping keeps the DOI/venue fields byte-identical to the
entries that were verified for the earlier round of the project.

Run:  python paper/figs/extract_bib.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "literature" / "A-revision" / "references.bib"
DST = ROOT / "paper" / "references.bib"

KEYS = [
    "liu2009fdia",        # added below, not present in the source bib
    "sun2020stealth",
    "yin2022powerfdnet",
    "zhu2024fllf",
    "lu2026picl",
    "li2025recad",
    "oseledets2011tensor",
    "yin2021tt",
    "kwon2021tensor",
    "naumov2019deep",
    "li2024embedding",
    "thurner2018pandapower",
]

MANUAL = r"""
@inproceedings{liu2009fdia,
  title     = {False Data Injection Attacks against State Estimation in Electric Power Grids},
  author    = {Liu, Yao and Ning, Peng and Reiter, Michael K.},
  booktitle = {Proceedings of the 16th ACM Conference on Computer and Communications Security (CCS)},
  pages     = {21--32},
  year      = {2009},
  doi       = {10.1145/1653662.1653666}
}
"""


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    blocks: dict[str, str] = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),([\s\S]*?)\n\}", text):
        blocks[m.group(2).strip()] = m.group(0)

    out, missing = [], []
    for key in KEYS:
        if key not in blocks:
            if key != "liu2009fdia":
                missing.append(key)
            continue
        out.append(blocks[key])
    out.append(MANUAL.strip())
    DST.write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {DST} ({DST.stat().st_size} bytes, {len(out)} entries)")
    if missing:
        raise SystemExit(f"missing keys in source bib: {missing}")


if __name__ == "__main__":
    main()
