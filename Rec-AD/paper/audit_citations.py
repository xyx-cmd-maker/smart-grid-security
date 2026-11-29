"""Rebuild the citation audit against the *current* `main.tex` and `references.bib`.

Why this exists
---------------
Audit 104R4-1: `paper/CITATION_AUDIT.*` still carried the input hashes of the
20:19 draft (`references.bib = e724170f...`, `main.tex = 02ed3254...`) two builds
after both files had changed, and its per-entry notes still described the
author-name fix that was later reverted to the Crossref form.  The file was
therefore evidence about a draft that no longer existed.

This script makes that failure mode impossible to repeat silently:

  * it re-extracts every `\\cite{...}` occurrence from the live source,
  * it asserts the occurrence count and the ordered key sequence against the
    table below, so a text edit that adds, removes or reorders a citation makes
    the script fail instead of producing a plausible-looking audit,
  * it asserts zero orphan entries (a bib key that is never cited) and zero
    missing entries (a cite key absent from the bib),
  * it recomputes the SHA-256 of both inputs *in the same run* and writes them
    into the audit, so the audit cannot describe an older draft,
  * it records the two source conflicts (Zhu / Lu given names) with the form
    actually used and the form the other index reports.

Verdicts are per occurrence, not per key: the same key can be correctly used in
one place and misused in another, which is exactly what audit 104R3 found twice.

Run:  python paper/audit_citations.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
TEX = PAPER / "main.tex"
BIB = PAPER / "references.bib"
OUT_JSON = PAPER / "CITATION_AUDIT.json"
OUT_MD = PAPER / "CITATION_AUDIT.md"
CST = timezone(timedelta(hours=8))

# Ordered occurrence table.  Each row is (keys, verdict, note).  `keys` is the
# comma-separated list exactly as it appears in the source; `verdict` says
# whether the cited work supports the clause the citation is attached to.
EXPECTED = [
    (["liu2009fdia"], "SUPPORTS",
     "the a=Hc construction is this paper's central result"),
    (["sun2020stealth"], "SUPPORTS",
     "attack-side variants of the construction"),
    (["yin2022powerfdnet", "zhu2024fllf", "lu2026picl"], "SUPPORTS",
     "three detection methods, one per axis (AC deep model, lightweight location detector, multi-family protocol)"),
    (["page1954cusum"], "SUPPORTS",
     "cumulative-sum detection of a step against bounded noise; generic SPC origin, not power-system specific"),
    (["naumov2019deep", "li2024embedding"], "SUPPORTS",
     "embedding tables as the dominant memory consumer (DLRM report + survey)"),
    (["oseledets2011tensor"], "SUPPORTS",
     "definition of the tensor-train factorization"),
    (["yin2021tt", "kwon2021tensor"], "SUPPORTS",
     "TT compression of embeddings and the access pattern it creates"),
    (["li2025recad"], "SUPPORTS",
     "the framework used here is the one described in that paper"),
    (["liu2009fdia"], "SUPPORTS",
     "origin of the unobservable injection"),
    (["sun2020stealth"], "SUPPORTS",
     "construction studied with partial knowledge of the network"),
    (["yin2022powerfdnet"], "SUPPORTS",
     "deep model for AC transmission systems"),
    (["zhu2024fllf"], "SUPPORTS",
     "lightweight location detector"),
    (["lu2026picl"], "SUPPORTS",
     "several attack families evaluated under a single protocol"),
    (["oseledets2011tensor"], "SUPPORTS",
     "definition repeated in the method section"),
    (["yin2021tt"], "SUPPORTS",
     "large parameter reductions at bounded accuracy"),
    (["kwon2021tensor"], "SUPPORTS",
     "hardware co-design aimed at the resulting access pattern"),
    (["li2024embedding"], "SUPPORTS",
     "design-space survey"),
    (["naumov2019deep"], "SUPPORTS",
     "the setting in which these tables became dominant"),
    (["li2025recad"], "SUPPORTS",
     "earlier description reports the parameter ratio as its compression result"),
    (["liu2009fdia"], "SUPPORTS",
     "residual unchanged under a=Hc"),
    (["liu2009fdia"], "SUPPORTS",
     "standard assumption behind the threat model"),
    (["sun2020stealth"], "SUPPORTS",
     "other threat variants exist and are studied there"),
    (["thurner2018pandapower"], "SUPPORTS",
     "pandapower builds the bus cases, topology and measurement matrix"),
]

# Per-entry disposition.  `fix` records what was changed in the bib (all fixes
# are already applied in references.bib); `note` carries the source conflicts.
ENTRIES = {
    "liu2009fdia": dict(verdict="KEEP", note="CCS 2009, pages 21--32; DOI resolves at Crossref"),
    "sun2020stealth": dict(verdict="KEEP", note="four authors including H. V. Poor; earlier draft used 'and others'"),
    "yin2022powerfdnet": dict(verdict="KEEP", note="IEEE Open Journal of the Computer Society 3:149--161"),
    "zhu2024fllf": dict(
        verdict="SOURCE_CONFLICT",
        note="given name of the first author: Crossref 'Jianxin' vs Semantic Scholar 'Jian-Xing'; "
             "bib uses the Crossref (publisher registration) form and the conflict is recorded here rather than hidden"),
    "lu2026picl": dict(
        verdict="SOURCE_CONFLICT",
        note="given name of the first author: Crossref 'Yi Hsien' vs Semantic Scholar 'Yi-Hsien'; "
             "bib uses the Crossref form"),
    "li2025recad": dict(verdict="KEEP", note="arXiv:2507.14668; the paper this one extends"),
    "oseledets2011tensor": dict(verdict="KEEP", note="SIAM J. Sci. Comput. 33(5):2295--2317"),
    "yin2021tt": dict(
        verdict="FIX_APPLIED",
        note="venue upgraded from arXiv to the MLSys proceedings; volume 3 and pages 448--462 added from the "
             "proceedings record; author order is Yin, Acun, Wu, Liu (not the arXiv order)"),
    "kwon2021tensor": dict(verdict="FIX_APPLIED", note="DOI 10.1109/HPCA51647.2021.00029 added"),
    "naumov2019deep": dict(verdict="KEEP", note="arXiv:1906.00091; DOI 10.48550/arXiv.1906.00091"),
    "li2024embedding": dict(verdict="FIX_APPLIED", note="number 5 and articleno 130 added"),
    "thurner2018pandapower": dict(verdict="KEEP", note="IEEE Trans. Power Syst. 33(6):6510--6521"),
    "page1954cusum": dict(
        verdict="NEW_THIS_ROUND",
        note="added to support the short-trajectory sentence; verified in the same round via "
             "Crossref /works/10.1093/biomet/41.1-2.100 -> Biometrika 41(1--2):100--115, E. S. Page, 1954"),
}

VERDICTS = {"SUPPORTS", "WEAK", "MISMATCH"}
# Audit 104R5-4: the first version only matched `\cite{...}`. `\citep`, `\citet`
# and `\nocite` would have been invisible to it, so a citation added in one of
# those forms would have left the occurrence count unchanged and the guard silent.
# The current manuscript uses `\cite` only; the counter below records that fact
# rather than assuming it.
CITE_RE = re.compile(r"\\(?:cite|citep|citet|nocite)\{([^}]*)\}")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_bib(text: str) -> dict[str, dict]:
    entries, depth, cur, buf = {}, 0, None, []
    for line in text.splitlines():
        m = re.match(r"\s*@(\w+)\{([^,]+),", line)
        if m and depth == 0:
            cur = {"type": m.group(1), "key": m.group(2).strip()}
            depth, buf = 1, []
            continue
        if cur is None:
            continue
        depth += line.count("{") - line.count("}")
        buf.append(line)
        if depth <= 0:
            body = "\n".join(buf)
            for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body):
                cur[fm.group(1).lower()] = re.sub(r"\s+", " ", fm.group(2)).strip()
            entries[cur["key"]] = cur
            cur = None
    return entries


def main() -> int:
    tex = TEX.read_text(encoding="utf-8")
    bib_text = BIB.read_text(encoding="utf-8")
    bib = parse_bib(bib_text)
    forms = Counter(re.findall(r"\\(cite|citep|citet|nocite)\{", tex))
    if set(forms) - {"cite"}:
        print(f"citation commands other than \\cite are present: {dict(forms)}; "
              "the occurrence table below was built for \\cite and must be revisited")
        return 1

    occ = []
    for i, line in enumerate(tex.splitlines(), 1):
        for m in CITE_RE.finditer(line):
            keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
            occ.append({"line": i, "keys": keys, "source_line": line.strip()})

    if len(occ) != len(EXPECTED):
        print(f"occurrence count changed: source has {len(occ)}, table has {len(EXPECTED)}")
        for k, (o, e) in enumerate(zip(occ, EXPECTED)):
            if o["keys"] != e[0]:
                print(f"  first divergence at occurrence {k + 1}: {o['keys']} vs {e[0]}")
        for j in range(min(len(occ), len(EXPECTED)), max(len(occ), len(EXPECTED))):
            side = occ[j]["keys"] if j < len(occ) else EXPECTED[j][0]
            print(f"  unpaired row {j + 1}: {side} "
                  f"({'source' if j < len(occ) else 'table'})")
        return 1
    for k, (o, e) in enumerate(zip(occ, EXPECTED)):
        if o["keys"] != e[0]:
            print(f"occurrence {k + 1} changed: {o['keys']} vs table {e[0]}")
            return 1

    cited = Counter(k for o in occ for k in o["keys"])
    missing = sorted(set(cited) - set(bib))
    orphans = sorted(set(bib) - set(cited))
    if missing:
        print(f"cited but absent from the bib: {missing}")
        return 1
    if orphans:
        print(f"present in the bib but never cited: {orphans}")
        return 1

    rows = []
    for k, (o, e) in enumerate(zip(occ, EXPECTED)):
        _, verdict, note = e
        assert verdict in VERDICTS, verdict
        rows.append({"index": k + 1, "line": o["line"], "keys": o["keys"],
                     "verdict": verdict, "note": note,
                     "source_line": o["source_line"]})

    bad = [r for r in rows if r["verdict"] != "SUPPORTS"]
    if bad:
        print(f"non-SUPPORTS occurrences: {[r['index'] for r in bad]}")
        return 1

    payload = {
        "audit_skill": "citation-audit",
        "scope": "bibliographic existence + occurrence-level context agreement against the live source",
        "verdict": "PASS_WITH_RECORDED_SOURCE_CONFLICT",
        "summary": (
            f"{len(bib)} entries, {len(occ)} citation occurrences, "
            f"{len(cited)} distinct keys cited; 0 orphan, 0 missing; "
            f"all {len(occ)} occurrences carry a context verdict; "
            "2 entries carry a recorded given-name conflict between Crossref and Semantic Scholar"
        ),
        "audited_input_hashes": {
            "references.bib": "sha256:" + sha(BIB),
            "main.tex": "sha256:" + sha(TEX),
            "references.bib_bytes": BIB.stat().st_size,
            "main_tex_bytes": TEX.stat().st_size,
        },
        "inputs_are_the_live_files": True,
        "counts": {"entries": len(bib), "occurrences": len(occ),
                   "distinct_keys": len(cited), "orphan": 0, "missing": 0,
                   "context_verdicts": len(rows)},
        "cite_commands": dict(forms),
        "verification_channels": [
            "crossref /works/<doi>",
            "openalex /works/doi:",
            "arxiv export /api/query",
            "semantic scholar /paper/DOI:",
            "proceedings.mlsys.org 2021 index",
        ],
        "reviewer_model": "none (DSH executed; the skill's fresh reviewer thread is unavailable here)",
        "review_independence": "not-applicable",
        "acceptance_status": "provisional",
        "source_conflicts": [
            {"key": "zhu2024fllf", "field": "author.given", "crossref": "Jianxin",
             "semantic_scholar": "Jian-Xing", "used": "Jianxin",
             "rule": "publisher registration record wins; conflict recorded rather than hidden"},
            {"key": "lu2026picl", "field": "author.given", "crossref": "Yi Hsien",
             "semantic_scholar": "Yi-Hsien", "used": "Yi Hsien",
             "rule": "publisher registration record wins; conflict recorded rather than hidden"},
        ],
        "entries": [{"key": k, **v} for k, v in ENTRIES.items()],
        "occurrences": rows,
        "generated_at": datetime.now(CST).isoformat(timespec="seconds"),
        "regenerate_with": "python paper/audit_citations.py",
    }

    lines = [
        "# Citation audit (live source)",
        "",
        f"Generated {payload['generated_at']} by `python paper/audit_citations.py`.",
        "",
        f"Inputs, hashed in the same run:",
        "",
        f"- `paper/main.tex` — {TEX.stat().st_size:,} B — `{sha(TEX)}`",
        f"- `paper/references.bib` — {BIB.stat().st_size:,} B — `{sha(BIB)}`",
        "",
        f"**{len(bib)} entries, {len(occ)} citation occurrences, {len(cited)} distinct keys; "
        f"0 orphan, 0 missing; every occurrence carries a context verdict.**",
        "",
        "## Occurrence-level context check",
        "",
        "| # | line | keys | verdict | what the cited work supports |",
        "|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['index']} | {r['line']} | `{', '.join(r['keys'])}` | "
                     f"{r['verdict']} | {r['note']} |")
    lines += ["", "## Entry-level disposition", "", "| key | verdict | note |", "|---|---|---|"]
    for k, v in ENTRIES.items():
        lines.append(f"| `{k}` | {v['verdict']} | {v['note']} |")
    lines += [
        "",
        "## Method and limits",
        "",
        "1. Existence is checked against Crossref / OpenAlex / arXiv / Semantic Scholar / the MLSys "
        "proceedings index; the entry list above is the union of those lookups.",
        "2. Context agreement is judged per occurrence, against the clause the citation is attached to. "
        "A key can be correct in one place and wrong in another, so a per-key verdict would have missed "
        "the two context errors found in audit 104R3.",
        "3. The audit is generated by the same process that owns the source. It is not an independent "
        "review; independence is supplied by the external auditor reading this file against the paper.",
        "4. Given-name conflicts are recorded with the form actually used. Neither form is asserted to be "
        "'more correct' than the other: the publisher registration record is used as the tiebreak.",
        "",
    ]

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"entries {len(bib)}  occurrences {len(occ)}  distinct keys {len(cited)}  "
          f"orphan 0  missing 0  context verdicts {len(rows)}")
    print(f"main.tex        {sha(TEX)}")
    print(f"references.bib  {sha(BIB)}")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}  {OUT_JSON.stat().st_size:,} B")
    print(f"wrote {OUT_MD.relative_to(ROOT)}  {OUT_MD.stat().st_size:,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
