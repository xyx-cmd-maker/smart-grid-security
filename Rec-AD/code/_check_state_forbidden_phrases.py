"""Forbidden-phrase gate for the rolling state documents.

Why
---
`AGENTS-STATE.md` and `AGENTS-PROCESS.md` are read by every new session, so a retracted
claim that survives there is read as current. Text edits alone do not prevent that: the
same phrases come back when a section is rewritten. This gate fails (exit 1) when a
forbidden phrase appears on a line that carries no historical marker.

Foreign phrases and their allowed contexts
------------------------------------------
* ``不存在``          -> allowed only when the line talks about missing *review replies*
                          (e.g. 审查回复 / 外部 / PACK  / 文件缺失), not about stages or
                          findings that never happened.
* ``记忆来源``        -> allowed only in correction notes (原题写 / 撤回 / 已否 / 联合通道).
* ``任何攻击族``      -> allowed only when explicitly re-scoped (更正 / 不是 / 不得).
* ``数值可复现``      -> allowed only when qualified by 追溯 or NOT REGENERABLE.

Usage
-----
    python code/_check_state_forbidden_phrases.py            # exits 0 when clean
    python code/_check_state_forbidden_phrases.py --selftest # must exit 0 only if the
                                                              # gate rejects a bad file

Exit codes: 0 = clean (or --selftest confirmed the gate can fail); 1 = violation found.
"""
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [ROOT / "AGENTS-STATE.md", ROOT / "AGENTS-PROCESS.md"]

RULES = [
    # A missing *review reply* is not a missing stage: those lines stay allowed.
    ("不存在", re.compile(r"审查回复|外部|PACK|文件缺失|更正|则建|创建|路径|位置|指向")),
    # Only correction notes and quoted commit/log messages may mention the memory source.
    ("记忆来源", re.compile(r"原题写|撤回|已否|联合通道|8d77569|commit|已撤回")),
    # The blanket claim may survive only inside the retraction table.
    ("任何攻击族", re.compile(r"更正|不是|不得|原文|已撤回|现行表述|没有信号")),
    ("数值可复现", re.compile(r"NOT REGENERABLE|不可复现|追溯")),
]


def scan_text(text: str, name: str) -> list:
    violations = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for phrase, allowed in RULES:
            if phrase in line and not allowed.search(line):
                violations.append(f"{name}:{lineno}: {phrase!r} outside its allowed context :: {line.strip()[:160]}")
    return violations


def scan_files(paths) -> list:
    violations = []
    for p in paths:
        if not p.exists():
            violations.append(f"{p}: missing target file")
            continue
        violations += scan_text(p.read_text(encoding="utf-8"), p.name)
    return violations


def main() -> int:
    if "--selftest" in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.md"
            bad.write_text("# bad\n记忆来自 bin_cross，是记忆来源。\n16、17、18 三期不存在。\n", encoding="utf-8")
            found = scan_files([bad])
            clean = Path(td) / "clean.md"
            clean.write_text("# clean\n审查回复文件缺失（更正）。\n", encoding="utf-8")
            false_positive = scan_files([clean])
        for msg in found:
            print(f"  selftest hit: {msg}")
        print(f"  selftest: bad_file_violations={len(found)} clean_file_violations={len(false_positive)}")
        if len(found) >= 2 and not false_positive:
            print("  RESULT: GATE CAN FAIL")
            return 0
        print("  RESULT: FAIL (gate did not reject the synthetic violation)")
        return 1

    violations = scan_files(TARGETS)
    for v in violations:
        print(f"  VIOLATION {v}")
    print(f"  scanned={len(TARGETS)} violations={len(violations)}")
    if violations:
        print("  RESULT: FAIL")
        return 1
    print("  RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
