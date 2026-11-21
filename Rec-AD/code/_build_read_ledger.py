"""Build the machine-readable read ledger (JSONL) for the migration evidence set.

Design
------
Each entry records what was read *as a line range*, plus the file's current SHA256 and
byte size. Ranges are integers; ``end=0`` means "to end of file" and is resolved at build
time. ``complete`` is **computed**, not asserted: it is true only when the union of the
ranges covers every line of the file. This is what the previous ledger got wrong (13 of
15 entries carried an empty object instead of an integer end).

Timestamps: the historical read times are unknown, so they are recorded as null with
``timestamp_status = "UNVERIFIABLE_HISTORICAL_READ"``. The build time is recorded
separately as ``verified_at`` — it says when the line ranges and hashes were verified,
not when the content was first read.

Run: python code/_build_read_ledger.py
Outputs: literature/A-revision/audit/read-ledger.jsonl, read-ledger.meta.json, read-ledger.sha256
Exit code: 0 = every entry's ranges cover its whole file; 1 = at least one gap.
"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "literature" / "A-revision" / "audit"
EXT = Path(r"C:\Users\本手\Documents\Science Research\智能电网科学审计报告")

SPEC = [
    (ROOT / "AGENTS.md", [[1, 0]], "项目不变量（harness 自动注入全文）"),
    (ROOT / "AGENTS-STATE.md", [[1, 0]], "初读全文；外部 16:32 修改后重读并编辑 8 处"),
    (ROOT / "AGENTS-PROCESS.md", [[1, 0]], "初读全文；快照与 §8.8 编辑后复核"),
    (ROOT / "AGENTS-MEMO.md", [[1, 0]], "用户 11-18 指令全文"),
    (ROOT / "研究进度.md", [[1, 0]], "项目早期史全文"),
    (ROOT / "AGENTS-archive.md", [[1, 270], [271, 355], [356, 485], [486, 0]], "四段；271-355 为 2026-11-20 补读"),
    (ROOT / "AGENTS-archive-cases.md", [[1, 0]], "失误案例库（第一册）"),
    (ROOT / "AGENTS-archive-cases-2.md", [[1, 0]], "失误案例库（第二册）"),
    (ROOT / "AGENTS-archive-cases-3.md", [[1, 0]], "失误案例库（第三册）"),
    (ROOT / "AGENTS-archive-cases-4.md", [[1, 0]], "失误案例库（第四册）"),
    (ROOT / "AGENTS-reference.md", [[1, 0]], "数据集属性表、时间契约、技能路由"),
    (EXT / "Rec-AD研究_第二十三阶段证据包23独立审查_2026-11-20.md", [[1, 0]], "全文"),
    (EXT / "Rec-AD研究_第二十四阶段证据包24独立审查_2026-11-20.md", [[1, 0]], "全文"),
    (EXT / "Rec-AD研究_第二十五阶段证据包25独立审查_2026-11-20.md", [[1, 0]], "全文"),
    (EXT / "Rec-AD研究_第二十七阶段证据包27独立审查_2026-11-20.md", [[1, 0]], "全文"),
    (EXT / "Rec-AD研究_第二十八阶段证据包28独立审查_2026-11-20.md", [[1, 0]], "全文"),
]


# Files authored during the migration. They are listed so the receipt covers the new
# evidence chain; they are not "reads" and are labelled as such in the note.
SPEC += [
    (ROOT / "code/analysis/recad_update_schema.py", [[1, 0]], "authored: helper"),
    (ROOT / "code/analysis/recad_budget_test_v3.py", [[1, 0]], "authored: v3 script"),
    (ROOT / "code/_selftest_budget_update_schema.py", [[1, 0]], "authored: selftest"),
    (ROOT / "code/_check_state_forbidden_phrases.py", [[1, 0]], "authored: forbidden-phrase gate"),
    (ROOT / "code/_build_read_ledger.py", [[1, 0]], "authored: this builder"),
    (ROOT / "code/results_tt_ablation/recad_budget_test_v2_57.superseded.json", [[1, 0]], "authored: supersession sidecar"),

    (ROOT / "code/_build_work_history_manifest.py", [[1, 0]], "authored: manifest builder"),
    (ROOT / "code/results_tt_ablation/recad_budget_test_v3_57.json", [[1, 0]], "generated: v3 result"),
    (ROOT / "code/results_tt_ablation/recad_budget_test_v3_57.split_indices.json", [[1, 0]], "generated: split indices"),
    (ROOT / "code/results_tt_ablation/recad_budget_test_v3_57.effective_config.json", [[1, 0]], "generated: effective config"),
]

# Every pack is part of the evidence chain; pick them up automatically so the ledger
# cannot drift behind the codex/ directory.
for _pack in sorted((ROOT / "codex").glob("REVIEW-EVIDENCE-PACK-*.md")):
    SPEC.append((_pack, [[1, 0]], f"authored: {_pack.name}"))


def covered_lines(ranges, total):
    seen = set()
    for s, e in ranges:
        s = max(1, int(s))
        e = total if int(e) == 0 else min(total, int(e))
        if e < s:
            continue
        seen.update(range(s, e + 1))
    return len(seen)


def main() -> int:
    now = datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")
    entries, gaps = [], []
    for path, ranges, note in SPEC:
        if not path.exists():
            gaps.append(f"{path}: missing")
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        total = text.count("\n") + (0 if text.endswith("\n") else 1)
        cov = covered_lines(ranges, total)
        complete = cov == total
        if not complete:
            gaps.append(f"{path.name}: covered {cov}/{total}")
        entries.append({
            "absolute_path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "lines_total": total,
            "line_ranges": [{"start": int(s), "end": (total if int(e) == 0 else int(e))} for s, e in ranges],
            "lines_covered": cov,
            "complete": complete,
            "tool_or_command": "read tool (content) + hash verification at build time",
            "executor": "DSH lead session",
            "read_started": None,
            "read_finished": None,
            "timestamp_status": "UNVERIFIABLE_HISTORICAL_READ",
            "verified_at": now,
            "note": note,
        })

    ledger = AUDIT / "read-ledger.jsonl"
    ledger.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
    digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
    meta = {
        "generated_at": now,
        "generator": "code/_build_read_ledger.py",
        "entries": len(entries),
        "gaps": gaps,
        "ledger_path": str(ledger),
        "ledger_sha256": digest,
        "note": "complete is computed from integer line ranges; timestamps of the original reads are unknown and marked UNVERIFIABLE_HISTORICAL_READ",
        "ledger_status": "INDEX_ONLY",
    }
    (AUDIT / "read-ledger.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (AUDIT / "read-ledger.sha256").write_text(f"{digest}  read-ledger.jsonl\n", encoding="utf-8")

    print(f"  entries={len(entries)} gaps={len(gaps)} ledger={ledger.name} sha256={digest[:16]}...")
    for g in gaps:
        print(f"  GAP {g}")
    print("  RESULT: " + ("PASS" if not gaps else "FAIL"))
    return 0 if not gaps else 1


if __name__ == "__main__":
    raise SystemExit(main())
