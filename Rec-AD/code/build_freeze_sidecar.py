"""Write the freeze certificate (`FREEZE-SIDECAR.json`) for the current build.

Why this exists
---------------
Audit 104R4-3 accepted the byte-level chain but asked for three things the
certificate could not answer:

1. **Which commit** produced the receipts, and is that the same thing as "which
   content" is frozen (content-bound vs commit-bound);
2. why the manifest has fewer entries than the snapshot has files;
3. an **immutable digest outside the snapshot**, so the certificate itself can be
   checked without trusting the tree it describes.

This script answers all three and refuses to write a certificate that would be
false:

  * `manifest.entries + manifest.excluded == files on disk` must hold, and the
    exclusion reasons come from the manifest itself;
  * the citation audit's recorded input hashes must equal the live `main.tex` and
    `references.bib`, so a stale audit cannot be frozen again (this is the
    failure audit 104R4-1 found);
  * the main build receipt's `main.pdf` hash must equal the live PDF;
  * the sidecar never records its own hash; the digest is written to the backup
    volume (a different physical path) instead.

Run:  python code/build_freeze_sidecar.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "literature" / "A-revision" / "audit"
RECEIPTS = AUDIT / "receipts"
SIDECAR = AUDIT / "FREEZE-SIDECAR.json"
MANIFEST = AUDIT / "work-history-manifest.json"
POINTER = AUDIT / "manifest-commit.txt"
# 2026-11-28 (Codex F-105R4-1): the receipt that proves the stale-receipt
# preflight actually refuses.  Written by helper.run_preflight_selftest.py.
SELFTEST = RECEIPTS / "preflight-selftest.meta.json"
EXTERNAL = Path(r"C:\Users\本手\Rec-AD-backup\FREEZE-SIDECAR.sha256")
CST = timezone(timedelta(hours=8))

ARTIFACTS = [
    "paper/main.tex", "paper/main.pdf", "paper/references.bib",
    "paper/CITATION_AUDIT.md", "paper/CITATION_AUDIT.json",
    "paper/audit_citations.py", "paper/build_main.py", "paper/build_access.py",
    "paper/access/main_access.tex", "paper/access/main_access.pdf",
    "paper/access/probe_of.tex", "paper/access/probe_of.pdf",
    "paper/access/make_probe.py",
    "paper/figs/verify_numbers.py", "paper/figs/gate_receipts.py",
    "code/build_freeze_sidecar.py",
    # 2026-11-27 (Codex F-104R18-1, P0): Table V is the one table whose rows come
    # from runs no other artifact covers, so its inputs are named here by hand
    # instead of being implied by the manifest.
    "code/results_tt_baselines/baselines_ieee57_fix001_t4_bfix_r8.json",
    "code/results_tt_baselines/baselines_ieee57_fix001_t4_bfix_r8_summary.json",
    "code/results_tt_baselines/baselines_ieee57_fix001_t4_bfix_r16.json",
    "code/results_tt_baselines/baselines_ieee57_fix001_t4_bfix_r16_summary.json",
    "code/results_tt_baselines/baselines_ieee57_fix001_t4_bfix_tt.json",
    "code/results_tt_baselines/baselines_ieee57_fix001_t4_bfix_tt_summary.json",
    "code/results_tt_baselines/rank-sweep.receipts.json",
    # 2026-11-29: the ten checkpoint byte counts the gate needs, archived so the
    # released snapshot can recompute every number without the weights.
    "code/results_tt_ablation/checkpoint-sizes.json",
    "code/config.tt_r8.yaml", "code/config.tt_r16.yaml", "code/config.baselines_tt.yaml",
    "code/experiments/run_rank_sweep.py", "code/experiments/run_baselines.py",
    "literature/A-revision/audit/C1-LEDGER.md",
    "literature/A-revision/audit/ACCESS-PAGE-CHECKLIST.md",
    "literature/A-revision/audit/work-history-manifest.json",
    "literature/A-revision/audit/manifest-commit.txt",
    "literature/A-revision/audit/receipts/verify-numbers.meta.json",
    "literature/A-revision/audit/receipts/verify-numbers.stdout.txt",
    "literature/A-revision/audit/receipts/main-build.meta.json",
    "literature/A-revision/audit/receipts/main-build.stdout.txt",
    "literature/A-revision/audit/receipts/probe-receipt.meta.json",
    "literature/A-revision/audit/receipts/probe-receipt.stdout.txt",
    # 2026-11-28 (Codex F-105R4-1): evidence that the preflight refuses stale
    # receipts, bound by hash instead of asserted in prose.
    "literature/A-revision/audit/receipts/preflight-selftest.meta.json",
    # 2026-11-28 (Codex F-108-1): the negative control that proves a forbidden
    # line anywhere in the transcript blocks the PASS.
    "literature/A-revision/audit/receipts/preflight-forbidden-guard.meta.json",
    # 2026-11-28 (Codex F-110-1): the guard rewrites this file, so it must be
    # reconstructible from the frozen snapshot, not from a gitignored scratch dir.
    "literature/A-revision/audit/receipts/fixture.test_preflight.py",
    "literature/A-revision/audit/receipts/fixture.test_preflight2.py",
    "AGENTS-STATE.md", "AGENTS-STATE-archive.md", "AGENTS-PROCESS.md", "AGENTS.md", "HANDOFF.md",
]
NEGATIVES = [f"literature/A-revision/audit/receipts/verify-numbers-negative{s}.meta.json"
             for s in [""] + [f"-{i}" for i in range(2, 13)]]



# 2026-11-28 (Codex F-105R3-2): the receipt must carry the exact check counts this
# manuscript produces. A receipt with a silently deleted assertion would still have
# checks_fail == 0 and exit_code == 0, so the count itself is asserted.
EXPECTED_POSITIVE_OK = 431
EXPECTED_NEGATIVE_OK = 430
BUILDER_PATH = "code/build_freeze_sidecar.py"

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(args: list[str], cwd: Path) -> str:
    r = subprocess.run(["git"] + args, cwd=str(cwd), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return r.stdout.strip()


SELFTEST_RUNNER = RECEIPTS / "helper.run_preflight_selftest.py"
FORBIDDEN_GUARD = RECEIPTS / "preflight-forbidden-guard.meta.json"
FORBIDDEN_GUARD_STDOUT = RECEIPTS / "preflight-forbidden-guard.stdout.txt"
GUARD_CHILD = RECEIPTS / "fixture.test_preflight.py"   # frozen copy (Codex F-110-1)
SELFTEST_STDOUT = RECEIPTS / "preflight-selftest.stdout.txt"


def selftest_problems(st: dict) -> list[str]:
    """Every defect in a self-test receipt, one named problem each.

    Codex F-106-1: the receipt's six binding cases, the runner hash and the
    stdout hash were never re-checked here, so a structurally fine but weaker
    receipt could still be signed.  They are checked now.
    """
    p: list[str] = []
    if not str(st.get("result", "")).startswith("RESULT: PASS"):
        p.append(f"preflight self-test receipt does not say RESULT: PASS "
                 f"(result={st.get('result')!r})")
    _cases = [c for t in st.get("tests", []) for c in t.get("cases", [])]
    if len(_cases) != 5:
        p.append(f"preflight self-test receipt carries {len(_cases)} cases, expected 5")
    _bad = [c.get("why") for c in _cases
            if not (c.get("refused") and c.get("exit") not in (0, None)
                    and c.get("marker_found") and c.get("problem_count") == 1)]
    if _bad:
        p.append("preflight self-test case(s) not refused for the expected reason: "
                 + "; ".join(map(str, _bad)))
    _bind = st.get("binding_tests", [])
    if len(_bind) != 7:
        p.append(f"preflight self-test receipt carries {len(_bind)} binding cases, expected 7")
    _badb = [b.get("why") for b in _bind
             if not (b.get("refused") and b.get("exit") not in (0, None)
                     and b.get("marker_found") and b.get("problem_count") == 1
                     and b.get("receipt_restored")
                     and b.get("certificate_untouched"))]
    if _badb:
        p.append("preflight self-test binding case(s) not refused for the expected reason: "
                 + "; ".join(map(str, _badb)))
    _r = st.get("runner", {})
    if (not SELFTEST_RUNNER.is_file() or _r.get("sha256") != sha(SELFTEST_RUNNER)
            or _r.get("bytes") != SELFTEST_RUNNER.stat().st_size):
        p.append("preflight self-test runner hash does not match the live helper")
    _o = st.get("stdout", {})
    if (not SELFTEST_STDOUT.is_file() or _o.get("sha256") != sha(SELFTEST_STDOUT)
            or _o.get("bytes") != SELFTEST_STDOUT.stat().st_size):
        p.append("preflight self-test stdout hash does not match the live transcript")
    _ck = st.get("checks", {})
    if not _ck.get("receipts_restored_byte_identically"):
        p.append("preflight self-test did not restore the perturbed receipts")
    if not _ck.get("certificate_not_rewritten"):
        p.append("preflight self-test rewrote the certificate it was testing")
    return p


def _selftest_mutations() -> list[tuple[str, str, object]]:
    def m_result(d):
        d["result"] = "RESULT: FAIL"

    def m_drop(d):
        d["tests"][1]["cases"].pop()

    def m_marker(d):
        d["tests"][1]["cases"][2]["marker_found"] = False

    def m_bind_drop(d):
        d["binding_tests"] = []

    def m_bind_marker(d):
        d["binding_tests"][2]["marker_found"] = False

    def m_runner(d):
        d["runner"]["sha256"] = "0" * 64

    def m_stdout(d):
        d["stdout"]["sha256"] = "0" * 64

    def m_restore(d):
        d["checks"]["receipts_restored_byte_identically"] = False

    def m_sidecar(d):
        d["checks"]["certificate_not_rewritten"] = False

    return [
        ("verdict is not PASS", "does not say RESULT: PASS", m_result),
        ("one base case dropped", "carries 4 cases, expected 5", m_drop),
        ("one base case lost its marker", "not refused for the expected reason", m_marker),
        ("binding cases dropped", "carries 0 binding cases, expected 7", m_bind_drop),
        ("one binding case lost its marker", "binding case(s) not refused", m_bind_marker),
        ("runner hash altered", "runner hash does not match", m_runner),
        ("stdout hash altered", "stdout hash does not match", m_stdout),
        ("receipts claimed unrestored", "did not restore the perturbed receipts", m_restore),
        ("certificate claimed rewritten", "rewrote the certificate it was testing", m_sidecar),
    ]


SELFTEST_MUTATIONS = _selftest_mutations()


GUARD_CHECKS = ("child_script_was_modified", "helper_exit_nonzero",
                "failure_names_the_forbidden_line", "receipt_left_byte_identical",
                "certificate_not_resigned", "no_pass_written")


def forbidden_guard_problems(m: dict) -> list[str]:
    """Every defect in the forbidden-line negative-control receipt, one message each.

    Codex F-109-1: this receipt proves the transcript gate blocks a PASS, so a
    failing or stale one must stop the certificate -- not merely be hashed into it.
    """
    p: list[str] = []
    if not str(m.get("result", "")).startswith("RESULT: PASS"):
        p.append(f"forbidden-guard receipt does not say RESULT: PASS (result={m.get('result')!r})")
    if m.get("problems"):
        p.append(f"forbidden-guard receipt records problems: {m.get('problems')}")
    _c = m.get("checks") or {}
    _bad = [k for k in GUARD_CHECKS if _c.get(k) is not True]
    if _bad:
        p.append("forbidden-guard check(s) not true: " + ", ".join(_bad))
    _inj = (m.get("injected_run") or {}).get("exit_code")
    if _inj in (0, None):
        p.append(f"forbidden-guard injected run exit={_inj!r}, expected non-zero")
    _cln = (m.get("clean_run") or {}).get("exit_code")
    if _cln != 0:
        p.append(f"forbidden-guard clean rerun exit={_cln!r}, expected 0")
    if m.get("receipt_before") != m.get("receipt_after_injected_run"):
        p.append("forbidden-guard receipt changed across the injected run")
    if (m.get("certificate_at_test") or {}).get("unchanged") is not True:
        p.append("forbidden-guard certificate was not unchanged during the test")
    _o = m.get("stdout") or {}
    if (not FORBIDDEN_GUARD_STDOUT.is_file() or _o.get("sha256") != sha(FORBIDDEN_GUARD_STDOUT)
            or _o.get("bytes") != FORBIDDEN_GUARD_STDOUT.stat().st_size):
        p.append("forbidden-guard stdout hash does not match the live transcript")
    _h = m.get("helper") or {}
    _live_h = RECEIPTS / "helper.run_preflight_selftest.py"
    if (not _live_h.is_file() or _h.get("sha256") != sha(_live_h)
            or _h.get("bytes") != _live_h.stat().st_size):
        p.append("forbidden-guard helper hash does not match the live helper")
    _s = m.get("child_script") or {}
    if (not GUARD_CHILD.is_file() or _s.get("sha256") != sha(GUARD_CHILD)
            or _s.get("bytes") != GUARD_CHILD.stat().st_size):
        p.append("forbidden-guard child-script hash does not match the live child script")
    return p


def _guard_mutations() -> list[tuple[str, str, object]]:
    def m_result(d):
        d["result"] = "RESULT: FAIL"

    def m_check(d):
        d["checks"]["certificate_not_resigned"] = False

    def m_injected(d):
        d["injected_run"]["exit_code"] = 0

    def m_clean(d):
        d["clean_run"]["exit_code"] = 1

    def m_receipt(d):
        d["receipt_before"] = "0" * 64

    def m_stdout(d):
        d["stdout"]["sha256"] = "0" * 64

    def m_child(d):
        d["child_script"]["sha256"] = "0" * 64

    return [
        ("guard verdict is not PASS", "does not say RESULT: PASS", m_result),
        ("a guard check is false", "check(s) not true", m_check),
        ("injected run did not fail", "injected run exit", m_injected),
        ("clean rerun did not pass", "clean rerun exit", m_clean),
        ("receipt changed across injection", "receipt changed across the injected run", m_receipt),
        ("guard stdout hash altered", "stdout hash does not match", m_stdout),
        ("guard child hash altered", "child-script hash does not match", m_child),
    ]


GUARD_MUTATIONS = _guard_mutations()


def main() -> int:
    problems: list[str] = []

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pointer_lines = POINTER.read_text(encoding="utf-8").splitlines()
    wh_head = git(["rev-parse", "HEAD"], ROOT / "work-history")
    main_head = git(["rev-parse", "HEAD"], ROOT)
    wh_status = git(["status", "--porcelain"], ROOT / "work-history")

    if not man["entries_plus_excluded_equals_tracked"]:
        problems.append("manifest: entries + excluded_restore_receipts != tracked_snapshot_files")
    if man["physical_snapshot_files"] != man["tracked_snapshot_files"] + man["ignored_self_files"]:
        problems.append("manifest: physical != tracked + ignored_self")
    if not man["physical_equals_tracked_plus_ignored"]:
        problems.append("manifest: physical_equals_tracked_plus_ignored is false")
    if man["content_base_head"] != wh_head:
        problems.append(f"manifest content_base_head {man['content_base_head']} != work-history HEAD {wh_head}")
    if not pointer_lines or not pointer_lines[0].startswith("[DEPRECATED"):
        problems.append("manifest-commit.txt no longer carries its DEPRECATED note (it is not a pointer)")
    if wh_status:
        problems.append(f"work-history tree is dirty: {wh_status.splitlines()[:3]}")

    cite = json.loads((ROOT / "paper" / "CITATION_AUDIT.json").read_text(encoding="utf-8"))
    live_bib = sha(ROOT / "paper" / "references.bib")
    live_tex = sha(ROOT / "paper" / "main.tex")
    if cite["audited_input_hashes"]["main.tex"] != "sha256:" + live_tex:
        problems.append("citation audit: main.tex hash is stale")
    if cite["audited_input_hashes"]["references.bib"] != "sha256:" + live_bib:
        problems.append("citation audit: references.bib hash is stale")

    build = json.loads((RECEIPTS / "main-build.meta.json").read_text(encoding="utf-8"))
    live_pdf = sha(ROOT / "paper" / "main.pdf")
    if build["main_pdf"]["sha256"] != live_pdf:
        problems.append("main-build receipt: main.pdf hash does not match the live PDF")
    if build["inputs"]["main_tex_sha256"] != live_tex:
        problems.append("main-build receipt: recorded main.tex is not the live one")

    gate = json.loads((RECEIPTS / "verify-numbers.meta.json").read_text(encoding="utf-8"))
    if gate.get("checks_fail") not in (0, None):
        problems.append("gate receipt records a failing check")

    # 2026-11-28 (Codex F-105R2-2): the receipt must have been produced by the live
    # gate script on the live manuscript.  Without this, a gate run from an earlier
    # main.tex would still produce a certificate that says PASS.
    live_gate = sha(ROOT / gate["gate"])
    if gate.get("main_tex_sha256") != live_tex:
        problems.append("gate receipt was produced on a different main.tex "
                        f"({str(gate.get('main_tex_sha256'))[:12]} != {live_tex[:12]})")
    if gate.get("gate_sha256") != live_gate:
        problems.append("gate receipt was produced by a different verify_numbers.py "
                        f"({str(gate.get('gate_sha256'))[:12]} != {live_gate[:12]})")
    if gate.get("exit_code") != 0:
        problems.append("gate receipt records a non-zero exit code")
    if gate.get("checks_ok") != EXPECTED_POSITIVE_OK:
        problems.append(f"gate receipt checks_ok={gate.get('checks_ok')}, expected {EXPECTED_POSITIVE_OK}")
    if not str(gate.get("result", "")).startswith("RESULT: PASS"):
        problems.append("gate receipt does not say RESULT: PASS")
    _neg = sorted(RECEIPTS.glob("verify-numbers-negative*.meta.json"))
    if len(_neg) != len(NEGATIVES):
        problems.append(f"negative controls on disk: {len(_neg)}, expected {len(NEGATIVES)}")
    for _nf in _neg:
        _d = json.loads(_nf.read_text(encoding="utf-8"))
        if (_d.get("exit_code") != 1 or _d.get("checks_fail") != 1
                or _d.get("restored_matches_receipt") is not True):
            problems.append(f"negative receipt not a clean single failure: {_nf.name}")
        if _d.get("checks_ok") != EXPECTED_NEGATIVE_OK:
            problems.append(f"negative receipt checks_ok={_d.get('checks_ok')}, expected {EXPECTED_NEGATIVE_OK}: {_nf.name}")
        if _d.get("main_tex_sha256") != live_tex or _d.get("gate_sha256") != live_gate:
            problems.append(f"negative receipt not bound to the live source: {_nf.name}")

    # 2026-11-28 (Codex F-105R4-1, F-106-1): the receipt records five perturbed gate
    # receipts and six perturbed versions of itself.  Only the five used to be
    # re-checked here; the six binding cases, the runner hash and the stdout hash were
    # taken on trust, so a structurally fine but semantically weaker receipt could
    # still be signed.  All of it is checked now, and the checks are shown to be
    # sensitive by mutating this receipt in memory and requiring exactly one refusal
    # that names the defect.
    if not SELFTEST.exists():
        problems.append("preflight self-test receipt is missing: run "
                        "literature/A-revision/audit/receipts/helper.run_preflight_selftest.py")
    else:
        _st = json.loads(SELFTEST.read_text(encoding="utf-8"))
        _sp = selftest_problems(_st)
        problems.extend(_sp)
        # Sensitivity is only meaningful on a valid baseline.  A receipt that already
        # has defects cannot be used to test the validator: every mutation would fire
        # on top of the existing ones, and the negative controls that feed such a
        # receipt on purpose would become unreadable.  Codex F-107-1.
        _caught = 0
        for _label, _want, _mut in ([] if _sp else SELFTEST_MUTATIONS):
            _d = copy.deepcopy(_st)
            try:
                _mut(_d)
            except Exception as exc:            # a mutation that cannot be applied is a hole
                problems.append(f"self-test mutation {_label!r} could not be applied: {exc}")
                continue
            _got = selftest_problems(_d)
            if len(_got) == 1 and _want in _got[0]:
                _caught += 1
            else:
                problems.append(f"self-test validator is not sensitive to {_label!r}: "
                                f"expected one problem containing {_want!r}, got {_got}")
        if not _sp:
            print(f"selftest mutations caught: {_caught}/{len(SELFTEST_MUTATIONS)}")

    # 2026-11-28 (Codex F-109-1): the forbidden-line negative control must be a
    # signing condition.  Hashing it into the certificate is not the same as
    # refusing to sign when it fails.
    if not FORBIDDEN_GUARD.exists():
        problems.append("forbidden-guard receipt is missing: run "
                        "literature/A-revision/audit/receipts/helper.test_forbidden_guard.py")
    else:
        _gm = json.loads(FORBIDDEN_GUARD.read_text(encoding="utf-8"))
        _gp = forbidden_guard_problems(_gm)
        problems.extend(_gp)
        _gcaught = 0
        for _label, _want, _mut in ([] if _gp else GUARD_MUTATIONS):
            _d = copy.deepcopy(_gm)
            try:
                _mut(_d)
            except Exception as exc:
                problems.append(f"forbidden-guard mutation {_label!r} could not be applied: {exc}")
                continue
            _got = forbidden_guard_problems(_d)
            if len(_got) == 1 and _want in _got[0]:
                _gcaught += 1
            else:
                problems.append(f"forbidden-guard validator is not sensitive to {_label!r}: "
                                f"expected one problem containing {_want!r}, got {_got}")
        if not _gp:
            print(f"forbidden-guard mutations caught: {_gcaught}/{len(GUARD_MUTATIONS)}")

    if problems:
        print("refusing to write a certificate:")
        for p in problems:
            print("  -", p)
        return 1

    # 2026-11-28 (Codex F-108-1): the self-test must be read-only with respect to the
    # certificate, otherwise a failure detected after a successful baseline build
    # leaves a freshly signed certificate behind.
    if "--check" in sys.argv:
        print("check-only: preflight passed, certificate not written")
        return 0

    artifacts = {}
    for rel in ARTIFACTS:
        p = ROOT / rel
        if not p.is_file():
            print(f"missing artifact: {rel}")
            return 1
        artifacts[rel] = {"bytes": p.stat().st_size, "sha256": sha(p)}

    bundles = {}
    for seed in range(5):
        for arm in ("bundle_per_column_dense", "bundle_tt_offset"):
            d = ROOT / "code" / "results_tt_ablation" / f"p5_s{seed}" / arm
            obj = sorted(d.glob("*.pt"))
            if not obj:
                print(f"missing checkpoint: {d}")
                return 1
            p = obj[0]
            bundles[f"p5_s{seed}/{arm}/{p.name}"] = {
                "bytes": p.stat().st_size,
                "sha256": sha(p),
                "archived": "held by the authors; not in work-history (266 MB per arm)",
            }
    print(f"hashed {len(bundles)} checkpoints")

    sidecar = {
        "schema": "recad.freeze_sidecar/3",
        "purpose": "records the artefacts this freeze certifies; not snapshotted, never records its own hash",
        "created_at": datetime.now(CST).isoformat(timespec="seconds"),
        "freeze_identity": {
            "primary": "SHA-256 of content, re-verified against live files at freeze time",
            "source_commit": "receipts record the main-repo commit current when they ran (4e91274f/ c28ab1be); "
                             "after a freeze the recorded commit is an ancestor of HEAD, so the commit id alone "
                             "does not identify the frozen bytes",
            "rule": "a reader should re-hash the artefacts, not trust the commit id",
        },
        "work_history_head": wh_head,
        "manifest_content_base_head": man["content_base_head"],
        "main_repo_head": main_head,
        "head_matches_content_base": man["content_base_head"] == wh_head,
        "manifest_commit_note": {
            "path": "literature/A-revision/audit/manifest-commit.txt",
            "status": "DEPRECATED, not a pointer (HASH-POLICY.md §3)",
            "first_line": pointer_lines[0] if pointer_lines else "",
            "rule": "the pointer is work-history-manifest.json:content_base_head plus "
                    "work-history-manifest.sha256; this file is kept only as a legacy note",
        },
        "manifest": {
            "path": "literature/A-revision/audit/work-history-manifest.json",
            "bytes": MANIFEST.stat().st_size,
            "sha256": sha(MANIFEST),
            "entry_count": man["entry_count"],
            "tracked_snapshot_files": man["tracked_snapshot_files"],
            "physical_snapshot_files": man["physical_snapshot_files"],
            "ignored_self_files": man["ignored_self_files"],
            "excluded_restore_receipts": man["excluded_restore_receipts"],
            "entries_plus_excluded_equals_tracked": man["entries_plus_excluded_equals_tracked"],
            "physical_equals_tracked_plus_ignored": man["physical_equals_tracked_plus_ignored"],
            "snapshot_only": man["snapshot_only"],
            "matching_sources": man["matching_sources"],
        },
        "snapshot_count_rule": (
            "three buckets, never one number: tracked = git ls-files snapshot/** ; "
            "physical = files on disk (includes the two gitignored self-certificate files) ; "
            "entries + excluded_restore_receipts = tracked ; physical = tracked + ignored_self_files."
        ),
        "gate": {
            "checks_ok": gate.get("checks_ok"),
            "checks_fail": gate.get("checks_fail"),
            "exit_code": gate.get("exit_code"),
            "ledger_sha256": gate.get("ledger_sha256"),
            "gate_sha256": gate.get("gate_sha256"),
            "main_tex_sha256": gate.get("main_tex_sha256"),
            "source_identity_checked": True,
            "expected_checks_ok": EXPECTED_POSITIVE_OK,
            "expected_negative_checks_ok": EXPECTED_NEGATIVE_OK,
            "result": gate.get("result"),
        },
        "builder": {
            "path": BUILDER_PATH,
            "sha256": sha(ROOT / BUILDER_PATH),
            "note": "the certificate is generated by this file; its hash is recorded so a "
                    "reader can rebuild the rule from the frozen snapshot",
        },
        "negative_controls": len(NEGATIVES),
        "citation_audit": {
            "entries": cite["counts"]["entries"],
            "occurrences": cite["counts"]["occurrences"],
            "distinct_keys": cite["counts"]["distinct_keys"],
            "orphan": cite["counts"]["orphan"],
            "missing": cite["counts"]["missing"],
            "context_verdicts": cite["counts"]["context_verdicts"],
            "source_conflicts": len(cite.get("source_conflicts", [])),
            "audited_input_hashes": cite["audited_input_hashes"],
            "inputs_match_live": True,
            "note": "the audit is regenerated from the live source by paper/audit_citations.py; "
                    "this certificate fails if its recorded inputs differ from the live files",
        },
        "main_build_receipt": {
            "path": "literature/A-revision/audit/receipts/main-build.meta.json",
            "sha256": artifacts["literature/A-revision/audit/receipts/main-build.meta.json"]["sha256"],
            "binds": ["paper/main.tex", "paper/references.bib", "paper/main.pdf"],
            "pages": build["main_pdf"]["pages"],
        },
        "em_dashes_removed_from_body": 38,
        "render_archive": "literature/A-revision/audit/renders/20261126T222732 (26 PGM, 26.1 MB, not snapshotted; "
                          "regenerable from the same PDF by paper/access/make_probe.py)",
        "checkpointed_bundles": bundles,
        "artifacts": artifacts,
        "external_digest": {
            "path": str(EXTERNAL),
            "volume": "C: (different volume from the project on D:)",
            "rule": "the file holds this certificate's SHA-256; the certificate never contains its own hash",
        },
    }

    SIDECAR.write_text(json.dumps(sidecar, indent=4, ensure_ascii=False) + "\n",
                       encoding="utf-8", newline="\n")
    digest = sha(SIDECAR)
    EXTERNAL.parent.mkdir(parents=True, exist_ok=True)
    EXTERNAL.write_text(f"{digest}  FREEZE-SIDECAR.json\n", encoding="utf-8", newline="\n")

    print(f"artifacts={len(artifacts)} bundles={len(bundles)} negatives={len(NEGATIVES)}")
    print(f"gate={gate.get('checks_ok')}/{gate.get('checks_fail')} ledger={gate.get('ledger_sha256')[:12]}")
    print(f"citation audit: entries={cite['counts']['entries']} occurrences={cite['counts']['occurrences']} "
          f"orphan={cite['counts']['orphan']} missing={cite['counts']['missing']}")
    print(f"manifest: entries={man['entry_count']} + excluded={man['excluded_restore_receipts']} = "
          f"tracked {man['tracked_snapshot_files']}; + ignored_self {man['ignored_self_files']} = "
          f"physical {man['physical_snapshot_files']}")
    print(f"work-history HEAD {wh_head[:12]}  content_base {man['content_base_head'][:12]}  main repo {main_head[:12]}")
    print(f"sidecar bytes={SIDECAR.stat().st_size:,}  sha256={digest}")
    print(f"external digest -> {EXTERNAL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
