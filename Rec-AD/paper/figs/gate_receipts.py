"""Run the number gate and three deliberate failures, and archive the receipts.

Why this exists
---------------
Audit 99 asked for a gate instead of a printer; audit 100 accepted the receipts
but found two gaps: the negative self-test only disturbed an old numeric
literal, so it proved nothing about the model-fidelity and figure-source
assertions added since, and the meta files did not record the source commit.
This script closes both. It runs the gate once untouched and then nine times
with one deliberate defect each, one per assertion family:

    dense-param   a headline arithmetic literal          (family: arithmetic)
    token-width   every `3m` in the manuscript -> `2m`   (family: model fidelity)
    figure-style  drop `\\input{slab.tex}` from Fig. 2    (family: figure source)
    fig1-identity Fig. 1 goes back to one trained detector (family: object identity)
    c1-ratio      the L3a ratio literal 1.42 -> 1.43   (family: C1 ledger)
    l3a-batched   1.20x -> 1.21x                        (family: implementation)
    l3a-grouped   574x -> 575x                          (family: implementation)
    l3a-equality  7.0e-10 -> 7.1e-10                    (family: numerical agreement)
    abs-span      the abstract's 251.7--253.5 MiB span  (family: abstract claims)

The fifth was added after audit 103 (CF103-2) observed that no negative test
covered the C1 ratios, so the claims about them were untested in both
directions: a gate that can pass, and a gate that can fail.  The last three were
added after audit 104 (CF104-1) found that every stored negative receipt bound an
older gate and an older manuscript: each one now records the gate and manuscript
hashes it actually ran against, and there are eight families instead of five.

Every perturbation is restored in a `finally` block and the restore is checked
against the sha256 taken before the run, so a crash cannot leave the manuscript
in the perturbed state.

Run:  python paper/figs/gate_receipts.py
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

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "paper" / "figs" / "verify_numbers.py"
TEX = ROOT / "paper" / "main.tex"
FIG1 = ROOT / "paper" / "figs" / "src" / "fig_frontends.tex"
FIG2 = ROOT / "paper" / "figs" / "src" / "fig_lookup.tex"
FIGS = ROOT / "paper" / "figs" / "figure-data.json"
SIDECAR = ROOT / "code" / "results_tt_ablation" / "p5_s0" / "bundle_tt_offset.effective-config.json"
LEDGER = ROOT / "literature" / "A-revision" / "audit" / "C1-LEDGER.md"
OUT = ROOT / "literature" / "A-revision" / "audit" / "receipts"
CST = timezone(timedelta(hours=8))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def run_gate() -> tuple[int, str, str]:
    r = subprocess.run([sys.executable, str(GATE)], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout, r.stderr


def archive(stem: str, code: int, out: str, err: str, extra: dict) -> None:
    (OUT / f"{stem}.stdout.txt").write_text(out, encoding="utf-8", newline="\n")
    (OUT / f"{stem}.stderr.txt").write_text(err, encoding="utf-8", newline="\n")
    oks = len(re.findall(r"^  ok   ", out, re.M))
    fails = len(re.findall(r"^  FAIL ", out, re.M))
    meta = {
        "gate": "paper/figs/verify_numbers.py",
        "gate_sha256": sha(GATE),
        "main_tex_sha256": sha(TEX),
        "figure_data_sha256": sha(FIGS),
        "sidecar_sha256": sha(SIDECAR) if SIDECAR.is_file() else None,
        # audit 104R3-6: the positive receipt did not bind the C1 ledger, so a
        # ledger edit could not invalidate it. It is hashed here from now on.
        "ledger_sha256": sha(LEDGER) if LEDGER.is_file() else None,
        "repo_root": git("rev-parse", "--show-toplevel"),
        "source_commit": git("rev-parse", "HEAD"),
        "source_commit_subject": git("log", "-1", "--format=%s"),
        "exit_code": code,
        "checks_ok": oks,
        "checks_fail": fails,
        "result": out.strip().splitlines()[-1] if out.strip() else "",
        "stdout_sha256": hashlib.sha256(out.encode()).hexdigest(),
        "stdout_bytes": len(out.encode()),
        "stderr_bytes": len(err.encode()),
        "python": sys.version.split()[0],
        "created_at": datetime.now(CST).isoformat(timespec="seconds"),
        **extra,
    }
    (OUT / f"{stem}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"  -> {stem}: exit={code} ok={oks} fail={fails}")


def perturb(stem: str, path: Path, transform, what: str) -> bool:
    """Apply `transform` to `path`, run the gate, restore, and archive."""
    before = path.read_bytes()
    before_sha = hashlib.sha256(before).hexdigest()
    text = before.decode("utf-8")
    new_text, n = transform(text)
    if n == 0:
        raise SystemExit(f"{stem}: perturbation {what!r} matched nothing; the anchor is stale")
    restored_ok = False
    code, out, err = 99, "", ""
    try:
        path.write_text(new_text, encoding="utf-8", newline="\n")
        code, out, err = run_gate()
    finally:
        path.write_bytes(before)
        restored_ok = sha(path) == before_sha
    first_fail = next((ln.strip() for ln in out.splitlines() if ln.startswith("  FAIL")), "")
    archive(stem, code, out, err, {
        "kind": "negative self-test",
        "target": str(path.relative_to(ROOT)).replace("\\", "/"),
        "perturbation": what,
        "replacements": n,
        "target_sha256_before": before_sha,
        "target_sha256_after_restore": sha(path),
        "restored_matches_receipt": restored_ok,
        "first_failure": first_fail,
    })
    return code != 0 and restored_ok


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # Clear the old receipts so a silent no-op cannot pass for a fresh run.
    for stem in ("verify-numbers", "verify-numbers-negative",
                 "verify-numbers-negative-2", "verify-numbers-negative-3",
                 "verify-numbers-negative-4", "verify-numbers-negative-5",
                 "verify-numbers-negative-6", "verify-numbers-negative-7",
                 "verify-numbers-negative-8", "verify-numbers-negative-9",
                     "verify-numbers-negative-10", "verify-numbers-negative-11", "verify-numbers-negative-12"):
        for ext in (".stdout.txt", ".stderr.txt", ".meta.json"):
            (OUT / f"{stem}{ext}").unlink(missing_ok=True)

    print("positive run")
    code, out, err = run_gate()
    archive("verify-numbers", code, out, err, {"kind": "positive run"})
    if code != 0:
        print("the gate fails on the unperturbed manuscript; not running negatives")
        return 1

    mains_before = sha(TEX)
    results = [
        perturb(
            "verify-numbers-negative", TEX,
            lambda t: (t.replace("65{,}804{,}032", "65{,}804{,}033"),
                       t.count("65{,}804{,}032")),
            "dense parameter literal 65,804,032 -> 65,804,033"),
        perturb(
            "verify-numbers-negative-2", TEX,
            lambda t: (re.sub(r"\b3m\b", "2m", t), len(re.findall(r"\b3m\b", t))),
            "every 3m token width -> 2m"),
        perturb(
            "verify-numbers-negative-3", FIG2,
            lambda t: (t.replace("\\input{slab.tex}\n", ""), t.count("\\input{slab.tex}")),
            "Fig. 2 stops taking its style from slab.tex"),
        perturb(
            "verify-numbers-negative-4", FIG1,
            lambda t: (t.replace("same architecture", "identical in both arms"),
                       t.count("same architecture")),
            "Fig. 1 goes back to claiming a shared trained detector"),
        perturb(
            "verify-numbers-negative-5", TEX,
            lambda t: (t.replace("1.42\\times", "1.43\\times"),
                       t.count("1.42\\times")),
            "the L3a ratio literal 1.42x -> 1.43x"),
        perturb(
            "verify-numbers-negative-6", TEX,
            lambda t: (t.replace("1.20\\times", "1.21\\times"),
                       t.count("1.20\\times")),
            "the batched-contraction ratio 1.20x -> 1.21x"),
        perturb(
            "verify-numbers-negative-7", TEX,
            lambda t: (t.replace("574\\times", "575\\times"),
                       t.count("574\\times")),
            "the grouping-path ratio 574x -> 575x"),
        perturb(
            "verify-numbers-negative-8", TEX,
            lambda t: (t.replace("7.0\\times10^{-10}", "7.1\\times10^{-10}"),
                       t.count("7.0\\times10^{-10}")),
            "the numerical-agreement literal 7.0e-10 -> 7.1e-10"),
        perturb(
            "verify-numbers-negative-9", TEX,
            lambda t: (t.replace("522--541", "522--542"),
                       t.count("522--541")),
            "the dense peak-memory span 522--541 -> 522--542 (anchor moved when the abstract stopped printing the dense payload span)"),
        # 2026-11-27 (Codex F-104R18.10-2): the bracketed seed SD of Table V was
        # not covered by any assertion, so a wrong SD passed the gate. This
        # negative proves the new literal bites: 0.0068 -> 0.0069.
        perturb(
            "verify-numbers-negative-10", TEX,
            lambda t: (t.replace("0.9868 [0.0068]", "0.9868 [0.0069]"),
                       t.count("0.9868 [0.0068]")),
            "the rank-8 seed SD in Table V 0.0068 -> 0.0069"),
        # 2026-11-27 (Codex F-105-1): Table IV's payload cells were outside the gate;
        # this negative proves the new per-cell assertions bite.
        perturb(
            "verify-numbers-negative-11", TEX,
            lambda t: (t.replace("& 252.5 \\\\", "& 252.6 \\\\"), t.count("& 252.5 \\\\")),
            "the LSTM dense payload cell in Table IV 252.5 -> 252.6"),
        # 2026-11-28 (Codex F-105R2-1): "2.4" occurs elsewhere in the text, so only a
        # row-scoped assertion can catch a TT payload cell edited in place.
        perturb(
            "verify-numbers-negative-12", TEX,
            lambda t: (t.replace("& 23.0 & \\textbf{2.4} \\\\",
                                  "& 23.0 & \\textbf{2.5} \\\\"),
                       t.count("& 23.0 & \\textbf{2.4} \\\\")),
            "the CNN TT payload cell in Table IV 2.4 -> 2.5"),
    ]

    if sha(TEX) != mains_before:
        print("main.tex did not come back byte-identical; refusing to report success")
        return 1
    print()
    print(f"manuscript restored: {sha(TEX) == mains_before}")
    print(f"negative self-tests that failed the gate as intended: {sum(results)}/{len(results)}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
