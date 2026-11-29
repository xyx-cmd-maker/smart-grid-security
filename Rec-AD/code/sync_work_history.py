"""Copy the working files into the local-only history and commit.

The main repository excludes these files by design, so they have no history there. This copies
them into work-history/snapshot/ and commits, which gives a recoverable history without a remote
and therefore without a way to leak.

Copy only. Nothing is moved, deleted or rewritten, so a failure here cannot damage the originals.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

def _project_root():
    p = Path(__file__).resolve()
    for anc in p.parents:
        if (anc / 'literature' / 'A-revision').is_dir():
            return anc
    raise RuntimeError('cannot locate literature/A-revision above ' + str(p))

ROOT = _project_root()
DEST = ROOT / "work-history" / "snapshot"

PATTERNS = ["AGENTS*.md", "AGENT-codex.md", "研究进度.md", "slots.json",
            "revision*.md",
            "cover-letter.md", "response-letter.md", "组会_internal/*.md",
            "literature/A-revision/audit/*.md",
            # 2026-11-26: the audit receipts are the evidence behind every "PASS"
            # we claim, so they need a history copy like the reports do.
            "literature/A-revision/audit/receipts/*.json",
            "literature/A-revision/audit/receipts/*.txt", "literature/A-revision/audit/receipts/*.py",
"MIGRATION*.md",
            # 2026-11-25: the submission manuscript and its figure/verification
            # scripts are excluded from the main repository by the whitelist, so
            # without these patterns they would have no version history at all.
            "paper/*.tex", "paper/*.bib", "paper/*.md",
            "paper/figs/*.py", "paper/figs/*.json",
            # 2026-11-25 (Pack 97 audit P0-97G): AGENT-codex.md was outside
            # "AGENTS*.md" and therefore had no history copy, which is how a
            # file Codex is asked to trust ended up as an unexplained mismatch.
            # The reference-implementation provenance files are included for
            # the same reason.
            "code/reference/*.txt", "code/reference/*.json",
            # 2026-11-25 (Pack 98 audit P0-98G): the final package must be in the
            # frozen snapshot, and flattening by basename cannot express the grid
            # cells (twelve directories all containing result.json). These
            # patterns are copied with their canonical relative paths instead.
            "paper/*.pdf", "paper/figs/*.pdf", "paper/figs/*.json", "paper/*.json",
            # 2026-11-25: the two schematics are TikZ sources; the PDF alone is not
            # the source of truth, and paper/ is untracked in the main repository.
            "paper/figs/src/*.tex", "paper/figs/src/*.md",
            "paper/access/*.pdf", "paper/access/*.tex", "paper/access/*.py",
            "paper/build_access.py", "paper/template/*.zip",
            # 2026-11-26 (audit 104R4-3): the main build now has its own source-to-PDF
            # receipt, and the citation audit is regenerated from the live source.
            # Both the builders and their receipts must be in the history copy, or the
            # receipt certifies a script that exists only on this disk.
            "paper/build_main.py", "paper/audit_citations.py",
            "paper/template/ACCESS_latex_template_20260513/ieeeaccess.cls",
            "codex/*.md",
            "code/results_tt_ablation/e2_grid_*/grid_receipt*.json",
            "code/results_tt_ablation/e2_grid_*/grid_summary.json",
            "code/results_tt_ablation/e2_grid_*/cells/*/*.json",
            "code/results_tt_ablation/e2_grid_*/cells/*/*.txt",
            # 2026-11-26 (audit 104, CF104-3): the per-run records that carry the
            # numbers printed in the paper (paired AUC, matched-FPR, the two
            # mechanism probes, the L3a implementation comparison and its repeats)
            # live under results_tt_ablation/, which the code repo's whitelist
            # excludes and which this list did not cover -- so they had no
            # archive anywhere. JSON only: the checkpoints stay out.
            "code/results_tt_ablation/*.json", "code/results_tt_ablation/*.txt",
            "code/results_tt_ablation/*.log",
            # 2026-11-26 (audit 104R2, CF104R2-1): the analysis scripts and the
            # per-run E1 records are the evidence behind the paper's detection
            # numbers, and neither was archived anywhere -- `code/analysis` is in
            # the main repo but the JSON it emits is not, and the p5 run
            # directories hold the only copy of the per-sample scores.
            # state.pt stays out: it is 266 MB per arm.
            "code/analysis/*.py",
            "code/results_tt_ablation/p5_s[0-4]/summary.json",
            "code/results_tt_ablation/p5_s[0-4]/run-state.json",
            "code/results_tt_ablation/p5_s[0-4]/*.effective-config.json",
            "code/results_tt_ablation/p5_s[0-4]/*/manifest.json",
            "code/results_tt_ablation/p5_s[0-4]/*/bundle.sha256",
            "code/results_tt_ablation/p5_s[0-4]/*/scores.npz",
            # 2026-11-27 (Codex F-104R18-1, P0): Table V's rank sweep produced six
            # new runs whose JSON/config/summary had no archive anywhere, so the
            # paper's "every run is archived" sentence was not true. JSON/CSV/summary
            # /curve plus the two rank configs and the receipt that binds them.
            "code/results_tt_baselines/*.json", "code/results_tt_baselines/*.csv",
            # 2026-11-27 (Codex F-104R18.9-1): a cold restore must be able to import
            # the package it restored; the manifest carried no code package, so the
            # probe failed with ModuleNotFoundError no matter which mirror it read.
            "code/baselines/*.py", "code/recad/*.py", "code/data/*.py",
            "code/evaluate.py", "code/train.py", "code/experiments/_harness.py",
            "code/results_tt_baselines/*.log",
            "code/config.tt_r8.yaml", "code/config.tt_r16.yaml",
            "code/config.baselines_tt.yaml",
            # the runner that produced them must be archiv, not just on disk
            # 2026-11-28 (Codex F-105R3-3): the program that writes the freeze
            # certificate must itself be archived and content-bound.
            "code/build_freeze_sidecar.py",
            "code/_build_work_history_manifest.py",
            "code/_cold_restore_check.py",
            "code/experiments/run_rank_sweep.py",
            "code/experiments/run_baselines.py",
            # NOTE: FREEZE-SIDECAR.json and work-history-manifest.json are NOT
            # snapshotted on purpose. Both are certificates about the snapshot;
            # a certificate that must live inside the thing it describes can only
            # ever certify a previous state.
            # 2026-11-26 (audit 104, CF104-11): HANDOFF.md is a state entry point
            # that a new session reads first, so it needs a history copy like the
            # AGENTS files; it was not matched by "AGENTS*.md" and had none.
            "HANDOFF.md"]

PRESERVE_PREFIXES = ("paper/", "codex/", "code/results_tt_ablation/", "code/analysis/",
                     "literature/A-revision/audit/",
                     # 2026-11-27 (Codex F-104R18-1): a flattened copy cannot be cold-restored
                     # to "code/results_tt_baselines/x.json", the path the paper and the receipt
                     # both name, so the canonical path is kept for this tree.
                     "code/results_tt_baselines/",
                     # the configs and the runner the receipt names must keep their paths too
                     "code/config.", "code/experiments/",
                     # 2026-11-27 (Codex F-104R18.9-1): the cold-restore import probe needs
                     # these packages at canonical paths, or the restored tree has no
                     # importable module.
                     "code/baselines/", "code/recad/", "code/data/",
                     "code/evaluate.py", "code/train.py",
                     # 2026-11-28 (Codex F-105R3-3): the freeze tools are certificate
                     # generators; they must keep their canonical paths in the snapshot.
                     "code/build_freeze_sidecar.py", "code/_build_work_history_manifest.py",
                     "code/_cold_restore_check.py")


def dest_for(src: Path) -> Path:
    """Canonical relative path for preserved trees, basename otherwise."""
    rel = src.relative_to(ROOT).as_posix()
    if rel.startswith(PRESERVE_PREFIXES):
        return DEST / rel
    return DEST / src.name


def staleness() -> tuple[int, int, float]:
    """Count files newer than their snapshot copy, and the worst lag in seconds."""
    stale, total, worst = 0, 0, 0.0
    for pat in PATTERNS:
        for src in sorted(ROOT.glob(pat)):
            if not src.is_file():
                continue
            total += 1
            # 2026-11-26 (CF104-3): this used to hard-code the flattened name, so
            # every preserved tree (paper/, codex/, receipts/) was compared
            # against a file that did not exist and the staleness count was
            # meaningless for exactly the files that matter most.
            dst = dest_for(src)
            if not dst.exists():
                stale += 1
                worst = max(worst, float("inf"))
                continue
            lag = src.stat().st_mtime - dst.stat().st_mtime
            if lag > 1.0:
                stale += 1
                worst = max(worst, lag)
    return stale, total, worst


def main() -> int:
    stale, total, worst = staleness()
    if stale == 0:
        print(f"  snapshot is current ({total} files, none changed since the last sync)")
    else:
        lag = "never synced" if worst == float("inf") else f"worst lag {worst/3600:.1f} h"
        print(f"  snapshot is STALE: {stale} of {total} files changed ({lag})")

    # Stage the copy, then swap. Clearing the destination first would leave nothing behind if
    # the copy failed, and the snapshot's purpose is to survive exactly that kind of accident.
    staging = DEST.parent / "snapshot.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    wanted = []
    for pat in PATTERNS:
        for src in sorted(ROOT.glob(pat)):
            if src.is_file():
                wanted.append(src)
    # Two patterns can match the same file (for example paper/figs/*.json and
    # paper/figs/figure-data.json). De-duplicate by destination, not by source,
    # so a pattern overlap cannot abort the swap.
    seen: set = set()
    unique = []
    for src in wanted:
        d = dest_for(src)
        if d in seen:
            continue
        seen.add(d)
        unique.append(src)
    wanted = unique
    dests = [staging / dest_for(src).relative_to(DEST) for src in wanted]
    for src, dst in zip(wanted, dests):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    copied = sum(1 for f in staging.rglob("*") if f.is_file())
    if copied != len(wanted):
        print(f"  ABORT: staged {copied} of {len(wanted)} files; snapshot left untouched")
        shutil.rmtree(staging, ignore_errors=True)
        return 1
    # Flattening by basename means two sources with the same name would silently collide.
    names = [dest_for(s).relative_to(DEST).as_posix() for s in wanted]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        print(f"  ABORT: basename collision would lose files: {dupes[:5]}")
        shutil.rmtree(staging, ignore_errors=True)
        return 1

    if DEST.exists():
        shutil.rmtree(DEST)
    staging.rename(DEST)
    print(f"  swapped in {copied} files to {DEST.relative_to(ROOT)}")
    repo = ROOT / "work-history"
    # git writes path names as UTF-8, while this process inherits a GBK locale:
    # decoding with the locale codec raised UnicodeDecodeError inside the reader
    # thread *after* the commit had already landed, so the run reported exit 1
    # for a successful sync (observed 2026-11-25). Decode explicitly.
    git_kw = dict(cwd=str(repo), capture_output=True, text=True,
                  encoding="utf-8", errors="replace")
    for cmd in (["git", "add", "-A"],
                ["git", "-c", "user.name=recad", "-c", "user.email=recad@local",
                 "commit", "-q", "-m", f"snapshot {copied} working files"]):
        r = subprocess.run(cmd, **git_kw)
        if r.returncode != 0 and "nothing to commit" not in ((r.stdout or "") + (r.stderr or "")):
            print(f"  git {cmd[1]}: {((r.stdout or '') + (r.stderr or '')).strip()[:120]}")
    r = subprocess.run(["git", "rev-list", "--count", "HEAD"], **git_kw)
    print(f"  history now has {(r.stdout or '').strip()} commits (no remote, by design)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())