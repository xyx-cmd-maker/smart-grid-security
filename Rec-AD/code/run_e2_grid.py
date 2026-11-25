"""Run the complete E2 amplitude grid as one clean, receipted execution.

Pack 97 audit P0-97A asked for the *full* grid (3 seeds x 4 scales) behind a
single wrapper, with clean stdout/stderr and an immutable result directory.
P0-97B asked for the encoding failure to be gone; P0-97C for a receipt that
carries process identity; P0-97D for `attack_scale` to stop being described as
a realised per-measurement RMS.

This script therefore does four things that the earlier one-cell run did not:

1. runs all twelve cells from one process, each cell's child stdout/stderr
   captured with an explicit UTF-8 decoding, and writes an immutable
   timestamped directory that refuses to overwrite;
2. records process identity (repository, cwd, source commit, dirty flag, pid,
   start/end, duration, Python/NumPy versions, locale, host, environment hash);
3. measures the **realised post-mask injection RMS** from the `injection` array
   the generator now optionally saves, instead of asserting a value;
4. re-runs the archived anchor cell (seed 0, scale 1.5) and fails loudly if it
   does not reproduce 0.9665 / 0.5109 exactly.

Run:  python code/run_e2_grid.py [--case 118] [--samples 8000]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import locale
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data.contract import (ATTACK_NORMAL, ATTACK_RANDOM,  # noqa: E402
                           ATTACK_STEALTHY)
from sweep_attack_scale import statistics  # noqa: E402  (same code path)

ROOT = HERE.parent
REPO_PREFIX = "Rec-AD/"          # project directory inside the git repository
SOURCE_FILES = ("code/run_e2_grid.py", "code/sweep_attack_scale.py",
                "code/data/generate_fdia.py", "code/data/contract.py")
SEEDS = (0, 1, 2)
SCALES = (0.3, 0.7, 1.0, 1.5)
ANCHOR = (0, 1.5, 0.9665, 0.5109)      # archived seed-0 / scale-1.5 result
THRESHOLDS = (0.90, 0.95, 0.98)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "(absent)"


def git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", errors="replace",
                             timeout=30)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:                                    # git may be absent
        return ""


def auc_rank(pos: np.ndarray, neg: np.ndarray) -> float:
    """Legacy statistic: rank AUC with ties broken by array order."""
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auc_tie_safe(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank AUC with mid-ranks for tied scores (pack 97 audit, P1-97H)."""
    allv = np.concatenate([pos, neg]).astype(np.float64)
    vals, counts = np.unique(np.sort(allv), return_counts=True)
    cum = np.cumsum(counts)
    mid = (cum - counts + 1 + cum) / 2.0
    ranks = mid[np.searchsorted(vals, allv)]
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bracket(rows: list[dict], thr: float) -> dict:
    """Largest scale that fails and smallest that passes, given a criterion."""
    fails = [r["scale"] for r in rows if r["temporal_tie_safe"] <= thr]
    passes = [r["scale"] for r in rows if r["temporal_tie_safe"] > thr]
    return {"threshold": thr,
            "largest_failing_scale": max(fails) if fails else None,
            "smallest_passing_scale": min(passes) if passes else None,
            "bracket": (f"({max(fails):g}, {min(passes):g}]"
                        if fails and passes else "not bracketed")}


def source_identity() -> list[dict]:
    """Worktree hash and committed blob for every file the run depends on.

    The Pack 97 audit noted that a bare `source_commit` is ambiguous when a
    receipt also carries worktree hashes: git stores LF while the worktree on
    Windows holds CRLF, so the two hashes differ for byte-identical content.
    Recording both, and whether the blob in HEAD equals the blob git would
    store for the worktree file now, removes the ambiguity.
    """
    out = []
    for rel in SOURCE_FILES:
        p = ROOT / rel
        wt_sha = sha256_file(p)
        blob = git("hash-object", str(p))
        head_blob = git("rev-parse", f"HEAD:{REPO_PREFIX}{rel}")
        out.append({"path": rel, "worktree_sha256": wt_sha,
                    "worktree_git_blob": blob, "head_git_blob": head_blob,
                    "in_commit": bool(blob) and blob == head_blob})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="118")
    ap.add_argument("--samples", type=int, default=8000)
    ap.add_argument("--out-root", default=str(HERE / "results_tt_ablation"))
    ap.add_argument("--keep-npz", action="store_true",
                    help="keep each cell's temp .npz (needs ~1 GB free)")
    args = ap.parse_args()

    free_mb = shutil.disk_usage(HERE).free / 1e6
    if free_mb < 400:
        print(f"only {free_mb:.0f} MB free where the grid runs; "
              f"need headroom for one cell", file=sys.stderr)
        return 4

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    outdir = Path(args.out_root) / f"e2_grid_{stamp}"
    if outdir.exists():
        print(f"refusing to overwrite {outdir}", file=sys.stderr)
        return 2
    (outdir / "cells").mkdir(parents=True)

    source_commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        # Read the version from package metadata instead of importing the
        # package: importing pandapower in the parent keeps a large library
        # resident for the whole run, and the earlier attempt died with
        # "OpenBLAS error: Memory allocation still failed" after five cells.
        "pandapower": _pkg_version("pandapower"),
        "platform": platform.platform(),
        "locale": locale.getpreferredencoding(False),
        "sys_flags": repr(sys.flags),
        "PYTHONUTF8": os.environ.get("PYTHONUTF8", ""),
        "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING", ""),
        "pid": os.getpid(),
        "cwd": str(Path.cwd()),
    }
    env_hash = sha256_bytes(json.dumps(env, sort_keys=True).encode())
    repo = {
        "toplevel": git("rev-parse", "--show-toplevel"),
        "remote": git("remote", "-v"),
        "commit": source_commit,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "worktree_dirty": dirty,
        "dirty_paths": len([l for l in git("status", "--porcelain").splitlines() if l.strip()]),
        "commit_time": git("show", "-s", "--format=%cI", "HEAD"),
    }
    sources = source_identity()
    generator = HERE / "data" / "generate_fdia.py"
    script = Path(__file__).resolve()

    started = time.time()
    run_started_iso = now()
    print(f"== E2 grid: case {args.case}, {len(SEEDS)}x{len(SCALES)} cells, "
          f"{args.samples} samples/cell ==")
    print(f"   out:  {outdir}")
    print(f"   repo: {repo['toplevel']} @ {source_commit[:12]} "
          f"(dirty={dirty}, {repo['dirty_paths']} paths)  cwd={env['cwd']}")
    print(f"   py {env['python']} / numpy {env['numpy']} / locale {env['locale']}")
    bad = [s["path"] for s in sources if not s["in_commit"]]
    print(f"   source files in commit {source_commit[:12]}: "
          f"{len(sources) - len(bad)}/{len(sources)}"
          + (f"  MISMATCH {bad}" if bad else ""))
    if bad:
        print("   refusing to run: a source file differs from the commit",
              file=sys.stderr)
        return 3

    rows: list[dict] = []
    cell_receipts: list[dict] = []
    anchor_ok = None
    with open(os.devnull, "w") as devnull:
        for seed in SEEDS:
            for scale in SCALES:
                tag = f"s{seed}_{str(scale).replace('.', 'p')}"
                cdir = outdir / "cells" / tag
                cdir.mkdir()
                npz = cdir / "data.npz"
                t0 = time.time()
                t0_iso = now()
                cmd = [sys.executable, "-X", "utf8", str(generator),
                       "--case", args.case, "--samples", str(args.samples),
                       "--seed", str(seed), "--attack-scale", str(scale),
                       "--out", str(npz), "--save-injection", "--quiet"]
                attempts = 1
                proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True,
                                      text=True, encoding="utf-8",
                                      errors="replace", stdin=devnull)
                if proc.returncode != 0 or not npz.exists():
                    # One retry: the observed failure mode is a transient disk
                    # or memory condition, not a deterministic one, and a
                    # silent retry would hide it, so the attempt count is
                    # recorded in the cell receipt.
                    attempts = 2
                    t0 = time.time()
                    t0_iso = now()
                    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True,
                                          text=True, encoding="utf-8",
                                          errors="replace", stdin=devnull)
                dur = time.time() - t0
                t1_iso = now()
                # Write the raw bytes the child produced, then hash those exact
                # bytes from disk. Writing text through write_text() would let
                # the platform translate LF to CRLF, so the receipt hash would
                # describe a string that is not the file (Pack 98 audit, P0-98C).
                out_bytes = (proc.stdout or "").encode("utf-8")
                err_bytes = (proc.stderr or "").encode("utf-8")
                (cdir / "child_stdout.txt").write_bytes(out_bytes)
                (cdir / "child_stderr.txt").write_bytes(err_bytes)
                if proc.returncode != 0 or not npz.exists():
                    print(f"   {tag}: generation FAILED rc={proc.returncode}")
                    cell_receipts.append({"tag": tag, "seed": seed, "scale": scale,
                                          "exit_code": proc.returncode,
                                          "status": "generation_failed"})
                    continue

                at, sp, tp = statistics(npz)          # identical code path
                b = at == ATTACK_NORMAL
                s = at == ATTACK_STEALTHY
                with np.load(npz, allow_pickle=False) as z:
                    inj = z["injection"].astype(np.float64)
                rms = np.sqrt((inj[s] ** 2).mean(axis=(1, 2)))
                res = {
                    "tag": tag, "seed": seed, "scale": scale,
                    "case": args.case, "samples": int(len(at)),
                    "n_benign": int(b.sum()), "n_stealthy": int(s.sum()),
                    "window": int(inj.shape[1]),
                    "n_measurements": int(inj.shape[2]),                    "spatial_stealthy": auc_rank(sp[s], sp[b]),
                    "temporal_stealthy": auc_rank(tp[s], tp[b]),
                    "spatial_tie_safe": auc_tie_safe(sp[s], sp[b]),
                    "temporal_tie_safe": auc_tie_safe(tp[s], tp[b]),
                    "temporal_tied_scores": int(len(tp) - len(np.unique(tp))),
                    "spatial_tied_scores": int(len(sp) - len(np.unique(sp))),
                    "spatial_random": auc_rank(sp[at == ATTACK_RANDOM], sp[b]),
                    "temporal_random": auc_rank(tp[at == ATTACK_RANDOM], tp[b]),
                    "realised_rms_mean": float(rms.mean()),
                    "realised_rms_sd": float(rms.std(ddof=1)),
                    "realised_rms_min": float(rms.min()),
                    "realised_rms_max": float(rms.max()),
                    "nominal_attack_scale": scale,
                }
                (cdir / "result.json").write_text(json.dumps(res, indent=2),
                                                  encoding="utf-8")
                cell = {
                    "tag": tag, "seed": seed, "scale": scale,
                    "command": " ".join(cmd),
                    "cwd": str(HERE),
                    "attempt_count": attempts,
                    "child_exit_code": proc.returncode,
                    "child_stdout_bytes": (cdir / "child_stdout.txt").stat().st_size,
                    "child_stdout_sha256": sha256_file(cdir / "child_stdout.txt"),
                    "child_stderr_bytes": (cdir / "child_stderr.txt").stat().st_size,
                    "child_stderr_sha256": sha256_file(cdir / "child_stderr.txt"),
                    "data_npz_bytes": npz.stat().st_size,
                    "data_npz_sha256": sha256_file(npz),
                    "result_sha256": sha256_file(cdir / "result.json"),
                    "started_at": t0_iso, "finished_at": t1_iso,
                    "duration_s": round(dur, 3),
                    "status": "ok",
                }
                (cdir / "cell.json").write_text(json.dumps(cell, indent=2),
                                                encoding="utf-8")
                cell_receipts.append(cell)
                rows.append(res)
                if not args.keep_npz:
                    # The window array dominates the file (~80 MB for 8k
                    # samples on IEEE-118) and is fully described by its hash
                    # and by the statistics computed above, so keeping twelve
                    # of them would only consume the disk that the next cell
                    # needs. The hash, not the bytes, is the evidence.
                    npz.unlink()
                # Release the per-cell arrays explicitly. Without this the
                # twelve cells accumulate ~400 MB each in one process and the
                # run dies inside OpenBLAS around the sixth cell (observed
                # twice on 2026-11-25), with an error that names the BLAS
                # allocator rather than the caller.
                del at, sp, tp, inj, b, s, rms
                gc.collect()
                flag = ""
                if (seed, scale) == (ANCHOR[0], ANCHOR[1]):
                    # The archived anchor is stored rounded to four decimals,
                    # so the comparison tolerance is half a unit in the last
                    # stored digit, not machine epsilon.
                    tol = 5e-5
                    anchor_ok = (abs(res["temporal_stealthy"] - ANCHOR[2]) <= tol
                                 and abs(res["spatial_stealthy"] - ANCHOR[3]) <= tol)
                    flag = (f"  <- anchor {ANCHOR[2]:.4f}/{ANCHOR[3]:.4f} "
                            + ("REPRODUCED" if anchor_ok else "MISMATCH"))
                print(f"   {tag}: temporal={res['temporal_stealthy']:.4f} "
                      f"(tie-safe {res['temporal_tie_safe']:.4f})  "
                      f"spatial={res['spatial_stealthy']:.4f}  "
                      f"realisedRMS={res['realised_rms_mean']:.4f}"
                      f"  {dur:.1f}s{flag}")

    by_scale = []
    for sc in SCALES:
        rs = [r for r in rows if r["scale"] == sc]
        by_scale.append({
            "scale": sc,
            "seeds": [r["seed"] for r in rs],
            "temporal_tie_safe_mean": float(np.mean([r["temporal_tie_safe"] for r in rs])),
            "temporal_tie_safe_sd": float(np.std([r["temporal_tie_safe"] for r in rs], ddof=1)),
            "temporal_legacy_mean": float(np.mean([r["temporal_stealthy"] for r in rs])),
            "temporal_legacy_sd": float(np.std([r["temporal_stealthy"] for r in rs], ddof=1)),
            "spatial_tie_safe_mean": float(np.mean([r["spatial_tie_safe"] for r in rs])),
            "spatial_tie_safe_sd": float(np.std([r["spatial_tie_safe"] for r in rs], ddof=1)),
            "realised_rms_mean": float(np.mean([r["realised_rms_mean"] for r in rs])),
        })

    summary = {
        "generated_by": "code/run_e2_grid.py",
        "case": args.case, "samples_per_cell": args.samples,
        "seeds": list(SEEDS), "scales": list(SCALES),
        "by_scale": by_scale,
        "threshold_sensitivity": [bracket(rows, t) for t in THRESHOLDS],
        "controls": {
            "n_cells_ok": len(rows),
            "random_family_temporal_min": min((r["temporal_random"] for r in rows), default=None),
            "random_family_spatial_min": min((r["spatial_random"] for r in rows), default=None),
        },
        "anchor": {"seed": ANCHOR[0], "scale": ANCHOR[1],
                   "expected_temporal": ANCHOR[2], "expected_spatial": ANCHOR[3],
                   "tolerance": 5e-5, "reproduced": anchor_ok},
    }
    (outdir / "grid_summary.json").write_text(json.dumps(summary, indent=2),
                                              encoding="utf-8")

    receipt = {
        "receipt_type": "e2_full_grid",
        "schema": "recad.e2_grid/1",
        "started_at": run_started_iso,
        "finished_at": now(),
        "wall_clock_s": round(time.time() - started, 2),
        "repository": repo,
        "source_files": sources,
        "environment": env,
        "environment_sha256": env_hash,
        "wrapper_script": str(script.relative_to(ROOT)),
        "wrapper_sha256": sha256_file(script),
        "generator_script": str(generator.relative_to(ROOT)),
        "generator_sha256": sha256_file(generator),
        "sweep_module": "code/sweep_attack_scale.py:statistics",
        "sweep_module_sha256": sha256_file(HERE / "sweep_attack_scale.py"),
        "protocol": {"case": args.case, "samples": args.samples,
                     "seeds": list(SEEDS), "scales": list(SCALES),
                     "window": 8, "state_step_sigma": 0.02,
                     "injection": "step at a random position inside the window",
                     "auc": "rank-based, tie-safe mid-ranks",
                     "attack_scale_semantics": "pre-step generator normalisation scale"},
        "cells": cell_receipts,
        "summary_file": "grid_summary.json",
        "summary_sha256": sha256_file(outdir / "grid_summary.json"),
    }
    (outdir / "grid_receipt.json").write_text(json.dumps(receipt, indent=2),
                                              encoding="utf-8")

    print("\n== by scale (tie-safe temporal AUC, mean +- sd over seeds) ==")
    for r in by_scale:
        print(f"   scale {r['scale']:.1f}: {r['temporal_tie_safe_mean']:.4f} "
              f"+- {r['temporal_tie_safe_sd']:.4f}   spatial "
              f"{r['spatial_tie_safe_mean']:.4f}   realisedRMS "
              f"{r['realised_rms_mean']:.4f}")
    print("\n== threshold sensitivity ==")
    for b in summary["threshold_sensitivity"]:
        print(f"   >{b['threshold']:.2f}: {b['bracket']}")
    print(f"\nanchor reproduced: {anchor_ok}")
    print(f"receipt: {outdir / 'grid_receipt.json'}")
    return 0 if (len(rows) == len(SEEDS) * len(SCALES) and anchor_ok is not False) else 1


if __name__ == "__main__":
    sys.exit(main())
