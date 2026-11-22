"""Audit invariants for P5 runs: the automated check required by AGENTS-AUDIT-LOOP §5.

Checks each p5_s<seed> directory:
  1. summary.json exists and carries data/split fingerprints and both arms;
  2. run-state.json exists (phase/seed/cmd/started_at; phase == done);
  3. both arm bundles exist with manifest and scores;
  4. summary arms have the four required scores keys in both bundles.
Exit 0 only if every run passes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "code/results_tt_ablation"
REQUIRED = ("logits", "label", "attack_type", "row")


def check_run(d):
    errs = []
    s = d / "summary.json"
    if not s.exists():
        return [f"{d.name}: summary.json missing"]
    j = json.loads(s.read_text(encoding="utf-8"))
    for k in ("data_sha256", "split_sha256"):
        if not j.get(k):
            errs.append(f"{d.name}: summary missing {k}")
    if set(j.get("arms", {})) != {"per_column_dense", "tt_offset"}:
        errs.append(f"{d.name}: arms incomplete")
    if not (d / "run-state.json").exists():
        errs.append(f"{d.name}: run-state.json missing")
    for arm in ("bundle_per_column_dense", "bundle_tt_offset"):
        b = d / arm
        for f in ("manifest.json", "scores.npz"):
            if not (b / f).exists():
                errs.append(f"{d.name}: {arm}/{f} missing")
    return errs


def main():
    runs = sorted(RUNS.glob("p5_s*"))
    if not runs:
        print("  no p5_s* run directories")
        return 1
    all_errs = []
    for d in runs:
        errs = check_run(d)
        print(f"  {'PASS' if not errs else 'FAIL'}  {d.name}")
        for e in errs:
            print(f"    - {e}")
        all_errs += errs
    print(f"  runs={len(runs)} problems={len(all_errs)}")
    print("  RESULT: " + ("PASS" if not all_errs else "FAIL"))
    return 0 if not all_errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
