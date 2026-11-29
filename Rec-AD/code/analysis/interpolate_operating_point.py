"""Interpolate each learned detector's stealthy detection rate onto a common false-alarm rate.

This is a post-processing script. It reads result JSON that already exists, does arithmetic on the numbers in them, and
prints what it used and what it got. It does not train, evaluate, or touch any model or dataset, and it never writes to
the result files.

**What it computes.** For one detector, take the runs at several false-alarm budgets. Each run reports a realised FPR and a
per-family stealthy detection rate. Average each across seeds, then find the two budgets whose averaged FPR bracket the
target rate. Interpolate linearly on the realised-FPR axis.

**Why average first.** Averaging first gives one bracket per model. Interpolating first gives one bracket per seed, and
those brackets differ enough that a seed can sit on the far side of the target: in the 118-bus fpr01 run the CNN's seed-0
realised FPR is 0.0218, already above the 0.02095 target, so per-seed interpolation turns into a backward extrapolation
for that seed alone. The mean-first convention is the only one under which "the two budgets that bracket the target" is a
well-defined phrase.

**Provenance.** This script was written during the phase 1.4 audit to make the arithmetic reusable. It is NOT the script
that produced the published numbers; no such script exists in the repository, and neither this file nor the audit claims
otherwise. What it does claim is narrow: the rule below reproduces the three published interpolated values to four decimal
places from inputs that are all on disk.

Usage
-----
    python code/analysis/interpolate_operating_point.py
    python code/analysis/interpolate_operating_point.py --target 0.020954 --dataset ieee118
    python code/analysis/interpolate_operating_point.py --verify    # exit 1 if a published value is not reproduced
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "code" / "results"

# The budgets the 118-bus sweep actually ran. Kept as data, not derived, because the set of
# budgets that exist is a fact about the runs, not something to guess.
BUDGETS = ("fpr001", "fpr01", "fpr02", "fpr05", "fpr10")

# Published values this script is expected to reproduce. Used only by --verify. These are the
# values printed in the manuscript body, not the abstract's one-decimal renderings.
PUBLISHED = {
    "Transformer": 0.4527,
    "CNN": 0.1254,
    "LSTM": 0.1118,
}


def load_budget(dataset: str, budget: str, results_dir: Path) -> Optional[dict]:
    """Read one budget's result JSON, or return None if it is not there."""
    p = results_dir / f"baselines_{dataset}_local_{budget}_{dataset}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def records_by_model(obj: dict) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for r in obj.get("records") or []:
        if not isinstance(r, dict):
            continue
        m = r.get("model")
        if m and r.get("detect_rate_stealthy") is not None and r.get("fpr") is not None:
            out.setdefault(m, []).append(r)
    return out


def mean(xs: List[float]) -> float:
    if not xs:
        raise ValueError("mean of empty list")
    return sum(xs) / len(xs)


def build_curve(dataset: str, budget: str, results_dir: Path) -> Dict[str, dict]:
    """Per model: the averaged fpr, the averaged stealthy rate, and the per-seed inputs behind them."""
    obj = load_budget(dataset, budget, results_dir)
    if obj is None:
        raise FileNotFoundError(
            f"budget {budget!r} for dataset {dataset!r} not found in {results_dir}"
        )
    curve = {}
    for model, recs in records_by_model(obj).items():
        recs = sorted(recs, key=lambda r: (r.get("seed") is None, r.get("seed")))
        curve[model] = {
            "budget": budget,
            "file": f"baselines_{dataset}_local_{budget}_{dataset}.json",
            "seeds": [
                {
                    "seed": r.get("seed"),
                    "fpr": float(r["fpr"]),
                    "detect_rate_stealthy": float(r["detect_rate_stealthy"]),
                    "n_stealthy": r.get("n_stealthy"),
                    "n_normal": r.get("n_normal"),
                }
                for r in recs
            ],
            "fpr_mean": mean([float(r["fpr"]) for r in recs]),
            "det_mean": mean([float(r["detect_rate_stealthy"]) for r in recs]),
        }
    return curve


def find_bracket(points: List[dict], target: float) -> Tuple[dict, dict]:
    """The two points whose fpr_mean straddle the target, nearest on each side."""
    below = [p for p in points if p["fpr_mean"] <= target]
    above = [p for p in points if p["fpr_mean"] >= target]
    if not below:
        raise ValueError(f"no measured budget has fpr_mean <= {target}; cannot bracket")
    if not above:
        raise ValueError(f"no measured budget has fpr_mean >= {target}; would require extrapolation")
    lo = max(below, key=lambda p: p["fpr_mean"])
    hi = min(above, key=lambda p: p["fpr_mean"])
    if lo["budget"] == hi["budget"] and lo["fpr_mean"] != target:
        raise ValueError("degenerate bracket")
    return lo, hi


def interpolate(x0: float, y0: float, x1: float, y1: float, x: float) -> float:
    if x1 == x0:
        raise ZeroDivisionError("identical x anchors; cannot interpolate")
    return y0 + (x - x0) / (x1 - x0) * (y1 - y0)


def run(dataset: str, target: float, results_dir: Path) -> Dict[str, dict]:
    curves = {}
    for b in BUDGETS:
        try:
            curves[b] = build_budget = build_curve(dataset, b, results_dir)
        except FileNotFoundError:
            continue

    if not curves:
        raise FileNotFoundError(f"no budget files found for dataset {dataset!r} in {results_dir}")

    models = sorted({m for c in curves.values() for m in c})
    out = {}
    for m in models:
        points = [c[m] for c in curves.values() if m in c]
        if len(points) < 2:
            out[m] = {"error": "fewer than two budgets carry this model"}
            continue
        try:
            lo, hi = find_bracket(points, target)
        except ValueError as e:
            out[m] = {"error": str(e)}
            continue
        y = interpolate(lo["fpr_mean"], lo["det_mean"], hi["fpr_mean"], hi["det_mean"], target)
        out[m] = {
            "anchors": f"{lo['budget']} -> {hi['budget']}",
            "lower": lo,
            "upper": hi,
            "target_fpr": target,
            "interpolated": y,
            "rounded4": round(y, 4),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="ieee118")
    ap.add_argument("--target", type=float, default=0.020954)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--json", action="store_true", help="print the whole result as JSON")
    ap.add_argument("--verify", action="store_true",
                    help="exit non-zero if a published value is not reproduced at 4 dp")
    args = ap.parse_args()

    res = run(args.dataset, args.target, Path(args.results_dir))

    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        print("=" * 104)
        print(f"  dataset {args.dataset}   target false-alarm rate {args.target}")
        print("=" * 104)
        for m in sorted(res):
            r = res[m]
            print(f"\n  {m}")
            if "error" in r:
                print(f"    ERROR: {r['error']}")
                continue
            for side in ("lower", "upper"):
                a = r[side]
                print(f"    {side:<6} {a['budget']:<8} fpr_mean={a['fpr_mean']:.10f}"
                      f"  det_mean={a['det_mean']:.10f}  ({a['file']})")
                for s in a["seeds"]:
                    print(f"        seed {s['seed']}: fpr={s['fpr']!r}  det={s['detect_rate_stealthy']!r}")
            print(f"    anchors          {r['anchors']}")
            print(f"    interpolated     {r['interpolated']!r}")
            print(f"    rounded to 4 dp  {r['rounded4']!r}")

    if args.verify:
        print()
        print("=" * 104)
        print("  verification against the published body values")
        print("=" * 104)
        bad = 0
        for m, want in PUBLISHED.items():
            got = res.get(m, {}).get("rounded4")
            ok = got is not None and abs(got - want) < 5e-5
            print(f"  {m:<14} published {want:<8.4f} recomputed {got!s:<10} {'OK' if ok else 'MISMATCH'}")
            if not ok:
                bad += 1
        print()
        print(f"  {len(PUBLISHED) - bad}/{len(PUBLISHED)} reproduced")
        return 1 if bad else 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
