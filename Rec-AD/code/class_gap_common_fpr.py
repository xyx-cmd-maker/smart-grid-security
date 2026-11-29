"""Common-FPR class-gap analysis, formal entry point.

**What this computes.** The manuscript's class-gap range compares how much of its ten-percent detection rate a detector
keeps at a lower false-alarm rate. Each detector's own two budget runs sit at *different realised* false-alarm rates, so
subtracting the two ratios mixes the class effect with the interval. This script instead measures both detectors over one
common **actual** false-alarm interval:

    FPR_low  = max over closed-form curves of (that curve's smallest mean FPR)
    FPR_high = min over closed-form curves of (that curve's largest mean FPR)
    realised%(x) = 100 * rate_fpr_low / rate_fpr_high, both rates linearly interpolated at the interval endpoints
    gap = realised_closed - realised_learned

**This is not the same quantity as the older method.** `build_full_class_curve.py` divides each detector's rate at its own
*one-percent target* by its rate at its own *ten-percent target*; those two targets realise different FPRs for different
detectors. The two methods are not interchangeable and this script does not replace the old one.

**SET A** is the primary comparison: the three IEEE 118 learned detectors (Transformer, LSTM, CNN). Those are the only
gradient-trained 118 models with a complete four-budget curve.
**SET B** adds the IEEE 57 CNN capacity ladder. It is a **cross-system** sensitivity check, not a same-system comparison,
and must not be read as replacing SET A.

**Limits that this script cannot fix.** Each closed-form curve has two budget points, so the linear interpolation between
them cannot be checked against an intermediate observation. The nearest-AUROC pairing is a selection made by looking at
the results. The min-max range is descriptive, not a confidence interval.

Usage:
    python code/class_gap_common_fpr.py                    # SET A, one decimal
    python code/class_gap_common_fpr.py --set both --verify
    python code/class_gap_common_fpr.py --set B --precision 6
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "code" / "results"
OUT_DIR = RESULTS / "analysis"

ANALYSIS_VERSION = "1.0.0"
METHOD = "common-actual-FPR-interval with linear interpolation"

# --- the closed-form ladder: amplitude label -> (1% budget file, 10% budget file)
CLOSED_FILES = {
    "1.5": ("baselines_ieee118_local_fpr01_ieee118.json",
            "baselines_ieee118_local_fpr10_ieee118.json"),
    "1.2": ("baselines_ieee118_s12_local_s12tr_fpr001.json",
            "baselines_ieee118_s12_local_s12tr_fpr010.json"),
    "1.0": ("baselines_ieee118_s10_local_s10tr_fpr001.json",
            "baselines_ieee118_s10_local_s10tr_fpr010.json"),
    "0.9": ("baselines_ieee118_s09_local_s09tr_fpr001.json",
            "baselines_ieee118_s09_local_s09tr_fpr010.json"),
    "0.8": ("baselines_ieee118_s08_local_s08tr_fpr001.json",
            "baselines_ieee118_s08_local_s08tr_fpr010.json"),
    "0.7": ("baselines_ieee118_s07_local_s07tr_fpr001.json",
            "baselines_ieee118_s07_local_s07tr_fpr010.json"),
}
CLOSED_MODEL = "TemporalResidual"
CLOSED_SYSTEM = "118"

# --- learned candidates
SET_A_MODELS = ("Transformer", "LSTM", "CNN")
BUDGET_TAGS = ("01", "02", "05", "10")

SET_B_MODELS = {
    "57 CNN 1ep": ("baselines_ieee57_local_cap1ep57_fpr001.json",
                   "baselines_ieee57_local_cap1ep57_fpr010.json", "57"),
    "57 CNN 2ep": ("baselines_ieee57_local_cap2ep57_fpr001.json",
                   "baselines_ieee57_local_cap2ep57_fpr010.json", "57"),
    "57 CNN 3ep": ("baselines_ieee57_local_cap3ep57_fpr001.json",
                   "baselines_ieee57_local_cap3ep57_fpr010.json", "57"),
    "57 CNN 20ep": ("baselines_ieee57_local_fam57.json",
                    "baselines_ieee57_local_cap20ep57_fpr010.json", "57"),
}

REQUIRED_FIELDS = ("model", "seed", "fpr", "detect_rate_stealthy", "auc_stealthy")
EXPECTED_SEEDS = 3
# The Phase 3.5 baselines are recorded to six decimal places, so comparison happens at that
# granularity. A tighter tolerance would fail on the baselines' own rounding, not on a
# computational difference -- which is precisely the precision point Phase 3.5 raised.
TOL = 1e-6
EXPECTED_DECIMALS = 6

# --- Phase 3.5 independent-rebuild baselines. Verification only; never a data source.
EXPECTED = {
    "A": {"fpr_low": 0.02331002331002328, "fpr_high": 0.08827463218903249,
          "gaps": {"1.5": 25.413017, "1.2": 22.470644, "1.0": 11.122373,
                   "0.9": 1.462495, "0.8": 26.065077, "0.7": 17.420839},
          "pairs": {"1.5": "Transformer", "1.2": "Transformer", "1.0": "Transformer",
                    "0.9": "Transformer", "0.8": "CNN", "0.7": "LSTM"}},
    "B": {"fpr_low": 0.02331002331002328, "fpr_high": 0.08827463218903249,
          "gaps": {"1.5": 5.793292, "1.2": 24.503145, "1.0": 20.065260,
                   "0.9": 1.462495, "0.8": 26.956673, "0.7": 17.420839},
          "pairs": {"1.5": "57 CNN 20ep", "1.2": "57 CNN 3ep", "1.0": "57 CNN 2ep",
                    "0.9": "Transformer", "0.8": "57 CNN 1ep", "0.7": "LSTM"}},
}


# --------------------------------------------------------------------------- 1. load
def load_input_records(fname: str) -> list[dict]:
    """Read one result JSON and return its record dicts."""
    path = RESULTS / fname
    if not path.exists():
        raise FileNotFoundError(f"required input missing: {path}")
    blob = json.loads(path.read_text(encoding="utf-8"))
    recs = blob.get("records")
    if not isinstance(recs, list):
        raise ValueError(f"{fname}: no 'records' list")
    return [r for r in recs if isinstance(r, dict)]


# --------------------------------------------------------------------------- 2. validate
def validate_input_records(fname: str, recs: list[dict], model: str | None = None) -> list[dict]:
    """Check the records needed for one anchor. Raises rather than skipping."""
    sel = [r for r in recs if model is None or str(r.get("model")) == model]
    if not sel:
        raise ValueError(f"{fname}: no record for model={model!r}")
    for r in sel:
        for f in REQUIRED_FIELDS:
            if f not in r:
                raise ValueError(f"{fname}: record missing field {f!r}")
        for f in ("fpr", "detect_rate_stealthy", "auc_stealthy"):
            v = r[f]
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError(f"{fname}: {f} not numeric: {v!r}")
            if math.isnan(v) or math.isinf(v):
                raise ValueError(f"{fname}: {f} is {v!r}")
            if f != "auc_stealthy" and not (0.0 <= v <= 1.0):
                raise ValueError(f"{fname}: {f} out of [0,1]: {v!r}")
        if r["fpr"] < 0:
            raise ValueError(f"{fname}: negative fpr {r['fpr']!r}")
    seeds = sorted({r["seed"] for r in sel})
    if len(seeds) != EXPECTED_SEEDS:
        raise ValueError(f"{fname}: expected {EXPECTED_SEEDS} seeds, found {len(seeds)}: {seeds}")
    return sel


# --------------------------------------------------------------------------- 3. aggregate
def aggregate_seed_metrics(records_by_file: dict[str, list[dict]], model: str | None) -> list[dict]:
    """Three-seed mean of (fpr, rate, auc) per budget file, sorted by mean FPR."""
    anchors = []
    for fname, recs in records_by_file.items():
        sel = validate_input_records(fname, recs, model)
        anchors.append({
            "file": fname,
            "model": model or "mixed",
            "n_seeds": len(sel),
            "seeds": sorted({r["seed"] for r in sel}),
            "fpr": statistics.fmean(float(r["fpr"]) for r in sel),
            "rate": statistics.fmean(float(r["detect_rate_stealthy"]) for r in sel),
            "auc": statistics.fmean(float(r["auc_stealthy"]) for r in sel),
        })
    anchors.sort(key=lambda a: a["fpr"])
    fps = [a["fpr"] for a in anchors]
    if len(set(fps)) != len(fps):
        raise ValueError(f"duplicate mean FPR among anchors: {fps}")
    return anchors


# --------------------------------------------------------------------------- 4. closed-form curves
def build_closed_form_curves() -> dict[str, list[dict]]:
    """Six curves, each two budget points, one per injection amplitude."""
    curves = {}
    for amp, (f1, f10) in CLOSED_FILES.items():
        recs = {f1: load_input_records(f1), f10: load_input_records(f10)}
        curves[amp] = aggregate_seed_metrics(recs, CLOSED_MODEL)
    return curves


# --------------------------------------------------------------------------- 5. common interval
def compute_common_fpr_interval(curves: dict[str, list[dict]]) -> dict:
    """[max of per-curve minima, min of per-curve maxima] over the closed-form curves."""
    mins = {amp: anc[0]["fpr"] for amp, anc in curves.items()}
    maxs = {amp: anc[-1]["fpr"] for amp, anc in curves.items()}
    low_amp = max(mins, key=lambda k: mins[k])
    high_amp = min(maxs, key=lambda k: maxs[k])
    return {
        "fpr_low": mins[low_amp],
        "fpr_high": maxs[high_amp],
        "lower_set_by": low_amp,
        "upper_set_by": high_amp,
        "per_curve_min": mins,
        "per_curve_max": maxs,
        "definition": ("FPR_low = max_i min(FPR_i); FPR_high = min_i max(FPR_i), "
                       "over the six closed-form curves only"),
    }


# --------------------------------------------------------------------------- 6. coverage
def check_curve_coverage(anc: list[dict], lo: float, hi: float) -> dict:
    """Does this curve span the interval? No extrapolation is performed."""
    return {"covers": anc[0]["fpr"] <= lo and anc[-1]["fpr"] >= hi,
            "min_fpr": anc[0]["fpr"], "max_fpr": anc[-1]["fpr"]}


# --------------------------------------------------------------------------- 7. candidates
def build_learned_detector_candidates() -> dict[str, dict]:
    """The three IEEE 118 learned detectors, each with its four-budget curve."""
    out = {}
    for m in SET_A_MODELS:
        files = [f"baselines_ieee118_local_fpr{t}_ieee118.json" for t in BUDGET_TAGS]
        out[m] = {"system": CLOSED_SYSTEM,
                  "anchors": aggregate_seed_metrics({f: load_input_records(f) for f in files}, m)}
    return out


def build_set_b_candidates() -> dict[str, dict]:
    """SET A plus the four IEEE 57 CNN capacity points. Cross-system."""
    out = {k: {"system": v["system"], "anchors": v["anchors"],
               "set_b_only": False} for k, v in build_learned_detector_candidates().items()}
    for name, (f1, f10, sysbus) in SET_B_MODELS.items():
        out[name] = {"system": sysbus,
                     "anchors": aggregate_seed_metrics(
                         {f1: load_input_records(f1), f10: load_input_records(f10)}, "CNN"),
                     "set_b_only": True}
    return out


# --------------------------------------------------------------------------- 8. pairing
def select_nearest_auroc_candidate(closed_auc: float, candidates: dict[str, dict],
                                   lo: float, hi: float) -> dict:
    """Nearest mean AUROC among candidates that span the interval. Full table, not just the winner."""
    table = []
    for name, c in candidates.items():
        cov = check_curve_coverage(c["anchors"], lo, hi)
        mean_auc = statistics.fmean(a["auc"] for a in c["anchors"])
        table.append({"candidate": name, "system": c["system"],
                      "mean_auc": mean_auc, "abs_distance": abs(mean_auc - closed_auc),
                      "covers_interval": cov["covers"]})
    viable = [t for t in table if t["covers_interval"]]
    if not viable:
        raise ValueError("no candidate covers the common interval")
    viable.sort(key=lambda t: t["abs_distance"])
    if len(viable) > 1 and abs(viable[0]["abs_distance"] - viable[1]["abs_distance"]) < 1e-12:
        raise ValueError(f"tie between {viable[0]['candidate']} and {viable[1]['candidate']}")
    winner = viable[0]
    return {"selected": winner["candidate"], "system": winner["system"],
            "mean_auc": winner["mean_auc"], "abs_distance": winner["abs_distance"],
            "table": table}


# --------------------------------------------------------------------------- 9. interpolation
def interpolate_detection_rate(anchors: list[dict], x: float) -> tuple[float, dict]:
    """Linear interpolation in mean actual FPR. Raises instead of extrapolating."""
    for i in range(len(anchors) - 1):
        a, b = anchors[i], anchors[i + 1]
        if a["fpr"] <= x <= b["fpr"]:
            if b["fpr"] == a["fpr"]:
                return b["rate"], {"left": a, "right": b, "weight": 1.0}
            w = (x - a["fpr"]) / (b["fpr"] - a["fpr"])
            return a["rate"] + w * (b["rate"] - a["rate"]), {"left": a, "right": b, "weight": w}
    raise ValueError(f"cannot interpolate at FPR {x!r}: outside every bracket (no extrapolation)")


# --------------------------------------------------------------------------- 10. gap
def compute_class_gap(closed_anchors: list[dict], learned_anchors: list[dict],
                      lo: float, hi: float) -> dict:
    """realised% = 100 * rate(lo)/rate(hi); gap = realised_closed - realised_learned."""
    c_lo, c_lo_br = interpolate_detection_rate(closed_anchors, lo)
    c_hi, c_hi_br = interpolate_detection_rate(closed_anchors, hi)
    l_lo, l_lo_br = interpolate_detection_rate(learned_anchors, lo)
    l_hi, l_hi_br = interpolate_detection_rate(learned_anchors, hi)
    if c_hi == 0 or l_hi == 0:
        raise ValueError("zero rate at the upper interval endpoint")
    r_c = 100.0 * c_lo / c_hi
    r_l = 100.0 * l_lo / l_hi
    return {"closed_rate_low": c_lo, "closed_rate_high": c_hi, "closed_realised": r_c,
            "learned_rate_low": l_lo, "learned_rate_high": l_hi, "learned_realised": r_l,
            "gap": r_c - r_l,
            "anchors": {"closed_low": c_lo_br, "closed_high": c_hi_br,
                        "learned_low": l_lo_br, "learned_high": l_hi_br}}


# --------------------------------------------------------------------------- 11/12. set builders
def _build(curves, candidates, interval, label):
    rows = []
    for amp in sorted(curves, key=lambda a: float(a), reverse=True):
        anc = curves[amp]
        closed_auc = statistics.fmean(a["auc"] for a in anc)
        pair = select_nearest_auroc_candidate(closed_auc, candidates,
                                              interval["fpr_low"], interval["fpr_high"])
        res = compute_class_gap(anc, candidates[pair["selected"]]["anchors"],
                                interval["fpr_low"], interval["fpr_high"])
        rows.append({
            "set": label, "amplitude": amp, "closed_auc": closed_auc,
            "selected_candidate": pair["selected"], "selected_system": pair["system"],
            "selected_auc": pair["mean_auc"], "auc_distance": pair["abs_distance"],
            "candidate_table": pair["table"],
            "closed_realised": res["closed_realised"],
            "learned_realised": res["learned_realised"],
            "gap": res["gap"],
            **{f"anchor_{k}": v for k, v in res["anchors"].items()},
        })
    gaps = [r["gap"] for r in rows]
    return {"set": label, "rows": rows,
            "min_gap": min(gaps), "max_gap": max(gaps),
            "all_positive": all(g > 0 for g in gaps)}


def build_set_a_results(curves, interval):
    return _build(curves, build_learned_detector_candidates(), interval, "A")


def build_set_b_results(curves, interval):
    """SET B reuses the SET A primary interval. It does not redefine it."""
    return _build(curves, build_set_b_candidates(), interval, "B")


# --------------------------------------------------------------------------- 13. outputs
def write_reproducibility_outputs(payload: dict) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jp = OUT_DIR / "common_fpr_class_gap_results.json"
    cp = OUT_DIR / "common_fpr_class_gap_results.csv"
    jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["set", "amplitude", "selected_candidate", "selected_system",
              "closed_auc", "selected_auc", "auc_distance",
              "closed_realised", "learned_realised", "gap"]
    with cp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for res in payload["results"]:
            for r in res["rows"]:
                w.writerow({k: r[k] for k in fields})
    return jp, cp


# --------------------------------------------------------------------------- 14. verify
def verify_expected_results(results: list[dict], interval: dict) -> list[str]:
    """Compare against the Phase 3.5 baselines. Preloaded expectations are never a data source."""
    problems = []
    for res in results:
        exp = EXPECTED[res["set"]]
        if abs(interval["fpr_low"] - exp["fpr_low"]) > TOL:
            problems.append(f"{res['set']}: fpr_low {interval['fpr_low']!r} != {exp['fpr_low']!r}")
        if abs(interval["fpr_high"] - exp["fpr_high"]) > TOL:
            problems.append(f"{res['set']}: fpr_high {interval['fpr_high']!r} != {exp['fpr_high']!r}")
        for r in res["rows"]:
            amp = r["amplitude"]
            if abs(r["gap"] - exp["gaps"][amp]) > TOL:
                problems.append(f"{res['set']} amp {amp}: gap {r['gap']!r} != {exp['gaps'][amp]!r}")
            if r["selected_candidate"] != exp["pairs"][amp]:
                problems.append(f"{res['set']} amp {amp}: paired {r['selected_candidate']!r} "
                                f"!= {exp['pairs'][amp]!r}")
    return problems


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="which", choices=("A", "B", "both"), default="A")
    ap.add_argument("--output", default=None, help="override JSON output path")
    ap.add_argument("--precision", type=int, default=1)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    print("=" * 100)
    print("  common-FPR class-gap analysis")
    print("=" * 100)
    print(f"  method   : {METHOD}")
    print(f"  version  : {ANALYSIS_VERSION}")

    curves = build_closed_form_curves()
    interval = compute_common_fpr_interval(curves)
    print(f"\n  common FPR interval: {interval['fpr_low']!r} .. {interval['fpr_high']!r}"
          f"  ({interval['fpr_low']*100:.6f}% .. {interval['fpr_high']*100:.6f}%)")
    print(f"  lower set by amplitude {interval['lower_set_by']}, "
          f"upper by amplitude {interval['upper_set_by']}")

    print(f"\n  {'amp':>5}{'min FPR':>13}{'max FPR':>13}")
    for amp in sorted(curves, key=lambda a: float(a), reverse=True):
        print(f"  {amp:>5}{interval['per_curve_min'][amp]*100:>12.6f}%"
              f"{interval['per_curve_max'][amp]*100:>12.6f}%")

    results = []
    if args.which in ("A", "both"):
        results.append(build_set_a_results(curves, interval))
    if args.which in ("B", "both"):
        results.append(build_set_b_results(curves, interval))

    for res in results:
        print()
        print("=" * 100)
        title = "SET A · three IEEE 118 learned detectors (primary)" if res["set"] == "A" else \
                "SET B · + IEEE 57 CNN capacity ladder (cross-system sensitivity)"
        print(f"  {title}")
        print("=" * 100)
        print(f"  {'amp':>5}{'closed AUC':>12}{'selected':>16}{'sys':>5}{'|dAUC|':>9}"
              f"{'closed r':>11}{'learned r':>11}{'gap':>12}{'gap@1dp':>9}")
        for r in res["rows"]:
            print(f"  {r['amplitude']:>5}{r['closed_auc']:>12.6f}{r['selected_candidate']:>16}"
                  f"{r['selected_system']:>5}{r['auc_distance']:>9.4f}"
                  f"{r['closed_realised']:>11.6f}{r['learned_realised']:>11.6f}"
                  f"{r['gap']:>12.6f}{r['gap']:>9.1f}")
        print(f"\n  range: {res['min_gap']:.6f} .. {res['max_gap']:.6f}")
        print(f"  displayed: {res['min_gap']:.{args.precision}f} .. {res['max_gap']:.{args.precision}f}")
        print(f"  all gaps positive: {res['all_positive']}")

    payload = {"analysis_version": ANALYSIS_VERSION, "method": METHOD,
               "interval": interval,
               "candidate_sets": {"A": list(SET_A_MODELS),
                                  "B": list(SET_A_MODELS) + list(SET_B_MODELS)},
               "seed_aggregation": "arithmetic mean over the three seeds, per budget, before interpolation",
               "interpolation": "linear in mean actual FPR; no extrapolation",
               "gap_definition": "gap = 100*(rate_low/rate_high)_closed - 100*(rate_low/rate_high)_learned",
               "results": results}
    jp, cp = write_reproducibility_outputs(payload)
    print(f"\n  written {jp.relative_to(ROOT)}")
    print(f"  written {cp.relative_to(ROOT)}")

    if args.verify:
        print()
        print("=" * 100)
        print(f"  verification against Phase 3.5 baselines (abs tol {TOL:g})")
        print("=" * 100)
        problems = verify_expected_results(results, interval)
        if problems:
            for p in problems:
                print(f"  FAIL {p}")
            return 1
        print(f"  {len(results)} set(s), "
              f"{sum(len(r['rows']) for r in results)} gaps: all match")
        print("  VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
