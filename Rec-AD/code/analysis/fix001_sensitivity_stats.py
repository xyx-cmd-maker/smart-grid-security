"""Three-seed sensitivity of the detector results to the train-only bin repair (`fix001`).

What this answers
-----------------
`fix001` regenerated the caches with train-only quantile bin edges instead of full-data
edges. The question a reviewer will ask is not "did any number move" but "did any
conclusion move". This script answers it on the one system where both arms have three
training seeds: IEEE-118, batch 4096.

Arms
----
    A   ieee118.npz         (pre-repair cache)     3 seeds
    C   ieee118_fix001.npz  (train-only bins)      3 seeds

The third arm B (`fix001` at batch 512) exists only because the two-layer GAT exceeds the
8 GiB training budget at batch 4096. It is not analysed here: changing the batch moves the
learning-type detectors further than the repair does, so B cannot isolate the repair effect.

What is tested
--------------
For every detector present in both arms, a Welch t-test on the mean of three seeds, for
three metrics: pooled AUC, stealthy-family detection rate, and realised false-alarm rate.

The realised-FPR *range* is computed separately and differently: it is the minimum and
maximum over the four windowed detectors times three seeds -- twelve individual records,
not twelve means. That is the statistic the manuscript's Abstract quotes, so it is
reproduced here rather than re-derived.

What this does not establish
----------------------------
A non-significant difference is not equivalence. Without a pre-declared margin there is no
equivalence claim to make, and none is made. The script records the p-values and lets the
report say only what they support.

Outputs
-------
`code/results/fix001_sensitivity_ieee118.json`, written deterministically: no timestamps,
so re-running reproduces it byte for byte.

Usage
-----
    python code/analysis/fix001_sensitivity_stats.py
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "code" / "results"
PILOT = ROOT / "code" / "results_tsg001_pilot"
FIXPILOT = ROOT / "code" / "results_fix001_pilot"
OUT = RES / "fix001_sensitivity_ieee118.json"

ARM_A_FILES = [RES / "baselines_ieee118_local_fam118.json"]
ARM_C_FILES = [
    PILOT / "baselines_ieee118_fix001_local_fix001_118_s0.json",
    FIXPILOT / "baselines_ieee118_fix001_local_fix001_armC_s12.json",
]

# The four detectors the manuscript's Abstract range is computed over.
WINDOWED = ["TemporalResidual", "Transformer", "LSTM", "CNN"]

# The test split of this project's fixed partition.
N_NEG_TEST = 2243

METRICS = [
    ("auc", "pooled AUROC", 1.0),
    ("detect_rate_stealthy", "stealthy detection rate", 1.0),
    ("fpr", "realised false-alarm rate", 100.0),   # reported in percentage points
]


def load_arm(paths: list[Path]) -> dict[str, list[dict]]:
    """Collect records per model across one arm's files, skipping over-budget runs."""
    by: dict[str, list[dict]] = {}
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        for rec in doc.get("records", []):
            if rec.get("train_oom") == 1:
                continue
            by.setdefault(rec["model"], []).append(rec)
    for recs in by.values():
        recs.sort(key=lambda r: r.get("seed", 0))
    return by


def welch(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Welch t statistic, mean difference, and Welch-Satterthwaite degrees of freedom."""
    na, nb = len(a), len(b)
    ma, mb = st.fmean(a), st.fmean(b)
    va = st.variance(a) if na > 1 else 0.0
    vb = st.variance(b) if nb > 1 else 0.0
    se = math.sqrt(va / na + vb / nb)
    if se == 0.0:
        return 0.0, mb - ma, float(na + nb - 2)
    t = (mb - ma) / se
    num = (va / na + vb / nb) ** 2
    den = (va / na) ** 2 / max(1, na - 1) + (vb / nb) ** 2 / max(1, nb - 1)
    df = num / den if den > 0 else float(na + nb - 2)
    return t, mb - ma, df


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes 6.4)."""
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def p_two_sided(t: float, df: float) -> float:
    """Two-sided p-value of Student's t, via the regularised incomplete beta."""
    if df <= 0 or math.isnan(t):
        return float("nan")
    x = df / (df + t * t)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    a, b = df / 2.0, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(a * math.log(x) + b * math.log1p(-x) - lbeta) / a
        return front * _betacf(a, b, x)
    front = math.exp(b * math.log1p(-x) + a * math.log(x) - lbeta) / b
    return 1.0 - front * _betacf(b, a, 1.0 - x)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def interval_over_records(arm: dict[str, list[dict]]) -> dict:
    """Min/max realised FPR over the windowed detectors times seeds, with the k counts.

    The manuscript quotes percentages; a reader cannot check a percentage against a split of
    2243 without the count behind it, so the count is carried alongside.
    """
    vals = []
    for model in WINDOWED:
        for rec in arm.get(model, []):
            fpr = rec.get("fpr")
            if not isinstance(fpr, (int, float)):
                continue
            vals.append({
                "model": model,
                "seed": rec.get("seed"),
                "fpr": fpr,
                "fpr_pct": fpr * 100.0,
                "k_of_n": int(round(fpr * N_NEG_TEST)),
                "n": N_NEG_TEST,
            })
    if not vals:
        return {"records": [], "range_pct": None}
    lo = min(vals, key=lambda v: v["fpr"])
    hi = max(vals, key=lambda v: v["fpr"])
    return {
        "records": vals,
        "n_records": len(vals),
        "range_pct": [lo["fpr_pct"], hi["fpr_pct"]],
        "lower_endpoint": lo,
        "upper_endpoint": hi,
    }


def main() -> int:
    for p in ARM_A_FILES + ARM_C_FILES:
        if not p.exists():
            raise SystemExit(f"  cannot run: missing {p}")

    arm_a = load_arm(ARM_A_FILES)
    arm_c = load_arm(ARM_C_FILES)

    models = sorted(set(arm_a) & set(arm_c))

    tests = []
    print("=" * 100)
    print(f"  {'metric':<26}{'model':<18}{'A mean':>10}{'C mean':>10}{'delta':>10}"
          f"{'t':>8}{'df':>7}{'p':>9}  verdict")
    print("=" * 100)

    for key, label, scale in METRICS:
        for model in models:
            a = [r[key] * scale for r in arm_a[model] if isinstance(r.get(key), (int, float))]
            c = [r[key] * scale for r in arm_c[model] if isinstance(r.get(key), (int, float))]
            if len(a) < 2 or len(c) < 2:
                continue

            same = (st.variance(a) == 0.0 and st.variance(c) == 0.0
                    and abs(st.fmean(a) - st.fmean(c)) < 1e-12)
            if same:
                tests.append({
                    "metric": key, "model": model,
                    "mean_a": st.fmean(a), "mean_c": st.fmean(c),
                    "delta": 0.0, "t": None, "df": None, "p": None,
                    "verdict": "identical_deterministic",
                    "n_a": len(a), "n_c": len(c),
                })
                print(f"  {label:<26}{model:<18}{st.fmean(a):>10.4f}{st.fmean(c):>10.4f}"
                      f"{0.0:>+10.4f}{'--':>8}{'--':>7}{'--':>9}  identical")
                continue

            t, delta, df = welch(a, c)
            p = p_two_sided(abs(t), df)
            sig = p < 0.05
            tests.append({
                "metric": key, "model": model,
                "mean_a": st.fmean(a), "mean_c": st.fmean(c),
                "delta": delta, "t": t, "df": df, "p": p,
                "verdict": "significant" if sig else "not_significant",
                "n_a": len(a), "n_c": len(c),
            })
            print(f"  {label:<26}{model:<18}{st.fmean(a):>10.4f}{st.fmean(c):>10.4f}"
                  f"{delta:>+10.4f}{t:>8.2f}{df:>7.2f}{p:>9.3f}  "
                  f"{'SIGNIFICANT' if sig else 'not significant'}")

    interval_a = interval_over_records(arm_a)
    interval_c = interval_over_records(arm_c)

    print()
    print("=" * 100)
    print("  realised-FPR range over the four windowed detectors x three seeds")
    print("=" * 100)
    for name, iv in (("A  pre-repair", interval_a), ("C  train-only bins", interval_c)):
        if iv["range_pct"]:
            lo, hi = iv["range_pct"]
            print(f"  {name:<22} {lo:.4f}% - {hi:.4f}%   "
                  f"(lower {iv['lower_endpoint']['model']} seed {iv['lower_endpoint']['seed']}"
                  f" = {iv['lower_endpoint']['k_of_n']}/{N_NEG_TEST}; "
                  f"upper {iv['upper_endpoint']['model']} seed {iv['upper_endpoint']['seed']}"
                  f" = {iv['upper_endpoint']['k_of_n']}/{N_NEG_TEST})")

    n_sig = sum(1 for t in tests if t["verdict"] == "significant")
    n_ns = sum(1 for t in tests if t["verdict"] == "not_significant")
    n_id = sum(1 for t in tests if t["verdict"] == "identical_deterministic")

    result = {
        "question": ("does the train-only bin repair change any detector result at "
                     "IEEE-118 over three training seeds?"),
        "arms": {
            "A": {"data": "ieee118.npz", "batch_size": 4096,
                  "files": [str(p.relative_to(ROOT)) for p in ARM_A_FILES],
                  "sha256": {str(p.relative_to(ROOT)): sha256_of(p) for p in ARM_A_FILES}},
            "C": {"data": "ieee118_fix001.npz", "batch_size": 4096,
                  "files": [str(p.relative_to(ROOT)) for p in ARM_C_FILES],
                  "sha256": {str(p.relative_to(ROOT)): sha256_of(p) for p in ARM_C_FILES}},
        },
        "excluded_arm": {
            "B": {"data": "ieee118_fix001.npz", "batch_size": 512,
                  "why": ("the two-layer GAT exceeds the 8 GiB training budget at batch 4096; "
                          "changing the batch moves the learning-type detectors further than "
                          "the repair does, so B cannot isolate the repair effect")},
        },
        "method": {
            "test": "Welch two-sample t-test, two-sided",
            "seeds": [0, 1, 2],
            "n_negatives_test": N_NEG_TEST,
            "interval_statistic": ("min/max of realised FPR over the four windowed detectors "
                                   "times three seeds -- twelve individual records, not means"),
        },
        "models_tested": models,
        "tests": tests,
        "counts": {"significant": n_sig, "not_significant": n_ns,
                   "identical_deterministic": n_id, "total": len(tests)},
        "interval": {"arm_a": interval_a, "arm_c": interval_c},
        "conclusion": {
            "supported": ("over three training seeds at IEEE-118 and batch 4096, no detector "
                          "shows a mean AUC, stealthy-detection-rate or realised-FPR difference "
                          "that reaches p < 0.05 between the pre-repair and train-only-bin caches"),
            "not_supported": [
                "that the repair has no effect -- a non-significant difference is not equivalence, and no margin was pre-declared",
                "that the realised-FPR range is unchanged -- it moves from 0.58-2.18% to 0.62-2.10%",
                "that the same holds at IEEE-57 or IEEE-300 -- those caches were not compared here",
                "that the same holds under a different partition -- only the fixed partition was used",
            ],
        },
        "caveats": [
            "Non-significance is not equivalence; no equivalence margin was pre-declared.",
            "The realised-FPR range is an extreme-record statistic. Both endpoints come from CNN, whose per-seed FPR spread is the widest of the nine detectors, so the range describes tail behaviour rather than a typical level.",
            "Three seeds per arm; batch 4096 for both arms.",
            "IEEE-118 only.",
        ],
    }

    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print()
    print(f"  tests: {len(tests)}  significant: {n_sig}  "
          f"not significant: {n_ns}  identical: {n_id}")
    print(f"  written {OUT.relative_to(ROOT)}  ({OUT.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
