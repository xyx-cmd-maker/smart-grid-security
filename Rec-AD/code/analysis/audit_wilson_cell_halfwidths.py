"""Audit the 324 Wilson intervals behind the abstract's "median half-width 0.0076".

This is a read-only post-processing script. It trains nothing, evaluates nothing, and writes only inside
`code/results/audit/`. It never modifies a result JSON.

**What a cell is**, per the manuscript: "A cell is one detector on one system at one seed on one attack family".
Nine shared-protocol detectors x four systems x three seeds x three families = 324.

**Where k and n come from.** Each result record carries a per-family detection rate and that family's sample count. The
rate was produced as `detected[mask].mean()`, so `k = rate * n` is an integer up to floating-point representation. If it
is not, the cell is reported as a mismatch rather than silently rounded.

**Half-width.** Wilson score interval at 95% (`z = 1.959963984540054`, the value used by `wilson_cis.py`), then
`(upper - lower) / 2`. The manuscript claims the median of these over the 324 cells is 0.0076.

Run:
    python code/analysis/audit_wilson_cell_halfwidths.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "code" / "results"
OUT = RES / "audit"

Z = 1.959963984540054  # two-sided 95%, identical to code/wilson_cis.py

# The nine shared-protocol detectors, from the manuscript's own note that the autoencoder's
# normalised variant is a configuration rather than a tenth architecture.
NINE = [
    "TemporalResidual", "Transformer", "LSTM", "CNN", "BDD", "SVM", "RF", "Autoencoder", "GCN",
]
FAMILIES = {
    "random": ("detect_rate_random", "n_random"),
    "stealthy": ("detect_rate_stealthy", "n_stealthy"),
    "load_redist": ("detect_rate_load_redist", "n_load_redist"),
}
FILES = {
    14: "baselines_ieee14_local_fam14.json",
    57: "baselines_ieee57_local_fam57.json",
    118: "baselines_ieee118_local_fam118.json",
    300: "baselines_ieee300_local_fam300.json",
}


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval, identical in form to code/wilson_cis.py."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    problems: list[str] = []
    seen: set[tuple] = set()

    for sysbus, fname in FILES.items():
        p = RES / fname
        if not p.exists():
            problems.append(f"MISSING FILE for IEEE {sysbus}: {fname}")
            continue
        o = json.loads(p.read_text(encoding="utf-8"))
        env = o.get("environment") or {}
        for r in (o.get("records") or []):
            if not isinstance(r, dict):
                continue
            det = r.get("model")
            if det not in NINE:
                continue
            seed = r.get("seed")
            for fam, (rk, rn) in FAMILIES.items():
                rate, n = r.get(rk), r.get(rn)
                if not isinstance(rate, (int, float)) or not isinstance(n, (int, float)) or n <= 0:
                    problems.append(f"MISSING k/n: {fname} {det} seed={seed} {fam}")
                    continue
                k_exact = rate * n
                k = round(k_exact)
                if abs(k_exact - k) > 1e-6:
                    problems.append(
                        f"k NOT INTEGRAL: {fname} {det} seed={seed} {fam} rate*n={k_exact!r}")
                key = (det, sysbus, seed, fam)
                if key in seen:
                    problems.append(f"DUPLICATE cell: {key}")
                    continue
                seen.add(key)
                lo, hi = wilson(k, int(n))
                rows.append({
                    "detector": det, "system": sysbus, "seed": seed, "family": fam,
                    "k": k, "n": int(n), "rate": rate,
                    "wilson_lo": lo, "wilson_hi": hi, "half_width": (hi - lo) / 2,
                    "source_file": fname, "source_fields": f"{rk},{rn}",
                    "cuda_available": env.get("cuda_available"),
                })

    # --- integrity
    expected = len(NINE) * len(FILES) * 3 * 3
    if len(rows) != expected:
        problems.append(f"CELL COUNT {len(rows)} != expected {expected}")

    rows.sort(key=lambda r: (r["system"], r["detector"], r["seed"], r["family"]))
    hw = [r["half_width"] for r in rows if not math.isnan(r["half_width"])]

    # --- outputs
    csv_path = OUT / "wilson_324_halfwidths.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def med(xs):
        return statistics.median(xs) if xs else float("nan")

    def group(field):
        out = {}
        for key in sorted({r[field] for r in rows}):
            vals = [r["half_width"] for r in rows if r[field] == key and not math.isnan(r["half_width"])]
            out[str(key)] = {"n": len(vals), "median": med(vals)}
        return out

    summary = {
        "claim_under_audit": "324 cells with Wilson intervals of median half-width 0.0076",
        "definition": {
            "cell": "one detector on one system at one seed on one attack family",
            "detectors": NINE,
            "systems": list(FILES),
            "seeds": [0, 1, 2],
            "families": list(FAMILIES),
            "confidence_level": "95% two-sided",
            "z": Z,
            "k": "round(detect_rate_<family> * n_<family>)",
            "n": "n_<family>",
            "half_width": "(wilson_hi - wilson_lo) / 2",
        },
        "cells_built": len(rows),
        "cells_expected": expected,
        "problems": problems,
        "half_width_distribution": {
            "median": med(hw),
            "mean": statistics.fmean(hw) if hw else float("nan"),
            "min": min(hw) if hw else float("nan"),
            "max": max(hw) if hw else float("nan"),
            "q1": statistics.quantiles(hw, n=4)[0] if len(hw) > 1 else float("nan"),
            "q3": statistics.quantiles(hw, n=4)[2] if len(hw) > 1 else float("nan"),
        },
        "median_by_detector": group("detector"),
        "median_by_system": group("system"),
        "median_by_family": group("family"),
        "comparison": {
            "paper_value": 0.0076,
            "recomputed_median": med(hw),
            "abs_diff": abs(med(hw) - 0.0076) if hw else float("nan"),
            "agrees_at_4dp": (round(med(hw), 4) == 0.0076) if hw else False,
        },
        "source_files": {str(k): v for k, v in FILES.items()},
    }
    (OUT / "wilson_324_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- report
    print("=" * 104)
    print("  324-cell Wilson audit")
    print("=" * 104)
    print(f"  cells built   : {len(rows)}  (expected {expected})")
    print(f"  problems      : {len(problems)}")
    for pr in problems[:10]:
        print(f"      {pr}")
    print()
    d = summary["half_width_distribution"]
    print(f"  median        : {d['median']:.10f}")
    print(f"  mean          : {d['mean']:.10f}")
    print(f"  min / max     : {d['min']:.10f} / {d['max']:.10f}")
    print(f"  Q1 / Q3       : {d['q1']:.10f} / {d['q3']:.10f}")
    print()
    c = summary["comparison"]
    print(f"  paper         : 0.0076")
    print(f"  recomputed    : {c['recomputed_median']:.10f}")
    print(f"  abs diff      : {c['abs_diff']:.10f}")
    print(f"  agrees at 4dp : {c['agrees_at_4dp']}")
    print()
    print("  median by system:")
    for k, v in summary["median_by_system"].items():
        print(f"    IEEE {k:<5} n={v['n']:>3}  median={v['median']:.10f}")
    print("  median by family:")
    for k, v in summary["median_by_family"].items():
        print(f"    {k:<14} n={v['n']:>3}  median={v['median']:.10f}")
    print()
    print(f"  written {csv_path.relative_to(ROOT)}")
    print(f"  written {(OUT / 'wilson_324_summary.json').relative_to(ROOT)}")
    return 0 if not problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
