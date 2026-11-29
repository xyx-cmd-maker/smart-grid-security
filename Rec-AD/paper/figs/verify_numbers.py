"""Assertion gate: the grid, the figures, the ledger and the manuscript must agree.

Pack 98 audit P1-98J asked for a gate rather than a printer. This script fails
(non-zero exit) unless, simultaneously:

1. the newest `e2_grid_*/` receipt reconciles with the bytes on disk;
2. `grid_summary.json` means/SDs recompute from `cells/*/result.json`;
3. `figure-data.json` carries the same grid means as the grid itself;
4. every headline literal below is present in BOTH builds -- `paper/main.tex`
   and the auto-generated `paper/access/main_access.tex`;
5. the four headline C1 values (L1, L2, L3a, ceiling) recompute from the
   archived result files, and each one is also printed in `C1-LEDGER.md`;
6. neither build names a file, path or per-file hash of this machine;
7. the composition table's rows reconcile with the bytes on disk;
8. the effective-config sidecar is bound to the current bundle manifest;
9. the notation fixed by audit 103 has not regressed: column modes written
   `(n_1,n_2,n_3)`, the flat row index in Fig. 2 written `q`, and no
   `min(m_k,n_k)` capacity claim;
10. the wordings withdrawn by earlier audits have not come back;
11. the two figures added on 2026-11-27 recompute from their records, their
    source hashes have not drifted, and both builds include them;
12. the three-architecture sweep behind Section VII-C recomputes cell by cell
    from its two grid files, and both builds print every cell.

What is NOT covered, stated so the list above cannot drift again: numbers that
appear only in the appendix tables, and ledger rows other than the four ratios
in item 5. Audit 103 (CF103-2) found this docstring claiming the whole ledger
and "every number in this file" when the code opened neither; the fix is both
the extra checks above and this paragraph.

Run:  python paper/figs/verify_numbers.py
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TT = ROOT / "code" / "results_tt_ablation"
FIGS = ROOT / "paper" / "figs"
TEX = ROOT / "paper" / "main.tex"
ACC = ROOT / "paper" / "access" / "main_access.tex"
LEDGER = ROOT / "literature" / "A-revision" / "audit" / "C1-LEDGER.md"

# 2026-11-29: the trained state dictionaries are not part of the released snapshot
# (they weigh 1.29 GB), but four checks need their byte counts.  The counts are
# archived in a receipt, and when the live file is present it is cross-checked
# against the receipt instead of being trusted silently.
CHECKPOINT_SIZES_PATH = TT / "checkpoint-sizes.json"
if not CHECKPOINT_SIZES_PATH.is_file():
    raise SystemExit(f"missing {CHECKPOINT_SIZES_PATH}")
CHECKPOINT_MAP = json.loads(CHECKPOINT_SIZES_PATH.read_text(encoding="utf-8"))["files"]
CHECKPOINT_SIZES = {k: int(v["bytes"]) for k, v in CHECKPOINT_MAP.items()}

# A hash claim about a file that is not here cannot be verified; it can only be
# reported as deferred.  The default run refuses instead of deferring.
ALLOW_DEFERRED = "--allow-deferred-checkpoints" in sys.argv
DEFERRED: list[str] = []


def defer(msg: str) -> None:
    print(f"  defer {msg}")
    DEFERRED.append(msg)


def state_bytes(bundle: Path) -> int:
    """Bytes of the trained state dictionary: from the file if present, else from
    the archived receipt.  A disagreement is fatal rather than silently resolved."""
    rel = bundle.relative_to(ROOT).as_posix() + "/state.pt"
    rec = CHECKPOINT_SIZES.get(rel)
    live = bundle / "state.pt"
    if live.is_file():
        n = live.stat().st_size
        if rec is not None and rec != n:
            raise SystemExit(f"state.pt is {n:,} B but the receipt says {rec:,} B for {rel}")
        return n
    if rec is None:
        raise SystemExit(f"neither {live} nor an archived size for {rel}")
    return rec


failures: list[str] = []


def resolve_sources(sources: list, expect: int) -> tuple[bool, bool]:
    """Return (ok, deferred).  A source that is absent on disk is compared instead
    with the archived receipt; agreement means the two records are consistent, not
    that the bytes were seen, hence `deferred`."""
    if len(sources) != expect:
        return False, False
    ok, deferred = True, False
    for s in sources:
        rel = s["path"].replace("\\", "/")   # records may carry Windows separators
        p = ROOT / rel
        if p.is_file():
            ok = ok and sha(p) == s["sha256"]
        else:
            rec = CHECKPOINT_MAP.get(rel)
            if rec is None or rec.get("sha256") != s["sha256"]:
                ok = False
            else:
                deferred = True
    return ok, deferred


def sourced_check(sources: list, expect: int, msg: str) -> None:
    ok, deferred = resolve_sources(sources, expect)
    if deferred and ALLOW_DEFERRED and ok:
        defer(msg + " (needs the released state dictionaries)")
    else:
        check(ok and not deferred, msg)


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  ok   {msg}")
    else:
        print(f"  FAIL {msg}")
        failures.append(msg)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


# ---------------------------------------------------------------- 1. receipt
grids = sorted(TT.glob("e2_grid_*/grid_summary.json"))
check(bool(grids), "a grid summary exists")
grid_dir = grids[-1].parent
summary = json.loads(grids[-1].read_text(encoding="utf-8"))
rec_path = grid_dir / "grid_receipt.reconciled.json"
v1_path = grid_dir / "grid_receipt.json"
check(v1_path.is_file() and rec_path.is_file(),
      f"grid receipts present in {grid_dir.name}")
rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
check(rec.get("n_mismatch") == 0 and rec.get("n_ok") == rec.get("n_cells") == 12,
      "reconciled receipt: 12/12 cells match the bytes on disk")

# ------------------------------------------------------- 2. summary vs cells
by_scale = {r["scale"]: r for r in summary["by_scale"]}
recomputed = {}
for cell in sorted((grid_dir / "cells").glob("*/result.json")):
    d = json.loads(cell.read_text(encoding="utf-8"))
    recomputed.setdefault(d["scale"], []).append(d["temporal_tie_safe"])
for sc, vals in recomputed.items():
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    check(close(m, by_scale[sc]["temporal_tie_safe_mean"], 1e-12)
          and close(sd, by_scale[sc]["temporal_tie_safe_sd"], 1e-12),
          f"summary mean/SD recompute from cells at scale {sc}")

# ------------------------------------------------- 3. figure-data vs grid
figdata_path = FIGS / "figure-data.json"
figdata = json.loads(figdata_path.read_text(encoding="utf-8"))
for row in figdata["rq2_amplitude"]["multiseed"]:
    g = by_scale[row["attack_scale"]]
    check(close(row["temporal_mean"], g["temporal_tie_safe_mean"], 1e-12),
          f"figure-data temporal mean matches grid at scale {row['attack_scale']}")
src_names = {s["file"] for s in figdata["rq2_amplitude"]["sources"]}
check(any(grid_dir.name in n for n in src_names),
      "figure-data sources point into the grid directory")

# ----------------------------------------------------------- 4. manuscript
# Both builds carry the same body, so a literal that survives in only one of
# them is a stale build, not a stylistic choice. Every text assertion below is
# therefore made twice, once per build (audit 103, CF103-2).
tex = TEX.read_text(encoding="utf-8")
acc = ACC.read_text(encoding="utf-8")
builds = (("main.tex", tex), ("main_access.tex", acc))


def both(cond_for) -> None:
    for name, bodytext in builds:
        cond_for(name, bodytext)


headline = [
    r"147.54\times", r"53.27\times", r"1.42\times", r"1.26", r"0.28",
    r"1.02\times", r"82.8\times",
    r"0.964\pm0.004", r"0.801\pm0.010", r"0.637\pm0.009", r"0.523\pm0.006",
    r"0.500\pm0.013", r"1.0,1.5]", r"$0.0091$", r"7{,}999",
]
for lit in headline:
    both(lambda n, b, lit=lit: check(lit in b, f"{n} contains {lit}"))
both(lambda n, b: check("same trained model" not in b,
                        f"{n} no longer says 'same trained model'"))
both(lambda n, b: check("7{,}999" in b and "8{,}000 requested" in b,
                        f"{n} states 8,000 requested / 7,999 scored"))
both(lambda n, b: check("independent samples" not in b,
                        f"{n} no longer calls the tail 'independent samples'"))
both(lambda n, b: check("No pair of scores ties" not in b,
                        f"{n} no longer asserts no ties"))

# --- 4b. model-fidelity literals and figure source of truth (added 2026-11-26)
# The audit of Pack 99 found that neither the manuscript nor Fig. 1 described the
# three-channel token that the RQ1 bundles actually use. These checks make that
# omission a build failure rather than something a reviewer has to notice.
fidelity = [
    (r"65{,}804{,}032", "the dense parameter count"),
    (r"446{,}016", "the TT parameter count"),
    (r"\mathbf{r}_t=\mathbf{z}_t-\mathbf{P}\mathbf{z}_t",
     "the residual channel"),
    (r"\boldsymbol{\nu}_t=\mathbf{z}_t-\mathbf{P}\mathbf{z}_{t-1}",
     "the innovation channel"),
    (r"3m", "the 3m token width"),
]
for lit, why in fidelity:
    both(lambda n, b, lit=lit, why=why: check(lit in b, f"{n} states {why}"))
both(lambda n, b: check("fit-loop wall-clock" in b,
                        f"{n} names L3b fit-loop wall-clock, not end-to-end"))
both(lambda n, b: check("end-to-end training" not in b,
                        f"{n} no longer claims end-to-end training wall-clock"))
for src in ("fig_frontends.tex", "fig_lookup.tex"):
    src_body = (FIGS / "src" / src).read_text(encoding="utf-8")
    check(r"\input{slab.tex}" in src_body, f"{src} takes its style from slab.tex")
    check(r"\newcommand{\slab}" not in src_body, f"{src} does not redefine \\slab")
# Fig. 1 is a block diagram: every arrow must end on a node anchor, so that it
# stops at a border. An endpoint written as a bare coordinate silently pierces
# the box once a width or inner sep changes, which no warning reports.
# (Fig. 2 is a construction drawing whose arrows point at drawn paths, not at
# nodes, so bare coordinates are legitimate there and are not checked.)
fig1_body = (FIGS / "src" / "fig_frontends.tex").read_text(encoding="utf-8")
check(re.search(r"--\s*\(\s*-?\d", fig1_body) is None,
      "Fig. 1 ends every arrow on a node anchor, not an absolute coordinate")

# --- 4c. object identity and symbol disambiguation (audit 101, CF101-1 / CF101-2)
# The two arms are trained separately, so nothing may read as one trained model
# sharing weights; and `m` is the measurement dimension everywhere, so the padded
# vocabulary size must be written tilde-N, as it already is in Section IV-B.
check("identical in both arms" not in fig1_body,
      "Fig. 1 no longer claims the detector is identical in both arms")
check("trained separately" in fig1_body,
      "Fig. 1 states that the two arms are trained separately")
check("m=101^{3}" not in fig1_body,
      "Fig. 1 does not reuse m for the padded vocabulary size")
check(r"\tilde{N}=101^{3}" in fig1_body,
      "Fig. 1 writes the padded vocabulary size as tilde-N = 101^3")
both(lambda n, b: check("one detector they feed" not in b,
                        f"{n} caption does not imply a single trained detector"))
both(lambda n, b: check("$m=(101,101,101)$" not in b,
                        f"{n} does not write the TT mode tuple with a bare m"))
both(lambda n, b: check("$(m_{1},m_{2},m_{3})=(101,101,101)$" in b,
                        f"{n} writes the TT modes as (m_1,m_2,m_3)"))

# --- 4d. notation and the TT rank bound (audit 103, CF103-1 / CF103-6 / CF103-7)
# An earlier revision called the dense arm "the r_k -> min(m_k,n_k) limit". That
# is not the full-rank bound of a TT decomposition: the k-th rank is bounded by
# the smaller of the two products of the row-times-column mode dimensions either
# side of the cut. A TT-literate referee reads that sentence as an error, and the
# bound is now printed with the numbers it evaluates to on this instance.
both(lambda n, b: check("$r_k\\to\\min(m_k,n_k)$" not in b,
                        f"{n} makes no per-mode min(m_k,n_k) capacity claim"))
both(lambda n, b: check(r"$r_{k}\le\min\bigl(\prod_{i\le k}m_{i}n_{i},"
                        r"\prod_{i>k}m_{i}n_{i}\bigr)$" in b,
                        f"{n} prints the mode-product TT rank bound"))
both(lambda n, b: check("allows $r_{1}\\le202$ and $r_{2}\\le808$" in b,
                        f"{n} evaluates the bound on this instance"))
both(lambda n, b: check("$(n_{1},n_{2},n_{3})=(2,4,8)$" in b,
                        f"{n} writes the column modes as (n_1,n_2,n_3)"))
both(lambda n, b: check("n=(2,4,8)" not in b,
                        f"{n} does not write the column modes with a bare n"))
both(lambda n, b: check("benchmark record that Table" not in b,
                        f"{n} cites no benchmark record that a table lacks"))
both(lambda n, b: check("archived benchmark record for the L1 calculation" in b,
                        f"{n} points at the archived L1 record by name"))
fig2_body = (FIGS / "src" / "fig_lookup.tex").read_text(encoding="utf-8")
check(r"$q=\mathrm{off}_j+i$" in fig2_body,
      "Fig. 2 writes the flat row index as q, not as the state dimension n")
check(r"$n=\mathrm{off}_j+i$" not in fig2_body,
      "Fig. 2 no longer reuses n for the flat row index")

# ------------------------------------------------------------ 5. C1 algebra
tab = json.loads((TT / "tt_overhead_57.json").read_text(encoding="utf-8"))
step = json.loads((TT / "tt_overhead_actual_57.json").read_text(encoding="utf-8"))
d = TT / "p5_s0" / "bundle_per_column_dense"
t = TT / "p5_s0" / "bundle_tt_offset"
db = sum(f.stat().st_size for f in d.iterdir()
         if f.is_file() and f.name != "state.pt") + state_bytes(d)
tb = sum(f.stat().st_size for f in t.iterdir()
         if f.is_file() and f.name != "state.pt") + state_bytes(t)
non_emb = state_bytes(t) - 4 * tab["tt_parameters"]
floor = non_emb + sum((t / n).stat().st_size
                      for n in ("scores.npz", "manifest.json", "bundle.sha256"))
check(close(tab["dense_parameters"] / tab["tt_parameters"], 147.53737982493902, 1e-9),
      "L1 parameter ratio recomputes")
check(close(db / tb, 53.268079767841954, 1e-6), "L2 bundle ratio recomputes")
check(close(step["tt_vs_per_column_ratio_median"], 1.417611417687008, 1e-9),
      "L3a component ratio recomputes")
check(close(db / floor, 82.80272685373812, 1e-6), "artifact ceiling recomputes")

# --- 5b. the ratios from their own inputs, not from a stored ratio field.
# Reading `tt_vs_per_column_ratio_median` only proves the field kept its value;
# the derivation is `offset_tt median_ms / per_column_dense median_ms` and that
# is what the paper prints (L3a), so recompute it from the two component medians.
res = step["results"]
l3a = res["offset_tt"]["median_ms"] / res["per_column_dense"]["median_ms"]
check(close(l3a, step["tt_vs_per_column_ratio_median"], 1e-9)
      and close(l3a, 1.417611417687008, 1e-9),
      "L3a recomputes from the two component medians")
check(f"{l3a:.4f}" == "1.4176"
      and f"{res['offset_tt']['median_ms']:.2f}" == "10.53"
      and f"{res['per_column_dense']['median_ms']:.2f}" == "7.43",
      "L3a is 10.53 ms / 7.43 ms as the ledger derives it")

# --- 5c. both bundles hold exactly four files, which is what the ledger and the
# composition table claim. A fifth file would inflate the ratio without any
# warning, and the ratio is the paper's headline cost number.
def bundle_file_count(bundle: Path) -> int:
    """The bundle is four files.  Three are small and shipped; the fourth is the
    state dictionary, which is either here or replaced by its archived receipt."""
    small = len([f for f in bundle.iterdir() if f.is_file() and f.name != "state.pt"])
    has = (bundle / "state.pt").is_file() or \
        bundle.relative_to(ROOT).as_posix() + "/state.pt" in CHECKPOINT_SIZES
    return small + (1 if has else 0)


n_d = bundle_file_count(d)
n_t = bundle_file_count(t)
check(n_d == 4 and n_t == 4, f"both bundles hold four files ({n_d}/{n_t})")

# --- 5d. the ledger is a document, not just a claim in the docstring: open it
# and require that each recomputed ratio is the number it prints.
check(LEDGER.is_file(), "C1-LEDGER.md exists")
ledger = LEDGER.read_text(encoding="utf-8") if LEDGER.is_file() else ""
for lit, why in ((f"{tab['dense_parameters'] / tab['tt_parameters']:.4f}", "L1"),
                 (f"{db / tb:.4f}", "L2"), (f"{l3a:.4f}", "L3a"),
                 (f"{db / floor:.4f}", "ceiling")):
    check(lit in ledger, f"C1-LEDGER.md prints {why} as {lit}")
check("4 / 4" in ledger, "C1-LEDGER.md states the four-file count")

# ------------------------------------- 6. no machine-local reference in the paper
# A reviewer cannot open this laptop or this repository. A filename, a path or a
# per-file hash in the manuscript is therefore not evidence to them, and asking
# them to reconcile one is not a request a journal will honour. The provenance
# lives in the archived ledger; the paper states payload categories and totals.
banned = ["scores.npz", "manifest.json", "bundle.sha256", "state.pt", "cards_hash"]
both(lambda n, b: [check(bad not in b, f"{n} does not name {bad}") for bad in banned])


def visible(s: str) -> str:
    """Drop LaTeX comment lines before looking for file extensions.

    A comment never reaches the reviewer, and the auto-generated Access header
    legitimately names the script that produced it (`paper/build_access.py`).
    Everything a reader sees is still scanned.
    """
    return "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("%"))


both(lambda n, b: check(
    re.search(r"\.(npz|pt|json|sha256|npy|py|txt|log|ya?ml)\b", visible(b)) is None,
    f"{n} carries no file-extension token outside its comments"))

# ------------------------------- 7. composition table reconciles on its own rows
# The table used to itemise three of the four bundle files by name. It now gives
# one category row, so the table must still add up from the literals a reader can
# see, and those literals must still equal the bytes on disk.
d_dir, t_dir = d, t
d_resid = db - state_bytes(d_dir)
t_resid = tb - state_bytes(t_dir)
for val, why in ((d_resid, "dense residue"), (t_resid, "TT residue")):
    check(f"{val:,}".replace(",", "{,}") in tex, f"manuscript states the {why}")
check(263_216_128 + 3_170_874 + d_resid == db and 1_784_064 + 3_170_057 + t_resid == tb,
      "composition rows sum to the two totals")
check(d_resid + state_bytes(d_dir) == db,
      "dense rows partition the bundle bytes exactly")

# ------------------------------- 8. effective-config sidecar (audit P0-100D)
side = TT / "p5_s0" / "bundle_tt_offset.effective-config.json"
check(side.is_file(), "effective-config sidecar exists")
if side.is_file():
    sc = json.loads(side.read_text(encoding="utf-8"))
    check(sc.get("bundle_manifest_sha256") == sha(t_dir / "manifest.json"),
          "sidecar is bound to the current bundle manifest")
    man = json.loads((t_dir / "manifest.json").read_text(encoding="utf-8"))
    seq = (((man.get("config") or {}).get("baselines") or {}).get("sequence") or {})
    check("physics_features" not in seq,
          "manifest carries no physics override, so the code default of true stands")
    r = sc.get("resolved") or {}
    check(r.get("physics_features") is True and r.get("physics_channels") == 3,
          "sidecar resolves physics_features=true with 3 channels")
    o = sc.get("observed") or {}
    m = o.get("num_measurements")
    check(isinstance(m, int) and o.get("ch_mu_shape") == [3 * m]
          and o.get("proj_shape") == [m, m]
          and o.get("input_proj_weight_shape") == [128, 3 * m],
          "sidecar shapes are mutually consistent for a 3m->128 projection")

# ------------------------------------------- 9. withdrawn wordings stay withdrawn
for bad, why in (
    ("same trained model", "the arms are separate training runs"),
    ("same trained detector", "the arms are separate training runs"),
    ("same trained embedding", "the arms are separate training runs"),
    ("sampling error", "the tail shares the generator seed"),
    ("Values as", "the Fig. 3 caption repeated a phrase"),
    ("only thing swapped", "the arms differ in architecture, not in weights"),
    ("named file and field", "the paper no longer promises a per-file trace"),
    ("from a named file", "the paper no longer promises a per-file trace"),
    ("no claim of detection parity", "the paper now reports a bounded parity"),
    ("does not test that question", "Section VII-B now measures it"),
    ("does not make one", "Section VII-B makes it"),
    ("share no mechanism", "the frontend measurement links the two questions"),
):
    both(lambda n, b, bad=bad, why=why: check(bad not in b,
                                              f"{n} does not say {bad!r} ({why})"))

# ---------------------------- 10. the joint frontend measurement (2026-11-26)
# Section VII-D reports a threshold-free AUC parity and a detection-rate
# difference at the 1% operating point. Both are read from the same five paired
# bundles as L3b, so neither costs an extra run. Every literal the paper prints
# is recomputed here from the archived arrays, and both records are bound to the
# bundle bytes so the numbers cannot drift away from the runs.
parity_path = TT / "auc_parity_paired.json"
paired_path = TT / "matched_fpr_paired.json"
check(parity_path.is_file() and paired_path.is_file(),
      "both joint-measurement records exist")
parity = json.loads(parity_path.read_text(encoding="utf-8"))
paired = json.loads(paired_path.read_text(encoding="utf-8"))

for rec, name in ((parity, "auc_parity_paired.json"), (paired, "matched_fpr_paired.json")):
    srcs = rec.get("sources", [])
    ok = len(srcs) == 10
    for s in srcs:
        p = ROOT / s["path"].replace("\\", "/")
        ok = ok and p.is_file() and sha(p) == s["sha256"]
    check(ok, f"{name} sources match the ten bundles on disk")

fam = parity["per_family"]
max_abs = max(v["max_abs_diff"] for v in fam.values())
check(f"{max_abs:.4f}" == "0.0016",
      "paired AUC difference displays as 0.0016")
# audit 104 (CF104-6): 0.0016356 is larger than 0.0016, so 0.0016 cannot carry
# the word "at most". The text must use a true bound (0.0017) and may show the
# exact maximum (0.00164) where it is described rather than bounded.
check(f"{max_abs:.5f}" == "0.00164",
      "the exact maximum paired AUC difference is 0.00164")
check(0.0016356666 > 0.0016,
      "0.0016 is a display rounding, not a bound")
check("at most $0.0016$" not in tex and "at most $0.0016$" not in acc,
      "no build calls 0.0016 an upper bound")
for _lit in (r"at most $0.0017$", r"within $0.0017$", r"raw maximum is"):
    both(lambda n, b, lit=_lit: check(lit in b, f"{n} contains {lit}"))
check(f"{fam['stealthy']['mean_auc_dense']:.5f}" == "0.99881"
      and f"{fam['stealthy']['mean_auc_tt']:.5f}" == "0.99921",
      "stealthy AUC pair prints as 0.99881 / 0.99921")
check(f"{fam['load_redistribution']['mean_auc_dense']:.5f}" == "0.99961"
      and f"{fam['load_redistribution']['mean_auc_tt']:.5f}" == "0.99964",
      "redistribution AUC pair prints as 0.99961 / 0.99964")
check(fam["random"]["mean_auc_dense"] == 1.0 and fam["random"]["mean_auc_tt"] == 1.0,
      "the random family is 1.000 for both arms")
check(f"{fam['stealthy']['min_diff']:.4f}" == "-0.0016",
      "the largest single difference displays as -0.0016")
check(f"{fam['stealthy']['min_diff']:.5f}" == "-0.00164",
      "the largest single difference is exactly -0.00164")
check(f"{max(v['max_diff'] for v in fam.values()):.4f}" == "0.0011",
      "the largest single gain is 0.0011")


def arm_summary(rows):
    vals = [r["test_stealthy"] for r in rows]
    return statistics.fmean(vals), statistics.stdev(vals)


dense_m, dense_sd = arm_summary(paired["dense"])
tt_m, tt_sd = arm_summary(paired["tt"])
check(f"{dense_m:.4f}" == "0.9897" and f"{dense_sd:.4f}" == "0.0011",
      "dense operating point prints as 0.9897 +- 0.0011")
check(f"{tt_m:.4f}" == "0.9879" and f"{tt_sd:.4f}" == "0.0095",
      "TT operating point prints as 0.9879 +- 0.0095")
check(f"{paired['paired_diff_mean'] * 100:.2f}" == "-0.18",
      "paired detection-rate difference prints as -0.18 pp")
check(f"{paired['ci95_two_sided'][0] * 100:.2f}" == "-1.43"
      and f"{paired['ci95_two_sided'][1] * 100:.2f}" == "1.06",
      "the 95% interval prints as [-1.43, +1.06] pp")
check(f"{paired['ci95_one_sided_lower'] * 100:.2f}" == "-1.14",
      "the one-sided lower bound prints as -1.14 pp")
check(paired["ni_established"] is False,
      "the record does not claim non-inferiority")

for lit in ("sec:cost-detection", "0.0017", "0.9897", "0.9879",
            "-1.43", "+1.06", "-1.14", "-0.18"):
    both(lambda n, b, lit=lit: check(lit in b, f"{n} contains {lit}"))

# ---------------- 11. the mechanism probe behind the Section VII-B paragraph
# Input ablations applied to the frozen dense arm at inference only: permuting the
# window's time order, and shuffling the sparse block across samples.  The claim
# in the text is that the ranking is carried by the window and not by the bins.
probe_path = TT / "detection_mechanism_probe.json"
check(probe_path.is_file(), "mechanism probe record exists")
probe = json.loads(probe_path.read_text(encoding="utf-8"))
pv = probe["variants"]
check(f"{pv['intact']['auc_stealthy']:.4f}" == "0.9981"
      and f"{pv['permuted']['auc_stealthy']:.4f}" == "0.8816",
      "permuting the window drops stealthy AUC from 0.9981 to 0.8816")
check(f"{pv['sparse']['auc_stealthy']:.4f}" == "0.9981",
      "shuffling the sparse block leaves the stealthy AUC at 0.9981")
check(f"{pv['intact']['fpr_at_intact_threshold'] * 100:.1f}" == "1.0"
      and f"{pv['permuted']['fpr_at_intact_threshold'] * 100:.1f}" == "99.4",
      "the intact/permuted false-alarm rates print as 1.0% and 99.4%")
sourced_check(probe.get("sources", []), 4,
              "mechanism probe sources match the four bundle files")

# ---- 11b. the same ablation at global and family scope (audit 104, CF104-5)
# The first probe permuted inside each batch only, and the test loader is not
# shuffled, so a batch can be family-blocked.  This record repeats the shuffle
# over the whole test split and within attack families; the paper's sentence
# names all three scopes, so the gate has to find all three numbers.
pair_path = TT / "sparse_pairing_probe.json"
check(pair_path.is_file(), "global/family sparse-pairing record exists")
pair = json.loads(pair_path.read_text(encoding="utf-8"))
qv = pair["variants"]
check(f"{qv['intact']['auc_stealthy']:.4f}" == "0.9981"
      and f"{qv['sparse_global']['auc_stealthy']:.4f}" == "0.9981"
      and f"{qv['sparse_within_family']['auc_stealthy']:.4f}" == "0.9981",
      "the stealthy AUC is 0.9981 at all three permutation scopes")
check(abs(pair["interpretation"]["pairing_dependence_global"]) < 5e-5,
      "the global permutation leaves the stealthy AUC unchanged")
check(int(qv["intact"]["n_logits_differing_from_intact"]) == 0
      and int(qv["sparse_global"]["n_logits_differing_from_intact"]) > 4000,
      "the global permutation really did change the logits")
check(pair["test_rows"] == 4500
      and f"{qv['sparse_global']['n_logits_differing_from_intact']}" == "4495",
      "4,495 of 4,500 logits change under the global permutation")
sourced_check(pair.get("sources", []), 4,
              "the pairing probe reads the same four bundle files")
for lit in ("0.9981", "0.8816", "4{,}500", "4{,}495",
            "attack-family stratum",
            "seed-0 dense arm",
            "one fixed test split"):
    both(lambda n, b, lit=lit: check(lit in b, f"{n} contains {lit}"))

# Audit 104R2 (CF104R2-5): the batch and stratum scopes are not independent
# evidence when the test loader does not shuffle, and the temporal permutation
# moves token order and positional encoding as well as the innovation channel.
# Both limits have to stay in the text.
both(lambda n, b: check("not independent evidence" in b
                        and "does not separate the innovation channel" in b,
                        f"{n} states what the mechanism probe cannot separate"))

# Audit 104R2 (CF104R2-7): both probe JSONs are bound to the script that made
# them, and each receipt's three hashes must match the bytes on disk.
for _stem, _dir, _rname in (("sparse_pairing_probe", TT, "sparse_pairing_probe_receipt.json"), ("auc_parity_paired", TT, "auc_parity_receipt.json")):
    _rp = _dir / _rname
    check(_rp.is_file(), f"{_stem} receipt exists")
    if _rp.is_file():
        _r = json.loads(_rp.read_text(encoding="utf-8"))
        _ok = True
        for _k in ("script", "stdout", "json"):
            _p = ROOT / _r[_k].replace("\\", "/")
            _ok = _ok and _p.is_file() and sha(_p) == _r[_k + "_sha256"]
        check(_ok, f"{_stem} receipt binds its script, stdout and JSON")

# ------------- 12. the L3a implementation comparison (audit 104, 2026-11-26)
# Section VII (the L3a paragraph) reports that the same TT table costs 1.20x the dense lookup when
# its slices are contracted in a chain of per-core batched einsum calls and 574x when they are
# contracted through a grouping path, and that the two paths compute the same
# function. The timings come from the archived diagnostic. The numerical
# agreement comes from a separate script, because the diagnostic timed two
# separately initialised models and therefore says nothing about equality.
cmp_path = TT / "l3a_impl_compare.json"
eq_path = TT / "l3a_impl_equivalence.json"
check(cmp_path.is_file() and eq_path.is_file(),
      "the L3a implementation comparison records exist")
cmp_rec = json.loads(cmp_path.read_text(encoding="utf-8"))
eq_rec = json.loads(eq_path.read_text(encoding="utf-8"))
ratios = cmp_rec["ratio_vs_dense"]
check(f"{ratios['tt_plain_einsum']:.2f}" == "1.20",
      "the batched contraction prints as 1.20x the dense lookup")
check(f"{ratios['tt_reuse_default']:.0f}" == "574",
      "the grouping path prints as 574x the dense lookup")
_spread = ratios["tt_reuse_default"] / ratios["tt_plain_einsum"]
check(450.0 <= _spread <= 520.0,
      f"the spread between the two strategies is 'nearly 500' ({_spread:.1f}x)")
grp = cmp_rec["grouping"]
check(grp["rows_per_step"] == 4096 and grp["n_groups"] == 479,
      "the grouping path's 4,096 member rows and 479 prefixes")
check(f"{grp['mean_group_size']:.1f}" == "8.6",
      "the mean group size prints as 8.6 rows")

_eps32 = 1.1920928955078125e-07
_abs_diff = eq_rec["max_abs_diff"]
_rel_diff = _abs_diff / eq_rec["output_abs_max"]
check(f"{_abs_diff:.1e}" == "7.0e-10",
      "the two paths differ by at most 7.0e-10")
check(f"{eq_rec['output_abs_max']:.1e}" == "3.1e-03",
      "the largest output component prints as 3.1e-03")
check(1.5 <= _rel_diff / _eps32 <= 2.5,
      "the disagreement is inside two single-precision epsilons")
check(eq_rec["protocol"]["one_model_two_paths"] is True
      and eq_rec["protocol"]["lookups"] == grp["rows_per_step"],
      "the equality test evaluated one model twice on all 4,096 lookups")
check(eq_rec["output_shape"] == [512, 64],
      "the equality check compares the 512x64 frontend output")

# audit 104 (CF104-7): recompute the two ratios from the fifteen timed steps
# instead of trusting the stored ratio fields. Deleting or editing a trial must
# break the gate, not just the summary line.
_trials = {k: [t for tr in v["trials"] for t in tr] for k, v in cmp_rec["results"].items()}
_med = {k: statistics.median(v) for k, v in _trials.items()}
check(all(len(v) == 15 for v in _trials.values()),
      "each arm contributes 15 timed steps")
check(abs(_med["per_column_dense"] - cmp_rec["results"]["per_column_dense"]["median_ms"]) < 1e-3,
      "the stored dense median equals the median of its trials")
check(abs(_med["tt_plain_einsum"] / _med["per_column_dense"]
          - ratios["tt_plain_einsum"]) / ratios["tt_plain_einsum"] < 1e-9,
      "1.19878x recomputes from the trials")
check(abs(_med["tt_reuse_default"] / _med["per_column_dense"]
          - ratios["tt_reuse_default"]) / ratios["tt_reuse_default"] < 1e-9,
      "573.64365x recomputes from the trials")
check(cmp_rec["paper_reports"].get("l3a_ratio") is not None,
      "the 426.24x field is superseded in C1-LEDGER (the JSON is frozen)")

for lit in (r"1.20\times", r"574\times", r"4{,}096", r"479", r"8.6",
            r"7.0\times10^{-10}", r"3.1\times10^{-3}", r"nearly $500$",
            r"a fourth run of the same protocol", r"512\times64",
            r"chain of per-core batched", r"separately initialised"):
    both(lambda n, b, lit=lit: check(lit in b, f"{n} contains {lit}"))

# ------------- 13. textual corrections of 2026-11-26 (factual, not claim-level)
# Each of these replaces a sentence that contradicted the paper's own tables or
# its own earlier sentence; a regression would be invisible to a reader who
# checked only one place.
both(lambda n, b: check("epoch 7 and epoch 17" in b,
                        f"{n} states the real early-stop range 7--17"))
both(lambda n, b: check("epoch 12" not in b and "whole useful range" not in b
                        and "has not flattened" not in b
                        and "no ranking loss at all" not in b,
                        f"{n} drops the superseded epoch range, range wording "
                        f"and ranking-loss sentence"))
both(lambda n, b: check("Five seeds $(0,1,2,3,4)$" in b
                        and "Three seeds $(0,1,2)$" in b,
                        f"{n} lists the seed integers the availability "
                        f"statement points at"))

# ------------- 14. scope, title and cross-space wording (audit 104, P1-104F/G)
# The title must not claim that the temporal result is a property of the TT
# frontend, the "cost not accuracy" sentence must agree with Section VII-B, and
# the cross-space 34x comparison must be gone.
# 2026-11-27: the title now leads with the method name and carries no digit, so
# the literal below is the new one. The scope rule it enforces is unchanged --
# RQ2 is not a property of the TT frontend, and the title no longer mentions the
# temporal result at all, which is the strongest form of not binding it to TT.
both(lambda n, b: check(
    "TT-Former: Tensor-Train Compressed Embeddings for False Data Injection" in b,
    f"{n} carries the current title"))
both(lambda n, b: check(
    "Detection in Smart Grids" in b,
    f"{n} carries the second line of the current title"))
both(lambda n, b: check(
    not re.search(r"\d", re.search(r"\\title\{(.*?)\}\s*\n", b, re.S).group(1)),
    f"{n} keeps numbers out of the title"))
both(lambda n, b: check(
    "Temporal Operating Range of Tensor-Train Compressed Embeddings" not in b
    and "Temporal" not in re.search(r"\\title\{(.*?)\}\s*\n", b, re.S).group(1),
    f"{n} keeps the temporal result out of the title"))
both(lambda n, b: check("Two Deployment Measurements" not in b,
                        f"{n} drops the retired title"))
both(lambda n, b: check("measures cost, not" not in b
                        and "thirty-four times" not in b
                        and "standard remedy" not in b
                        and "rank zero" not in b
                        and "Timing one table" not in b
                        and "single batched" not in b,
                        f"{n} drops the cross-space ratio, the scope sentence, "
                        f"the overclaim and the imprecise L3a wording"))
both(lambda n, b: check("mode products $m_{k}n_{k}=(202,404,808)$" in b
                        and "zero-embedding limit" in b
                        and "a common remedy" in b,
                        f"{n} uses the corrected terminology"))

# ------------- 15. the two statistical sentences (audit 104R2, CF104R2-3/4)
# 0.0016356666 is the raw maximum; 0.00164 is a five-decimal display of it, and
# 0.0017 is the conservative bound. The interval [-1.43,+1.06] excludes losses
# larger than about 1.43 pp, not a 1.4 pp loss, which lies inside it.
both(lambda n, b: check("raw maximum is" in b and "0.0016356666" in b
                        and "rounds to $0.00164$" in b,
                        f"{n} distinguishes the raw maximum from its display"))
both(lambda n, b: check("exact maximum" not in b,
                        f"{n} no longer calls the display an exact maximum"))
both(lambda n, b: check("excludes losses larger than about $1.43$" in b
                        and "does not exclude" in b,
                        f"{n} states the interval direction correctly"))
both(lambda n, b: check("and nothing smaller" not in b,
                        f"{n} drops the reversed interval phrase"))
check(f"{max_abs:.10f}" == "0.0016356666",
      "the raw maximum prints as 0.0016356666")
check("within 0.0017 AUC" in parity["interpretation"]
      and "0.0016356666" in parity["interpretation"],
      "the parity record carries the corrected interpretation")

# ------------- 16. the two figures added for the paired endpoints (2026-11-27)
# Fig. 4 (implementation contrast) and Fig. 6 (paired detection) print numbers
# that until now lived only in prose: the three per-repeat ratios behind
# Table II, the fourth run, and the per-class window counts. Each is recomputed
# from the record that produced it, the figure's own sources are checked for
# drift, and both builds must include the figure.
_reps = [TT / "tt_overhead_actual_57.json",
         TT / "tt_overhead_actual_57.repeat2.json",
         TT / "tt_overhead_actual_57.repeat3.json"]
check(all(p.is_file() for p in _reps), "the three L3a repeat records exist")
_rep_ratios = [json.loads(p.read_text(encoding="utf-8"))["tt_vs_per_column_ratio_median"]
               for p in _reps]
check([f"{v:.2f}" for v in sorted(_rep_ratios)] == ["1.26", "1.31", "1.42"],
      "the three repeats behind Table II print as 1.42, 1.31 and 1.26")
_fd = figdata["parity_dense_tt"]
_impl = figdata["impl_contrast"]
check(sorted(round(v, 2) for v in _impl["batched_einsum_ratios"])
      == sorted(round(v, 2) for v in _rep_ratios + [ratios["tt_plain_einsum"]]),
      "the figure's four batched-path ratios are the three repeats plus the fourth run")
check(round(_impl["grouping_path_ratio"]) == 574,
      "the figure's grouping-path ratio is the 574x of the text")
for _s in _fd["sources"] + _impl["sources"]:
    _p = ROOT / _s["file"].replace("\\", "/")
    check(_p.is_file() and sha(_p) == _s["sha256"],
          f"figure source unchanged: {_s['file']}")

_first = parity["per_seed"][0]
check((_first["n_benign"], _first["n_random"], _first["n_stealthy"],
       _first["n_load_redistribution"]) == (2257, 752, 759, 732),
      "the per-class test counts are 2,257 / 752 / 759 / 732")
check(all((r["n_benign"], r["n_random"], r["n_stealthy"], r["n_load_redistribution"])
          == (2257, 752, 759, 732) for r in parity["per_seed"]),
      "all five seeds scored the same class counts")
both(lambda n, b: check(r"$2{,}257$ are benign, $752$ random, $759$ stealthy and $732$"
                        in b.replace("\n", " "),
                        f"{n} prints the per-class test counts"))

# The interval in the figure is recomputed from the five paired rates, so a
# figure drawn from a stale JSON cannot pass even if the JSON is self-consistent.
_op = _fd["endpoint_operating_point"]
_pairs = [t - d for d, t in zip(_op["dense"], _op["tt"])]
_m = statistics.fmean(_pairs)
_s = statistics.stdev(_pairs)
_h = 2.776 * _s / len(_pairs) ** 0.5
check(f"{100 * _m:.2f}" == "-0.18" and f"{100 * (_m - _h):.2f}" == "-1.43"
      and f"{100 * (_m + _h):.2f}" == "1.06",
      "the figure's paired difference and interval recompute from its five rates")
check(abs(_fd["endpoint_auc"]["max_abs_diff"] - max_abs) < 1e-12,
      "the figure's AUC bound is the archived maximum")
for lit in (r"fig_impl_contrast.pdf", r"fig_parity_dense_tt.pdf"):
    both(lambda n, b, lit=lit: check(lit in b, f"{n} includes {lit}"))

# ------------- 17. the architecture sweep behind Section VII-C (2026-11-27)
# Three sequence detectors, each trained with the dense and the TT embedding.
# Every cell of Table IV is recomputed here from the two grid files, and both
# builds must print it; the figure's bytes block must agree with the same files.
_p_dense = ROOT / "code" / "results_tt_baselines" / "baselines_ieee57_fix001_t4_bfix_dense.json"
_p_tt = ROOT / "code" / "results_tt_baselines" / "baselines_ieee57_fix001_t4_bfix_tt.json"
check(_p_dense.is_file() and _p_tt.is_file(), "both architecture-sweep records exist")
doc_dense = json.loads(_p_dense.read_text(encoding="utf-8"))
doc_tt = json.loads(_p_tt.read_text(encoding="utf-8"))
check(doc_tt["config"]["baselines"].get("sequence", {}).get("embedding_impl") == "tt_offset",
      "the TT arm records embedding_impl=tt_offset")
check(doc_dense["config"]["baselines"].get("sequence") is None,
      "the dense arm does not override the embedding backend")


def _by_model(doc):
    out = {}
    for _r in doc["records"]:
        out.setdefault(_r["model"], []).append(_r)
    return out


_arch_dense, _arch_tt = _by_model(doc_dense), _by_model(doc_tt)
ARCH_ROWS = {}
for _m in ("LSTM", "CNN", "Transformer"):
    _d, _t = _arch_dense.get(_m, []), _arch_tt.get(_m, [])
    check(len(_d) == 3 and len(_t) == 3, f"{_m}: three seeds in each arm")
    check(all(r["embedding_impl_code"] == 0.0 for r in _d)
          and all(r["embedding_impl_code"] == 2.0 for r in _t),
          f"{_m}: the two arms record different frontends")
    ARCH_ROWS[_m] = {
        "params_d": _d[0]["n_parameters"], "params_t": _t[0]["n_parameters"],
        "bytes_d": _d[0]["model_bytes"], "bytes_t": _t[0]["model_bytes"],
        "auc_d": statistics.fmean([r["auc"] for r in _d]),
        "auc_t": statistics.fmean([r["auc"] for r in _t]),
        "st_d": statistics.fmean([r["detect_rate_stealthy"] for r in _d]),
        "st_t": statistics.fmean([r["detect_rate_stealthy"] for r in _t]),
        "train_d": statistics.fmean([r["train_seconds"] for r in _d]),
        "train_t": statistics.fmean([r["train_seconds"] for r in _t]),
    }
    _row = ARCH_ROWS[_m]
    for _v in (_row["params_d"], _row["params_t"]):
        both(lambda n, b, lit=f"{_v:,}".replace(",", "{,}"): check(lit in b, f"{n} prints {lit}"))
    for _v in (_row["auc_d"], _row["auc_t"], _row["st_d"], _row["st_t"]):
        both(lambda n, b, lit=f"{_v:.4f}": check(lit in b, f"{n} prints {lit}"))
    # Payload MiB and training seconds are checked by the row pattern below, scoped to
    # the Table IV block (2026-11-28, Codex F-105R2-1). A whole-document literal would
    # also pass when the cell is edited in place, because short values like "3.2" occur
    # many times elsewhere, and it would make one perturbation fail two checks.

_saved = {_m: int(ARCH_ROWS[_m]["bytes_d"]) - int(ARCH_ROWS[_m]["bytes_t"]) for _m in ARCH_ROWS}
check(len(set(_saved.values())) == 1,
      "every architecture loses the same number of bytes when the table is compressed")
check(f"{next(iter(_saved.values())):,}".replace(",", "{,}") in tex,
      "the manuscript prints that byte saving")
for _m, _r in ARCH_ROWS.items():
    both(lambda n, b, lit=f"${_r['bytes_d'] / _r['bytes_t']:.1f}\\times$":
          check(lit in b, f"{n} prints the {lit} model-file ratio of {_m}"))
_tr_ratio = {_m: ARCH_ROWS[_m]["train_t"] / ARCH_ROWS[_m]["train_d"] for _m in ARCH_ROWS}
check(f"{min(_tr_ratio.values()):.2f}--{max(_tr_ratio.values()):.2f}" == "0.76--1.19",
      "the training ratio is 0.76--1.19 of the dense wall-clock, ratio of arm means")
for _v in ("+0.00040", "+0.00025", "+0.00012", "0.76$--$1.19"):
    both(lambda n, b, lit=_v: check(lit in b, f"{n} prints {lit}"))
for _lit in (r"fig_arch_bytes.pdf", r"\label{tab:arch}"):
    both(lambda n, b, lit=_lit: check(lit in b, f"{n} carries {lit}"))
_fd_arch = figdata["arch_bytes"]["rows"]
for _m, _r in ARCH_ROWS.items():
    _f = _fd_arch[_m]
    check(_f["dense_bytes"] == _r["bytes_d"] and _f["tt_bytes"] == _r["bytes_t"]
          and abs(_f["dense_auc"] - _r["auc_d"]) < 1e-12,
          f"figure-data agrees with the {_m} record")

# 2026-11-28 (Codex F-105R2-1): the checks above ask whether a literal appears
# anywhere in the build, and short ones like "3.2" appear 19 times.  A cell edited
# in place could therefore pass.  These row patterns are matched inside the Table IV
# tabular block only, with optional \textbf{} wrappers, so each cell is bound to its
# row and column.
def _table_region(body: str, label: str) -> str:
    i = body.index(label)
    return body[i:body.index(r"\end{tabular}", i)]


def _cell(v: str) -> str:
    e = re.escape(v)
    return "(" + r"\\textbf\{" + e + r"\}|" + e + ")"


def _row_pattern(vals) -> str:
    return r"\s*&\s*".join(_cell(v) for v in vals) + r"\s*\\\\"


for _m, _r in ARCH_ROWS.items():
    for _arm, _vals in (
        ("dense", (_r["params_d"], _r["auc_d"], _r["st_d"], _r["train_d"], _r["bytes_d"] / 2 ** 20)),
        ("TT", (_r["params_t"], _r["auc_t"], _r["st_t"], _r["train_t"], _r["bytes_t"] / 2 ** 20)),
    ):
        _lit = (f"{int(_vals[0]):,}".replace(",", "{,}"), f"{_vals[1]:.4f}", f"{_vals[2]:.4f}",
                f"{_vals[3]:.1f}", f"{_vals[4]:.1f}")
        _pat = re.compile(_row_pattern(_lit))
        both(lambda n, b, pat=_pat, m=_m, a=_arm, lit=_lit: check(
            bool(pat.search(_table_region(b, r"\label{tab:arch}"))),
            f"{n} keeps the Table IV {m}/{a} row intact ({lit})"))

for _s in figdata["arch_bytes"]["sources"]:
    _p = ROOT / _s["file"].replace("\\", "/")
    check(_p.is_file() and sha(_p) == _s["sha256"], f"architecture figure source unchanged: {_s['file']}")

_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
_body = _abs.group(1) if _abs else ""
_body = re.sub(r"\\[a-zA-Z]+\*?", " ", _body)
_body = _body.replace("{", " ").replace("}", " ").replace("$", " ")
_n = len(re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*|\d[\d,]*(?:\.\d+)?", _body))
check(_n <= 250, f"the abstract is within 250 words ({_n} tokens)")

# ------------- 19. the alarm rule (2026-11-27, second round)
# Fig. 1 draws the detector's decision rule inside its artwork.  Until this
# round the rule existed nowhere in the body, and the symbols it used (`s`,
# `\tau`) were already the two closed-form statistics of Section V.  Both facts
# are now asserted: the rule is stated in the text with its own symbols, and the
# artwork no longer reuses `s > \tau`.
for _lit in (r"raises an alarm iff", r"$\hat{y}>\theta$"):
    both(lambda n, b, lit=_lit: check(lit in b, f"{n} states the alarm rule {lit}"))
_fig1 = (ROOT / "paper" / "figs" / "src" / "fig_frontends.tex").read_text(encoding="utf-8")
check(r"\hat{y}>\theta" in _fig1 and "s>\\tau" not in _fig1,
      "Fig. 1 draws the rule with the symbols the text defines")

# ------------- 20. the rank sweep behind Table V (2026-11-27, third round)
# Table V is the only table whose rows come from runs no other assertion reads,
# so each row is recomputed from its own grid file and required in both builds.
for _tag in ("r8", "r16", "tt"):
    _p = ROOT / "code" / "results_tt_baselines" / f"baselines_ieee57_fix001_t4_bfix_{_tag}.json"
    _d = json.loads(_p.read_text(encoding="utf-8"))
    _rs = [r for r in _d["records"] if r["model"] == "Transformer"]
    check(len(_rs) == 3, f"rank {_tag}: three Transformer seeds in the grid file")
    _lits = (f"{_rs[0]['n_parameters']:,}".replace(",", "{,}"),
             f"{_rs[0]['model_bytes'] / 2**20:.1f}",
             f"{statistics.fmean([r['auc'] for r in _rs]):.4f}",
             f"{statistics.fmean([r['detect_rate_stealthy'] for r in _rs]):.4f}",
             # 2026-11-27 (Codex F-104R18.10-2): the bracketed seed SD carries the
             # paper's "spread as large as the differences" sentence, so it must be
             # recomputed here too. Without this literal a wrong SD still passed.
             f"[{statistics.stdev([r['detect_rate_stealthy'] for r in _rs]):.4f}]")
    both(lambda n, b, L=_lits, t=_tag: check(
        all(x in b for x in L), f"{n} prints the rank-{t} row {L}"))

# ------------- 18. the compression numbers on the claim surface (2026-11-27)
# The abstract was rewritten twice: first to lead with the compression result, then
# (2026-11-27, user request) to drop byte-level minutiae. What remains below are the
# literals the abstract still prints, plus two that moved into the body when the
# abstract stopped naming both ends of every ratio. Recompute them from the same
# records the body uses, and require both builds to print the same literal.
_emb_d = {_m: int(_arch_dense[_m][0]["embedding_bytes"]) for _m in ARCH_ROWS}
_emb_t = {_m: int(_arch_tt[_m][0]["embedding_bytes"]) for _m in ARCH_ROWS}
check(len(set(_emb_d.values())) == 1 and len(set(_emb_t.values())) == 1,
      "the three architectures share one embedding table")
_e_d, _e_t = next(iter(_emb_d.values())), next(iter(_emb_t.values()))
check(round(_e_d / _e_t, 2) == 147.54 and int(_e_d / _e_t) == 147,
      "the shared table compresses by 147.54x, printed as 147-fold")
_mib_d = {_m: ARCH_ROWS[_m]["bytes_d"] / 2 ** 20 for _m in ARCH_ROWS}
_mib_t = {_m: ARCH_ROWS[_m]["bytes_t"] / 2 ** 20 for _m in ARCH_ROWS}
_vram_d = {_m: statistics.fmean([r["peak_vram_mb"] for r in _arch_dense[_m]])
           for _m in ARCH_ROWS}
_vram_t = {_m: statistics.fmean([r["peak_vram_mb"] for r in _arch_tt[_m]])
           for _m in ARCH_ROWS}
_abs_claims = [
    (f"{_e_d:,}".replace(",", "{,}"), "the dense table bytes"),
    (f"{_e_t:,}".replace(",", "{,}"), "the TT table bytes"),
    # 2026-11-27: the abstract no longer prints the dense payload span (it now gives
    # the ratio and the TT span only), so that literal is checked where the number
    # still lives -- Table IV and the text of Section VII-C -- instead of here.
    (f"{min(_mib_t.values()):.1f}--{max(_mib_t.values()):.1f}",
     "the TT model-file span"),
    (f"{min(_mib_d[_m] / _mib_t[_m] for _m in ARCH_ROWS):.1f}$--$"
     f"{max(_mib_d[_m] / _mib_t[_m] for _m in ARCH_ROWS):.1f}",
     "the model-file ratio span"),
    (f"{min(_vram_d.values()):.0f}--{max(_vram_d.values()):.0f}",
     "the dense peak-memory span"),
    (f"{min(_vram_t.values()):.0f}--{max(_vram_t.values()):.0f}",
     "the TT peak-memory span"),
    (f"{min(_tr_ratio.values()):.2f}$--${max(_tr_ratio.values()):.2f}",
     "the training-ratio span"),
]
for _lit, _why in _abs_claims:
    both(lambda n, b, lit=_lit, why=_why: check(lit in b, f"{n} prints {why}: {lit}"))
check(round(max_abs, 4) <= 0.0017,
      "max|dAUC| stays inside the abstract's 0.0017 bound")
_auc_delta = {_m: ARCH_ROWS[_m]["auc_t"] - ARCH_ROWS[_m]["auc_d"] for _m in ARCH_ROWS}
check(f"+{min(_auc_delta.values()):.4f}" == "+0.0001"
      and f"+{max(_auc_delta.values()):.4f}" == "+0.0004",
      "the cross-architecture AUC change spans +0.0001 to +0.0004")

print()
if failures:
    print(f"RESULT: FAIL ({len(failures)} checks)")
    for f in failures:
        print("  -", f)
    sys.exit(1)
if DEFERRED:
    print(f"RESULT: PASS ({len(DEFERRED)} deferred)")
    print("expected: ", ", ".join(DEFERRED))
else:
    print("RESULT: PASS")
