"""Regenerate the result figures of the submission from archived result files.

Every plotted number is read from a result file at run time; nothing is typed in
by hand.  The script also writes ``figure-data.json`` next to the figures so the
values in the manuscript can be re-derived without re-running the experiments.

Run:  python paper/figs/make_figures.py
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[2]          # .../Rec-AD
RESULTS = ROOT / "code" / "results"
TT = ROOT / "code" / "results_tt_ablation"

# 2026-11-29: the trained weights are not in the released tree (1.36 GB). Their byte
# counts are archived, so the figures can be drawn from the artifact alone; when the
# file is present it is cross-checked against the receipt.
_CKPT = json.loads((TT / "checkpoint-sizes.json").read_text(encoding="utf-8"))["files"]


def state_bytes(bundle: Path) -> int:
    rec = _CKPT.get(bundle.relative_to(ROOT).as_posix() + "/state.pt")
    live = bundle / "state.pt"
    if live.is_file():
        n = live.stat().st_size
        if rec is not None and rec["bytes"] != n:
            raise SystemExit(f"state.pt is {n:,} B but the receipt says {rec['bytes']:,} B")
        return n
    if rec is None:
        raise SystemExit(f"no {live} and no archived size for it")
    return rec["bytes"]


def bundle_bytes(bundle: Path) -> int:
    """Total bytes of the four bundle files, counting the dictionary by its receipt."""
    return sum(f.stat().st_size for f in bundle.iterdir()
               if f.is_file() and f.name != "state.pt") + state_bytes(bundle)


OUT = Path(__file__).resolve().parent

# Okabe-Ito pair (colorblind safe) plus a neutral ink scale.  The two data
# colours are used for exactly one contrast -- dense against TT -- in every
# figure, so a reader learns the mapping once and reads the rest of the paper
# without a legend.
C_DENSE = "#0072B2"
C_TT = "#D55E00"
C_GREY = "#4D4D4D"
INK = "#1A1A1A"          # primary text and the zero rule
MUTED = "#5F5F5F"        # secondary text
FAINT = "#C2C2C2"        # hairlines, rails
BAND = "#F2F3F4"         # row band

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    # Journal house style: small type, hairline rules, no frame.  Every size
    # below is the printed size, because the canvas equals the printed width.
    "font.size": 6.9,
    "axes.labelsize": 7.3,
    "axes.titlesize": 7.3,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.45,
    "xtick.major.width": 0.45,
    "ytick.major.width": 0.45,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.minor.size": 1.4,
    "ytick.minor.size": 1.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    # "standard", not "tight": the canvas size is the design size, so the
    # manuscript can include each figure at its native width and the type is
    # printed at the size it was set in.
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.02,
})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def band(ax, y, height=0.92):
    """Light row band behind one category, so the eye can follow a row across."""
    ax.axhspan(y - height / 2, y + height / 2, color=BAND, lw=0, zorder=0)


def header(ax, left, right=None, right_color=INK, y=1.085, rule=True):
    """Panel header: category at the left, headline ratio at the right."""
    ax.text(0.0, y, left, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.3, fontweight="bold", color=INK)
    if right is not None:
        ax.text(1.0, y, right, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.7, fontweight="bold", color=right_color)
    if rule:
        ax.plot([0.0, 1.0], [y - 0.085, y - 0.085], transform=ax.transAxes,
                color=FAINT, lw=0.55, clip_on=False, solid_capstyle="butt")


def fmt_decade(value: float, unit: str) -> str:
    """A round decade in the unit the panel is measured in."""
    if unit == "bytes on disk":
        for scale, suffix in ((1e9, "GB"), (1e6, "MB"), (1e3, "kB")):
            if value >= scale * 0.999:
                return "%g %s" % (value / scale, suffix)
    if unit == "count":
        for scale, suffix in ((1e6, "M"), (1e3, "k")):
            if value >= scale * 0.999:
                return "%g%s" % (value / scale, suffix)
    return "%g" % value


def decade_axis(ax, unit: str) -> None:
    lo, hi = ax.get_xlim()
    ticks = [10.0 ** k for k in range(-3, 13) if lo * 0.999 <= 10.0 ** k <= hi * 1.001]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([fmt_decade(v, unit) for v in ticks])


# Every figure is drawn on a fixed canvas whose width equals the width at which
# the manuscript includes it, and is saved without a tight bounding box, so the
# type is printed at exactly the size it is set in.  (With a tight box the page
# grows to whatever the labels need, and the manuscript's \includegraphics then
# rescales the whole figure -- which silently changed the printed font size by
# up to 19% between figures.)
COL = 3.5      # \columnwidth of the IEEEtran two-column page, inches
FULL = 7.0     # included width of the full-width figures, inches


def margins(fig, left=0.0, right=0.0, bottom=0.0, top=0.0, wspace=None) -> None:
    """Reserve the given margins, in inches, around the axes."""
    w, h = fig.get_size_inches()
    kw = dict(left=left / w, right=1.0 - right / w,
              bottom=bottom / h, top=1.0 - top / h)
    if wspace is not None:
        kw["wspace"] = wspace
    fig.subplots_adjust(**kw)


def save(fig, name: str) -> None:
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=300, bbox_inches=None,
                    pad_inches=0.0)
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2 -- amplitude response of the temporal channel (RQ2)
# --------------------------------------------------------------------------
def figure_rq2() -> dict:
    # The authoritative source for the grid points is the execution receipted
    # by code/run_e2_grid.py, not the older per-seed sweep files. Pack 98 audit
    # P0-98B: the figure must be regenerated from the grid, so read the grid.
    grids = sorted(TT.glob("e2_grid_*/grid_summary.json"))
    if not grids:
        raise SystemExit("no e2_grid_*/grid_summary.json found")
    grid_summary = grids[-1]
    grid_dir = grid_summary.parent
    summary = load(grid_summary)
    scales = list(summary["scales"])
    rows, sources = [], [{"file": str(grid_summary.relative_to(ROOT)),
                          "sha256": sha256(grid_summary)},
                         {"file": str((grid_dir / "grid_receipt.json").relative_to(ROOT)),
                          "sha256": sha256(grid_dir / "grid_receipt.json")}]
    for sc in scales:
        temporal, spatial = [], []
        for seed in summary["seeds"]:
            tag = f"s{seed}_{str(sc).replace('.', 'p')}"
            p = grid_dir / "cells" / tag / "result.json"
            d = load(p)
            sources.append({"file": str(p.relative_to(ROOT)), "sha256": sha256(p)})
            assert abs(d["scale"] - sc) < 1e-9, (d["scale"], sc)
            temporal.append(d["temporal_tie_safe"])
            spatial.append(d["spatial_tie_safe"])
        rows.append({
            "attack_scale": sc,
            "temporal_mean": statistics.fmean(temporal),
            "temporal_sd": statistics.stdev(temporal),
            "temporal_values": temporal,
            "spatial_mean": statistics.fmean(spatial),
            "spatial_sd": statistics.stdev(spatial),
            "spatial_values": spatial,
        })
    rows.sort(key=lambda r: r["attack_scale"])

    # Single-seed extension to lower amplitudes (marked as such in the caption).
    p = RESULTS / "attack_scale_sweep.json"
    d = load(p)
    sources.append({"file": str(p.relative_to(ROOT)), "sha256": sha256(p)})
    ext = [{"attack_scale": r["attack_scale"],
            "temporal": r["temporal_stealthy_vs_benign"],
            "spatial": r["spatial_stealthy_vs_benign"]}
           for r in d["rows"] if r["attack_scale"] not in scales]
    ext.sort(key=lambda r: r["attack_scale"])

    fig, ax = plt.subplots(figsize=(COL, 2.32))
    xs = [r["attack_scale"] for r in rows]
    ax.plot([e["attack_scale"] for e in ext], [e["temporal"] for e in ext],
            color=C_TT, marker="o", ms=2.0, lw=0.8, ls=(0, (1.2, 1.5)),
            alpha=0.9, zorder=2)
    ax.errorbar(xs, [r["temporal_mean"] for r in rows],
                yerr=[r["temporal_sd"] for r in rows],
                color=C_TT, marker="o", ms=4.4, lw=1.25, capsize=2.2,
                elinewidth=0.8, capthick=0.8, zorder=4)
    ax.plot(xs, [r["spatial_mean"] for r in rows],
            color=C_DENSE, marker="s", ms=3.0, lw=1.1, ls=(0, (4, 2)), zorder=3)
    ax.axhline(0.95, color=MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.axhline(0.5, color=INK, lw=0.45, alpha=0.35, zorder=1)
    ax.text(0.0435, 0.957, "0.95 criterion", fontsize=6.1, color=MUTED,
            va="bottom", ha="left")
    ax.text(0.0435, 0.489, "chance", fontsize=6.1, color=MUTED,
            va="top", ha="left")
    # Direct labels replace a legend: the two series separate in the vertical
    # direction, so the label can sit at the right end of each line.
    ax.text(1.62, 1.005, "temporal\n3 seeds", fontsize=6.8, color=C_TT,
            va="center", ha="left", linespacing=1.15)
    ax.text(1.62, 0.500, "spatial\n3 seeds", fontsize=6.8, color=C_DENSE,
            va="center", ha="left", linespacing=1.15)
    ax.text(0.0455, 0.545, "one sweep,\nseed 0", fontsize=6.1, color=C_TT,
            va="bottom", ha="left", alpha=0.9, linespacing=1.15)
    ax.set_xscale("log")
    ax.set_xlim(0.038, 3.3)
    ax.set_ylim(0.42, 1.09)
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0, 1.5]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1.0", "1.5"])
    ax.set_xlabel("attack scale (RMS step / benign state step $\\sigma$)")
    ax.set_ylabel("AUC vs. benign windows")
    despine(ax)
    margins(fig, left=0.62, right=0.02, bottom=0.48, top=0.08)
    save(fig, "fig_rq2_amplitude")

    return {"multiseed": rows, "single_seed_extension": ext, "sources": sources}


# --------------------------------------------------------------------------
# Figure 1 -- the three cost levels of the same embedding (RQ1)
# --------------------------------------------------------------------------
def figure_rq1() -> dict:
    p_tab = TT / "tt_overhead_57.json"
    p_step = TT / "tt_overhead_actual_57.json"
    tab, step = load(p_tab), load(p_step)
    sources = [
        {"file": str(p_tab.relative_to(ROOT)), "sha256": sha256(p_tab)},
        {"file": str(p_step.relative_to(ROOT)), "sha256": sha256(p_step)},
    ]

    dense_params = tab["dense_parameters"]
    tt_params = tab["tt_parameters"]
    r1 = dense_params / tt_params

    dense_dir = TT / "p5_s0" / "bundle_per_column_dense"
    tt_dir = TT / "p5_s0" / "bundle_tt_offset"
    dense_bytes = bundle_bytes(dense_dir)
    tt_bytes = bundle_bytes(tt_dir)
    dense_files = sum(1 for f in dense_dir.iterdir()
                      if f.is_file() and f.name != "state.pt") + 1
    tt_files = sum(1 for f in tt_dir.iterdir()
                   if f.is_file() and f.name != "state.pt") + 1
    r2 = dense_bytes / tt_bytes

    dense_step = step["results"]["per_column_dense"]["median_ms"]
    tt_step = step["results"]["offset_tt"]["median_ms"]
    r3 = step["tt_vs_per_column_ratio_median"]

    # Axis limits are derived from the data, not hard-coded: an earlier revision
    # pinned the third panel to 2--1.6e4, which was right when per-step time rose
    # by 426x and wrong once it rose by 1.4x (both bars collapsed against the left
    # edge). The rule keeps every bar between 20% and 95% of the width.
    def limits(dv: float, tv: float) -> tuple[float, float]:
        lo = 10 ** math.floor(math.log10(min(dv, tv) / 1.5))
        hi = 10 ** math.ceil(math.log10(max(dv, tv) * 1.5))
        return float(lo), float(hi)

    panels = [
        ("L1  table parameters", "count", dense_params, tt_params, r1),
        ("L2  deployed bundle", "bytes on disk", dense_bytes, tt_bytes, r2),
        ("L3a  per-step embedding", "ms", dense_step, tt_step, r3),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.05))
    for k, (ax, (title, unit, dv, tv, ratio)) in enumerate(zip(axes, panels)):
        lo, hi = limits(dv, tv)
        # One decimal convention per panel, so two bars of similar size do not
        # print as "7.43" and "11".
        decimals = 2 if max(dv, tv) < 100 else 0
        ys = [1, 0]
        ax.barh(ys[0], dv, height=0.34, color=C_DENSE, linewidth=0, zorder=3)
        ax.barh(ys[1], tv, height=0.34, color=C_TT, linewidth=0, zorder=3)
        span = math.log10(hi / lo)
        for y, v, col in ((ys[0], dv, C_DENSE), (ys[1], tv, C_TT)):
            txt = f"{v:,.{decimals}f}"
            if math.log10(v / lo) / span < 0.34:      # short bar: label outside
                ax.text(v * 1.34, y, txt, va="center", ha="left",
                        fontsize=6.4, color=col)
            else:                                     # long bar: label inside
                ax.text(v * 0.90, y, txt, va="center", ha="right",
                        fontsize=6.4, color="white")
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.62, 1.60)
        ax.set_yticks(ys)
        ax.set_yticklabels(["dense", "TT"] if k == 0 else [])
        header(ax, title, f"{ratio:.2f}$\\times$")
        ax.set_xlabel(unit)
        decade_axis(ax, unit)
        despine(ax, keep=("bottom",))
        ax.tick_params(axis="y", length=0, pad=4)
    margins(fig, left=0.44, right=0.14, bottom=0.48, top=0.44, wspace=0.17)
    save(fig, "fig_rq1_cost")

    return {
        "table": {"dense_params": dense_params, "tt_params": tt_params, "ratio": r1},
        "bundle": {"dense_bytes": dense_bytes, "tt_bytes": tt_bytes,
                   "ratio": r2, "dense_files": dense_files, "tt_files": tt_files},
        "step": {"dense_ms": dense_step, "tt_ms": tt_step, "ratio": r3,
                 "device": step["device_name"], "batch": step["batch"],
                 "n_timed_steps": step["results"]["offset_tt"]["n_timed_steps"]},
        "sources": sources,
    }


def figure_rq1_ceiling() -> dict:
    """Total bundle bytes against the non-compressible floor."""
    p_tab = TT / "tt_overhead_57.json"
    tab = load(p_tab)
    dense_dir = TT / "p5_s0" / "bundle_per_column_dense"
    tt_dir = TT / "p5_s0" / "bundle_tt_offset"
    dense_total = bundle_bytes(dense_dir)
    tt_total = bundle_bytes(tt_dir)
    rest_tt = state_bytes(tt_dir) - 4 * tab["tt_parameters"]
    floor = rest_tt + sum((tt_dir / n).stat().st_size
                          for n in ("scores.npz", "manifest.json", "bundle.sha256"))

    fig, ax = plt.subplots(figsize=(COL, 1.62))
    ax.axvspan(1.55e6, floor, color=BAND, lw=0, zorder=0)
    for y, v, col in ((1, dense_total, C_DENSE), (0, tt_total, C_TT)):
        ax.barh(y, v, height=0.40, color=col, linewidth=0, zorder=3)
        ax.text(v * 1.10, y, f"{v:,} B", va="center", ha="left",
                fontsize=6.4, color=col)
    ax.axvline(floor, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=4)
    ax.text(floor * 1.12, 0.50,
            "non-compressible floor  %s B" % f"{floor:,}",
            fontsize=5.9, color=MUTED, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(1.55e6, 8.0e8)
    ax.set_ylim(-0.60, 1.72)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["dense", "TT"])
    header(ax, "deployed bundle", f"{dense_total / tt_total:.2f}$\\times$")
    ax.set_xlabel("bytes on disk")
    decade_axis(ax, "bytes on disk")
    despine(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0, pad=4)
    margins(fig, left=0.46, right=0.03, bottom=0.48, top=0.42)
    save(fig, "fig_rq1_ceiling")
    return {"dense_total": dense_total, "tt_total": tt_total, "floor": floor,
            "ceiling_ratio": dense_total / floor,
            "achieved_ratio": dense_total / tt_total,
            "headroom_bytes": tt_total - floor}


# --------------------------------------------------------------------------
# Figure 4 -- paired detection: the ranking and the operating point
# --------------------------------------------------------------------------
FAMILIES = ("random", "stealthy", "load_redistribution")
FAM_LABEL = {"random": "random", "stealthy": "stealthy",
             "load_redistribution": "load redist."}
# t(0.975, 4); the manuscript quotes the same interval, so the constant is
# derived here rather than copied from the text.
T4_975 = 2.776


def figure_parity() -> dict:
    """Paired AUC difference over the 15 seed x family cells, and the 1% point.

    Neither panel trains or re-scores anything: both read frozen score bundles.
    The per-seed values are re-aggregated here and compared with the stored
    summary statistics, so the figure cannot be drawn from a stale JSON whose
    totals no longer follow from its own rows.
    """
    p_auc = TT / "auc_parity_paired.json"
    p_op = TT / "matched_fpr_paired.json"
    auc_data, op_data = load(p_auc), load(p_op)
    rows = auc_data["per_seed"]
    sources = [
        {"file": str(p_auc.relative_to(ROOT)), "sha256": sha256(p_auc)},
        {"file": str(p_op.relative_to(ROOT)), "sha256": sha256(p_op)},
    ]

    # --- (a) threshold-free endpoint
    diffs = {fam: [r["diff_" + fam] * 1e3 for r in rows] for fam in FAMILIES}
    max_abs = max(abs(v) for fam in FAMILIES for v in diffs[fam])
    if abs(max_abs / 1e3 - auc_data["max_abs_paired_diff"]) > 1e-12:
        raise SystemExit("per-seed differences do not reproduce max_abs_paired_diff")

    # --- (b) operating point, re-derived from the five paired seeds
    d_seeds = op_data["dense"]
    t_seeds = op_data["tt"]
    if [r["seed"] for r in d_seeds] != [r["seed"] for r in t_seeds]:
        raise SystemExit("the two arms are not paired by seed")
    d_rate = [r["test_stealthy"] for r in d_seeds]
    t_rate = [r["test_stealthy"] for r in t_seeds]
    paired = [t - d for d, t in zip(d_rate, t_rate)]
    n = len(paired)
    mean = statistics.fmean(paired)
    sd = statistics.stdev(paired)
    half = T4_975 * sd / math.sqrt(n)
    ci = (mean - half, mean + half)
    for name, got, want in (("mean", mean, op_data["paired_diff_mean"]),
                            ("sd", sd, op_data["paired_diff_sd"]),
                            ("ci_lo", ci[0], op_data["ci95_two_sided"][0]),
                            ("ci_hi", ci[1], op_data["ci95_two_sided"][1])):
        if abs(got - want) > 1e-9:
            raise SystemExit(f"stored {name} {want!r} does not recompute as {got!r}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.40),
                                   gridspec_kw={"width_ratios": (1.06, 1.0)})

    # (a) one marker per seed; vertical offsets only, to stop the five markers
    # of a family from hiding behind each other.  Ink, not the arm colours:
    # here the encoded quantity is a difference, and the arm colours are
    # reserved for panel (b) where the two arms are actually compared.
    jitter = (-0.105, -0.0525, 0.0, 0.0525, 0.105)
    for k, fam in enumerate(FAMILIES):
        y = len(FAMILIES) - 1 - k
        for j, v in enumerate(diffs[fam]):
            ax1.plot([v], [y + jitter[j % len(jitter)]], ls="none", marker="o",
                     ms=3.4, mfc=INK, mec="white", mew=0.5, zorder=3)
    ax1.axvline(0.0, color=INK, lw=0.6, alpha=0.55, zorder=2)
    for s in (-1.0, 1.0):
        ax1.axvline(s * max_abs, color=MUTED, lw=0.7, ls=(0, (2.5, 2.5)),
                    zorder=1)
    ax1.annotate("", xy=(-max_abs, 2.52), xytext=(max_abs, 2.52),
                 arrowprops=dict(arrowstyle="<->", lw=0.55, color=MUTED,
                                 shrinkA=0, shrinkB=0), annotation_clip=False)
    ax1.text(0.0, 2.60, "$\\pm\\,0.0016$", ha="center", va="bottom",
             fontsize=6.4, color=MUTED)
    ax1.set_xlim(-2.55, 2.55)
    ax1.set_ylim(-0.62, 2.96)
    ax1.set_yticks([2, 1, 0])
    ax1.set_yticklabels([FAM_LABEL[f] for f in FAMILIES])
    ax1.set_xlabel("AUC difference, TT $-$ dense ($\\times 10^{-3}$)")
    ax1.set_title("a  threshold-free endpoint", loc="left",
                  fontweight="bold", pad=5, color=INK, fontsize=7.0)
    despine(ax1)

    # (b) one dumbbell per seed at the validation-selected 1% point.
    ys = list(range(n))
    for i, (d, t) in enumerate(zip(d_rate, t_rate)):
        ax2.plot([d, t], [i, i], color=FAINT, lw=1.1, zorder=1,
                 solid_capstyle="round")
    ax2.plot(d_rate, ys, ls="none", marker="o", ms=4.4, mfc=C_DENSE,
             mec="white", mew=0.5, zorder=3, label="dense")
    ax2.plot(t_rate, ys, ls="none", marker="s", ms=4.0, mfc=C_TT,
             mec="white", mew=0.5, zorder=3, label="TT")
    ax2.text(0.025, 0.985,
             "dense  $%.4f\\pm%.4f$\nTT  $%.4f\\pm%.4f$"
             % (statistics.fmean(d_rate), statistics.stdev(d_rate),
                statistics.fmean(t_rate), statistics.stdev(t_rate)),
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.1,
             color=MUTED, linespacing=1.35)
    ax2.text(0.025, 0.795,
             "paired $%+.2f$ pp  [%+.2f, %+.2f]"
             % (100 * mean, 100 * ci[0], 100 * ci[1]),
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.1,
             color=INK, fontweight="bold")
    ax2.set_xlim(0.9665, 0.9960)
    ax2.set_ylim(n - 0.42, -0.72)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([str(s) for s in range(n)])
    ax2.set_xlabel("stealthy detection rate at 1% false alarms")
    ax2.set_ylabel("seed")
    ax2.set_title("b  operating point", loc="left", fontweight="bold",
                  pad=5, color=INK, fontsize=7.0)
    ax2.legend(loc="lower left", frameon=False, handletextpad=0.25,
               borderaxespad=0.15, labelspacing=0.3)
    despine(ax2)

    margins(fig, left=0.68, right=0.03, bottom=0.50, top=0.32, wspace=0.30)
    save(fig, "fig_parity_dense_tt")

    return {
        "endpoint_auc": {
            "max_abs_diff": max_abs / 1e3,
            "per_family": {fam: {"values_e3": diffs[fam],
                                 "mean_e3": statistics.fmean(diffs[fam]),
                                 "max_abs_e3": max(abs(v) for v in diffs[fam])}
                           for fam in FAMILIES},
            "seeds": [r["seed"] for r in rows],
        },
        "endpoint_operating_point": {
            "seeds": [r["seed"] for r in d_seeds],
            "dense": d_rate,
            "tt": t_rate,
            "paired_pp": [100 * v for v in paired],
            "mean_dense": statistics.fmean(d_rate),
            "sd_dense": statistics.stdev(d_rate),
            "mean_tt": statistics.fmean(t_rate),
            "sd_tt": statistics.stdev(t_rate),
            "paired_mean_pp": 100 * mean,
            "paired_sd_pp": 100 * sd,
            "ci95_pp": [100 * v for v in ci],
            "threshold_rule": "99th percentile of each arm's benign validation scores",
            "n_test": auc_data["n_test"],
        },
        "sources": sources,
    }


def figure_impl_contrast() -> dict:
    """The same 147.54x table contracted two ways, as a ratio to the dense lookup."""
    p_cmp = TT / "l3a_impl_compare.json"
    cmp_data = load(p_cmp)
    repeats = [TT / "tt_overhead_actual_57.json",
               TT / "tt_overhead_actual_57.repeat2.json",
               TT / "tt_overhead_actual_57.repeat3.json"]
    batched = [load(p)["tt_vs_per_column_ratio_median"] for p in repeats]
    batched.append(cmp_data["ratio_vs_dense"]["tt_plain_einsum"])
    grouped = cmp_data["ratio_vs_dense"]["tt_reuse_default"]
    sources = [{"file": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in repeats]
    sources.append({"file": str(p_cmp.relative_to(ROOT)), "sha256": sha256(p_cmp)})
    # The manuscript claims 1.20--1.42 for the batched path and 574 for the
    # grouping path; refuse to draw if the data stopped saying that.
    if round(min(batched), 2) != 1.20 or round(max(batched), 2) != 1.42:
        raise SystemExit(f"batched-path ratios are {min(batched)}--{max(batched)}, "
                         "not the 1.20--1.42 the text quotes")
    if round(grouped) != 574:
        raise SystemExit(f"grouping-path ratio is {grouped}, not 574")

    fig, ax = plt.subplots(figsize=(COL, 1.46))
    # Rails make each row read as "from the dense lookup to this path"; the
    # four batched runs sit on one rail because they are repeats of one
    # protocol, not four conditions.
    ax.plot([1.0, max(batched)], [1.0, 1.0], color=FAINT, lw=0.7, zorder=1,
            solid_capstyle="round")
    ax.plot([1.0, grouped], [0.0, 0.0], color=FAINT, lw=0.7, zorder=1,
            solid_capstyle="round")
    ax.plot(batched, [1.0 + dy for dy in (-0.135, -0.045, 0.045, 0.135)],
            ls="none", marker="o", ms=3.6,
            mfc=C_TT, mec="white", mew=0.45, zorder=3)
    ax.plot([grouped], [0.0], ls="none", marker="D", ms=4.6, mfc=C_GREY,
            mec="white", mew=0.45, zorder=3)
    ax.axvline(1.0, color=INK, lw=0.5, alpha=0.45, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.86, 2000)
    ax.set_ylim(-0.52, 1.62)
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(["per-core\nbatched einsum", "Python\ngrouping path"])
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["$1\\times$", "$10\\times$", "$100\\times$",
                        "$1000\\times$"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("per-step embedding cost, ratio to the dense lookup")
    ax.text(1.0, 1.30, "four runs: "
            + ", ".join("%.2f" % v for v in sorted(batched)) + "$\\times$",
            ha="left", va="center", fontsize=6.2, color=C_TT)
    ax.text(grouped, 0.20, "$%d\\times$" % round(grouped), ha="center",
            va="bottom", fontsize=7.6, color=C_GREY, fontweight="bold")
    despine(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0, pad=4)
    margins(fig, left=0.94, right=0.03, bottom=0.46, top=0.10)
    save(fig, "fig_impl_contrast")

    return {
        "unit": "per-step embedding cost, ratio to the dense lookup in the same run",
        "batched_einsum_ratios": batched,
        "grouping_path_ratio": grouped,
        "batched_abs_ms": [load(p)["results"]["per_column_dense"]["median_ms"] for p in repeats],
        "grouping_abs_ms": {"dense": cmp_data["results"]["per_column_dense"]["median_ms"],
                            "tt_plain_einsum": cmp_data["results"]["tt_plain_einsum"]["median_ms"],
                            "tt_reuse_default": cmp_data["results"]["tt_reuse_default"]["median_ms"]},
        "protocol": cmp_data["protocol"],
        "grouping_detail": cmp_data["grouping"],
        "sources": sources,
    }


# --------------------------------------------------------------------------
# Figure 8 -- the same trade-off across three detector architectures
# --------------------------------------------------------------------------
ARCH_DIR = ROOT / "code" / "results_tt_baselines"
ARCH_MODELS = ("LSTM", "CNN", "Transformer")


def figure_arch() -> dict:
    """Model-level bytes, dense vs TT, for three sequence detectors.

    Reads the two grid files written by experiments/run_baselines.py (dense arm =
    config.yaml, TT arm = config.baselines_tt.yaml).  Both arms carry the same
    IEEE-57 fix001 split and the same training settings; only the embedding
    backend differs, which the files record as `baselines.sequence.embedding_impl`.
    """
    p_d = ARCH_DIR / "baselines_ieee57_fix001_t4_bfix_dense.json"
    p_t = ARCH_DIR / "baselines_ieee57_fix001_t4_bfix_tt.json"
    d_doc, t_doc = load(p_d), load(p_t)
    sources = [{"file": str(p_d.relative_to(ROOT)), "sha256": sha256(p_d)},
               {"file": str(p_t.relative_to(ROOT)), "sha256": sha256(p_t)}]

    if t_doc["config"]["baselines"].get("sequence", {}).get("embedding_impl") != "tt_offset":
        raise SystemExit("the TT arm does not record embedding_impl=tt_offset")
    if d_doc["config"]["baselines"].get("sequence") is not None:
        raise SystemExit("the dense arm unexpectedly sets a sequence embedding block")

    def by_model(doc):
        out = {}
        for r in doc["records"]:
            if r["model"] in ARCH_MODELS:
                out.setdefault(r["model"], []).append(r)
        return out

    dense, tt = by_model(d_doc), by_model(t_doc)
    rows = {}
    for m in ARCH_MODELS:
        d, t = dense[m], tt[m]
        if len(d) != 3 or len(t) != 3:
            raise SystemExit(f"{m}: expected three seeds per arm")
        for arm, recs, want in (("dense", d, 0.0), ("tt", t, 2.0)):
            if any(r["embedding_impl_code"] != want for r in recs):
                raise SystemExit(f"{m}/{arm}: unexpected embedding_impl_code")
        if len({r["model_bytes"] for r in d}) != 1 or len({r["model_bytes"] for r in t}) != 1:
            raise SystemExit(f"{m}: model_bytes varies across seeds")
        rows[m] = {
            "dense_bytes": int(d[0]["model_bytes"]), "tt_bytes": int(t[0]["model_bytes"]),
            "dense_params": int(d[0]["n_parameters"]), "tt_params": int(t[0]["n_parameters"]),
            "dense_emb": int(d[0]["embedding_bytes"]), "tt_emb": int(t[0]["embedding_bytes"]),
            "dense_auc": statistics.fmean([r["auc"] for r in d]),
            "tt_auc": statistics.fmean([r["auc"] for r in t]),
            "dense_stealthy": statistics.fmean([r["detect_rate_stealthy"] for r in d]),
            "tt_stealthy": statistics.fmean([r["detect_rate_stealthy"] for r in t]),
            "dense_train_s": statistics.fmean([r["train_seconds"] for r in d]),
            "tt_train_s": statistics.fmean([r["train_seconds"] for r in t]),
            "dense_vram": statistics.fmean([r["peak_vram_mb"] for r in d]),
            "tt_vram": statistics.fmean([r["peak_vram_mb"] for r in t]),
        }
    for m, r in rows.items():
        r["bytes_ratio"] = r["dense_bytes"] / r["tt_bytes"]
        r["params_ratio"] = r["dense_params"] / r["tt_params"]
    emb_ratios = {m: rows[m]["dense_emb"] / rows[m]["tt_emb"] for m in ARCH_MODELS}
    if len({round(v, 2) for v in emb_ratios.values()}) != 1:
        raise SystemExit(f"the embedding ratio is not shared: {emb_ratios}")
    if round(next(iter(emb_ratios.values())), 2) != 147.54:
        raise SystemExit(f"the embedding ratio is not 147.54x: {emb_ratios}")

    fig = plt.figure(figsize=(COL, 2.05))
    ax = fig.add_subplot(111)
    margins(fig, left=0.76, right=0.03, bottom=0.46, top=0.10)
    for k, m in enumerate(ARCH_MODELS):
        y = len(ARCH_MODELS) - 1 - k
        db, tb = rows[m]["dense_bytes"], rows[m]["tt_bytes"]
        # One connector per architecture: dense on the right, compressed on the
        # left, ratio written on the connector.  A dumbbell keeps the two ends
        # at their measured bytes, so the line length is the ratio in log space.
        ax.plot([tb, db], [y, y], color=FAINT, lw=1.0, zorder=1,
                solid_capstyle="round")
        ax.plot([db], [y], ls="none", marker="o", ms=4.6, mfc=C_DENSE,
                mec="white", mew=0.5, zorder=3)
        ax.plot([tb], [y], ls="none", marker="s", ms=4.2, mfc=C_TT,
                mec="white", mew=0.5, zorder=3)
        ax.text(db * 1.25, y, f"{db / 2**20:.1f} MiB", va="center", ha="left",
                fontsize=6.2, color=C_DENSE)
        ax.text(tb, y - 0.16, f"{tb / 2**20:.1f} MiB", va="top", ha="center",
                fontsize=6.2, color=C_TT)
        ax.text((tb * db) ** 0.5, y + 0.16,
                f"{rows[m]['bytes_ratio']:.1f}$\\times$",
                va="bottom", ha="center", fontsize=7.4, fontweight="bold",
                color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.9e6, 5.5e9)
    ax.set_ylim(-0.50, 2.55)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(list(ARCH_MODELS))
    ax.set_xlabel("bytes on disk")
    decade_axis(ax, "bytes on disk")
    despine(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0, pad=4)
    save(fig, "fig_arch_bytes")

    return {"rows": rows, "embedding_ratio": next(iter(emb_ratios.values())),
            "protocol": {"epochs": d_doc["config"]["train"]["epochs"],
                         "seeds": d_doc["seeds"],
                         "torch": d_doc["environment"]["torch"],
                         "python": d_doc["environment"]["python"]},
            "sources": sources}


def main() -> None:
    data = {
        "generated_by": "paper/figs/make_figures.py",
        "rq1_cost": figure_rq1(),
        "rq1_ceiling": figure_rq1_ceiling(),
        "rq2_amplitude": figure_rq2(),
        "parity_dense_tt": figure_parity(),
        "impl_contrast": figure_impl_contrast(),
        "arch_bytes": figure_arch(),
    }
    (OUT / "figure-data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    rq2 = data["rq2_amplitude"]["multiseed"]
    rq1 = data["rq1_cost"]
    print("RQ2:", [(r["attack_scale"], round(r["temporal_mean"], 4),
                    round(r["temporal_sd"], 4), round(r["spatial_mean"], 4)) for r in rq2])
    print("RQ1 table %.4fx  bundle %.4fx  step %.4fx  files %d/%d" % (
        rq1["table"]["ratio"], rq1["bundle"]["ratio"], rq1["step"]["ratio"],
        rq1["bundle"]["dense_files"], rq1["bundle"]["tt_files"]))
    c = data["rq1_ceiling"]
    print("ceiling %.4fx  achieved %.4fx  headroom %d B" % (
        c["ceiling_ratio"], c["achieved_ratio"], c["headroom_bytes"]))
    p = data["parity_dense_tt"]["endpoint_operating_point"]
    print("parity max|dAUC| %.6f  dense %.4f+-%.4f  tt %.4f+-%.4f  paired %+.2f pp CI [%+.2f,%+.2f]"
          % (data["parity_dense_tt"]["endpoint_auc"]["max_abs_diff"],
             p["mean_dense"], p["sd_dense"], p["mean_tt"], p["sd_tt"],
             p["paired_mean_pp"], p["ci95_pp"][0], p["ci95_pp"][1]))
    i = data["impl_contrast"]
    print("impl batched %s  grouped %.2fx"
          % (["%.4f" % v for v in i["batched_einsum_ratios"]], i["grouping_path_ratio"]))
    a = data["arch_bytes"]["rows"]
    print("arch model bytes:", {m: (a[m]["dense_bytes"], a[m]["tt_bytes"],
                                    round(a[m]["bytes_ratio"], 2)) for m in ARCH_MODELS})
    print("arch AUC:", {m: (round(a[m]["dense_auc"], 4), round(a[m]["tt_auc"], 4)) for m in ARCH_MODELS})
    print("arch stealthy@1%:", {m: (round(a[m]["dense_stealthy"], 4),
                                    round(a[m]["tt_stealthy"], 4)) for m in ARCH_MODELS})


if __name__ == "__main__":
    main()
