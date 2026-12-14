"""
Main Figure 5:
the gap of each training method and of both network heuristics to the all-free baseline on each row of the second test
set (704 held-out instances) and over all its instances, under both cost views.

    python -B figures/fig_heldout_gaps_r53.py      # run from code/

Reads RUN/eval/summary/r53_heldout_panel.csv (revision1.r53_analyses heldout; columns pct, pct_lo, pct_hi: the mean
difference from all free as % of the row's mean all-free cost, with the two-level bootstrap 95% interval). Writes
exhibits/figures/heldout_gaps_r53.pdf (drawn at the include width, \\linewidth = 468 pt) and
exhibits/figures/data/heldout_gaps_r53.csv.

Panels (a) planner's net cost and (b) provision-cost view; dot (mean) and interval, one row per set of the second test
set and one for all 704 instances, the five series dodged within a row. Rows B-stable and C, where every gap lies far
below zero (to about -110%), sit in a lower block with their own horizontal scale, so that the scale of the other rows
is not compressed. Colors, markers and names from figure_utils (POLICY_COLORS, POLICY_MARKERS,
DISPLAY_NAMES); each series has its own marker, so the series stay distinct in grayscale.
"""

import re

import matplotlib.lines as mlines
import pandas as pd

import figure_utils as fu

NAME = "heldout_gaps_r53"
SUMMARY = fu.REV_EVAL_DIR / "summary"
WIDTH_IN = 468 / 72                     # \linewidth of elsarticle 3p
SERIES = ["P10", "G10", "TGI30", "network_heuristic_H30", "network_heuristic"]   # top to bottom within a row
TOP = ["all", "A", "B-borderline", "B-unstable", "D", "E1000", "F"]
BOTTOM = ["B-stable", "C"]
ROW_LABEL = {"all": "All 704 instances", "A": "A", "B-stable": "B-stable", "B-borderline": "B-borderline",
             "B-unstable": "B-unstable", "C": "C", "D": "D", "E1000": "E ($N = 1000$)", "F": "F"}
VIEWS = [("net", "(a) Planner's net cost"), ("prov", "(b) Provision-cost view")]
STEP = 0.16                             # vertical offset between the series of one row (row pitch 1)
XLIM = {"top": (-35, 65), "bottom": (-115, 5)}
XTICKS = {"top": [-20, 0, 20, 40, 60], "bottom": [-100, -75, -50, -25, 0]}


def label(key):
    name = fu.DISPLAY_NAMES[key]
    if key == "network_heuristic":
        name += " (H = 10)"            # the H = 30 heuristic is in the same figure
    return re.sub(r"H = (\d+)", r"$H = \1$", name)


def load():
    p = pd.read_csv(SUMMARY / "r53_heldout_panel.csv")
    p = p[p.policy.isin(SERIES)].copy()
    assert set(p.policy) == set(SERIES) and set(p.row) == set(TOP + BOTTOM)
    assert len(p) == len(SERIES) * 2 * len(TOP + BOTTOM)
    assert (p[p.policy.isin(["P10", "G10", "TGI30"])].agents == 10).all()
    for block, rows in (("top", TOP), ("bottom", BOTTOM)):   # every interval lies inside its block's scale
        q = p[p.row.isin(rows)]
        lo, hi = XLIM[block]
        assert q.pct_lo.min() > lo and q.pct_hi.max() < hi, (block, q.pct_lo.min(), q.pct_hi.max())
    return p


def draw(ax, p, rows, view):
    for i, row in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=fu.MARGIN_GRAY, linewidth=0, zorder=0)
        for j, key in enumerate(SERIES):
            r = p[(p.policy == key) & (p.view == view) & (p.row == row)].iloc[0]
            y = i + (j - (len(SERIES) - 1) / 2) * STEP
            color, marker = fu.POLICY_COLORS[key], fu.POLICY_MARKERS[key]
            ax.plot([r.pct_lo, r.pct_hi], [y, y], color=color, linewidth=0.9, solid_capstyle="butt", zorder=2)
            ax.plot([r.pct], [y], linestyle="none", marker=marker, markersize=3.4, color=color,
                    markeredgecolor=color if marker in "x+" else "white", markeredgewidth=0.8 if marker in "x+" else 0.3,
                    zorder=3)
    ax.axvline(0, color="0.35", linewidth=0.6, zorder=1)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([ROW_LABEL[r] for r in rows])
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(False)


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    p = load()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 3.75), sharey="row", sharex="row",
                             gridspec_kw=dict(height_ratios=[len(TOP), len(BOTTOM) + 0.35]))
    for c, (view, title) in enumerate(VIEWS):
        for r, (block, rows) in enumerate((("top", TOP), ("bottom", BOTTOM))):
            ax = axes[r, c]
            draw(ax, p, rows, view)
            ax.set_xlim(*XLIM[block])
            ax.set_xticks(XTICKS[block])
            if c:
                ax.tick_params(labelleft=False)
        axes[0, c].axhline(0.5, color="0.6", linewidth=0.4, zorder=1)   # separates the pooled row
        axes[0, c].set_title(title)

    handles = [mlines.Line2D([], [], color=fu.POLICY_COLORS[k], linewidth=0.9, marker=fu.POLICY_MARKERS[k],
                             markersize=3.4, markeredgecolor=fu.POLICY_COLORS[k] if fu.POLICY_MARKERS[k] in "x+"
                             else "white", markeredgewidth=0.8 if fu.POLICY_MARKERS[k] in "x+" else 0.3)
               for k in SERIES]
    fig.supxlabel(r"Gap to all free (\% of the row's mean all-free cost)", fontsize=9)
    fig.legend(handles, [label(k) for k in SERIES], loc="outside upper center", ncol=3, frameon=False,
               columnspacing=1.5, handlelength=1.8, handletextpad=0.5)
    fu.save_fig(fig, NAME)

    out = p[["view", "row", "policy", "display", "agents", "n", "mean", "mean_AF", "pct", "pct_lo", "pct_hi"]].copy()
    out["block"] = out.row.map(lambda r: "lower block, own scale" if r in BOTTOM else "upper block")
    order = {r: i for i, r in enumerate(TOP + BOTTOM)}
    out = out.sort_values(["view", "row", "policy"], key=lambda s: s.map(order) if s.name == "row" else s)
    fu.save_data(out.reset_index(drop=True), NAME)


if __name__ == "__main__":
    main()
