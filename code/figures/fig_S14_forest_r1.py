"""
Supplement Figure S14.1 (revision 1; the design forest plot, moved from the main text): the seven guidance
designs, the six guidance settings and pure PPO with the 100,000-step cap, each against Guided PPO at
100,000 steps on Set A, under the planner's net cost (a) and the provision-cost view (b).

    python -B -m figures.fig_S14_forest_r1        (from code/)

Reads RUN/eval/summary/design_intervals.csv: the mean paired difference as a share of the
mean all-free cost, its two-level bootstrap 95% interval (arm rows) and each seed's difference (seed rows).
The two-seed settings and pure PPO (not at matched steps) are descriptive. Writes
exhibits/figures/fig_S14_forest_r1.pdf and exhibits/figures/data/fig_S14_forest_r1.csv.
"""

import re

import pandas as pd
from matplotlib.ticker import MultipleLocator

from figures import figure_utils as fu

WIDTH_IN = 468 / 72.27          # the \linewidth of the elsarticle 3p layout (include width = \linewidth)
GROUPS = [("design", "Guidance designs (three agents)"), ("setting", "Guidance settings (two agents; descriptive)"),
          ("pure PPO", "Pure PPO (descriptive)")]
VIEWS = [("net", "(a) Planner's net cost"), ("prov", "(b) Provision-cost view")]


def tex(name):
    return re.sub(r"\bH = (\d+)", r"$H=\1$", name)


def main():
    plt = fu.setup_mpl()
    d = pd.read_csv(fu.REV_EVAL_DIR / "summary" / "design_intervals.csv")
    assert set(d["reference"]) == {"G100"}
    arms = d[d["row"] == "arm"]
    order = []                                   # (y label, arm or None for a group header)
    for group, title in GROUPS:
        order.append((r"\textit{" + title + "}", None))
        order += [(tex(fu.display(a)), a) for a in arms[arms["group"] == group]["arm"].drop_duplicates()]
    ypos = {lab: len(order) - 1 - i for i, (lab, _) in enumerate(order)}

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.7), sharey=True, sharex=True)
    for ax, (view, title) in zip(axes, VIEWS):
        ax.axvline(0, color="0.35", lw=0.7)
        for lab, arm in order:
            if arm is None:
                continue
            r = arms[(arms["arm"] == arm) & (arms["view"] == view)].iloc[0]
            pure = r["group"] == "pure PPO"
            c = fu.POLICY_COLORS["P" if pure else "G"]
            filled = r["group"] == "design"
            y = ypos[lab]
            seeds = d[(d["row"] == "seed") & (d["arm"] == arm) & (d["view"] == view)]
            ax.plot(100 * seeds["rel_diff"], [y] * len(seeds), ls="none", marker="|", ms=5, color="0.55", mew=0.8)
            ax.plot([100 * r["ci_rel_lo"], 100 * r["ci_rel_hi"]], [y, y], color=c, lw=1.1)
            ax.plot(100 * r["rel_diff"], y, ls="none", marker=fu.POLICY_MARKERS["P" if pure else "G"], ms=4.5,
                    color=c, mfc=c if (filled or pure) else "white", mew=1.0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", lw=0.3, color="0.88")
    axes[0].set_yticks([ypos[lab] for lab, _ in order], [lab for lab, _ in order])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    axes[0].set_ylim(-0.6, len(order) - 0.4)

    import matplotlib.lines as ml
    handles = [ml.Line2D([], [], color=fu.POLICY_COLORS["G"], marker="o", ms=4.5, lw=1.1,
                         label="Design: mean and 95\\% interval"),
               ml.Line2D([], [], color=fu.POLICY_COLORS["G"], marker="o", mfc="white", ms=4.5, lw=1.1,
                         label="Setting: mean and 95\\% interval"),
               ml.Line2D([], [], color=fu.POLICY_COLORS["P"], marker=fu.POLICY_MARKERS["P"], ms=4.5, lw=1.1,
                         label="Pure PPO: mean and 95\\% interval"),
               ml.Line2D([], [], color="0.55", marker="|", ls="none", ms=5, label="One agent")]
    for ax in axes:
        ax.set_xlabel("Difference\n(\\% of the mean all-free cost)")
        ax.xaxis.set_major_locator(MultipleLocator(10))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)

    name = "fig_S14_forest_r1"
    fu.save_fig(fig, name)
    fu.save_data(d, name)


if __name__ == "__main__":
    main()
