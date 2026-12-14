"""
Main Figure 5 of revision 1 (Figure S7.4 under fallback 1): the price threshold on Set C.

    python -B figures/fig_setC_threshold_r1.py        # run from code/

Reads RUN/eval/summary/setC_threshold.csv and setC_threshold.json
and writes exhibits/figures/setC_threshold_r1.pdf (drawn at the include width, \\linewidth = 468 pt) and
exhibits/figures/data/setC_threshold_r1.csv. The same artwork serves as Figure S7.4 under fallback 1.

Policies: Guided PPO and Pure PPO and the network heuristic with H = 10 and H = 30.
(a) Share of epochs in which a group is designated free, by bins of the position of the posted price relative to
    the group's price threshold, log(p_bar / p*_g) (bin edges -1.5, -1, ..., 1.5; the two outer bins are open),
    over the 900 (instance, group) pairs of Set C (every instance has a threshold, so the 'no threshold'
    category is empty); 95% percentile intervals from 10,000 draws that resample instances within each block.
    The top axis gives the pairs and the instances in each bin (8 pt). The outer bins are open: their points sit
    at -1.75 and +1.75, labeled '< -1.5' and '> 1.5' without a tick mark; minor ticks mark the edges -1.5, 1.5.
(b), (c) Gap to all-free by bins of the paid uptake factor u (the mean over the five groups of exp(-d_g p_bar)).
    Each instance's gap is in % of its own all-free cost (paired); the plotted value is the mean over the blocks
    of the block means of these gaps (not the plain mean of the per-instance gaps), with a t interval over the
    block means; (b) planner's net cost, (c) provision-cost view.
A Trust-gated PPO series (the mean over its
ten agents TGI30_s1-s10) in every panel, from RUN/eval/summary/r2p_sets_setC_bins.csv (revision1.r2p_sets threshold:
the binning, draws and t intervals of threshold_analysis). The five series of a bin are centered on it, 0.06 (a) and
0.03 (b, c) apart, so the four earlier series move by half a step; their values do not change. The legend takes two
rows, and the figure is 0.2 in taller, so the panels keep their size.
"""

import json
import re

import matplotlib.lines as mlines
import numpy as np
import pandas as pd

import figure_utils as fu

NAME = "setC_threshold_r1"
SUMMARY = fu.REV_EVAL_DIR / "summary"
WIDTH_IN = 468 / 72                     # \linewidth of elsarticle 3p
POLICIES = {"G": "G", "P": "P", "H10": "network_heuristic", "H30": "network_heuristic_H30",
            "TGI30": "TGI30"}  # csv: style key
OFFSET_A = {"G": -0.12, "P": -0.06, "H10": 0.0, "H30": 0.06, "TGI30": 0.12}
OFFSET_B = {"G": -0.06, "P": -0.03, "H10": 0.0, "H30": 0.03, "TGI30": 0.06}     # markers must not touch


def tex(name):
    """Display name with the horizon in math; H = 10 is named when H = 30 is present."""
    if name == fu.DISPLAY_NAMES["network_heuristic"]:
        name += " (H = 10)"
    return re.sub(r"H = (\d+)", r"$H = \1$", name)


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    tg = pd.read_csv(SUMMARY / "r2p_sets_setC_bins.csv")
    assert (tg.policy == "TGI30").all() and (tg.agents == 10).all()
    df = pd.concat([pd.read_csv(SUMMARY / "setC_threshold.csv"), tg.drop(columns="agents")], ignore_index=True)
    meta = json.loads((SUMMARY / "setC_threshold.json").read_text(encoding="utf-8"))
    counts = meta["counts"]
    assert counts["pairs_with_threshold"] == counts["pairs"] == 900, "Set C pairs without a threshold"
    a = df[(df.panel == "a") & (df.category == "z bin")].copy()
    assert (df[(df.panel == "a") & (df.category == "no threshold")].n_pairs == 0).all()
    a["x"] = np.where(np.isinf(a.bin_lo), a.bin_hi - 0.25, np.where(np.isinf(a.bin_hi), a.bin_lo + 0.25,
                                                                    (a.bin_lo + a.bin_hi) / 2))
    b = df[df.panel == "b"].copy()
    b["x"] = (b.bin_lo + b.bin_hi) / 2

    # 2.65 in: the 8 pt counts on the top axis need about 2 pt more than 7 pt did; the panels keep their size
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.85), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    ax = axes[0]
    for pol, key in POLICIES.items():
        s = a[a.policy == pol].sort_values("x")
        ax.errorbar(s.x + OFFSET_A[pol], s.value, yerr=[s.value - s.lo, s.hi - s.value], color=fu.POLICY_COLORS[key],
                    marker=fu.POLICY_MARKERS[key], linestyle=fu.POLICY_LINESTYLES[key], linewidth=0.9, markersize=3.5,
                    elinewidth=0.6, capsize=1.5, markeredgewidth=0.7)
    ax.axvline(0, color="#999999", linewidth=0.5, zorder=0)
    ax.set_xlim(-2.05, 2.05)
    ax.set_xticks([-1.75, -1.0, -0.5, 0, 0.5, 1.0, 1.75])
    ax.set_xticklabels(["$<-1.5$", "$-1$", "$-0.5$", "0", "0.5", "1", "$>1.5$"])
    for t in (ax.xaxis.get_major_ticks()[0], ax.xaxis.get_major_ticks()[-1]):
        t.tick1line.set_visible(False)             # labels of the open outer bins, at their points
    ax.set_xticks([-1.5, 1.5], minor=True)         # the edges of the open outer bins
    ax.tick_params(axis="x", which="minor", length=plt.rcParams["xtick.major.size"],
                   width=plt.rcParams["xtick.major.width"])
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"Posted price relative to threshold, $\log(\bar p/p_g^{\star})$")
    ax.set_ylabel("Share designated free")
    g = a[a.policy == "G"].sort_values("x")
    assert all((a[a.policy == p].sort_values("x")[["n_pairs", "n_instances"]].values == g[["n_pairs", "n_instances"]].values).all()
               for p in POLICIES)
    top = ax.secondary_xaxis("top")
    top.set_xticks(g.x.tolist())
    top.set_xticklabels([f"{int(n)}\n{int(m)}" for n, m in zip(g.n_pairs, g.n_instances)], fontsize=8)
    top.tick_params(length=0, pad=1)
    for y, word in [(11.2, "Pairs"), (1.5, "Instances")]:    # row labels of the two lines of each top label
        ax.annotate(word, xy=(0, 1), xycoords="axes fraction", xytext=(-4, y), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8)
    ax.set_title("(a) Share designated free", pad=3)

    for ax, view, title in [(axes[1], "net", "(b) Planner's net cost"), (axes[2], "prov", "(c) Provision-cost view")]:
        for pol, key in POLICIES.items():
            s = b[(b.policy == pol) & (b.view == view)].sort_values("x")
            ax.errorbar(s.x + OFFSET_B[pol], s.value, yerr=[s.value - s.lo, s.hi - s.value],
                        color=fu.POLICY_COLORS[key], marker=fu.POLICY_MARKERS[key], linestyle=fu.POLICY_LINESTYLES[key],
                        linewidth=0.9, markersize=3.5, elinewidth=0.6, capsize=1.5, markeredgewidth=0.7)
        ax.axhline(0, color="#999999", linewidth=0.5, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
        ax.set_ylim(-200, 35)
        ax.set_xlabel("Paid uptake factor\n" r"$\exp(-d_g\bar p)$, group mean")
        ax.set_title(title)
    axes[1].set_ylabel("Gap to all-free\n(\\% of all-free cost)")
    axes[2].tick_params(labelleft=False)
    for ax in axes:
        ax.grid(False)

    handles = [mlines.Line2D([], [], color=fu.POLICY_COLORS[k], marker=fu.POLICY_MARKERS[k],
                             linestyle=fu.POLICY_LINESTYLES[k], linewidth=0.9, markersize=3.5, markeredgewidth=0.7)
               for k in POLICIES.values()]
    labels = [tex(fu.DISPLAY_NAMES[k]) for k in POLICIES.values()]
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, columnspacing=1.6,
               handlelength=2.6, handletextpad=0.5)
    fu.save_fig(fig, NAME)

    out = pd.concat([a.assign(panel="a"), b], ignore_index=True)
    out["display_name"] = out.policy.map({p: fu.DISPLAY_NAMES[k] for p, k in POLICIES.items()})
    out.loc[out.policy == "H10", "display_name"] += " (H = 10)"
    fu.save_data(out[["panel", "policy", "display_name", "view", "bin", "bin_lo", "bin_hi", "x", "n_pairs",
                      "n_instances", "n_blocks", "value", "lo", "hi", "unit"]], NAME)

    # Numbers for the text and the manifest
    print("pairs with a threshold:", counts["pairs_with_threshold"], "of", counts["pairs"],
          "; above the threshold:", counts["pairs_above_threshold"])
    for t in meta["tests"]:
        print(t["id"], t["policy"], "rho-bar", round(t["statistic"], 3), "p", round(t["p"], 4), "Holm",
              round(t["p_holm"], 4), t["reading"])
    print(a.pivot(index="bin", columns="policy", values="value").round(3).to_string())
    print(b.pivot_table(index=["view", "bin"], columns="policy", values="value").round(1).to_string())


if __name__ == "__main__":
    main()
