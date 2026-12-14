"""
Main Figure 3 of revision 1: the mean-field approximations against the stochastic simulator
.

    python -B figures/fig_meanfield_r1.py        # run from code/

Reads RUN/eval/summary/mf_fig3.csv and checks panel (d) against
mf_table_S1_2.csv. Writes exhibits/figures/meanfield_r1.pdf (drawn at the include width, \\linewidth = 468 pt)
and exhibits/figures/data/meanfield_r1.csv.

(a)-(c) The representative instance of mf_fig3.csv (flag 'representative': the (draw, network family) whose
    group-level error of the infected share under action 11000, averaged over N = 100, 500 and 2,000, is the
    median of the 15; a rule fixed in meanfield_summary.py before this figure was drawn) at N = 100, 500 and
    2,000 under action 11000 (groups 1 and 2 designated free at every epoch). For each compartment (S, I, V):
    the mean share over the 100 simulated episodes with the central 95% of the episodes as a band, and the
    three predictions: the node-level system, the group-level system and the group-level system with one
    Euler step per decision interval (the form that the network heuristic uses).
(d) The root mean square error of the infected share over epochs 1-50 of each prediction against the mean of
    the episodes, over the 30 (instance, action) pairs at each N (5 draws x 3 network families x 2 actions):
    median (marker) and interquartile range (bar), the values of Table S1.2. The one-step form has no bars: its
    quartiles lie within 0.003 of the group-level ones (largest gap 0.0021; the script asserts the bound, which
    the caption states). The legend keys the line styles only; the markers of (d) mark the medians.
"""

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

import figure_utils as fu

NAME = "meanfield_r1"
SUMMARY = fu.REV_EVAL_DIR / "summary"
WIDTH_IN = 468 / 72                     # \linewidth of elsarticle 3p
SIZES = [100, 500, 2000]                # panels (a)-(c)
ALL_SIZES = [100, 300, 500, 1000, 2000]
# Compartments: a light gray and two accents, at three distinct gray levels. Methods: line
# styles (and markers in (d)).
COMP = {"S": ("#B8B8B8", "Susceptible"), "I": ("#C07A2C", "Infected"), "V": ("#2A649A", "Vaccinated")}
QUARTILE_GAP = 0.003                    # bound on |one-step - group-level| quartiles in (d), stated in the caption
METHODS = {  # key: (legend label, line style, line width, marker in (d))
    "node": ("Node-level system", (0, (4, 2)), 0.9, "o"),
    "group": ("Group-level system", (0, (1, 1.2)), 1.2, "s"),
    "coarse": ("Group-level, one step per decision interval", (0, (6, 1.5, 1, 1.5)), 0.9, "^"),
}


def panel_d(mf):
    """Median and quartiles of the RMSE of the infected share per N and prediction, checked against Table S1.2."""
    rm = mf[mf.panel == "rmse"]
    rows = []
    for (n, m), g in rm.groupby(["N", "method"]):
        q25, med, q75 = np.percentile(g["value"], [25, 50, 75])
        rows.append(dict(N=n, method=m, n_pairs=len(g), value=med, lo=q25, hi=q75))
    d = pd.DataFrame(rows)
    tab = pd.read_csv(SUMMARY / "mf_table_S1_2.csv")
    tab = tab[(tab.grouping == "N") & (tab.metric == "rmse_I") & tab.quantity.isin(METHODS)]
    tab = tab.assign(N=tab.N.astype(int)).rename(columns={"quantity": "method", "median": "t_value", "q25": "t_lo",
                                                          "q75": "t_hi", "n_pairs": "t_n"})
    both = d.merge(tab[["N", "method", "t_value", "t_lo", "t_hi", "t_n"]], on=["N", "method"])
    assert len(both) == len(d) == 15, "panel (d) does not match the rows of Table S1.2"
    for col in ["value", "lo", "hi", "n"]:
        mine = both["n_pairs" if col == "n" else col]
        assert np.allclose(mine, both[f"t_{col}"], rtol=0, atol=1e-12), f"panel (d) differs from Table S1.2: {col}"
    group, coarse = (d[d.method == m].sort_values("N")[["lo", "hi"]].to_numpy() for m in ("group", "coarse"))
    assert np.abs(coarse - group).max() < QUARTILE_GAP, "one-step quartiles not within the caption's bound"
    return d


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    mf = pd.read_csv(SUMMARY / "mf_fig3.csv", dtype={"action": str})
    rep = mf[(mf.panel == "traj") & mf.representative]
    assert rep[["draw", "topology"]].drop_duplicates().shape[0] == 1, "one representative instance expected"
    assert set(rep.action) == {"11000"} and sorted(rep.N.unique()) == SIZES
    d = panel_d(mf)

    fig, axes = plt.subplots(1, 4, figsize=(WIDTH_IN, 2.45), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.12]))
    for k, (ax, n) in enumerate(zip(axes[:3], SIZES)):
        sub = rep[rep.N == n]
        for c, (color, _) in COMP.items():
            s = sub[(sub.compartment == c) & (sub.method == "simulation")].sort_values("epoch")
            ax.fill_between(s.epoch, s.lo, s.hi, color=color, alpha=0.16, linewidth=0)
            ax.plot(s.epoch, s.value, color=color, linewidth=1.1, linestyle="-")
            for m, (_, ls, lw, _) in METHODS.items():
                p = sub[(sub.compartment == c) & (sub.method == m)].sort_values("epoch")
                ax.plot(p.epoch, p.value, color=color, linewidth=lw, linestyle=ls)
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 0.85)                       # the band of S at epoch 0 reaches 0.82 (N = 100)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Epoch")
        ax.set_title(f"({'abc'[k]}) $N = {n:,}$".replace(",", "{,}"))
        if k == 0:
            ax.set_ylabel("Fraction of population")
        else:
            ax.tick_params(labelleft=False)
    # Direct labels of the compartments in panel (c), where the band is narrowest: at the right end of each
    # simulated mean curve, above it for I and below it for S and V
    sub = rep[(rep.N == SIZES[-1]) & (rep.method == "simulation") & (rep.epoch == 50)].set_index("compartment")
    for c, (color, label) in COMP.items():
        below = c != "I"
        axes[2].annotate(label, (49, sub.loc[c, "value"]), xytext=(0, -7 if below else 7), textcoords="offset points",
                         ha="right", va="top" if below else "bottom", fontsize=8, color="black")

    ax = axes[3]
    pos = {n: i for i, n in enumerate(ALL_SIZES)}          # equal spacing of the five sizes
    for m, (label, ls, lw, marker) in METHODS.items():
        s = d[d.method == m].sort_values("N")
        x = s.N.map(pos) + {"node": -0.12, "group": 0.0, "coarse": 0.12}[m]
        bars = None if m == "coarse" else [s.value - s.lo, s.hi - s.value]   # coarse: within QUARTILE_GAP
        ax.errorbar(x, s.value, yerr=bars, color=COMP["I"][0], linestyle=ls, linewidth=lw, marker=marker,
                    markersize=3.5, elinewidth=0.6, capsize=1.5, markeredgewidth=0.7,
                    markerfacecolor="white" if m == "coarse" else COMP["I"][0])
    ax.set_xticks(range(len(ALL_SIZES)))
    ax.set_xticklabels(["0.1", "0.3", "0.5", "1", "2"])
    ax.set_xlim(-0.4, len(ALL_SIZES) - 0.6)
    ax.set_ylim(0, None)
    ax.set_xlabel("Size $N$ (thousands)")
    ax.set_ylabel("Root mean square error")
    ax.set_title("(d) Infected fraction")          # 30 pairs per N: in the caption
    for a in axes:
        a.grid(False)

    handles = [mlines.Line2D([], [], color="black", linewidth=1.1, linestyle="-"),
               mpatches.Patch(color="black", alpha=0.16, linewidth=0)]
    labels = ["Simulation, mean of 100 episodes", "Central 95\\% of episodes"]
    for label, ls, lw, _ in METHODS.values():      # line styles only: (a)-(c) draw no markers
        handles.append(mlines.Line2D([], [], color="black", linewidth=lw, linestyle=ls))
        labels.append(label)
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, columnspacing=1.2,
               handlelength=2.6, handletextpad=0.5)
    fu.save_fig(fig, NAME)

    # The plotted data
    a = rep[["N", "compartment", "epoch", "method", "value", "lo", "hi"]].assign(panel="a-c", n_pairs=np.nan)
    a["instance"] = rep["instance"]
    dd = d.assign(panel="d", compartment="I", epoch=np.nan, instance="all")
    out = pd.concat([a, dd], ignore_index=True)[["panel", "instance", "N", "compartment", "epoch", "method",
                                                 "value", "lo", "hi", "n_pairs"]]
    fu.save_data(out, NAME)

    # Numbers for the text and the manifest
    info = rep[["draw", "topology"]].iloc[0]
    print(f"representative instance: draw {info.draw}, {info.topology}; instances {sorted(rep.instance.unique())}")
    for n in SIZES:
        s = rep[(rep.N == n) & (rep.compartment == "I") & (rep.epoch == 50)].set_index("method")
        print(f"N = {n}: infected share at epoch 50: simulation {s.loc['simulation', 'value']:.3f} "
              f"[{s.loc['simulation', 'lo']:.3f}, {s.loc['simulation', 'hi']:.3f}] (band width "
              f"{s.loc['simulation', 'hi'] - s.loc['simulation', 'lo']:.3f}); node {s.loc['node', 'value']:.3f}, "
              f"group {s.loc['group', 'value']:.3f}, one step per interval {s.loc['coarse', 'value']:.3f}")
    print(d.pivot(index="N", columns="method", values="value").round(4).to_string())


if __name__ == "__main__":
    main()
