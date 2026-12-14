"""
Main Figure 6 of revision 1: the guided agents' gain over pure PPO against the quality of their teacher, on the
first test set, with the no-teacher control.

    python -B figures/fig_pattern_r1.py        # run from code/

Reads RUN/eval/summary/pattern.csv and pattern_rho.csv, and
r2p_first_pattern.csv (revision1.r2p_first gf: Trust-gated PPO, ten agents, minus pure PPO; its teacher
quality column must equal pattern.csv's).
Writes, in one run:
- exhibits/figures/pattern_r1.pdf (2 x 4 panels, one per set of the first test set; drawn at \\linewidth = 468 pt);
- exhibits/figures/pattern_pooled_r1.pdf (fallback 3: one panel with all 704 instances; drawn at 0.5\\linewidth);
- exhibits/figures/data/pattern_r1.csv (the plotted data of both).

Planner's net cost. Per instance: on the horizontal axis, the network heuristic with H = 10 minus all-free on the
separate gate episodes 200-209, in % of the all-free cost (negative: the teacher beat all-free); on the vertical
axis, the agent minus pure PPO on the test episodes, in % of the all-free cost (negative: the agent is cheaper),
for the trained guided agents (Guided PPO, ten seeds), Trust-gated PPO (ten seeds, TGI30_s1-s10) and the
no-teacher control (five seeds, PRIOR150_s1-s5), each the mean over its seeds. Light points: instances. Lines: medians of the vertical value within equal-count
bins of the horizontal value (10 bins in a set with more than 100 instances, else 5; in the pooled panel 10 bins
over all 704), drawn at the median horizontal value of each bin. Above each panel, keyed by each agent's marker:
the within-set Spearman correlation (mid-ranks), and in the pooled panel its mean over the sets weighted by their
instances. The values sit outside the axes, so they cover no data mark.

Ties. The script computes the correlations from pattern.csv after the tie rule
(a difference within 1e-6 of the instance's all-free cost counts as 0), and plots the same values.
pattern_rho.csv ranks the 54 instances where the control and pure PPO cost exactly the same by floating-point
noise (at most 5.3e-13: the mean of five equal costs minus the mean of ten), which changes four printed per-set
values of the control by 0.01-0.04 (G1 check, finding G1-01). The guided agents have no such noise: the script asserts
that their values equal pattern_rho.csv within 1e-12.
"""

import matplotlib.lines as mlines
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea

import figure_utils as fu
from revision1.guidance_tests import rho_bar, spearman

NAME, NAME_POOLED = "pattern_r1", "pattern_pooled_r1"
SUMMARY = fu.REV_EVAL_DIR / "summary"
WIDTH_IN = 468 / 72                     # \linewidth of elsarticle 3p
SETS = {  # set: panel title
    "set_A_prime": "Set A$'$", "set_B_stable": "Set B-stable", "set_B_borderline": "Set B-borderline",
    "set_B_unstable": "Set B-unstable", "set_C_threshold_grid": "Set C", "set_D_topology_grid": "Set D",
    "set_E_scale_N1000": "Set E ($N = 1{,}000$)", "set_F_lowprev": "Set F",
}
AGENTS = {"guided": ("G10", "x_guided_net"), "trust": ("TGI30", "x_trust_net"), "control": ("PRIOR150", "x_control_net")}
POOLED = "all (weighted by instances per set)"     # the set name of the weighted mean in pattern_rho.csv
TIE = 1e-6                                          # tie rule, in units of the instance's all-free cost
X_LABEL = r"Network heuristic ($H = 10$) minus all-free (\% of all-free cost)"
Y_LABEL = "Agent minus pure PPO\n(\\% of all-free cost)"


def binned_medians(tq, x, k):
    """Equal-count bins of tq (sorted order): median tq and median x per bin."""
    order = np.argsort(tq, kind="stable")
    return [(float(np.median(tq[i])), float(np.median(x[i])), len(i)) for i in np.array_split(order, k)]


def tied(values):
    """The values with the tie rule applied: a difference within TIE of the all-free cost is exactly 0."""
    v = np.asarray(values, dtype=float).copy()
    v[np.abs(v) <= TIE] = 0.0
    return v


def correlations(df, view):
    """Within-set Spearman (mid-ranks) of each agent's x against tq, per set and weighted by instances (POOLED)."""
    tq, sets = tied(df[f"tq_{view}"]), df["set"].to_numpy()
    groups = [np.flatnonzero(sets == s) for s in SETS]
    out = {}
    for agent in AGENTS:
        x = tied(df[f"x_{agent}_{view}"])
        out.update({(agent, s): float(spearman(x[g], tq[g])) for s, g in zip(SETS, groups)})
        out[(agent, POOLED)] = float(rho_bar([(x[g], tq[g]) for g in groups]))
    return out


def value_row(ax, values, lead=None):
    """Centred above the axes: each agent's marker and its correlation, 8 pt (outside the data area)."""
    kids = [TextArea(lead, textprops=dict(fontsize=8))] if lead else []
    for agent, (arm, _) in AGENTS.items():
        c = fu.POLICY_COLORS[arm]
        key = DrawingArea(6, 6, 0, 0)
        key.add_artist(mlines.Line2D([3], [3], color=c, marker=fu.POLICY_MARKERS[arm], markersize=3.5,
                                     markeredgewidth=0.6, markeredgecolor="black" if agent == "control" else c))
        kids.append(HPacker(children=[key, TextArea(f"{values[agent]:.2f}", textprops=dict(fontsize=8))],
                            align="center", pad=0, sep=1.5))
    place = mtransforms.offset_copy(ax.transAxes, fig=ax.figure, y=2, units="points")
    ax.add_artist(AnchoredOffsetbox(loc="lower center", child=HPacker(children=kids, align="center", pad=0, sep=7),
                                    pad=0, borderpad=0, frameon=False, bbox_to_anchor=(0.5, 1.0),
                                    bbox_transform=place))


def draw(ax, df, k, values, rows, panel, lead=None):
    tq = 100 * df["tq_net"].to_numpy()
    for agent, (arm, col) in AGENTS.items():
        x = 100 * df[col].to_numpy()
        color, marker, ls = fu.POLICY_COLORS[arm], fu.POLICY_MARKERS[arm], fu.POLICY_LINESTYLES[arm]
        ax.scatter(tq, x, s=3, marker=marker, color=color, alpha=0.3, linewidths=0, zorder=2)
        med = binned_medians(tq, x, k)
        ax.plot([m[0] for m in med], [m[1] for m in med], color=color, linestyle=ls, marker=marker, markersize=3.5,
                linewidth=1.2, markeredgewidth=0.6, markeredgecolor="black" if agent == "control" else color,
                zorder=3)
        rows += [dict(panel=panel, series="instance", agent=agent, instance=i, teacher_minus_af_pct=t, agent_minus_pure_pct=v)
                 for i, t, v in zip(df["instance"], tq, x)]
        rows += [dict(panel=panel, series="bin median", agent=agent, teacher_minus_af_pct=t, agent_minus_pure_pct=v,
                      n_in_bin=n) for t, v, n in med]
        rows.append(dict(panel=panel, series="within-set Spearman" if lead is None else
                         "within-set Spearman, mean weighted by instances", agent=agent, spearman=values[agent]))
    ax.axhline(0, color="#999999", linewidth=0.5, zorder=1)
    ax.axvline(0, color="#999999", linewidth=0.5, zorder=1)
    value_row(ax, values, lead)
    ax.grid(False)


def legend(fig):
    """One entry per agent (line and marker of the binned medians); the caption explains the light points."""
    handles, labels = [], []
    for agent, (arm, _) in AGENTS.items():
        c, m, ls = fu.POLICY_COLORS[arm], fu.POLICY_MARKERS[arm], fu.POLICY_LINESTYLES[arm]
        handles.append(mlines.Line2D([], [], color=c, linestyle=ls, marker=m, markersize=3.5, linewidth=1.2,
                                     markeredgewidth=0.6, markeredgecolor="black" if agent == "control" else c))
        labels.append(fu.DISPLAY_NAMES[arm])
    fig.legend(handles, labels, loc="outside upper center", ncol=len(AGENTS), frameon=False, columnspacing=2.0,
               handlelength=2.6, handletextpad=0.5)


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    df = pd.read_csv(SUMMARY / "pattern.csv")
    stored = pd.read_csv(SUMMARY / "pattern_rho.csv").set_index(["view", "agent", "set"])["rho"]
    assert len(df) == 704 and set(df.set) == set(SETS) and df.instance.is_unique
    tg = pd.read_csv(SUMMARY / "r2p_first_pattern.csv")
    assert (tg["instance"] == df["instance"]).all()
    for v in ("net", "prov"):
        assert np.allclose(tg[f"tq_{v}"], df[f"tq_{v}"], rtol=0, atol=1e-12)   # the same teacher quality
        df[f"x_trust_{v}"] = tg[f"x_trust_{v}"]
    rho = {v: correlations(df, v) for v in ("net", "prov")}
    for v, table in rho.items():
        for (agent, s), r in table.items():
            if agent == "guided":
                assert abs(r - stored[(v, agent, s)]) < 1e-12, f"{v}, {s}: {r} differs from pattern_rho.csv"
    for col in [c for c in df.columns if c.startswith(("tq_", "x_"))]:
        df[col] = tied(df[col])                    # plot the values that the correlations use
    rows = []

    fig, axes = plt.subplots(2, 4, figsize=(WIDTH_IN, 4.0))
    for ax, (s, title), letter in zip(axes.flat, SETS.items(), "abcdefgh"):
        sub = df[df.set == s]
        k = 10 if len(sub) > 100 else 5
        draw(ax, sub, k, {a: rho["net"][(a, s)] for a in AGENTS}, rows, s)
        ax.set_title(f"({letter}) {title}", pad=13)
    fig.supxlabel(X_LABEL, fontsize=9)
    fig.supylabel(Y_LABEL, fontsize=9)
    legend(fig)
    fu.save_fig(fig, NAME)

    fig, ax = plt.subplots(1, 1, figsize=(WIDTH_IN / 2, 3.05))
    draw(ax, df, 10, {a: rho["net"][(a, POOLED)] for a in AGENTS}, rows, "pooled", lead="Mean within-set Spearman")
    ax.set_xlabel("Network heuristic ($H = 10$) minus\nall-free (\\% of all-free cost)")
    ax.set_ylabel(Y_LABEL)
    legend(fig)
    fu.save_fig(fig, NAME_POOLED)

    fu.save_data(pd.DataFrame(rows), NAME)

    # Numbers for the text and the manifest (with the tie rule; pattern_rho.csv in brackets)
    for v, table in rho.items():
        for (agent, s), r in table.items():
            ref = f" [{stored[(v, agent, s)]:.4f}]" if (v, agent, s) in stored.index else ""
            print(f"{v:4s} {agent:7s} {s:36s} {r:.4f}{ref}")


if __name__ == "__main__":
    main()
