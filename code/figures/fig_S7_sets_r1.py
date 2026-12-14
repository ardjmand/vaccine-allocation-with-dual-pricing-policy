"""
Figures S7.1-S7.3 of Supplement S7, redrawn from the revision's runs (old main Figures 6, 9 and 10):
- S7.1 (label fig:stability_regimes): gap to all-free on the three Set B strata, both views;
- S7.2 (label fig:topology_heatmap): gap to all-free of each learner by network family and mean degree
  on Set D, both views (the quantity of hypothesis H-D1);
- S7.3 (label fig:scale_generalization): gap to all-free against network size (Set E, N = 300 to 10,000)
  and against the number of groups (Set G), both views.

    cd code && python -B figures/fig_S7_sets_r1.py

Gaps are means over instances of the per-instance relative difference to all-free, (X_i - AF_i) / AF_i,
in % (the analysis-plan definition, as in the by-set table of the main text). Inputs: S7.1 and S7.3 read
RUN/eval/summary/by_set.csv; S7.2 recomputes the per-cell means from the Set D part files with the
definitions of revision1.regime_tests (G_s1-s5, P_s1-s5, all-free; test episodes 0-4).
Outputs: exhibits/figures/supp_set_B_strata.pdf, supp_set_D_heatmap.pdf, supp_scale.pdf, each with
exhibits/figures/data/<name>.csv. Include widths: 0.94, 0.9 and 1.0 of the 468 pt text width (S7.1 is drawn at
0.94 because its one-row legend of four entries is wider than two panels at 0.9).
A Trust-gated PPO series (ten agents) in
every figure, from RUN/eval/summary/r2p_sets_byset.csv (S7.1, S7.3; revision1.r2p_sets byset) and from the Set D part
files of TGI30_s1-s10 (S7.2, a third column of panels). The series of a stratum or size stay 0.16 (S7.1) or one step
(S7.3) apart and are centered on the tick, so the four earlier series move by half a step; their values do not change.
"""

import re
from datetime import date

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from figure_utils import (DIVERGING_CMAP, POLICY_COLORS, POLICY_LINESTYLES, POLICY_MARKERS, save_data, save_fig,
                          setup_mpl)
from revision1.regime_tests import AF, SET_D, LEARNERS, episode_table, features, gap
from revision1.trust_tests import TGI30
from supp_tex_r1 import SUMMARY

TEXT_W = 468 / 72
SERIES = [("G", "Guided PPO"), ("P", "Pure PPO"), ("H10", "Network heuristic (H = 10)"),
          ("H30", "Network heuristic (H = 30)"), ("TGI30", "Trust-gated PPO")]
KEY = {"G": "G", "P": "P", "H10": "network_heuristic", "H30": "network_heuristic_H30", "TGI30": "TGI30"}
VIEWS = [("net", "Planner's net cost"), ("prov", "Provision-cost view")]
SHORT = {"net": "net cost", "prov": "provision view"}


def style(series):
    k = KEY[series]
    return dict(color=POLICY_COLORS[k], marker=POLICY_MARKERS[k])


def label(text):
    return text.replace("H = ", "$H=").replace(")", "$)") if "H = " in text else text


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def by_set():
    """by_set.csv with the gaps of Trust-gated PPO (ten agents; r2p_sets_byset.csv) as columns TGI30_gap_pct*."""
    t = pd.read_csv(SUMMARY / "by_set.csv")
    tg = pd.read_csv(SUMMARY / "r2p_sets_byset.csv")
    assert (tg.tg_agents == 10).all() and len(tg) == len(t)
    cols = ["TG_gap_pct", "TG_gap_pct_lo", "TG_gap_pct_hi"]
    tg = tg[["set", "view"] + cols].rename(columns={c: "TGI30" + c[2:] for c in cols})
    out = t.merge(tg, on=["set", "view"], how="left", validate="one_to_one")
    assert out["TGI30_gap_pct"].notna().all()
    return out


def plain_label(text):
    """The data label of by_set.csv without the plan codes in parentheses and with the date in words, for
    the published data files: 'opened 2026-12-07 (S-set, ...); not seen ...' -> 'opened 7 December 2026; ...'."""
    out = re.sub(r" \([^)]*\)", "", text)
    out = re.sub(r"(\d{4})-(\d{2})-(\d{2})",
                 lambda m: date(int(m[1]), int(m[2]), int(m[3])).strftime("%d %B %Y").lstrip("0"), out)
    assert "(" not in out and not re.search(r"\b[A-Z]+-[a-z]+\b|\bGF\b", out), out
    return out


def long_rows(t, sets):
    rows = []
    for _, r in t[t.set.isin(sets)].iterrows():
        for s, name in SERIES:
            rows.append(dict(set=r["set"], view=r["view"], n=r["n"], series=name, gap_pct=r[f"{s}_gap_pct"],
                             lo=r[f"{s}_gap_pct_lo"], hi=r[f"{s}_gap_pct_hi"],
                             data_label=plain_label(r["data_label"])))
    return pd.DataFrame(rows)


def strata(plt):
    sets = ["set_B_stable", "set_B_borderline", "set_B_unstable"]
    d = long_rows(by_set(), sets)
    save_data(d, "supp_set_B_strata")
    fig, axes = plt.subplots(1, 2, figsize=(0.94 * TEXT_W, 2.7), sharey=True)
    offsets = (np.arange(len(SERIES)) - (len(SERIES) - 1) / 2) * 0.16
    for ax, (view, title), letter in zip(axes, VIEWS, "ab"):
        ax.axhline(0, color="0.5", lw=0.6, zorder=1)
        for (s, name), dx in zip(SERIES, offsets):
            q = d[(d.view == view) & (d.series == name)].set_index("set").loc[sets]
            x = np.arange(len(sets)) + dx
            ax.errorbar(x, q.gap_pct, yerr=[q.gap_pct - q.lo, q.hi - q.gap_pct], ls="none", ms=4.5,
                        elinewidth=0.8, label=label(name), zorder=3, **style(s))
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels(["Stable", "Borderline", "Unstable"])
        ax.set_xlabel("Set B stratum")
        ax.set_title(f"({letter}) {title}", loc="left")
        ax.grid(axis="y", color="0.9", lw=0.4)
        clean(ax)
    axes[0].set_ylabel("Gap to all free (\\%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    save_fig(fig, "supp_set_B_strata")


FAMILIES = [("renyi", "Erd\\H{o}s--R\\'enyi"), ("barabasi", "Barab\\'asi--Albert"), ("expo", "Exponential degree")]


def heatmap(plt):
    f = features(SET_D)
    ids = list(f.index)
    arms = dict(LEARNERS, TGI30=TGI30)   # Guided PPO and Pure PPO: the first five agents; Trust-gated PPO: ten
    tab = episode_table(SET_D, LEARNERS["G"] + LEARNERS["P"] + TGI30 + [AF], ids)
    rows = []
    for arm in ("G", "P", "TGI30"):
        for view, _ in VIEWS:
            r = 100 * gap(tab, arms[arm], AF, view, ids)
            cell = pd.DataFrame({"topology": f.topology, "avg_deg": f.avg_deg, "gap_pct": r})
            for (top, deg), g in cell.groupby(["topology", "avg_deg"]):
                rows.append(dict(learner=arm, view=view, topology=top, mean_degree=deg, n=len(g),
                                 gap_pct=g.gap_pct.mean()))
    d = pd.DataFrame(rows)
    assert (d.n == 6).all() and len(d) == 3 * 2 * 9
    save_data(d, "supp_set_D_heatmap")
    lim = float(np.ceil(d.gap_pct.abs().max() / 5) * 5)
    cmap = DIVERGING_CMAP
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    degrees = sorted(d.mean_degree.unique())
    fig, axes = plt.subplots(2, 3, figsize=(0.9 * TEXT_W, 4.0), sharex=True, sharey=True)
    for i, (view, _) in enumerate(VIEWS):
        for j, (arm, aname) in enumerate([("G", "Guided PPO"), ("P", "Pure PPO"), ("TGI30", "Trust-gated PPO")]):
            ax = axes[i, j]
            m = (d[(d.learner == arm) & (d.view == view)]
                 .pivot(index="topology", columns="mean_degree", values="gap_pct")
                 .loc[[k for k, _ in FAMILIES], degrees])
            im = ax.imshow(m.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
            for (a, b), v in np.ndenumerate(m.to_numpy()):
                ax.text(b, a, f"{v:.1f}".replace("-", "$-$"), ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 * lim else "0.1")
            ax.set_xticks(range(len(degrees)))
            ax.set_xticklabels([f"{x:g}" for x in degrees])
            ax.set_yticks(range(len(FAMILIES)))
            ax.set_yticklabels([name for _, name in FAMILIES])
            ax.set_title(f"({'abcdef'[3 * i + j]}) {aname}", loc="left")   # three columns: the view names the row
            if j == 0:
                ax.set_ylabel(dict(VIEWS)[view])
            for side in ax.spines.values():
                side.set_visible(False)
            ax.tick_params(length=0)
            if i == 1:
                ax.set_xlabel("Mean degree")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Gap to all free (\\%)")
    cb.outline.set_linewidth(0.4)
    save_fig(fig, "supp_set_D_heatmap")


E_SETS = [("set_E_scale_N300", 300), ("set_E_scale_N500", 500), ("set_E_scale_N1000", 1000),
          ("set_E_scale_N2000", 2000), ("set_E_scale_N5000", 5000), ("set_E_scale_N10000", 10000)]
G_SETS = [("set_G_K10", 10), ("set_G_K15", 15), ("set_G_K20", 20)]


def scale(plt):
    t = by_set()
    d = long_rows(t, [s for s, _ in E_SETS + G_SETS])
    x_of = dict(E_SETS + G_SETS)
    d["x"] = d.set.map(x_of)
    d["family"] = np.where(d.set.str.startswith("set_E"), "Set E (network size)", "Set G (number of groups)")
    d["outside_panel"] = d.set.map(t.drop_duplicates("set").set_index("set").outside_panel)
    save_data(d, "supp_scale")
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 4.6), sharey="row",
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    for i, (view, _) in enumerate(VIEWS):
        for j, (sets, log) in enumerate([(E_SETS, True), (G_SETS, False)]):
            ax = axes[i, j]
            ax.axhline(0, color="0.5", lw=0.6, zorder=1)
            for k, (s, name) in enumerate(SERIES):
                q = d[(d.view == view) & (d.series == name) & d.set.isin([a for a, _ in sets])].dropna(subset=["gap_pct"])
                q = q.sort_values("x")
                if q.empty:
                    continue
                shift = (k - (len(SERIES) - 1) / 2) * (0.035 if log else 0.45)
                x = q.x * 10 ** shift if log else q.x + shift
                ax.errorbar(x, q.gap_pct, yerr=[q.gap_pct - q.lo, q.hi - q.gap_pct], ms=4.5, elinewidth=0.8,
                            lw=1.0, ls=POLICY_LINESTYLES[KEY[s]], label=label(name), zorder=3, **style(s))
            if log:
                ax.set_xscale("log")
                ax.set_xticks([x for _, x in sets])
                ax.set_xticklabels([f"{x:,}" for _, x in sets])
                ax.minorticks_off()
                ax.axvline(1000, color="0.6", lw=0.6, ls=":", zorder=0)
                ax.set_xlabel("Network size $N$ (five groups)")
            else:
                ax.set_xticks([x for _, x in sets])
                ax.set_xlim(7.5, 22.5)
                ax.set_xlabel("Number of groups ($N=1000$)")
            ax.set_title(f"({'abcd'[2 * i + j]}) {'Set E' if log else 'Set G'}, {SHORT[view]}", loc="left")
            ax.grid(axis="y", color="0.9", lw=0.4)
            clean(ax)
        axes[i, 0].set_ylabel("Gap to all free (\\%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    save_fig(fig, "supp_scale")


if __name__ == "__main__":
    plt = setup_mpl()
    strata(plt)
    heatmap(plt)
    scale(plt)
