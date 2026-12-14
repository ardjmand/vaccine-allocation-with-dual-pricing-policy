"""
Figure S4.1 (label fig:supp_rewiring): paired change in the guided agents' mean cost when the observed
edges are rewired, against the rewired fraction f, for both rewiring types and both cost views.

    cd code && python -B figures/fig_S4_rewiring_r1.py

Input: RUN/eval/summary/rewiring.csv: Guided PPO (G_s1-s5) on Set A, test episodes 0-4,
each rewired run against its own unperturbed episodes; two-level 95% intervals (seeds, then instances).
At f = 0 the change is zero by construction. Drawn at 0.9 of the 468 pt text width.
Trust-gated PPO (TGI30_s1-s10) was rewired at f = 1 only; its two points come
from RUN/eval/summary/r2p_robust_rewiring.csv (revision1/r2p_robust.py) and are drawn just right of f = 1, so that
they do not hide the Guided PPO points there.
Outputs: exhibits/figures/supp_rewiring.pdf and exhibits/figures/data/supp_rewiring.csv.
"""

import pandas as pd

from figure_utils import (ACCENT_BLUE, ACCENT_OCHRE, MARGIN_GRAY, POLICY_COLORS, POLICY_MARKERS, save_data, save_fig,
                          setup_mpl)
from supp_tex_r1 import SUMMARY

WIDTH_IN = 0.9 * 468 / 72
# The rewiring types are not policies, so they take the two neutral accents (blue and ochre), not a policy color.
TYPES = [("degree-preserving", "Guided PPO, degree-preserving", ACCENT_BLUE, "o", "-"),
         ("random", "Guided PPO, random", ACCENT_OCHRE, "s", "--")]
# Trust-gated PPO at f = 1 only: drawn at f = 1 + offset, filled for degree-preserving and open for random rewiring
TG_POINTS = [("degree-preserving", 0.06, POLICY_COLORS["TGI30"]), ("random", 0.12, "white")]
VIEWS = [("net", "Planner's net cost"), ("provision", "Provision-cost view")]
MARGIN = 2.0   # the +-2% margin fixed before the experiments


def main():
    t = pd.read_csv(SUMMARY / "rewiring.csv")
    t = t[t.arm == "G"].copy()
    assert set(t.f) == {0.1, 0.25, 0.5, 1.0} and (t.n_seeds == 5).all()
    zero = [dict(arm="G", rewiring=k, f=0.0, view=v, pct=0.0, pct_lo=0.0, pct_hi=0.0)
            for k, *_ in TYPES for v, _ in VIEWS]
    t = pd.concat([pd.DataFrame(zero), t], ignore_index=True).sort_values(["view", "rewiring", "f"])
    tg = pd.read_csv(SUMMARY / "r2p_robust_rewiring.csv").sort_values(["view", "rewiring"])
    assert set(tg.arm) == {"TGI30"} and set(tg.f) == {1.0} and (tg.n_seeds == 10).all()
    save_data(pd.concat([t, tg])[["arm", "rewiring", "f", "view", "n_seeds", "mean_variant", "mean_reference", "pct",
                                  "pct_lo", "pct_hi", "margin_class"]], "supp_rewiring")

    plt = setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.15), sharey=True)
    for ax, (view, title), letter in zip(axes, VIEWS, "ab"):
        ax.axhspan(-MARGIN, MARGIN, color=MARGIN_GRAY, lw=0, zorder=0)
        ax.axhline(0, color="0.5", lw=0.5, zorder=1)
        for kind, label, color, marker, ls in TYPES:
            d = t[(t.view == view) & (t.rewiring == kind)]
            ax.fill_between(d.f, d.pct_lo, d.pct_hi, color=color, alpha=0.18, lw=0, zorder=2)
            ax.plot(d.f, d.pct, color=color, marker=marker, ls=ls, label=label, zorder=3)
        for kind, dx, face in TG_POINTS:
            r = tg[(tg.view == view) & (tg.rewiring == kind)].iloc[0]
            ax.errorbar(1.0 + dx, r.pct, yerr=[[r.pct - r.pct_lo], [r.pct_hi - r.pct]], fmt=POLICY_MARKERS["TGI30"],
                        color=POLICY_COLORS["TGI30"], mfc=face, elinewidth=0.8, zorder=4,
                        label=f"Trust-gated PPO, {kind}")
        ax.set_xlim(-0.05, 1.17)
        ax.set_xlabel(r"Rewired fraction of observed edges, $f$")
        ax.set_xticks([0, 0.1, 0.25, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.1", "0.25", "0.5", "1"])
        ax.set_ylim(-2.6, 2.6)
        ax.set_title(f"({letter}) {title}", loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Change in mean cost (\\%)")
    axes[0].text(0.98, MARGIN - 0.15, r"$\pm2\%$ margin", ha="right", va="top", fontsize=8, color="0.35")
    for ax, which in zip(axes, ("Guided", "Trust-gated")):   # Guided PPO lines in (a), Trust-gated points in (b)
        h, lab = ax.get_legend_handles_labels()
        ax.legend([x for x, y in zip(h, lab) if y.startswith(which)], [y for y in lab if y.startswith(which)],
                  loc="lower right", frameon=False)
    save_fig(fig, "supp_rewiring")


if __name__ == "__main__":
    main()
