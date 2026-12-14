"""
Supplement Figure S13.1 (revision 1; replaces the submitted Figure 11): share of groups designated free
(a) at each epoch on Set A and (b) on the three Set B strata, for both learners and both heuristics.

    python -B -m figures.fig_S13_behavior_r1        (from code/)

Reads RUN/eval/summary/behavior_epoch_profile.csv and behavior_arms.csv. Learners: the five
original seeds of each arm (G_s1-5, P_s1-5), the seeds of the agreement analysis. Writes
exhibits/figures/fig_S13_share_free_r1.pdf and exhibits/figures/data/fig_S13_share_free_r1.csv.
Trust-gated PPO (TGI30_s1-10, ten agents) from r2p_behavior_epoch_profile.csv and
r2p_behavior_arms.csv of revision1.r2p_behavior, read next to the stored files.
"""

import re

import pandas as pd

from figures import figure_utils as fu

WIDTH_IN = 468 / 72.27          # the \linewidth of the elsarticle 3p layout (include width = \linewidth)
ARMS = ["G", "P", "TGI30", "network_heuristic", "network_heuristic_H30"]
STRATA = [("set_B_stable", "Stable"), ("set_B_borderline", "Borderline"), ("set_B_unstable", "Unstable")]


def label(arm):
    name = "Network heuristic (H = 10)" if arm == "network_heuristic" else fu.display(arm)
    return re.sub(r"\bH = (\d+)", r"$H=\1$", name)


def main():
    plt = fu.setup_mpl()
    read = lambda *names: pd.concat([pd.read_csv(fu.REV_EVAL_DIR / "summary" / n) for n in names],  # noqa: E731
                                    ignore_index=True)
    prof = read("behavior_epoch_profile.csv", "r2p_behavior_epoch_profile.csv")
    arms = read("behavior_arms.csv", "r2p_behavior_arms.csv")
    prof = prof[(prof["scope"] == "set_A_main") & prof["arm"].isin(ARMS)]
    strata = arms[arms["scope"].isin([s for s, _ in STRATA]) & arms["arm"].isin(ARMS)]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.63), gridspec_kw=dict(width_ratios=[1.55, 1]))
    for arm in ARMS:
        p = prof[prof["arm"] == arm].sort_values("epoch")
        ax_a.plot(p["epoch"], p["share_free"], color=fu.POLICY_COLORS[arm], ls=fu.POLICY_LINESTYLES[arm],
                  marker=fu.POLICY_MARKERS[arm], markevery=5, ms=4, lw=1.1, label=label(arm))
    ax_a.set_xlabel("Decision epoch")
    ax_a.set_ylabel("Share of groups designated free")
    ax_a.set_xlim(0, prof["epoch"].max())

    offsets = dict(zip(ARMS, [-0.28, -0.14, 0.0, 0.14, 0.28]))
    for arm in ARMS:
        s = strata[strata["arm"] == arm].set_index("scope").loc[[k for k, _ in STRATA]]
        x = [i + offsets[arm] for i in range(len(STRATA))]
        yerr = None
        if s["n_seeds"].iloc[0] > 1:
            yerr = [s["share_free"] - s["share_free_seed_min"], s["share_free_seed_max"] - s["share_free"]]
        ax_b.errorbar(x, s["share_free"], yerr=yerr, fmt=fu.POLICY_MARKERS[arm], color=fu.POLICY_COLORS[arm],
                      ms=4.5, elinewidth=0.8, capsize=2, label=label(arm))
    ax_b.set_xticks(range(len(STRATA)), [n for _, n in STRATA])
    ax_b.set_xlabel("Set B stratum")
    ax_b.set_xlim(-0.5, len(STRATA) - 0.5)
    for ax, letter in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", lw=0.3, color="0.85")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.0, 1.02, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.6)

    name = "fig_S13_share_free_r1"
    fu.save_fig(fig, name)
    data = pd.concat([
        prof.assign(panel="a: Set A, share free per epoch")[["panel", "scope", "arm", "epoch", "share_free",
                                                              "n_running_episodes", "data_note"]],
        strata.assign(panel="b: Set B strata, time-averaged share free")[
            ["panel", "scope", "arm", "n_seeds", "share_free", "share_free_seed_min", "share_free_seed_max",
             "data_note"]],
    ], ignore_index=True)
    fu.save_data(data, name)


if __name__ == "__main__":
    main()
