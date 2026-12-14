"""
Supplement Figure S17.1: per-seed validation curves of the two trust-gated arms.

    python -B figures/fig_S17_trust_curves_r1.py      # run from code/; about 10 seconds (LaTeX text)

Reads RUN/eval/summary/curves_per_run.csv and curves_reference.csv (written by revision1/curves_r1.py; the
pilot runs are not in them) and draws a 2 x 2 grid: columns Trust-gated PPO (H = 30 teacher) and the
exploratory trust-gated agents with the H = 10 teacher; rows the planner's net cost and the provision-cost
view on the validation set V. Each line is one agent (one training seed); the marker is the checkpoint chosen on V (lowest mean
planner's net cost). Writes exhibits/figures/fig_S17_trust_curves_r1.pdf and exhibits/figures/data/fig_S17_trust_curves_r1.csv.
Drawn at its include width, \\linewidth of the 3p layout (468 pt).
"""

import re

import matplotlib.lines as mlines
from matplotlib.ticker import FuncFormatter
import pandas as pd

from figure_utils import DISPLAY_NAMES, PAPER_FIG_DIR, POLICY_COLORS, POLICY_LINESTYLES, REPO, save_data, setup_mpl
from revision1.settings import EVAL_DIR

NAME = "fig_S17_trust_curves_r1"
WIDTH_IN = 468 / 72.27  # \linewidth of the elsarticle 3p layout
ARMS = ["TGI30", "TGI10x"]
CHOSEN = "o"  # one neutral marker for the chosen checkpoint in every panel; its fill is the arm's color
TEACHER = {"TGI30": "network_heuristic_H30", "TGI10x": "network_heuristic"}
VIEWS = [("v_cost_net", "Planner's net cost\non V (units)"), ("v_cost_prov", "Provision-cost view\non V (units)")]
REF_STYLE = {  # reference lines: color, line style
    # Not the module's all-free pattern (4, 2): it is close to the dashes of the H = 10 heuristic, which panels
    # (b) and (d) also draw. Dotted lines are free in this figure (no all-paid line).
    "all_free": (POLICY_COLORS["all_free"], (0, (1, 1.5))),
    "network_heuristic_H30": (POLICY_COLORS["network_heuristic_H30"], POLICY_LINESTYLES["network_heuristic_H30"]),
    "network_heuristic": (POLICY_COLORS["network_heuristic"], POLICY_LINESTYLES["network_heuristic"]),
}


def tex(name):
    """A display name with its horizon typeset as math."""
    return re.sub(r"H = (\d+)", r"$H=\1$", name)


REF_LABEL = {"all_free": DISPLAY_NAMES["all_free"], "network_heuristic_H30": tex(DISPLAY_NAMES["network_heuristic_H30"]),
             "network_heuristic": tex(DISPLAY_NAMES["network_heuristic"] + " (H = 10)")}
ARM_LABEL = {"TGI30": tex(DISPLAY_NAMES["TGI30_teacher"]) + ", one line per agent",  # agents, not seeds
             "TGI10x": tex(DISPLAY_NAMES["TGI10x_exploratory"]) + ", one line per agent"}


def main():
    summary = EVAL_DIR / "summary"
    cur = pd.read_csv(summary / "curves_per_run.csv")
    cur = cur[cur["arm"].isin(ARMS)].copy()
    assert not cur["run"].str.contains("PIL").any()
    assert cur.groupby("arm")["run"].nunique().to_dict() == {"TGI30": 10, "TGI10x": 10}
    assert (cur.groupby("run")["selected"].sum() == 1).all()
    assert not cur["seen_before_plan"].any() and (cur["exploratory"] == (cur["arm"] == "TGI10x")).all()
    ref = pd.read_csv(summary / "curves_reference.csv").set_index("policy")

    plt = setup_mpl()
    plt.rcParams["savefig.bbox"] = None  # keep the page at the include width; constrained layout sets the margins
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.3), sharex=True, sharey="row")
    for c, arm in enumerate(ARMS):
        color, ls = POLICY_COLORS[arm], POLICY_LINESTYLES[arm]
        for r, (col, ylab) in enumerate(VIEWS):
            ax = axes[r, c]
            for run, g in cur[cur["arm"] == arm].groupby("run"):
                g = g.sort_values("step")
                ax.plot(g["step"] / 1000, g[col], color=color, ls=ls, lw=0.7, alpha=0.85)
                s = g[g["selected"]]
                ax.plot(s["step"] / 1000, s[col], ls="none", marker=CHOSEN, ms=4.5, mew=0.6, mfc=color,
                        mec="black", zorder=3)
            for pol in ["all_free", TEACHER[arm]]:
                rc, rls = REF_STYLE[pol]
                ax.axhline(ref.loc[pol, col], color=rc, ls=rls, lw=1.0, zorder=1)
            ax.grid(axis="y", lw=0.3, color="#D9D9D9")
            ax.set_axisbelow(True)
            ax.text(0.02, 0.96, f"({'abcd'[2 * r + c]})", transform=ax.transAxes, va="top", ha="left")
            if c == 0:
                ax.set_ylabel(ylab)
                lo = min(cur[col].min(), ref.loc[["all_free", "network_heuristic", "network_heuristic_H30"], col].min())
                hi = max(cur[col].max(), ref.loc[["all_free", "network_heuristic", "network_heuristic_H30"], col].max())
                ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.2 * (hi - lo))  # headroom for the panel letters
            if r == 1:
                ax.set_xlabel("Training steps (thousands)")
                ax.set_xticks([0, 50, 100, 150])
    for ax in axes.flat:
        ax.set_xlim(0, 156)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}".replace(",", "{,}")))

    handles = [mlines.Line2D([], [], color=POLICY_COLORS[a], ls=POLICY_LINESTYLES[a], lw=0.9, label=ARM_LABEL[a])
               for a in ARMS]
    handles.append(mlines.Line2D([], [], color="#BFBFBF", ls="none", marker=CHOSEN, ms=4.5, mew=0.6, mec="black",
                                 label="Checkpoint chosen on V"))
    handles += [mlines.Line2D([], [], color=REF_STYLE[p][0], ls=REF_STYLE[p][1], lw=1.0, label=REF_LABEL[p])
                for p in ["all_free", "network_heuristic_H30", "network_heuristic"]]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, handlelength=3.2,
               columnspacing=1.5)

    data = cur[["run", "arm", "step", "v_cost_net", "v_cost_prov", "selected", "exploratory"]].copy()
    refs = ref.loc[["all_free", "network_heuristic_H30", "network_heuristic"], ["v_cost_net", "v_cost_prov"]]
    refs = refs.reset_index().rename(columns={"policy": "run"}).assign(arm="reference")
    save_data(pd.concat([data, refs], ignore_index=True), NAME)
    out = PAPER_FIG_DIR / f"{NAME}.pdf"
    fig.savefig(out, metadata={"CreationDate": None})  # no time stamp, so that a rerun writes the same bytes
    print(f"  fig : {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
