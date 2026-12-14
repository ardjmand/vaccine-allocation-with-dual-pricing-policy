"""
Supplement Figures S11.1-S11.3 (revision 1): per-seed training curves of every arm of the decaying-weight
design and of pure PPO (the trust-gated arms are in Section S17; pilot runs are never read).

    python -B -m figures.fig_S11_curves_r1        (from code/)

Reads RUN/eval/summary/curves_per_run.csv and curves_reference.csv. Each line is one seed; the
open circle marks the checkpoint chosen on the validation set V.
  fig_S11_main_r1     Guided PPO and Pure PPO, original and new seeds: net cost on V, share free on V,
                      training return and policy entropy
  fig_S11_more_r1     the same four rows for the H = 30-teacher agents, the potential-guided agents, the
                      no-teacher control and tuned pure PPO
  fig_S11_variants_r1 net cost on V of every other arm: other pure-PPO settings and rewards, the seven
                      guidance designs, the six guidance settings and the encoder variants
Each figure writes its plotted data to exhibits/figures/data/<name>.csv.
"""

import re
import textwrap

import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

from figures import figure_utils as fu

WIDTH_IN = 468 / 72.27          # the \linewidth of the elsarticle 3p layout (include width = \linewidth)
PURE_FAMILY = {"P", "PN", "PENT05", "PLR3", "PEP4", "T21a", "PMLP"}
MAIN = [("G", "original agents"), ("GN", "new agents"), ("P", "original agents"), ("PN", "new agents")]
MORE = ["GH", "SH150", "PRIOR150", "PENT05"]
VARIANTS = ["PLR3", "PEP4", "T21a", "PMLP",
            "PRIOR", "NOISY", "KLc", "KICK", "BCT", "DAG", "SHAPE",
            "LAM03", "LAM3", "ANN30", "ANN80", "TEMP05", "TEMP2",
            "MLP", "MLPDEG", "GAT"]
ROWS = [("v_cost_net", "Net cost on V"), ("v_free_share", "Share free on V"),
        ("train_mean_reward", "Training return"), ("train_entropy", "Entropy (nats)")]
# Reference lines on V, in the module's styles (all free is dotted, as in main Figure 4).
REFS = [(k, fu.POLICY_LINESTYLES[k]) for k in ("all_free", "network_heuristic", "network_heuristic_H30")]
THOUSANDS = FuncFormatter(lambda v, _: f"${v:,.0f}$".replace(",", "{,}"))
FAMILY_NAMES = {fu.POLICY_COLORS["G"]: "a guidance arm", fu.POLICY_COLORS["P"]: "a pure-PPO arm"}


def tex(name):
    return re.sub(r"\bH = (\d+)", r"$H=\1$", name)


def ref_label(key):
    return tex("Network heuristic (H = 10)" if key == "network_heuristic" else fu.display(key))


def color(arm):
    return fu.POLICY_COLORS.get(arm, fu.POLICY_COLORS["P" if arm in PURE_FAMILY else "G"])


def draw_seeds(ax, runs, col, arm, with_selected=True):
    c = color(arm)
    for _, r in runs.groupby("run"):
        r = r.sort_values("step")
        ax.plot(r["step"] / 1000, r[col], color=c, lw=0.8, alpha=0.85)
        sel = r[r["selected"]]
        if with_selected and not sel.empty:
            ax.plot(sel["step"] / 1000, sel[col], ls="none", marker="o", mfc="white", mec=c, ms=3.5, mew=0.9)


def draw_refs(ax, ref, col):
    if col not in ("v_cost_net", "v_free_share"):
        return
    for key, ls in REFS:
        if not (col == "v_free_share" and key == "all_free"):
            ax.axhline(ref.loc[key, col], color=fu.POLICY_COLORS[key], ls=ls, lw=0.8)


def finish(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.3, color="0.88")


def legend(fig, arms, by_family=False):
    """One seed line per arm color in the figure (named by arm, or by family for the variant grid), the chosen
    checkpoint and the three reference lines."""
    import matplotlib.lines as ml
    colors = {}
    for a in arms:
        colors.setdefault(color(a), a)
    handles = [ml.Line2D([], [], color=c, lw=0.8,
                         label=f"One agent of {FAMILY_NAMES[c] if by_family else tex(fu.display(a))}")
               for c, a in colors.items()]
    handles += [ml.Line2D([], [], color="0.35", ls="none", marker="o", mfc="white", ms=3.5,
                          label="Checkpoint chosen on V")]
    handles += [ml.Line2D([], [], color=fu.POLICY_COLORS[k], ls=ls, lw=0.8, label=ref_label(k)) for k, ls in REFS]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 if len(handles) <= 6 else 2, frameon=False,
               handlelength=2.6)


def save(fig, curves, ref, arms, name):
    fu.save_fig(fig, name)
    keep = curves[curves["arm"].isin(arms)]
    fu.save_data(pd.concat([keep, ref.reset_index().assign(arm="reference", run=lambda d: d["policy"])],
                           ignore_index=True), name)


def metric_grid(plt, curves, ref, arms, titles, name):
    fig, axes = plt.subplots(len(ROWS), len(arms), figsize=(WIDTH_IN, 6.6), sharex=True, sharey="row")
    for j, arm in enumerate(arms):
        runs = curves[curves["arm"] == arm]
        for i, (col, ylabel) in enumerate(ROWS):
            ax = axes[i, j]
            draw_refs(ax, ref, col)
            draw_seeds(ax, runs, col, arm, with_selected=col in ("v_cost_net", "v_free_share"))
            finish(ax)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(ROWS) - 1:
                ax.set_xlabel("Steps (thousands)")
        axes[0, j].set_title(f"({chr(97 + j)}) {titles[j]}", fontsize=8, loc="left")
    axes[0, 0].set_ylim(9500, 14500)
    axes[0, 0].yaxis.set_major_formatter(THOUSANDS)
    axes[1, 0].set_ylim(-0.03, 1.03)
    axes[0, 0].set_xlim(0, 155)
    axes[0, 0].xaxis.set_major_locator(MultipleLocator(50))
    legend(fig, arms)
    save(fig, curves, ref, arms, name)


def variant_grid(plt, curves, ref, name):
    nrow, ncol = 4, 5
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH_IN, 7.4), sharey=True)
    for k, arm in enumerate(VARIANTS):
        ax = axes.flat[k]
        runs = curves[curves["arm"] == arm]
        draw_refs(ax, ref, "v_cost_net")
        draw_seeds(ax, runs, "v_cost_net", arm)
        finish(ax)
        ax.set_title("\n".join(textwrap.wrap(f"({chr(97 + k)}) {tex(fu.display(arm))}", 19)), fontsize=8, loc="left")
        ax.set_xlim(0, runs["step"].max() / 1000 * 1.04)
        ax.xaxis.set_major_locator(MultipleLocator(50))
        if k % ncol == 0:
            ax.set_ylabel("Net cost on V")
        if k >= len(VARIANTS) - ncol:
            ax.set_xlabel("Steps (thousands)")
    axes.flat[0].set_ylim(9500, 14500)
    axes.flat[0].yaxis.set_major_formatter(THOUSANDS)
    legend(fig, VARIANTS, by_family=True)
    save(fig, curves, ref, VARIANTS, name)


def main():
    plt = fu.setup_mpl()
    curves = pd.read_csv(fu.REV_EVAL_DIR / "summary" / "curves_per_run.csv")
    assert not curves["run"].str.contains("PIL").any()
    ref = pd.read_csv(fu.REV_EVAL_DIR / "summary" / "curves_reference.csv").set_index("policy")
    metric_grid(plt, curves, ref, [a for a, _ in MAIN], [f"{fu.display(a)},\n{q}" for a, q in MAIN],
                "fig_S11_main_r1")
    # A long title breaks before its parenthesis, never inside it ("Guided PPO" / "(H = 30 teacher)").
    metric_grid(plt, curves, ref, MORE, [tex(fu.display(a)).replace(" (", "\n(") if " (" in fu.display(a)
                                         else "\n".join(textwrap.wrap(tex(fu.display(a)), 18)) for a in MORE],
                "fig_S11_more_r1")
    variant_grid(plt, curves, ref, "fig_S11_variants_r1")


if __name__ == "__main__":
    main()
