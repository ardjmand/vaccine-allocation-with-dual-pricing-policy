"""
Supplement Section S15 (robustness details).

    python -B figures/tab_S15_robustness_r1.py      # run from code/; a few seconds

Reads the stored robustness summaries (RUN/eval/summary/robust_change.csv, robust_gap_af.csv,
robust_variants.csv and robust.json; written by revision1/robustness.py) and writes four fragments to
exhibits/tables/:
- tab_S15_1_robust_net.tex: degraded information and misspecified price sensitivity, planner's net cost
  (the former main robustness table): change against each policy's own unperturbed episodes (ratio of
  means with interval; mean of per-instance ratios; counts; Wilcoxon), breakthroughs, gap to all-free;
- tab_S15_2_robust_provision.tex: the same under the provision-cost view;
- tab_S15_3_robust_variants.tex: the model variants (lasting immunity, breakthrough recovery, dose caps),
  planner's net cost, with the view-independent behavior columns;
- tab_S15_4_robust_variants_provision.tex: the model variants under the provision-cost view.
Also reads the Trust-gated PPO rows (ten agents) of r2p_robust_change.csv and
r2p_robust_gap_af.csv, the pure-PPO and Trust-gated variant gaps of r2p_robust_gap_af.csv, and the variant rows of
all eight policies with their ranks among eight from r2p_robust_variants.csv (revision1/r2p_robust.py).
"""

import json
import math

import pandas as pd

from supp_tex_r1 import SUMMARY, cig, num, tex_name, write_fragment

INFO = ["misreport-0.1", "misreport-0.25", "delay-1"]
DSPEC = ["dbias-0.5", "dbias-0.8", "dbias-1.25", "dbias-1.5", "dnoise-0.5"]
CONDITIONS = {
    "none": "Full information (no perturbation)",
    "misreport-0.1": r"10\% of node states misreported",
    "misreport-0.25": r"25\% of node states misreported",
    "delay-1": "One-epoch reporting delay",
    "dbias-0.5": r"Observed price sensitivity $\times\,0.5$",
    "dbias-0.8": r"Observed price sensitivity $\times\,0.8$",
    "dbias-1.25": r"Observed price sensitivity $\times\,1.25$",
    "dbias-1.5": r"Observed price sensitivity $\times\,1.5$",
    "dnoise-0.5": r"Observed price sensitivity $\times$ a log-normal factor per group ($\sigma=0.5$)",
}
POLICIES = ["G", "P", "TGI30", "network_heuristic", "threshold_rule_paid", "price_sensitive_free", "composite_score"]
VARIANTS = {
    "sirv": "Lasting immunity after recovery",
    "btv": "Breakthrough recovery to the vaccinated state",
    "cap05": r"Dose cap: 5\% of $N$ per decision interval",
    "cap10": r"Dose cap: 10\% of $N$ per decision interval",
}
VARIANT_POLICIES = ["G", "P", "TGI30", "all_free", "all_paid", "composite_score", "network_heuristic", "matching"]
VIEWS = {"net": "planner's net cost", "provision": "provision-cost view"}
DEC = 2  # decimals of the percentages


def val_ci(x, lo, hi, dec):
    """Value with its interval; a bound that rounds to zero gets more decimals, so that its sign shows."""
    return f"{num(x, dec)} {cig(lo, hi, dec)}"


def name(policy, variant=None):
    """Display name from figure_utils; the H = 10 heuristic carries its horizon, and under a model
    variant its mean field (base or matching)."""
    if policy == "matching":
        return tex_name(f"network_heuristic_{variant}")
    if policy == "network_heuristic" and variant is not None:
        return tex_name("network_heuristic_base_mf")
    return tex_name(policy, h10_suffix=True)


def pval(p):
    """The printed form of a p-value: two significant digits from 0.001 up,
    a power of ten below."""
    if p != p:
        return "--"
    if p >= 1e-3:
        r = float(f"{p:.2g}")
        return f"{r:.{max(0, 1 - math.floor(math.log10(r)))}f}"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def counts(r):
    return f"{int(r.n_lower)}/{int(r.n_higher)}/{int(r.n_ties)}"


def float_text(caption, label, colspec, head, rows, note, sep="3pt"):
    return "\n".join([
        r"\begin{table}[!htbp]", r"\centering",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\footnotesize", rf"\setlength{{\tabcolsep}}{{{sep}}}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule", head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}",
        r"\end{table}"])


def info_table(view, change, gap):
    """Table S15.1 (planner's net cost) or S15.2 (provision-cost view)."""
    ch = change[change.view == view].set_index(["condition", "policy"])
    gp = gap[gap.view == view].set_index(["condition", "policy"])
    af_mean = gp["mean_all_free"].loc["none"].iloc[0]
    assert (gp.loc[["none"] + INFO + DSPEC, "mean_all_free"] == af_mean).all()  # all-free reads no information
    n_ratio = ch["n_ratio_instances"]
    scale_invariant = ["price_sensitive_free", "composite_score"]  # unchanged when every d_g has the same factor
    for cond in [c for c in DSPEC if c.startswith("dbias")]:
        for pol in scale_invariant:
            c = ch.loc[(cond, pol)]
            assert c.pct_ratio_of_means == 0 and c.n_ties == 100 and c.mean_perturbed == c.mean_base
    net = view == "net"
    ncol = 7 if net else 6
    rows = []
    for cond in ["none"] + INFO + DSPEC:
        rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{CONDITIONS[cond]}}}}} \\")
        pols = POLICIES[:4] if cond in INFO else POLICIES[:5] if cond.startswith("dbias") else POLICIES
        for pol in pols:
            g = gp.loc[(cond, pol)]
            gap_cell = val_ci(g.pct_of_all_free, g.pct_lo, g.pct_hi, DEC)
            if cond == "none":
                cells = ["--", "--", "--", "--"]
            else:
                c = ch.loc[(cond, pol)]
                assert abs(c.bt_perturbed - g.bt_policy) < 1e-9 and abs(c.mean_perturbed - g.mean_policy) < 1e-6
                cells = [val_ci(c.pct_ratio_of_means, c.pct_lo, c.pct_hi, DEC), num(c.pct_mean_of_ratios, DEC),
                         counts(c), pval(c.p_wilcoxon)]
            cells += ([num(g.bt_policy, 1)] if net else []) + [gap_cell]
            rows.append(" & ".join([name(pol)] + cells) + r" \\")
    caption = (f"Degraded information and misspecified price sensitivity on the benchmark (Set~A, 100 instances, "
               f"episodes 0--4), under the {VIEWS[view]}. Changes are against each policy's own unperturbed episodes.")
    ratios = f"{int(n_ratio.min())}--{int(n_ratio.max())} instances with a positive unperturbed cost"
    if net:
        note = (
            f"Mean of ratios: over the {ratios}. Lower/higher/tied and $p$ (paired Wilcoxon test): perturbed against "
            f"unperturbed cost (tie: within $10^{{-6}}$ of the instance's mean all-free cost). Gap to all-free: \\% of "
            f"the mean all-free cost ({num(af_mean, 1)}). Missing rows: not run, or unchanged under a common scaling "
            "of the price sensitivities.")
    else:
        note = (
            f"Columns and missing rows as in Table~\\ref{{tab:supp_robust_net}}. Mean of ratios: over the {ratios}. "
            f"Mean all-free cost: {num(af_mean, 1)}.")
    head = (r"Policy & \makecell{Change, ratio of\\means, \% [95\% int.]} & \makecell{Mean of\\ratios, \%} & "
            r"\makecell{Lower/higher/\\tied} & $p$ & " + (r"\makecell{Break-\\throughs} & " if net else "")
            + r"\makecell{Gap to all-free,\\\% [95\% int.]} \\")
    label = "tab:supp_robust_net" if net else "tab:supp_robust_provision"
    # Without the breakthrough column, the p column stands next to the gap column: keep them apart
    colspec = "lrrrrrr" if net else r"lrrrr@{\hspace{12pt}}r"
    # 2.3 pt (was 2.5 pt): the Trust-gated gap cells ($-$7.34 [$-$10.50, $-$4.78]) made the table 1.4 pt too wide
    return float_text(caption, label, colspec, head, rows, note, sep="2.3pt" if net else "3pt")


def variants_table(view, var, gap):
    """Table S15.3 (planner's net cost) or S15.4 (provision-cost view): the model variants."""
    gp = gap.set_index(["condition", "view", "policy"])
    net = view == "net"
    ncol = 8 if net else 5
    rows = []
    for v, vname in VARIANTS.items():
        rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{vname}}}}} \\")
        sub = var[(var.variant == v) & (var.view == view)].set_index("policy")
        for pol in VARIANT_POLICIES:
            key = pol if pol != "matching" else f"network_heuristic_{v}"
            r = sub.loc[key]
            if pol == "all_free":
                gap_cell = "--"
            else:
                g = gp.loc[(v, view, key)]
                assert abs(g.mean_policy - r.mean_variant) < 1e-6
                gap_cell = val_ci(g.pct_of_all_free, g.pct_lo, g.pct_hi, DEC)
            cells = [num(r.mean_base, 1), num(r.mean_variant, 1), str(int(r.rank_variant_with_matching)), gap_cell]
            if net:
                cells += [f"{r.share_free_variant:.2f}", num(r.bt_variant, 1), num(100 * r.designations_changed, 1)]
            rows.append(" & ".join([name(pol, v)] + cells) + r" \\")
    caption = (f"Model variants on the benchmark (Set~A, 100 instances, episodes 0--4), under the {VIEWS[view]}. Every "
               f"policy runs under the variant; the agents were trained under the base model.")
    note = ("Base model, Variant: mean cost per episode. Rank: 1 is the lowest mean cost. Gap to all-free: \\% of the "
            "variant's mean all-free cost.")
    if net:
        note += " Share free, breakthroughs and designations changed (against the base model) do not depend on the view."
    head = r"Policy & \makecell{Base\\model} & Variant & Rank & \makecell{Gap to all-free,\\\% [95\% int.]}"
    head += (r" & \makecell{Share\\free} & \makecell{Break-\\throughs} & \makecell{Designations\\changed, \%} \\"
             if net else r" \\")
    label = "tab:supp_robust_variants" if net else "tab:supp_robust_variants_provision"
    colspec = (r">{\raggedright\arraybackslash}p{0.27\linewidth}" if net else "l") + "r" * (ncol - 1)
    return float_text(caption, label, colspec, head, rows, note)


def main():
    meta = json.loads((SUMMARY / "robust.json").read_text(encoding="utf-8"))
    assert meta["episodes"] == [0, 1, 2, 3, 4] and meta["n_boot"] == 10_000
    change = pd.concat([pd.read_csv(SUMMARY / f) for f in ("robust_change.csv", "r2p_robust_change.csv")])
    gap = pd.concat([pd.read_csv(SUMMARY / f) for f in ("robust_gap_af.csv", "r2p_robust_gap_af.csv")])
    var = pd.read_csv(SUMMARY / "r2p_robust_variants.csv")  # all eight policies, ranks among eight
    old = pd.read_csv(SUMMARY / "robust_variants.csv").set_index(["variant", "policy", "view"])
    assert (var.set_index(["variant", "policy", "view"]).loc[old.index, "mean_variant"] == old.mean_variant).all()
    assert not change.duplicated(["condition", "policy", "view"]).any()
    assert not gap.duplicated(["condition", "policy", "view"]).any()
    assert set(change.n_instances) == {100} and set(gap.n_instances) == {100}
    write_fragment("tab_S15_1_robust_net", info_table("net", change, gap))
    write_fragment("tab_S15_2_robust_provision", info_table("provision", change, gap))
    write_fragment("tab_S15_3_robust_variants", variants_table("net", var, gap))
    write_fragment("tab_S15_4_robust_variants_provision", variants_table("provision", var, gap))


if __name__ == "__main__":
    main()
