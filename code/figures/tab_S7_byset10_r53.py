"""
Table tab:supp_byset10 (Section S7): Guided PPO and Pure PPO with all ten agents each on the eight sets of the
first test set, under both cost views.

    cd code && python -B figures/tab_S7_byset10_r53.py

Input: RUN/eval/summary/r53_byset10.csv (revision1.r53_analyses byset; read only). Gaps are means and medians
of the per-instance relative gap to the all-free cost (base i); the difference of the two methods is the
difference of mean costs over the set's mean all-free cost (base ii), as in main Section 7.6. Intervals: the
bootstrap of revision1.by_set (agents, then instances). Output: exhibits/tables/tab_S7_byset10.tex.
Panel (c), Trust-gated PPO (ten agents) on the
same sets in both views: its mean and median gap to all free and Trust-gated PPO minus Pure PPO (ten agents, base ii),
from RUN/eval/summary/r2p_sets_byset.csv (revision1.r2p_sets byset: the same instance draws, one more weight draw).
"""

import pandas as pd

from supp_tex_r1 import SUMMARY, bound_kind, cig, numg, write_fragment

SETS = [("set_A_prime", r"A$'$"), ("set_B_stable", "B-stable"), ("set_B_borderline", "B-borderline"),
        ("set_B_unstable", "B-unstable"), ("set_C_threshold_grid", "C"), ("set_D_topology_grid", "D"),
        ("set_E_scale_N1000", r"E, $N=1000$"), ("set_F_lowprev", "F")]
VIEWS = [("net", "(a) Planner's net cost"), ("prov", "(b) Provision-cost view")]


def main():
    t = pd.read_csv(SUMMARY / "r53_byset10.csv").set_index(["set", "view"])
    assert set(t.index) == {(s, v) for s, _ in SETS for v, _ in VIEWS} and (t["agents"] == 10).all()
    assert t.loc[[(s, "net") for s, _ in SETS], "n"].sum() == 704
    kinds = []

    def val_ci(r, col):
        kinds.extend(bound_kind(r[col + x], 1) for x in ("_lo", "_hi"))
        return f"{numg(r[col], 1)} {cig(r[col + '_lo'], r[col + '_hi'], 1)}"

    body = []
    for v, title in VIEWS:
        body += [r"\midrule", r"\multicolumn{8}{@{}l}{\emph{" + title + r"}} \\"]
        for s, label in SETS:
            r = t.loc[(s, v)]
            body.append(" & ".join([label, str(int(r.n)), val_ci(r, "G_gap_pct"), numg(r.G_median_gap_AF_pct, 1),
                                    val_ci(r, "P_gap_pct"), numg(r.P_median_gap_AF_pct, 1),
                                    val_ci(r, "GminusP_ratio_pct"), numg(r.G_median_gap_H10_pct, 1)]) + r" \\")
    tg = pd.read_csv(SUMMARY / "r2p_sets_byset.csv").set_index(["set", "view"])
    tg_body = []
    for s, label in SETS:
        cells = [label, str(int(t.loc[(s, "net"), "n"]))]
        for v, _ in VIEWS:
            r = tg.loc[(s, v)]
            assert r.tg_agents == 10 and r.ref_agents == 10 and r.n == t.loc[(s, v), "n"]
            cells += [val_ci(r, "TG_gap_pct"), numg(r.TG_median_gap_AF_pct, 1), val_ci(r, "TGminusP_ratio_pct")]
        tg_body.append(" & ".join(cells) + r" \\")
    note = r"Intervals resample the agents, then the instances."
    if "zero" in kinds:
        note += r" A bound printed as 0.0 is exactly zero."
    if "extra" in kinds:
        note += r" Extra decimals show the sign of a bound near zero."
    text = r"""\begin{table}[!htbp]
\centering
\caption{Guided PPO, Pure PPO and Trust-gated PPO with ten agents each on the eight sets of the first test set: gaps to all free and differences between the methods (\%).}
\label{tab:supp_byset10}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrlrlrlr@{}}
\toprule
 & & \multicolumn{2}{c}{Guided PPO $-$ all free} & \multicolumn{2}{c}{Pure PPO $-$ all free} & Guided $-$ Pure & Guided $-$ $H=10$ \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Set & $n$ & Mean [95\% interval] & Median & Mean [95\% interval] & Median & Mean [95\% interval] & Median \\
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{@{}lrlrllrl@{}}
\multicolumn{8}{@{}l}{\emph{(c) Trust-gated PPO}} \\
\toprule
 & & \multicolumn{3}{c}{Planner's net cost} & \multicolumn{3}{c}{Provision-cost view} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
 & & \multicolumn{2}{c}{Trust-gated PPO $-$ all free} & Trust-gated $-$ Pure & \multicolumn{2}{c}{Trust-gated PPO $-$ all free} & Trust-gated $-$ Pure \\
\cmidrule(lr){3-4}\cmidrule(lr){6-7}
Set & $n$ & Mean [95\% interval] & Median & Mean [95\% interval] & Mean [95\% interval] & Median & Mean [95\% interval] \\
\midrule
""" + "\n".join(tg_body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize """ + note + r"""}
\end{table}"""
    write_fragment("tab_S7_byset10", text)


if __name__ == "__main__":
    main()
