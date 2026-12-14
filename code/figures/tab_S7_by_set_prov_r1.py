"""
Table tab:supp_by_set_prov: the provision-view rows of the by-set table of the main text (Table 7), for
every set other than Set A, with the scale checks outside the panel.

    cd code && python -B figures/tab_S7_by_set_prov_r1.py

Inputs: RUN/eval/summary/by_set.csv, rows view = prov; and
learner_tests_by_set.csv for the asterisks: the paired Wilcoxon test of each learner against
all-free in the provision view, Bonferroni x17, on the sets with a test panel (as main Table 7 marks them).
The gaps are means of the per-instance relative differences to all-free (gap_pct, the analysis-plan
definition, as in Table 7); learner intervals resample seeds and then instances. The sign test of Guided PPO
against Pure PPO uses the seeds as tested (ten on the sets of the first test set) and its Holm p (family
S-set); on Set A' Table S14.2 reports that test with its own Holm family, so the cell points there.
Output: exhibits/tables/tab_S7_by_set_prov.tex.
Trust-gated PPO (ten agents; no panel
test) in a second block under the unchanged tabular, two sets per line, because one more gap column would make the
table about 100 pt wider than the text: its gap_pct with the 95% interval from RUN/eval/summary/r2p_sets_byset.csv
(revision1.r2p_sets byset).
"""

import pandas as pd

from supp_tex_r1 import SUMMARY, bound_kind, cig, numg, pfs, write_fragment

SETS = [("set_A_prime", r"A$'$"), ("set_B_stable", "B-stable"), ("set_B_borderline", "B-borderline"),
        ("set_B_unstable", "B-unstable"), ("set_C_threshold_grid", "C"), ("set_D_topology_grid", "D"),
        ("set_E_scale_N300", r"E, $N=300$"), ("set_E_scale_N500", r"E, $N=500$"),
        ("set_E_scale_N1000", r"E, $N=1000$"), ("set_E_scale_N2000", r"E, $N=2000$"),
        ("set_E_scale_N5000", r"E, $N=5000$"), ("set_E_scale_N10000", r"E, $N=10{,}000$"),
        ("set_F_lowprev", "F"), ("set_G_K10", "G, 10 groups"), ("set_G_K15", "G, 15 groups"), ("set_G_K20", "G, 20 groups")]
POINT_TO_TABLE8 = "set_A_prime"


KINDS = []   # bound_kind of every printed interval bound, for the note


def gap(r, arm, mark=""):
    lo, hi = r[arm + '_gap_pct_lo'], r[arm + '_gap_pct_hi']
    KINDS.extend(bound_kind(x, 1) for x in (lo, hi))
    return f"{numg(r[arm + '_gap_pct'], 1)}{mark} {cig(lo, hi, 1)}"


def bound_note():
    """Sentences on the interval bounds that print as an exact zero or with more decimals."""
    out = ""
    if "zero" in KINDS:
        out += r" A bound printed as 0.0 is exactly zero."
    if "extra" in KINDS:
        out += r" Extra decimals show the sign of a bound near zero."
    return out


def main():
    t = pd.read_csv(SUMMARY / "by_set.csv").set_index(["set", "view"])
    assert set(s for s, _ in SETS) == set(t.index.get_level_values("set"))
    lt = pd.read_csv(SUMMARY / "learner_tests_by_set.csv")
    lt = lt[(lt.view == "provision") & (lt.other == "all_free")].set_index(["set", "arm"])
    tg = pd.read_csv(SUMMARY / "r2p_sets_byset.csv").set_index(["set", "view"])
    assert set(tg.index) == set(t.index) and (tg.tg_agents == 10).all()
    body = []
    for set_name, set_label in SETS:
        r = t.loc[(set_name, "prov")]
        tested = set_name in lt.index.get_level_values("set")
        assert tested != (bool(r.outside_panel) or set_name == POINT_TO_TABLE8)
        marks = {a: ("$^{*}$" if tested and lt.loc[(set_name, a), "p_bonferroni17"] < 0.05 else "") for a in ("G", "P")}
        mark = r"$^{a}$" if r.outside_panel else ""
        cells = [set_label + mark, str(int(r.n)), gap(r, "G", marks["G"]), gap(r, "P", marks["P"]),
                 numg(r.H10_gap_pct, 1), numg(r.H30_gap_pct, 1)]
        if set_name == POINT_TO_TABLE8:
            cells.append(r"\multicolumn{2}{l}{Table~\ref{tab:supp_gf}$^{c}$}")
        else:
            cells += [f"{int(r.sign_wins)}/{int(r.sign_losses)}/{int(r.sign_ties)} ({pfs(r.sign_p_holm)})",
                      str(int(r.sign_seeds))]
        body.append(" & ".join(cells) + r" \\")
    tg_rows = [" & ".join([label + (r"$^{a}$" if t.loc[(s, "prov")].outside_panel else ""),
                           str(int(tg.loc[(s, "prov")].n)), gap(tg.loc[(s, "prov")], "TG")]) for s, label in SETS]
    half = len(SETS) // 2
    tg_body = [a + " & " + b + r" \\" for a, b in zip(tg_rows[:half], tg_rows[half:])]
    text = r"""\begin{table}[!htbp]
\centering
\caption{Gaps to the all-free baseline by set under the provision-cost view: means of the per-instance relative differences (\%), and the sign test of Guided PPO against Pure PPO.}
\label{tab:supp_by_set_prov}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrllrrlr@{}}
\toprule
 & & \multicolumn{4}{c}{Gap to all free (\%)} & Guided vs.\ pure PPO: & \\
\cmidrule(lr){3-6}
Set & $n$ & Guided PPO [95\% CI] & Pure PPO [95\% CI] & $H=10$ & $H=30^{b}$ & wins/losses/ties (Holm $p$) & Agents \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{@{}lrl@{\hspace{14pt}}lrl@{}}
\multicolumn{6}{@{}l}{\emph{Trust-gated PPO (ten agents; outside the panel tests): gap to all free (\%)}} \\
\toprule
Set & $n$ & [95\% CI] & Set & $n$ & [95\% CI] \\
\midrule
""" + "\n".join(tg_body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize Intervals resample the agents, then the instances.""" + bound_note() + r""" $^{*}$Bonferroni $p<0.05$ against all free in the panel test. Sign test: agents of the last column; Holm over the 17 sign tests of this view. --: not evaluated. $^{a}$Scale check outside the panel. $^{b}$Teacher of Trust-gated PPO. $^{c}$With its own Holm correction.}
\end{table}"""
    write_fragment("tab_S7_by_set_prov", text)


if __name__ == "__main__":
    main()
