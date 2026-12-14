"""
Four test tables of Supplement S7:
- tab:supp_learner_tests: each learner against the H = 10 heuristic and all-free on every panel set, both
  views;
- tab:supp_regime_tests: the 18 regime tests with one Holm pass;
- tab:supp_threshold_subset: the threshold rules on Set A, on all instances and on those where a threshold
  exists;
- tab:supp_setC_threshold: the clustered threshold test on Set C by block, with
  the clustered bootstrap interval and the central 95% of the permutation distribution of each rho-bar
 .

    cd code && python -B figures/tab_S7_tests_r1.py

Outputs: exhibits/tables/tab_S7_learner_tests.tex, tab_S7_regime_tests.tex,
tab_S7_threshold_subset.tex, tab_S7_setC_threshold.tex. Every table prints at \\scriptsize without scaling;
p-values follow the printed form (supp_tex_r1.pfs). In the learner-test table, the intervals against
all-free come from by_set.csv on every set
but Set A, which by_set.csv does not cover; there they come from learner_tests_by_set.csv.
Trust-gated PPO (ten agents) is added
outside every test family (inputs RUN/eval/summary/r2p_sets_*.csv, revision1.r2p_sets): two columns of the learner
table (minus its teacher, the H = 30 heuristic, with the two-level interval of r2p_sets_panels.csv; minus all-free with
the by_set draws of r2p_sets_byset.csv, and on Set A the two-level interval of r2p_sets_panels.csv); one row per
regime test with its unadjusted p (r2p_sets_regime.csv); the threshold rules minus Trust-gated PPO on Set A
(r2p_sets_threshold_subset.csv, no p); and one row of the clustered threshold test (r2p_sets_threshold.csv).
"""

import pandas as pd

from supp_tex_r1 import STATS, SUMMARY, bound_kind, cig, load_json, numg, pfs, pfs_pair, write_fragment

SETS = [("set_A_main", r"A$^{a}$"), ("set_B_stable", "B-stable"), ("set_B_borderline", "B-borderline"),
        ("set_B_unstable", "B-unstable"), ("set_C_threshold_grid", "C"), ("set_D_topology_grid", "D"),
        ("set_E_scale_N300", r"E, $N=300$"), ("set_E_scale_N500", r"E, $N=500$"),
        ("set_E_scale_N1000", r"E, $N=1000$"), ("set_E_scale_N2000", r"E, $N=2000$"), ("set_F_lowprev", "F")]
PAIRS = [("G", "network_heuristic"), ("G", "all_free"), ("P", "network_heuristic"), ("P", "all_free")]
VIEWS = [("net", "Planner's net cost"), ("provision", "Provision-cost view")]
BYSET_VIEW = {"net": "net", "provision": "prov"}


def bound_note(kinds, dec):
    """Sentences on the interval bounds that print as an exact zero or with more decimals."""
    out = ""
    if "zero" in kinds:
        out += f" A bound printed as {0:.{dec}f} is exactly zero."
    if "extra" in kinds:
        out += " Extra decimals show the sign of a bound near zero."
    return out


def tg_learner_cells(set_name, view, kinds):
    """Trust-gated PPO minus its teacher (H = 30) and minus all-free, in % of the mean all-free cost (no test)."""
    pn = pd.read_csv(SUMMARY / "r2p_sets_panels.csv").set_index(["set", "view"]).loc[(set_name, view)]
    assert int(pn.tg_agents) == 10
    cells = []
    for pt, lo, hi in ((pn.TG_minus_H30_share_af, pn.TG_minus_H30_share_af_low, pn.TG_minus_H30_share_af_high),
                       (pn.TG_minus_AF_share_af, pn.TG_minus_AF_share_af_low, pn.TG_minus_AF_share_af_high)):
        cells.append([100 * pt, 100 * lo, 100 * hi])
    if set_name != "set_A_main":   # against all-free: the by_set draws, as the columns of the two learners
        b = pd.read_csv(SUMMARY / "r2p_sets_byset.csv").set_index(["set", "view"]).loc[(set_name, BYSET_VIEW[view])]
        assert abs(b.TG_gap_ratio_pct - cells[1][0]) < 1e-9 * max(1.0, abs(cells[1][0]))
        cells[1] = [b.TG_gap_ratio_pct, b.TG_gap_ratio_pct_lo, b.TG_gap_ratio_pct_hi]
    out = []
    for pt, lo, hi in cells:
        kinds.extend(bound_kind(x, 1) for x in (lo, hi))
        out.append(r"\makecell{" + numg(pt, 1) + r" \\ \relax" + cig(lo, hi, 1) + "}")
    return out


def learner_tests():
    t = pd.read_csv(SUMMARY / "learner_tests_by_set.csv").set_index(["set", "view", "arm", "other"])
    bs = pd.read_csv(SUMMARY / "by_set.csv").set_index(["set", "view"])
    body, kinds = [], []
    for v, (view, title) in enumerate(VIEWS):
        body.append(r"\multicolumn{8}{l}{\emph{" + title + r"}} \\")
        for set_name, set_label in SETS:
            cells = [set_label, str(int(t.loc[(set_name, view, "G", "all_free")].n_instances))]
            for arm, other in PAIRS:
                r = t.loc[(set_name, view, arm, other)]
                assert r.seen_before_plan == (set_name == "set_A_main")
                star = "$^{*}$" if r.p_bonferroni17 < 0.05 else ""
                assert (r.result == "not significant") == (star == "")
                pt, lo, hi = 100 * r.share_af, 100 * r.share_af_low, 100 * r.share_af_high
                if other == "all_free" and set_name != "set_A_main":
                    b = bs.loc[(set_name, BYSET_VIEW[view])]
                    assert abs(b[f"{arm}_gap_ratio_pct"] - pt) < 1e-9 * max(1.0, abs(pt))
                    lo, hi = b[f"{arm}_gap_ratio_pct_lo"], b[f"{arm}_gap_ratio_pct_hi"]
                kinds.extend(bound_kind(x, 1) for x in (lo, hi))
                cells.append(r"\makecell{" + numg(pt, 1) + star + r" \\ \relax" + cig(lo, hi, 1) + "}")
            cells += tg_learner_cells(set_name, view, kinds)
            body.append(" & ".join(cells) + r" \\")
        if v == 0:
            body.append(r"\midrule")
    text = r"""\begin{table}[!htbp]
\centering
\caption{Each learner against the network heuristic ($H=10$; for Trust-gated PPO, its teacher with $H=30$) and the all-free baseline on every panel set: difference in mean cost, in percent of the mean all-free cost, with 95\% intervals.}
\label{tab:supp_learner_tests}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrcccccc}
\toprule
 & & \multicolumn{2}{c}{Guided PPO minus} & \multicolumn{2}{c}{Pure PPO minus} & \multicolumn{2}{c}{Trust-gated PPO$^{b}$ minus} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Set & $n$ & Network heuristic & All free & Network heuristic & All free & Teacher ($H=30$) & All free \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize Intervals resample the agents, then the instances. $^{*}$Bonferroni $p<0.05$ in the panel test.""" + bound_note(kinds, 1) + r""" $^{a}$Not in Table~\ref{tab:by_set}. $^{b}$Ten agents; outside the panel tests.}
\end{table}"""
    write_fragment("tab_S7_learner_tests", text)


LEARNER = {"G": "Guided PPO", "P": "Pure PPO"}
SET_LABEL = {"set_C_threshold_grid": "C", "set_D_topology_grid": "D"}
VIEW_LABEL = {"net": "Net cost", "prov": "Provision", None: "--"}
HYP = {  # (hypothesis, outcome): heading in words, with the statistic and the stated sign
    ("H-C1", "r_i(L, AF)"): r"H-C1, Set~C: gap to all free against the mean paid uptake; Spearman correlation, block mean; stated sign negative",
    ("H-C2", "s_i(L) (share free)"): r"H-C2, Set~C: share free against the mean price sensitivity; Spearman correlation, block mean; stated sign positive",
    ("H-D1", "delta = r(L, AF) at mean degree 4 minus r(L, AF) at mean degree 10"):
        r"H-D1, Set~D: gap to all free, mean degree 4 minus mean degree 10; Wilcoxon rank-biserial correlation; stated sign negative",
    ("Set B", "r_i(L, AF)"): r"Set~B, three strata: gap to all free; Kruskal--Wallis $H$; no stated sign",
    ("Set B", "r_i(L, H10)"): r"Set~B, three strata: gap to the network heuristic ($H=10$); Kruskal--Wallis $H$; no stated sign",
}


RESULT = {"confirmed": "yes"}   # the Result column: Holm p < 0.05 under both views (the decision of the frozen file)


def regime_value(t):
    if t["hypothesis"] == "Set B":
        return f"{t['statistic']:.1f}"
    if t["hypothesis"] == "H-D1":
        return f"{t['rank_biserial']:.3f}"
    return f"{t['statistic']:.3f}"


def tg_regime_rows(key):
    """Trust-gated PPO (ten agents) on one hypothesis block: value, n and the unadjusted p (no Holm, no result)."""
    tg = pd.read_csv(SUMMARY / "r2p_sets_regime.csv").to_dict("records")
    rows = [dict(r, view=r["view"] if isinstance(r["view"], str) else None) for r in tg
            if (r["hypothesis"], r["outcome"]) == key]
    assert len(rows) == (1 if key[0] == "H-C2" else 2) and all(r["agents"] == 10 for r in rows)
    return [" & ".join([r"\quad Trust-gated PPO$^{a}$", VIEW_LABEL[r["view"]], regime_value(r).replace("-", "$-$"),
                        str(int(r["n"])), pfs(r["p"]), "--", "--"]) + r" \\" for r in rows]


def regime_tests():
    d = load_json(STATS / "regime_tests.json")
    m = d["holm_m"]
    assert len(d["tests"]) == m
    body, last = [], None
    order = list(HYP)  # group the tests by hypothesis and outcome (the Set B tests alternate in the file)
    for t in sorted(d["tests"], key=lambda t: order.index((t["hypothesis"], t["outcome"]))):
        key = (t["hypothesis"], t["outcome"])
        if key != last:
            if last is not None:
                body += tg_regime_rows(last)   # Trust-gated PPO closes each block
                body.append(r"\addlinespace")
            body.append(r"\multicolumn{7}{l}{\emph{" + HYP[key] + r"}} \\")
            last = key
        value = regime_value(t)
        decided = next(x["result"] for x in d["decisions"] if t["id"] in x["tests"])
        body.append(" & ".join([r"\quad " + LEARNER[t["learner"]], VIEW_LABEL[t["view"]], value.replace("-", "$-$"),
                                str(t["n"]), pfs(t["p"]), pfs(t["p_holm"]), RESULT[decided]]) + r" \\")
    body += tg_regime_rows(last)
    floor = min(t["p"] for t in d["tests"] if t["hypothesis"] in ("H-C1", "H-C2"))  # permutation tests
    assert abs(floor - 1 / 10001) < 1e-12
    text = r"""\begin{table}[!htbp]
\centering
\caption{The """ + str(m) + r""" regime tests on Sets B--D, with one Holm correction over all """ + str(m) + r""" tests.}
\label{tab:supp_regime_tests}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrlll@{}}
\toprule
Learner & View & Value & $n$ & $p$ & Holm $p$ & Result \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}

\smallskip
\parbox{\linewidth}{\footnotesize Gap: per-instance cost minus that of all free (or of the heuristic), over the all-free cost. Set~D: exact Wilcoxon signed-rank test over the """ + str(next(t["n"] for t in d["tests"] if t["hypothesis"] == "H-D1")) + r""" pairs of replicate and network family. All tests are two-sided. $^{a}$Ten agents; outside the Holm correction.}
\end{table}"""
    write_fragment("tab_S7_regime_tests", text)


COMP = {"G": "Guided PPO", "network_heuristic": r"network heuristic ($H=10$)", "all_free": "all free"}
RULE = {"threshold_rule_paid": "Paid fallback", "threshold_rule_free": "Free fallback",
        "threshold_rule (either fallback)": "Either fallback"}


def threshold_subset():
    d = load_json(SUMMARY / "threshold_subset.json")
    assert d["seen_before_plan"]
    te = d["threshold_exists"]
    assert te["n_rule_based"] == te["n_metadata"] and te["agree"] == te["n_instances"]
    net, prov = d["results"]["net"], d["results"]["provision"]
    assert len(net) == len(prov) == 9
    tg = pd.read_csv(SUMMARY / "r2p_sets_threshold_subset.csv")
    assert (tg.n_seeds_b == 10).all() and len(tg) == 6
    body, kinds = [], []

    def tg_rows(view, subset):
        """The threshold rules minus Trust-gated PPO (ten agents) on this subset: outside the nine comparisons."""
        out = []
        for r in tg[(tg.view == view) & (tg.subset == subset)].to_dict("records"):
            kinds.extend(bound_kind(x) for x in (r["ci_low"], r["ci_high"]))
            out.append(" & ".join([r"\qquad " + f"{RULE[r['rule']]} minus Trust-gated PPO$^{{a}}$",
                                   f"{numg(r['mean_diff'])} {cig(r['ci_low'], r['ci_high'])}",
                                   f"{r['wins']}/{r['losses']}/{r['ties']}", "--"]) + r" \\")
        return out

    for v, (rows, title, view) in enumerate(((net, VIEWS[0][1], "net"), (prov, VIEWS[1][1], "provision"))):
        body.append(r"\multicolumn{4}{l}{\emph{" + title + r"}} \\")
        last = None
        for r in rows:
            if r["subset"] != last:
                if last is not None:
                    body += tg_rows(view, last)
                sub = (f"All {r['n_instances']} instances" if r["subset"] == "all" else
                       f"The {r['n_instances']} instances on which a threshold exists (the two fallbacks coincide)")
                body.append(r"\multicolumn{4}{l}{\quad " + sub + r"} \\")
                last = r["subset"]
            kinds.extend(bound_kind(x) for x in (r["ci_low"], r["ci_high"]))
            body.append(" & ".join([r"\qquad " + f"{RULE[r['rule']]} minus {COMP[r['comparator']]}",
                                    f"{numg(r['mean_diff'])} {cig(r['ci_low'], r['ci_high'])}",
                                    f"{r['wins']}/{r['losses']}/{r['ties']}",
                                    pfs_pair(r["p_bonferroni"], r["p_holm"])]) + r" \\")
        body += tg_rows(view, last)
        if v == 0:
            body.append(r"\midrule")
    for a, b in zip(net, prov):
        assert (a["subset"], a["rule"], a["comparator"]) == (b["subset"], b["rule"], b["comparator"])
    text = r"""\begin{table}[!htbp]
\centering
\caption{The two threshold rules on the benchmark (Set~A): all instances and the """ + str(te["n_rule_based"]) + r""" instances on which a threshold exists. Differences in mean cost per episode, with 95\% intervals.}
\label{tab:supp_threshold_subset}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrll}
\toprule
Comparison & Difference [95\% CI] & Rule cheaper/ & Bonferroni $p$ \\
 & & costlier/tied & (Holm $p$) \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize Intervals against Guided PPO and Trust-gated PPO resample the agents, then the instances.""" + bound_note(kinds, 0) + r""" $^{a}$Ten agents; outside the nine comparisons of each view.}
\end{table}"""
    write_fragment("tab_S7_threshold_subset", text)


THR_ROWS = [("G", "Guided PPO"), ("P", "Pure PPO"), ("H10", r"\makecell[l]{Network heuristic\\($H=10$)$^{a}$}"),
            ("H30", r"\makecell[l]{Network heuristic\\($H=30$)$^{a}$}"),
            ("G10", r"\makecell[l]{Guided PPO,\\all ten agents$^{a}$}"),
            ("P10", r"\makecell[l]{Pure PPO,\\all ten agents$^{a}$}")]   # two lines: the rows are two lines high


def rho(x):
    return f"{x:.3f}".replace("-", "$-$")


def setc_threshold():
    d = load_json(SUMMARY / "setC_threshold.json")
    ci = pd.read_csv(SUMMARY / "r53_threshold_ci.csv").set_index("policy")
    tests = {t["policy"]: t for t in d["tests"]}
    rows = {**tests, **d["descriptive"]["same_test_other_policies"]}
    within = d["descriptive"]["within_instances"]
    assert all(t["completed"] for t in tests.values())
    body = []
    for key, name in THR_ROWS:
        r = rows[key]
        holm = pfs(r["p_holm"]) if key in tests else "--"
        w = within.get(key)
        wcells = [rho(w["mean_spearman_f_d"]), f"{w['instances_f_not_constant']}"] if w else ["--", "--"]
        b = ci.loc[key]
        assert abs(b["rho_bar"] - r["statistic"]) < 1e-12   # the same statistic as the stored test
        mean_cell = rf"\makecell[r]{{{rho(r['statistic'])}\\{{}}[{rho(b['ci_lo'])}, {rho(b['ci_hi'])}]}}"
        null_cell = f"[{f'{b.perm_null_lo:.2f}'.replace('-', '$-$')}, {f'{b.perm_null_hi:.2f}'.replace('-', '$-$')}]"
        body.append(" & ".join([name, mean_cell] + [rho(x) for x in r["per_block"]]
                               + [pfs(r["p"]), holm, null_cell] + wcells) + r" \\")
        if key == "P":
            body.append(r"\midrule")
    n_blocks = len(rows["G"]["per_block"])
    # Trust-gated PPO, outside the Holm correction; its minus signs widen three columns by 13.7 pt, so the column
    # gap of this table is 2.3 pt instead of 3 pt (measured: 481.7 pt at 3 pt against the 468 pt text width)
    tg = pd.read_csv(SUMMARY / "r2p_sets_threshold.csv").iloc[0]
    assert tg.policy == "TGI30" and tg.agents == 10
    body.append(" & ".join(
        [r"\makecell[l]{Trust-gated PPO,\\ten agents$^{a}$}",
         rf"\makecell[r]{{{rho(tg.rho_bar)}\\{{}}[{rho(tg.ci_lo)}, {rho(tg.ci_hi)}]}}"]
        + [rho(tg[f"block_{b + 1}"]) for b in range(n_blocks)]
        + [pfs(tg.p), "--", f"[{f'{tg.perm_null_lo:.2f}'.replace('-', '$-$')}, {f'{tg.perm_null_hi:.2f}'.replace('-', '$-$')}]",
           rho(tg.within_spearman), f"{int(tg.within_instances_f_not_constant)}"]) + r" \\")
    text = r"""\begin{table}[!htbp]
\centering
\caption{Clustered threshold test on Set~C, by block: partial Spearman correlation of a group's share free with its threshold position $\log(\bar p/p_g^\star)$, given its price sensitivity.}
\label{tab:supp_setC_threshold}
\scriptsize
\setlength{\tabcolsep}{2.3pt}
\begin{tabular}{lr""" + "r" * n_blocks + r"""@{\hspace{6pt}}l@{\hspace{6pt}}lrrr}
\toprule
 & Weighted mean & \multicolumn{""" + str(n_blocks) + r"""}{c}{Block} & & & Null & \multicolumn{2}{c}{Within instances} \\
\cmidrule(lr){3-""" + str(2 + n_blocks) + r"""}\cmidrule(lr){""" + str(6 + n_blocks) + "-" + str(7 + n_blocks) + r"""}
Policy & [95\% interval] & """ + " & ".join(str(b + 1) for b in range(n_blocks)) + r""" & $p$ & Holm $p$ & range & Spearman & Instances$^{b}$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize Block mean weighted by (instance, group) pairs; 10{,}000 permutations. Interval: clustered bootstrap (instances resampled within blocks). Null range: central 95\% of the permutation distribution. Within instances: Spearman correlation of share free and price sensitivity. $^{a}$Outside the Holm correction. $^{b}$Instances with unequal shares free.}
\end{table}"""
    write_fragment("tab_S7_setC_threshold", text)


if __name__ == "__main__":
    learner_tests()
    regime_tests()
    threshold_subset()
    setc_threshold()
