"""
Tables S2.1 (label tab:supp_horizon) and S2.2 (label tab:supp_horizon_sets): horizon sweep of the
network heuristic, including H = 30 (descriptive).

    cd code && python -B figures/tab_S2_horizon_r1.py

Inputs: RUN/eval/summary/horizon_setA.csv and horizon_sets.csv for the fixed policies; breakthroughs_by_set.csv for the episode counts of Sets B-F. The learner rows
(Guided PPO, Pure PPO) are computed here from the part files with ten agents per method (G_s1-5 + GN_s1-5,
P_s1-5 + PN_s1-5, the agents of main Table 7 and Table S7.18), by the method of results_tables horizon
(results_tables.compare, seed 0; the interval resamples agents, then instances); on a set where the second five
agents have no part files (Set E at N = 300, 500, 2000) the first five are used and the cells are marked. It also
adds Trust-gated PPO (TGI30_s1-s10, ten agents on every set, from the parity runs) by the same method.
Percentages are differences over the mean cost of the H = 10 heuristic in the same view (column share_h10, a
ratio of means); the interval is the bootstrap interval of the mean difference divided by that mean.
Table S2.1 has no column of instance shares cheaper than H = 10. Outputs:
exhibits/tables/tab_S2_horizon.tex, tab_S2_horizon_sets.tex. Both print at \\scriptsize: Table S2.1
sets the two views as row blocks and needs no scaling; with the trust-gated column Table S2.2 is
about 495 pt wide at \\scriptsize against a 468 pt text width, so its tabular sits in adjustbox (max width
\\textwidth, a factor of about 0.945).
The table has no column of time per decision.
"""

import pandas as pd

import figure_utils as fu
from supp_tex_r1 import SUMMARY, bound_kind, cig, num, numg, tex_name, write_fragment
from revision1.results_tables import VIEW_COL, compare, table

ROWS = ["all_paid", "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5",
        "network_heuristic", "network_heuristic_H30", "G", "P", "TGI30"]
LABEL = {"all_paid": r"All paid (network heuristic, $H=1$)",
         "network_heuristic": r"Network heuristic ($H=10$; teacher of Guided PPO)",
         "network_heuristic_H30": r"Network heuristic ($H=30$)$^{a}$",
         "G": r"Guided PPO$^{b}$", "P": r"Pure PPO$^{b}$", "TGI30": r"Trust-gated PPO$^{b}$"}
SETS = [("set_B_stable", "B-stable"), ("set_B_borderline", "B-borderline"), ("set_B_unstable", "B-unstable"),
        ("set_C_threshold_grid", "C"), ("set_D_topology_grid", "D"), ("set_E_scale_N300", r"E, $N=300$"),
        ("set_E_scale_N500", r"E, $N=500$"), ("set_E_scale_N1000", r"E, $N=1000$"),
        ("set_E_scale_N2000", r"E, $N=2000$"), ("set_F_lowprev", "F")]
SET_COLS = ["all_paid", "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5",
            "network_heuristic_H30", "G", "P", "TGI30"]
VIEWS = [("net", "Planner's net cost"), ("provision", "Provision-cost view")]
EXTRA_NOTE = r" Extra decimals show the sign of a bound near zero."
MARKS = r"$^{a}$Teacher of Trust-gated PPO. $^{b}$Mean over ten agents."
FIVE_MARK, FIVE_NOTE = r"$^{c}$", r" $^{c}$Mean over agents 1--5 only; agents 6--10 did not run at this network size."
TEN = {"G": ("G", "GN"), "P": ("P", "PN")}   # ten agents per method: <arm>_s1-5 of both arms
LEARNERS = {**{r: [f"{a}_s{k}" for a in arms for k in range(1, 6)] for r, arms in TEN.items()},
            "TGI30": [f"TGI30_s{k}" for k in range(1, 11)]}   # trust-gated agents (parity runs)


def label(key):
    return LABEL.get(key) or tex_name(key)


def learners(set_name):
    """Guided PPO and Pure PPO minus the H = 10 heuristic on one set, keyed (view, row), with the ten agents of
    each method where all ten have part files, else the first five."""
    base = fu.REV_EVAL_DIR / "sets" / set_name / "test"
    arms = {r: [lab for lab in labs if (base / lab).is_dir()] for r, labs in LEARNERS.items()}
    assert all(len(cols) in (5, 10) for cols in arms.values()) and len(arms["TGI30"]) == 10, arms
    df = fu.load_parts(set_name, labels=["all_free", "network_heuristic"] + arms["G"] + arms["P"] + arms["TGI30"])
    free = df.groupby("label")["free_frac"].mean()
    out = {}
    for view, _ in VIEWS:
        t = table(df, VIEW_COL[view])
        h10 = float(t["network_heuristic"].mean())
        for r, cols in arms.items():
            c = compare(t, cols, ["network_heuristic"])
            out[(view, r)] = pd.Series(dict(
                n_instances=c["n_instances"], agents=len(cols), mean_a=c["mean_a"], mean_b=c["mean_b"],
                share_h10=c["mean_diff"] / h10, share_h10_low=c["ci_low"] / h10, share_h10_high=c["ci_high"] / h10,
                free_frac=float(free[cols].mean())))
    return out


def set_a():
    t = pd.read_csv(SUMMARY / "horizon_setA.csv").set_index(["view", "row"])
    assert set(t.index.get_level_values("row")) == set(ROWS) - {"TGI30"}   # TGI30: computed here
    n = int(t["n_instances"].iloc[0])
    ten = learners("set_A_main")
    assert all(x.agents == 10 for x in ten.values())
    body, extra = [], []
    for v, (view, title) in enumerate(VIEWS):
        body.append(r"\multicolumn{4}{l}{\emph{" + title + r"}} \\")
        for key in ROWS:
            r = ten[(view, key)] if key in LEARNERS else t.loc[(view, key)]
            assert int(r.n_instances) == n and (key == "TGI30" or bool(t.loc[(view, key)].seen_before_plan))
            if key in LEARNERS:
                assert abs(r.mean_b - t.loc[(view, "network_heuristic")].mean_a) < 1e-6
            free = f"{r.free_frac:.2f}" if view == "net" else ""   # two decimals, as in every table
            if key == "network_heuristic":
                cells = [label(key), num(r.mean_a), "--", free]
            else:
                lo, hi = 100 * r.share_h10_low, 100 * r.share_h10_high
                extra += [b for b in (lo, hi) if bound_kind(b, 1) == "extra"]
                cells = [label(key), num(r.mean_a), f"{numg(100 * r.share_h10, 1)} {cig(lo, hi, 1)}", free]
            body.append(" & ".join(cells) + r" \\")
        if v == 0:
            body.append(r"\midrule")
    text = r"""\begin{table}[!htbp]
\centering
\caption{Horizon sweep of the network heuristic on the benchmark (Set~A; """ + str(n) + r""" instances, 10 paired episodes each). Differences are to the heuristic at $H=10$, in percent of its mean cost.}
\label{tab:supp_horizon}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
 & Mean & Difference to & Share \\
Policy & cost & $H=10$ (\%) [95\% CI] & free \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize """ + MARKS + r""" Share free does not depend on the view.""" + (EXTRA_NOTE if extra else "") + r"""}
\end{table}"""
    write_fragment("tab_S2_horizon", text)


def episodes(set_names):
    """Paired episodes per instance on each set, from the all-free rows of the test blocks."""
    b = pd.read_csv(SUMMARY / "breakthroughs_by_set.csv")
    b = b[(b.block == "test") & (b.row == "all_free") & (b.kind == "label")].set_index("set")
    return {s: int(b.loc[s, "n_episodes"]) for s in set_names}


def other_sets():
    t = pd.read_csv(SUMMARY / "horizon_sets.csv").set_index(["set", "view", "row"])
    ep = episodes([s for s, _ in SETS])
    lrn = {s: learners(s) for s, _ in SETS}
    body, extra, five = [], [], False
    for v, (view, title) in enumerate(VIEWS):
        body.append(r"\multicolumn{10}{l}{\emph{" + title + r"}} \\")
        for set_name, set_label in SETS:
            n = int(t.loc[(set_name, view, "G")].n_instances)
            cells = [set_label, str(n)]
            for key in SET_COLS:
                r = lrn[set_name][(view, key)] if key in LEARNERS else t.loc[(set_name, view, key)]
                assert key == "TGI30" or not bool(t.loc[(set_name, view, key)].seen_before_plan)
                assert int(r.n_instances) == n
                mark = ""
                if key in LEARNERS:
                    assert abs(r.mean_b - t.loc[(set_name, view, "network_heuristic")].mean_a) < 1e-6
                    if r.agents == 5:
                        mark, five = FIVE_MARK, True
                lo, hi = 100 * r.share_h10_low, 100 * r.share_h10_high
                extra += [b for b in (lo, hi) if bound_kind(b, 1) == "extra"]
                cells.append(r"\makecell{" + numg(100 * r.share_h10, 1) + mark + r" \\ \relax" + cig(lo, hi, 1) + "}")
            body.append(" & ".join(cells) + r" \\")
        if v == 0:
            body.append(r"\midrule")
    by_ep = {}
    for s, lab in SETS:
        letter = lab.split(",")[0].split("-")[0]
        if letter not in by_ep.setdefault(ep[s], []):
            by_ep[ep[s]].append(letter)
    assert sum(len(v) for v in by_ep.values()) == len({lab.split(",")[0].split("-")[0] for _, lab in SETS})
    ep_text = "; ".join(f"{k} on Sets " + (", ".join(v[:-1]) + " and " + v[-1] if len(v) > 1 else v[0])
                        for k, v in sorted(by_ep.items(), reverse=True))
    text = r"""\begin{table}[!htbp]
\centering
\caption{Horizon sweep on Sets B--F: difference in mean cost to the network heuristic at $H=10$, in percent of its mean cost, with 95\% intervals (negative: cheaper than $H=10$).}
\label{tab:supp_horizon_sets}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{@{}lrcccccccc@{}}
\toprule
Set & $n$ & All paid & Myopic rule & $H=2$ & $H=5$ & $H=30^{a}$ & Guided PPO$^{b}$ & Pure PPO$^{b}$ & \makecell{Trust-gated\\PPO$^{b}$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}

\smallskip
\parbox{\linewidth}{\footnotesize $n$: instances. Paired episodes per instance: """ + ep_text + r""". """ + MARKS + (FIVE_NOTE if five else "") + (EXTRA_NOTE if extra else "") + r"""}
\end{table}"""
    write_fragment("tab_S2_horizon_sets", text)


if __name__ == "__main__":
    set_a()
    other_sets()
