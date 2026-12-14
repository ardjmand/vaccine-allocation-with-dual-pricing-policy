"""
Tables S7.1-S7.10 (labels kept: tab:headline_set_A_detail, tab:set_B_*_detail, tab:set_C_detail,
tab:set_D_detail, tab:set_E_N*_detail) and the Set F table (label tab:set_F_detail): the panel tests of
the 18 policies on every panel set, rebuilt from the revision's runs.

    cd code && python -B figures/tab_S7_panels_r1.py

Inputs:
- RUN/eval/stats/<set>_test_vs_G.csv and _test_vs_P.csv: two-sided paired Wilcoxon tests on instance means of
  each learner (G = G_s1-s5, P = P_s1-s5) against the other 17 panel policies, net cost, Bonferroni x17 and Holm;
- RUN/eval/stats/<set>_panelext.csv: the same tests in the provision view (part panel_provision) and the
  two-level intervals (seeds, then instances; 10,000 draws) of the differences (part two_level);
- RUN/eval/summary/breakthroughs_by_set.csv: new and breakthrough infections per episode;
- RUN/eval/summary/horizon_sets.csv: means of the H = 30 heuristic (descriptive row) on Sets B-F;
- RUN/eval/summary/setA_policies.csv: Set A means under four views and the cost components (Table S7.1(b)).
Outputs: exhibits/tables/tab_S7_set_<A|B_stable|...|F>.tex.

Layout: every table prints at \\scriptsize without scaling. Panel (a) holds the
net-cost tests and panel (b) the provision-cost tests (with the infections, except on Set A); on Set A the
four accounting views, the cost components and the infections form panel (c), in a continued float with the
same number. p-values follow the printed form (supp_tex_r1.pfs). Residual round (2026-12-11): 11 pt
before the Difference column of (a), whose Guided-cheaper header leaves its unit to the note so that (a)
still fits, and a centered Agents column in (c), so that its dash stands apart from the net cost; interval bounds follow
the bound rule (supp_tex_r1.numg), and the note says what a zero or extra-decimal bound means.
Residual round, second pass (2026-12-12, R7-02): Table S7.1 also shows the H = 30-teacher arm, so there the
H = 10 arm is "Guided PPO (H = 10 teacher)" in every panel, header, caption and note;
Tables S7.2-S7.11 keep "Guided PPO".
One Trust-gated PPO row (ten agents) in
every table, outside the panel tests, below the H = 30 heuristic: its mean cost, its difference from Guided PPO (first
five agents) with the two-level interval, the median difference and the Guided-cheaper share in (a), its provision-view
mean (and infections) in (b), and its row of (c) on Set A. Inputs: RUN/eval/summary/r2p_sets_panels.csv and
r2p_sets_setA.csv (revision1.r2p_sets panels).
"""

import pandas as pd

from supp_tex_r1 import STATS, SUMMARY, bound_kind, cig, load_json, num, numg, pfs_pair, tex_name, write_fragment

PANEL = ["all_free", "all_paid", "random", "half_free", "high_risk_free", "price_sensitive_free",
         "largest_groups_free", "most_infected_free", "composite_score", "network_heuristic",
         "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5", "threshold_rule_paid",
         "threshold_rule_free", "deployable_const", "G", "P"]
H30 = "network_heuristic_H30"
SETS = {  # set: (fragment, label, description for the caption)
    "set_A_main": ("tab_S7_set_A", "tab:headline_set_A_detail", "Set~A, the benchmark"),
    "set_B_stable": ("tab_S7_set_B_stable", "tab:set_B_stable_detail",
                     r"Set~B-stable, instances with $\rho(D_\beta A D_\delta^{-1})<1$"),
    "set_B_borderline": ("tab_S7_set_B_borderline", "tab:set_B_borderline_detail",
                         r"Set~B-borderline, instances with $\rho(D_\kappa A D_\delta^{-1})\in[0.7,1.3]$"),
    "set_B_unstable": ("tab_S7_set_B_unstable", "tab:set_B_unstable_detail",
                       r"Set~B-unstable, instances with $\rho(D_\kappa A D_\delta^{-1})>1.3$"),
    "set_C_threshold_grid": ("tab_S7_set_C", "tab:set_C_detail",
                             r"Set~C, the price-threshold grid"),
    "set_D_topology_grid": ("tab_S7_set_D", "tab:set_D_detail",
                            r"Set~D, the topology-by-density grid"),
    "set_E_scale_N300": ("tab_S7_set_E_N300", "tab:set_E_N300_detail", r"Set~E at $N=300$"),
    "set_E_scale_N500": ("tab_S7_set_E_N500", "tab:set_E_N500_detail", r"Set~E at $N=500$"),
    "set_E_scale_N1000": ("tab_S7_set_E_N1000", "tab:set_E_N1000_detail", r"Set~E at $N=1000$"),
    "set_E_scale_N2000": ("tab_S7_set_E_N2000", "tab:set_E_N2000_detail", r"Set~E at $N=2000$"),
    "set_F_lowprev": ("tab_S7_set_F", "tab:set_F_detail", "Set~F, low initial prevalence"),
}
EXTRA_A = [  # Table S7.1(b) rows outside the panel: (row in setA_policies.csv, label)
    (H30, r"Network heuristic ($H=30$)$^{b}$"),
    ("oracle_const", r"Best constant vector$^{c}$"),
    ("GN", r"\quad agents 6--10$^{b}$"), ("G10", r"\quad all ten agents$^{b}$"),   # under the line G10T + ","
    ("PN", r"Pure PPO, agents 6--10$^{b}$"), ("P10", r"Pure PPO, all ten agents$^{b}$"),
    ("GH", tex_name("GH") + "$^{b}$"), ("SH150", tex_name("SH150") + "$^{b,d}$"),
    ("PENT05", tex_name("PENT05") + "$^{b,d,e}$"), ("T21a", tex_name("T21a") + "$^{b}$"),
]
G10T = tex_name("G10_teacher")   # "Guided PPO ($H=10$ teacher)", the name of the H = 10 arm in Table S7.1
assert G10T.startswith(tex_name("G") + " ")
TEACHER = G10T[len(tex_name("G")) + 1:]   # "($H=10$ teacher)", the second line of the two-line headers
TG_NAME = tex_name("TGI30") + "$^{b}$"   # "Trust-gated PPO", ten agents, outside the panel tests
NOTE_B = r"$^{b}$Outside the panel tests; Trust-gated PPO has ten agents."


def tg_panel(set_name):
    """The Trust-gated row of a panel set in both views (revision1.r2p_sets panels)."""
    t = pd.read_csv(SUMMARY / "r2p_sets_panels.csv").set_index(["set", "view"])
    net, prov = t.loc[(set_name, "net")], t.loc[(set_name, "provision")]
    assert int(net.tg_agents) == 10 and int(net.g_agents) == 5
    return net, prov


def tg_net_cells(r, kinds):
    kinds.extend(bound_kind(b) for b in (r.TG_minus_G_lo, r.TG_minus_G_hi))
    return [TG_NAME, num(r.TG_mean), f"{numg(r.TG_minus_G)} {cig(r.TG_minus_G_lo, r.TG_minus_G_hi)}",
            numg(r.TG_minus_G_median), numg(r.G_cheaper_pct), "--", "--"]


def label(key, teacher=False):
    if key == "all_free":
        return r"All free$^{a}$"
    if key == "network_heuristic":
        return r"Network heuristic ($H=10$)"
    if teacher and key == "G":
        return G10T
    return tex_name(key)


def panel(set_name):
    """Per panel policy: means, the comparison with G (policy minus G) and the Bonferroni/Holm p against G
    and P in both views. all_free and deployable_const are merged after a check that they are identical."""
    g = pd.read_csv(STATS / f"{set_name}_test_vs_G.csv").set_index("other")
    p = pd.read_csv(STATS / f"{set_name}_test_vs_P.csv").set_index("other")
    ext = pd.read_csv(STATS / f"{set_name}_panelext.csv")
    two = ext[(ext.part == "two_level") & (ext.view == "net") & (ext.arm == "G")].set_index("other")
    prov = {a: ext[(ext.part == "panel_provision") & (ext.arm == a)].set_index("other") for a in ("G", "P")}
    assert set(g.index) | {"G"} == set(PANEL) and set(p.index) | {"P"} == set(PANEL)
    n = int(g.n_instances.iloc[0])
    rows = {}
    for key in PANEL:
        r = dict(key=key)
        if key == "G":
            r.update(net=g.mean_ref.iloc[0], prov=prov["G"].mean_arm.iloc[0])
        else:
            r.update(net=g.loc[key, "mean_other"], prov=prov["G"].loc[key, "mean_other"],
                     diff=-two.loc[key, "mean_diff"], lo=-two.loc[key, "ci_high"], hi=-two.loc[key, "ci_low"],
                     median=-g.loc[key, "median_diff"], win=100 * g.loc[key, "win_rate"],
                     pg=pfs_pair(g.loc[key, "p_bonferroni"], g.loc[key, "p_holm"]),
                     pg_prov=pfs_pair(prov["G"].loc[key, "p_bonferroni"], prov["G"].loc[key, "p_holm"]))
            assert abs(two.loc[key, "mean_other"] - r["net"]) < 1e-6
        if key != "P":
            r.update(pp=pfs_pair(p.loc[key, "p_bonferroni"], p.loc[key, "p_holm"]),
                     pp_prov=pfs_pair(prov["P"].loc[key, "p_bonferroni"], prov["P"].loc[key, "p_holm"]))
        rows[key] = r
    a, d = rows["all_free"], rows.pop("deployable_const")
    assert all(a[k] == d[k] if isinstance(a[k], str) else abs(a[k] - d[k]) < 1e-6
               for k in a if k != "key"), f"deployable vector differs from all-free on {set_name}"
    return n, sorted(rows.values(), key=lambda r: r["net"])


def infections(set_name):
    b = pd.read_csv(SUMMARY / "breakthroughs_by_set.csv")
    b = b[(b.set == set_name) & (b.block == "test")]
    b = b[((b.kind == "arm") & b.row.isin(["G", "P"])) | ((b.kind == "label") & ~b.row.isin(["G", "P"]))]
    return b.set_index("row")


GAP = r"@{\hspace{7pt}}"   # extra space before the p columns, so that a number and a p never touch
SEP = r"@{\hspace{11pt}}"  # 7 pt more than the 4 pt between two columns, before the Difference column of
                           # panel (a), so that a mean cost and a negative difference never read as a
                           # subtraction
TIGHT = r"\setlength{\tabcolsep}{2pt}\medmuskip=2mu"   # column and operator spacing of every panel


def net_cells(r, kinds, teacher=False):
    """Cells of panel (a); kinds collects the bound_kind of each interval bound for the note."""
    if r["key"] == "G":
        return [label("G", teacher), num(r["net"]), "--", "--", "--", "--", r["pp"]]
    kinds.extend(bound_kind(b) for b in (r["lo"], r["hi"]))
    return [label(r["key"], teacher), num(r["net"]), f"{numg(r['diff'])} {cig(r['lo'], r['hi'])}",
            numg(r["median"]), numg(r["win"]), r["pg"], r.get("pp", "--")]


def prov_cells(r, teacher=False):
    return [label(r["key"], teacher), num(r["prov"]), r.get("pg_prov", "--"), r.get("pp_prov", "--")]


def net_tabular(body, letter="a", teacher=False):
    """Panel (a); with teacher, the headers name the H = 10 arm with its teacher on a second line."""
    head = (r"\makecell[b]{Policy minus Guided PPO\\" + TEACHER + "}") if teacher else "Policy minus Guided PPO"
    return r"""\begin{tabular}{@{}lr""" + SEP + "rrr" + GAP + "l" + GAP + r"""l@{}}
\multicolumn{7}{l}{\emph{(""" + letter + r""") Planner's net cost}} \\
\toprule
 & Mean & \multicolumn{3}{c}{""" + head + r"""} & \multicolumn{2}{c}{Bonferroni $p$ (Holm $p$) against} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Policy & cost & Difference [95\% CI] & Median & Guided & Guided PPO & Pure PPO \\
 & & & & cheaper & """ + (TEACHER + " " if teacher else "") + r"""& \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}"""


def prov_tabular(body, letter, with_infections, teacher=False):
    inf_head = (r" & \multicolumn{2}{c}{Infections per episode}", r"\cmidrule(lr){5-6}",
                r" & New ($S\to I$) & Breakthrough ($V\to I$)") if with_infections else ("", "", "")
    cols = "@{}lr" + GAP + "l" + GAP + "l" + ("rr" if with_infections else "") + "@{}"
    title = "Provision-cost view, and infections" if with_infections else "Provision-cost view"
    teacher_line = (" & & " + TEACHER + " & " + ("& & " if with_infections else "") + "\\\\\n") if teacher else ""
    return r"""\begin{tabular}{""" + cols + r"""}
\multicolumn{""" + str(6 if with_infections else 4) + r"""}{l}{\emph{(""" + letter + ") " + title + r"""}} \\
\toprule
 & Mean & \multicolumn{2}{c}{Bonferroni $p$ (Holm $p$) against}""" + inf_head[0] + r""" \\
\cmidrule(lr){3-4}""" + inf_head[1] + r"""
Policy & cost & Guided PPO & Pure PPO""" + inf_head[2] + r""" \\
""" + teacher_line + r"""\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}"""


NOTE_TESTS = (r"Intervals resample the agents, then the instances. Guided cheaper: \% of instances on which "
              r"Guided PPO has the lower mean cost. $^{a}$Also the constant vector chosen on V.")


def note_tests(kinds, teacher=False):
    """The note of panels (a) and (b): NOTE_TESTS with the sentences that the bound rule needs for the interval
    bounds of this table. With teacher, the H = 10 arm takes its teacher name."""
    text = NOTE_TESTS
    if teacher:
        old = "on which Guided PPO has"
        assert old in text
        text = text.replace(old, f"on which {G10T} has")
    bounds = ""
    if "zero" in kinds:
        bounds += r" A bound printed as 0 is exactly zero."
    if "extra" in kinds:
        bounds += r" Extra decimals show the sign of a bound near zero."
    head, foot = text.split(" $^{a}$")
    return head + bounds + " $^{a}$" + foot


def set_table(set_name):
    frag, lab, desc = SETS[set_name]
    n, rows = panel(set_name)
    inf = infections(set_name)
    hz = pd.read_csv(SUMMARY / "horizon_sets.csv").set_index(["set", "view", "row"])
    ep = int(inf.loc["all_free", "n_episodes"])
    a_body, b_body, kinds = [], [], []
    for r in rows:
        assert int(inf.loc[r["key"], "n_episodes"]) == ep and int(inf.loc[r["key"], "n_instances"]) == n
        a_body.append(" & ".join(net_cells(r, kinds)) + r" \\")
        b_body.append(" & ".join(prov_cells(r) + [num(inf.loc[r["key"], "new_infections"]),
                                                  num(inf.loc[r["key"], "breakthroughs"])]) + r" \\")
    h = [hz.loc[(set_name, v, H30)] for v in ("net", "provision")]
    assert int(h[0].n_instances) == n
    h30 = r"Network heuristic ($H=30$)$^{b}$"
    a_body += [r"\midrule", " & ".join([h30, num(h[0].mean_a)] + ["--"] * 5) + r" \\"]
    b_body += [r"\midrule", " & ".join([h30, num(h[1].mean_a), "--", "--", num(inf.loc[H30, "new_infections"]),
                                        num(inf.loc[H30, "breakthroughs"])]) + r" \\"]
    tn, tp = tg_panel(set_name)
    assert int(tn.n) == n and int(tn.n_episodes) == ep
    a_body.append(" & ".join(tg_net_cells(tn, kinds)) + r" \\")
    b_body.append(" & ".join([TG_NAME, num(tp.TG_mean), "--", "--", num(tp.new_infections), num(tp.breakthroughs)])
                  + r" \\")
    text = r"""\begin{table}[!htbp]
\centering
\caption{Panel tests on """ + desc + f" ({n} instances, {ep} paired episodes each)" + r""" under (a) the planner's net cost and (b) the provision-cost view, with infections per episode.}
\label{""" + lab + r"""}
\scriptsize
""" + TIGHT + "\n" + net_tabular(a_body) + r"""

\medskip
""" + prov_tabular(b_body, "b", True) + r"""

\smallskip
\parbox{\linewidth}{\footnotesize """ + note_tests(kinds) + " " + NOTE_B + r"""}
\end{table}"""
    write_fragment(frag, text)


SELECTION = (r"Chosen on V among seven guidance designs (Table~\ref{tab:supp_design_tests}) or three settings "
             r"(Table~\ref{tab:supp_seeds_main}).")


def set_a_table():
    frag, lab, desc = SETS["set_A_main"]
    n, rows = panel("set_A_main")
    pol = pd.read_csv(SUMMARY / "setA_policies.csv").set_index("row")
    assert pol.seen_before_plan.all()
    ep = int(pol.loc["all_free", "n_episodes"])
    a_body, b_body, kinds = [], [], []
    for r in rows:
        assert abs(pol.loc[r["key"], "mean_net"] - r["net"]) < 1e-6
        assert abs(pol.loc[r["key"], "mean_provision"] - r["prov"]) < 1e-6
        a_body.append(" & ".join(net_cells(r, kinds, teacher=True)) + r" \\")
        b_body.append(" & ".join(prov_cells(r, teacher=True)) + r" \\")
    h = pol.loc[H30]
    h30 = r"Network heuristic ($H=30$)$^{b}$"
    a_body += [r"\midrule", " & ".join([h30, num(h.mean_net)] + ["--"] * 5) + r" \\"]
    b_body += [r"\midrule", " & ".join([h30, num(h.mean_provision), "--", "--"]) + r" \\"]
    tn, tp = tg_panel("set_A_main")
    tga = pd.read_csv(SUMMARY / "r2p_sets_setA.csv").set_index("row").loc["TGI30"]
    assert int(tn.n) == n and int(tn.n_episodes) == ep == int(tga.n_episodes) and int(tga.n_seeds) == 10
    assert abs(tga.mean_net - tn.TG_mean) < 1e-6 and abs(tga.mean_provision - tp.TG_mean) < 1e-6
    a_body.append(" & ".join(tg_net_cells(tn, kinds)) + r" \\")
    b_body.append(" & ".join([TG_NAME, num(tp.TG_mean), "--", "--"]) + r" \\")

    def c_row(key, name, r=None):
        r = pol.loc[key] if r is None else r
        agents = str(int(r.n_seeds)) if r.kind == "arm" else ("1" if r.kind == "submitted" else "--")
        return " & ".join([name, agents, num(r.mean_net), num(r.mean_provision), num(r.mean_payer),
                           num(r.mean_societal), num(r.illness_cost), num(r.free_vax_cost), num(r.paid_vax_revenue),
                           num(r.total_infections), num(r.breakthroughs), f"{r.peak_infected:.3f}",
                           f"{r.final_vaccinated:.3f}", f"{r.free_frac:.2f}"]) + r" \\"

    c_body = [c_row(r["key"], label(r["key"], teacher=True)) for r in rows]
    c_body.append(r"\midrule")
    for key, name in EXTRA_A:
        if key == "GN":   # with its teacher, the arm's name and "all ten agents" are too wide for one line
            c_body.append(G10T + "," + " &" * 13 + r" \\")
        c_body.append(c_row(key, name))
    c_body.append(c_row(None, TG_NAME, tga))
    assert pol.loc["PENT05", "n_episodes"] == 5 and all(pol.loc[k, "n_episodes"] == ep for k, _ in EXTRA_A if k != "PENT05")
    assert all(abs(pol.loc[k, "mean_net"] - pol.loc["all_free", "mean_net"]) < 1e-6 for k in ("deployable_const", "P_published"))
    n_vec = load_json(SUMMARY / "const_summary.json")["deployable"]["n_vectors"]
    text = r"""\begin{table}[!htbp]
\centering
\caption{Detailed statistics on """ + desc + f" ({n} instances, {ep} paired episodes each)" + r""": panel tests under (a) the planner's net cost and (b) the provision-cost view; (c) four accounting views, cost components and infections.}
\label{""" + lab + r"""}
\scriptsize
""" + TIGHT + "\n" + net_tabular(a_body, teacher=True) + r"""

\medskip
""" + prov_tabular(b_body, "b", False, teacher=True) + r"""

\smallskip
\parbox{\linewidth}{\footnotesize """ + note_tests(kinds, teacher=True) + " " + NOTE_B + r"""}
\end{table}

\begin{table}[!htbp]
\ContinuedFloat
\centering
\caption{(continued) Detailed statistics on Set~A: (c) four accounting views, cost components and infections.}
\scriptsize
""" + TIGHT + r"""
\begin{tabular}{@{}lcrrrrrrrrrrrr@{}}
\multicolumn{14}{l}{\emph{(c) Accounting views, cost components and infections}} \\
\toprule
 & & \multicolumn{4}{c}{Mean cost by view} & \multicolumn{3}{c}{Net-cost components} & \multicolumn{2}{c}{Infections} & Peak & Final & Share \\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}
Policy & Agents & Net & Prov. & Payer & Soc. & Illness & Subsidy & Receipts & New & Break- & $I$ & $V$ & free \\
 & & & & & & & outlay & & & through & & & \\
\midrule
""" + "\n".join(c_body) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize Net, Prov., Soc.: planner's net cost, provision-cost view, societal view. Peak $I$, final $V$: population shares. $^{a}$As in panel (a). $^{b}$Outside the panel tests. $^{c}$Per instance, the cheapest of the """ + str(n_vec) + r""" constant vectors on separate selection episodes. $^{d}$""" + SELECTION + r""" $^{e}$Episodes 0--4.}
\end{table}"""
    write_fragment(frag, text)


if __name__ == "__main__":
    set_a_table()
    for s in SETS:
        if s != "set_A_main":
            set_table(s)
