"""
Supplementary Tables S16.1 and S16.2: every policy on the second test set (704 held-out instances), by row, under the planner's net cost
(S16.1) and the provision-cost view (S16.2).

    python -B figures/tab_S16_heldout_r53.py      # run from code/

Writes exhibits/tables/tab_S16_1_heldout_net.tex and tab_S16_2_heldout_prov.tex (LF, as the other
supplement fragments). Rows: the fixed policies of the panel (the constant vector chosen on V is all free), the network
heuristic with H = 30, the three training methods, Guided PPO (H = 30 teacher), Tuned pure PPO and the exploratory
trust-gated agents with the H = 10 teacher. Columns: mean cost on each row of the set and over all 704 instances, the
difference from all free over all 704 instances (% of the mean all-free cost, two-level bootstrap 95% interval) and the
share of the 704 instances on which the policy costs less than all free.

Inputs (read only): RUN/eval/summary/r53_heldout_panel.csv (revision1.r53_analyses heldout). The twelve rule-based
policies print \\pend{RULES...} cells until r53_heldout_panel_rules.csv (heldout --rules) exists; then this
script fills them.
"""

import re

import pandas as pd

from figure_utils import DISPLAY_NAMES, REV_EVAL_DIR
from supp_tex_r1 import write_fragment

SUMMARY = REV_EVAL_DIR / "summary"
ROWS = ["A", "B-stable", "B-borderline", "B-unstable", "C", "D", "E1000", "F", "all"]
ROW_HEAD = {"A": "A", "B-stable": r"\makecell[r]{B-\\stable}", "B-borderline": r"\makecell[r]{B-\\border.}",
            "B-unstable": r"\makecell[r]{B-\\unstab.}", "C": "C", "D": "D", "E1000": "E$^{c}$",
            "F": "F", "all": "All"}
RULES = ["random", "half_free", "high_risk_free", "price_sensitive_free", "largest_groups_free", "most_infected_free",
         "composite_score", "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5",
         "threshold_rule_paid", "threshold_rule_free"]
GROUPS = [
    ("Fixed policies", ["all_free", "all_paid", "random", "half_free", "high_risk_free", "price_sensitive_free",
                        "largest_groups_free", "most_infected_free", "composite_score", "network_heuristic_H1_sub10",
                        "network_heuristic_H2", "network_heuristic_H5", "network_heuristic", "threshold_rule_paid",
                        "threshold_rule_free", "network_heuristic_H30"]),
    ("Training methods", ["P10", "G10", "TGI30"]),
    ("Other learned arms", ["GH", "PENT05", "TGI10x"]),
]
VIEWS = {"net": ("tab_S16_1_heldout_net", "tab:supp_heldout_net", "the planner's net cost"),
         "prov": ("tab_S16_2_heldout_prov", "tab:supp_heldout_prov", "the provision-cost view")}
N_ROWS = {"A": 300, "B-stable": 30, "B-borderline": 30, "B-unstable": 30, "C": 180, "D": 54, "E1000": 20, "F": 60,
          "all": 704}


def name(key):
    """Display names. Both teachers of each guided design appear, so the arms carry their teacher; the H = 10 heuristic carries its horizon."""
    text = {"G10": DISPLAY_NAMES["G10_teacher"], "TGI30": DISPLAY_NAMES["TGI30_teacher"],
            "TGI10x": DISPLAY_NAMES["TGI10x"] + "$^{b}$", "P10": "Pure PPO",
            "network_heuristic": DISPLAY_NAMES["network_heuristic"] + " (H = 10)"}.get(key, DISPLAY_NAMES[key])
    return re.sub(r"H = (\d+)", r"$H=\1$", text)


def signed(x, dec=2, bound=False):
    """$-$2.29 or +2.14; an interval bound that is not zero but rounds to zero gets up to three more decimals."""
    if bound and round(x, dec) == 0 and abs(x) > 1e-9:
        dec = next((d for d in range(dec + 1, dec + 4) if round(x, d) != 0), dec + 3)
    if abs(x) < 1e-9:
        return f"{0:.{dec}f}"
    return ("$-$" if x < 0 else "+") + f"{abs(x):,.{dec}f}"


def load():
    panel = pd.read_csv(SUMMARY / "r53_heldout_panel.csv")
    rules_file = SUMMARY / "r53_heldout_panel_rules.csv"
    if rules_file.exists():   # the same rows plus the twelve rule-based policies
        rp = pd.read_csv(rules_file)
        same = rp[rp.policy.isin(panel.policy.unique())]
        key = ["policy", "view", "row"]
        pd.testing.assert_frame_equal(same.sort_values(key).reset_index(drop=True)[panel.columns],
                                      panel.sort_values(key).reset_index(drop=True))
        panel = rp
    return panel.set_index(["policy", "view", "row"])


def check(panel):
    af = panel.loc[("all_free", "net", "all"), "mean"]
    for (pol, v, row), r in panel.iterrows():
        assert r["n"] == N_ROWS[row], (pol, v, row)
        if row == "all":
            assert abs(r["mean_AF"] - af) < 1e-9
        if pol != "all_free" and row == "all":
            assert abs(r["win_share_vs_AF"] - r["wins"] / r["n"]) < 1e-12
    keys = {k for _, ks in GROUPS for k in ks}
    assert keys - set(RULES) <= {p for p, _, _ in panel.index}, keys - {p for p, _, _ in panel.index}
    assert int(panel.loc[("TGI10x", "net", "all"), "agents"]) == 10 and int(panel.loc[("GH", "net", "all"), "agents"]) == 5


def build(panel, view):
    stem, label, view_text = VIEWS[view]
    pending = []
    head = [
        r" & \multicolumn{9}{c}{Mean cost by row} & Difference from & Win \\",
        r"\cmidrule(lr){2-10}",
        r"Policy & " + " & ".join(ROW_HEAD[r] for r in ROWS) + r" & all free, \% [95\%] & share \\",
        r"$n$ & " + " & ".join(f"{N_ROWS[r]:,}" for r in ROWS) + r" & & \\",
    ]
    body = []
    for g, (title, keys) in enumerate(GROUPS):
        if g:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for key in keys:
            label_cell = name(key) + ("$^{a}$" if key == "all_free" else "")
            if (key, view, "all") not in panel.index:
                assert key in RULES, key
                k = f"RULES.panel.{key}.{view}"
                cells = [label_cell] + [rf"\pend{{{k}.row.{r}.mean}}" for r in ROWS]
                cells += [rf"\pend{{{k}.pct}} [\pend{{{k}.pct_lo}}, \pend{{{k}.pct_hi}}]", rf"\pend{{{k}.win_share}}"]
                pending.append(k)
            else:
                a = panel.loc[(key, view, "all")]
                cells = [label_cell] + [f"{panel.loc[(key, view, r), 'mean']:,.0f}" for r in ROWS]
                if key == "all_free":
                    cells += ["--", "--"]
                else:
                    cells += [f"{signed(a['pct'])} [{signed(a['pct_lo'], bound=True)}, {signed(a['pct_hi'], bound=True)}]",
                              f"{a['win_share_vs_AF']:.2f}"]
            body.append(" & ".join(cells) + r" \\")
    agents = {k: int(panel.loc[(k, view, "all"), "agents"]) for k in ("P10", "G10", "TGI30", "GH", "PENT05", "TGI10x")}
    assert agents == {"P10": 10, "G10": 10, "TGI30": 10, "GH": 5, "PENT05": 3, "TGI10x": 10}, agents
    note = ("Agents: ten per learned arm (Guided PPO ($H=30$ teacher): five; Tuned pure PPO: three). $^{a}$Also the "
            "constant vector chosen on V. $^{b}$Exploratory. $^{c}$Set E at $N=1000$.")
    text = "\n".join([
        "% Generated table fragment; regenerate it from its script, do not edit by hand.",
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{Every policy on the second test set (704 held-out instances), by row, under {view_text}.}}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}l" + "r" * len(ROWS) + "rr@{}}",
        r"\toprule", *head, r"\midrule", *body, r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}",
        r"\end{table}"])
    write_fragment(stem, text)
    return pending


def main():
    panel = load()
    check(panel)
    for view in VIEWS:
        pending = build(panel, view)
        print(view, "rows waiting for the rule runs:", len(pending))


if __name__ == "__main__":
    main()
