"""
Main Table 6: every
policy of the main comparison on the second test set (704 held-out instances), under both cost views.

    python -B figures/tab_main_comparison_r53.py      # run from code/

Writes exhibits/tables/main_comparison_r53.tex (CRLF, ASCII, as the other main-table fragments).

(a) Thirteen rows, fixed before the rule results (D6): eight fixed policies, the three training methods (ten agents
    each) and two other learned arms. Columns: agents, mean cost and the difference from all free (% of the mean
    all-free cost, two-level bootstrap 95% interval) in both views, share of group-epochs designated free.
(b) Paired differences: the four tests fixed before the second test set was evaluated (Holm p over the nine tests
    of their family, read from RUN/eval/trust/S-TG.json), and six descriptive contrasts, among them Guided PPO
    (H = 30 teacher) minus pure PPO.

Inputs (read only): RUN/eval/summary/r53_heldout_panel.csv and r53_heldout_contrasts.csv (revision1.r53_analyses
heldout), RUN/eval/trust/S-TG.json. The four rule-based rows of (a) print \\pend{RULES...} cells until
r53_heldout_panel_rules.csv (r53_analyses heldout --rules) exists; then this script fills them.
"""

import json
import math
import os
import re

import pandas as pd

from figure_utils import DISPLAY_NAMES, REPO, REV_EVAL_DIR

TABLE = REPO / "exhibits" / "tables" / "main_comparison_r53.tex"
SUMMARY = REV_EVAL_DIR / "summary"
TRUST = REV_EVAL_DIR / "trust"
VIEWS = ["net", "prov"]
N_INST = 704

GROUPS = [
    ("Fixed policies", ["all_free", "all_paid", "composite_score", "threshold_rule_paid", "threshold_rule_free",
                        "network_heuristic_H1_sub10", "network_heuristic", "network_heuristic_H30"]),
    ("Training methods", ["P10", "G10", "TGI30"]),
    ("Other learned arms", ["GH", "PENT05"]),
]
RULES = {"composite_score", "threshold_rule_paid", "threshold_rule_free", "network_heuristic_H1_sub10"}
# (A, B, ids of the tests fixed before the second test set, net and provision view; None: descriptive)
CONTRASTS = [
    ("TGI30", "P10", ("S-TG3", "S-TG4")),
    ("TGI30", "network_heuristic_H30", ("S-TG1", "S-TG2")),
    ("TGI30", "G10", None),
    ("TGI30", "GH", None),
    ("TGI30", "PENT05", None),
    ("G10", "P10", None),
    ("G10", "network_heuristic", None),
    ("GH", "P10", None),
]


def name(key):
    """Display names from figure_utils. Both teachers of the decaying-weight design appear, so the
    guided arms carry their teacher; the H = 10 heuristic carries its horizon."""
    text = {"G10": DISPLAY_NAMES["G10_teacher"], "network_heuristic": DISPLAY_NAMES["network_heuristic"] + " (H = 10)",
            "P10": "Pure PPO"}.get(key, DISPLAY_NAMES[key])
    return re.sub(r"H = (\d+)", r"$H=\1$", text)


def signed(x, dec=2, bound=False):
    """$-$2.29 or +2.14; an interval bound that is not zero but rounds to zero gets up to three more decimals, so
    that its sign shows."""
    if bound and round(x, dec) == 0 and abs(x) > 1e-9:
        dec = next((d for d in range(dec + 1, dec + 4) if round(x, d) != 0), dec + 3)
    if abs(x) < 1e-9:
        return f"{0:.{dec}f}"
    return ("$-$" if x < 0 else "+") + f"{abs(x):,.{dec}f}"


def pval(p):
    """Two significant digits; scientific below 0.001; 1.0 at the cap."""
    if p >= 0.995:
        return "1.0"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{p:.{1 - math.floor(math.log10(p))}f}"


def pend(key):
    return rf"\pend{{{key}}}"


def interval(r):
    return f"{signed(r['pct'])} [{signed(r['pct_lo'], bound=True)}, {signed(r['pct_hi'], bound=True)}]"


def load():
    panel = pd.read_csv(SUMMARY / "r53_heldout_panel.csv")
    rules_file = SUMMARY / "r53_heldout_panel_rules.csv"
    if rules_file.exists():   # the same rows plus the twelve rule-based policies
        rp = pd.read_csv(rules_file)
        same = rp[rp.policy.isin(panel.policy.unique())].reset_index(drop=True)
        pd.testing.assert_frame_equal(same.sort_values(["policy", "view", "row"]).reset_index(drop=True)[panel.columns],
                                      panel.sort_values(["policy", "view", "row"]).reset_index(drop=True))
        panel = rp
    panel = panel[panel.row == "all"].set_index(["policy", "view"])
    con = pd.read_csv(SUMMARY / "r53_heldout_contrasts.csv")
    con = con[con.row == "all"].set_index(["contrast", "view"])
    stg = json.loads((TRUST / "S-TG.json").read_text(encoding="utf-8"))
    return panel, con, stg


def check(panel, con, stg):
    assert stg["family"] == "S-TG" and stg["holm_m"] == 9 and stg["n_instances"] == N_INST
    tests = {t["id"]: t for t in stg["tests"]}
    af = panel.loc[("all_free", "net"), "mean"]
    assert abs(af - stg["tests"][0]["mean_AF"]) < 1e-9 and abs(af - panel.loc[("all_free", "prov"), "mean"]) < 1e-9
    for (pol, v), r in panel.iterrows():
        assert r["n"] == N_INST and abs(r["mean_AF"] - af) < 1e-9, (pol, v)
    for a, b, ids in CONTRASTS:
        for v, tid in zip(VIEWS, ids or (None, None)):
            c = con.loc[(f"{a} - {b}", v)]
            assert c["n"] == N_INST
            assert abs(c["mean_A"] - panel.loc[(a, v), "mean"]) < 1e-9 and abs(c["mean_B"] - panel.loc[(b, v), "mean"]) < 1e-9
            if tid:   # the frozen test: same arms, same view, same interval, the stored Holm p
                t = tests[tid]
                assert t["A"] == a and t["B"] == b and t["view"] == v and t["completed"], tid
                assert abs(c["p_holm_m9"] - t["p_holm"]) < 1e-15, tid
                assert abs(c["pct"] - 100 * t["rel_diff"]) < 1e-9, tid
                assert all(abs(x - 100 * y) < 1e-9 for x, y in zip((c["pct_lo"], c["pct_hi"]), t["ci_rel"])), tid
                assert len(t["seeds_A"]) == 10 and len(t["seeds_B"]) in (1, 10), tid
            else:
                assert pd.isna(c["p_holm_m9"])
    for key in ["P10", "G10", "TGI30"]:
        assert int(panel.loc[(key, "net"), "agents"]) == 10, key
    assert int(panel.loc[("GH", "net"), "agents"]) == 5 and int(panel.loc[("PENT05", "net"), "agents"]) == 3


def build(panel, con, stg):
    tests = {t["id"]: t for t in stg["tests"]}
    af = panel.loc[("all_free", "net"), "mean"]
    pending = []
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Policies on the second test set (704 held-out instances) under both cost views. Panel~(b) gives "
        r"paired differences; only its first two rows are tests.}",
        r"\label{tab:main_comparison}\label{tab:trust_gated}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\multicolumn{7}{@{}l}{(a) Policies} \\",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Mean cost} & \multicolumn{2}{c}{Difference from all free, \% [95\% interval]} & Share \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Policy & Agents & Net & Prov. & Net & Prov. & free \\",
    ]
    for head, keys in GROUPS:
        lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{head}}}}} \\"]
        for key in keys:
            if (key, "net") not in panel.index:
                assert key in RULES, key
                k = f"RULES.panel.{key}"
                cells = [name(key), "--", pend(f"{k}.net.mean"), pend(f"{k}.prov.mean")]
                cells += [f"{pend(f'{k}.{v}.pct')} [{pend(f'{k}.{v}.pct_lo')}, {pend(f'{k}.{v}.pct_hi')}]" for v in VIEWS]
                cells.append(pend(f"{k}.free"))
                pending.append(k)
            else:
                rn = panel.loc[(key, "net")]
                agents = str(int(rn["agents"])) if rn["agents"] > 0 else "--"
                cells = [name(key), agents] + [f"{panel.loc[(key, v), 'mean']:,.1f}" for v in VIEWS]
                cells += ["--" if key == "all_free" else interval(panel.loc[(key, v)]) for v in VIEWS]
                assert abs(rn["free_share"] - panel.loc[(key, "prov"), "free_share"]) < 1e-12
                cells.append(f"{rn['free_share']:.2f}")
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\par\medskip"]

    lines += [
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\multicolumn{6}{@{}l}{(b) Paired differences} \\",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Net} & \multicolumn{2}{c}{Prov.} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"Difference & Agents & \% [95\% interval] & Holm $p$ & \% [95\% interval] & Holm $p$ \\",
        r"\midrule",
    ]
    for i, (a, b, ids) in enumerate(CONTRASTS):
        if i == 0 or CONTRASTS[i - 1][0] != a:   # rows grouped by the first arm, so that the labels stay short
            lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{name(a)} minus}}}} \\")
        na, nb = (int(panel.loc[(k, "net"), "agents"]) for k in (a, b))
        cells = [r"\quad " + name(b), f"{na}/{nb if nb else '--'}"]
        for v, tid in zip(VIEWS, ids or (None, None)):
            cells += [interval(con.loc[(f"{a} - {b}", v)]), pval(tests[tid]["p_holm"]) if tid else "--"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]

    note = ("Net, Prov.: planner's net cost, provision-cost view. Differences: \\% of the mean all-free cost "
            f"({af:,.1f} in both views). Holm $p$: over the nine tests fixed for this set "
            r"(Section~\ref{subsec:exp_design}).")
    lines += [r"\par\smallskip", r"\begin{minipage}{\textwidth}", r"\footnotesize " + note, r"\end{minipage}",
              r"\end{table}"]
    return lines, pending


def write(lines):
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    tmp = TABLE.with_suffix(".tmp")
    tmp.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))   # CRLF, as the main-text table fragments
    os.replace(tmp, TABLE)
    print("wrote", TABLE)


def main():
    panel, con, stg = load()
    check(panel, con, stg)
    lines, pending = build(panel, con, stg)
    write(lines)
    print("rows waiting for the rule runs:", pending or "none")
    for a, b, ids in CONTRASTS:
        for v in VIEWS:
            c = con.loc[(f"{a} - {b}", v)]
            print(f"{a} - {b} ({v}): {c['pct']:.2f} [{c['pct_lo']:.2f}, {c['pct_hi']:.2f}]")


if __name__ == "__main__":
    main()
