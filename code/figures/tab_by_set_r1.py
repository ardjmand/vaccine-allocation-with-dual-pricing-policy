"""
Main Table 7 of revision 1: the gap to the all-free
baseline on every set other than Set A, under the planner's net cost. The provision-view twin is Table S7 tab:supp_by_set_prov.

    python -B figures/tab_by_set_r1.py      # run from code/

Writes exhibits/tables/by_set_r1.tex. One row per set (net cost):
- gap_pct of by_set.csv for Guided PPO and Pure PPO (five panel agents, two-level 95% intervals) and for
  the H = 10 and H = 30 heuristics. gap_pct is the mean over the instances of (X - AF) / AF; the header and the note say so;
- a marker where the panel Wilcoxon test of the learner against all-free has Bonferroni p < 0.05
  (learner_tests_by_set.csv; factor 17); the note says that the intervals are not tests;
- the share of group-epochs designated free and the breakthrough infections per episode of both learners
 ;
- the per-set sign test of Guided PPO against Pure PPO (by_set.csv, copied there from S-set.json), with the
  seeds as tested: W/L/T in the table, a dagger where the Holm p < 0.05, and in the note a pointer to
  Table S14.8, which gives every Holm p (so that the table fits the text width without scaling; G2-03). On A' the same comparison is
  a test of Table S14.2 (GF3), so the cell points there instead of repeating it.
Trust-gated PPO (ten agents; no panel
test) in a second block under the unchanged tabular, two sets per line, because a ninth gap column would make the
table about 90 pt wider than the text: its gap_pct with the 95% interval from RUN/eval/summary/r2p_sets_byset.csv
(revision1.r2p_sets byset; the by_set draws plus one weight draw of ten agents).
"""

import csv
import os
import re

from figure_utils import REPO, REV_EVAL_DIR

TABLE_DIR = REPO / "exhibits" / "tables"
SUMMARY = REV_EVAL_DIR / "summary"

SETS = [  # (by_set name, row label); the order of by_set.csv and of S-set1-16
    ("set_A_prime", "A$'$"), ("set_B_stable", "B-stable"), ("set_B_borderline", "B-borderline"),
    ("set_B_unstable", "B-unstable"), ("set_C_threshold_grid", "C"), ("set_D_topology_grid", "D"),
    ("set_E_scale_N300", "E, $N=300$"), ("set_E_scale_N500", "E, $N=500$"), ("set_E_scale_N1000", "E, $N=1000$"),
    ("set_E_scale_N2000", "E, $N=2000$"), ("set_E_scale_N5000", "E, $N=5000$"),
    ("set_E_scale_N10000", "E, $N=10{,}000$"), ("set_F_lowprev", "F"), ("set_G_K10", "G, 10 groups"),
    ("set_G_K15", "G, 15 groups"), ("set_G_K20", "G, 20 groups"),
]
POINT_TO_TABLE8 = "set_A_prime"
VIEWS = [("net", "net", "Net"), ("prov", "provision", "Prov.")]  # by_set view, learner_tests view, label
SHOWN = "net"  # the main table shows the net-cost rows; the provision rows are in Table S7
ZERO = 1e-9  # |gap| in % below this is float noise around an exact 0 (8.8e-15 occurs on Set E, N = 10,000)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def signed(x, dec=1):
    """$-$2.3 or +2.5; a nonzero value that rounds to zero keeps its sign; an exact 0 prints 0.0."""
    s = f"{abs(x):,.{dec}f}"
    if abs(x) < ZERO:
        return f"{0:.{dec}f}"
    return ("$-$" if x < 0 else "+") + s


def load():
    by_set = {(r["set"], r["view"]): r for r in read_csv(SUMMARY / "by_set.csv")}
    panel = {(r["set"], r["view"], r["arm"]): float(r["p_bonferroni17"])
             for r in read_csv(SUMMARY / "learner_tests_by_set.csv") if r["other"] == "all_free"}
    bt = {(r["set"], r["row"]): float(r["breakthroughs"])
          for r in read_csv(SUMMARY / "breakthroughs_by_set.csv") if r["block"] == "test" and r["kind"] == "arm"}
    tg = {(r["set"], r["view"]): r for r in read_csv(SUMMARY / "r2p_sets_byset.csv")}
    assert set(tg) == set(by_set) and all(r["tg_agents"] == "10" for r in tg.values())
    for k, r in by_set.items():   # Trust-gated PPO is in the column of the same set and view
        by_set[k] = dict(r, **{c: v for c, v in tg[k].items() if c.startswith("TG_gap_pct")})
    return by_set, panel, bt


def check(by_set, panel, bt):
    assert {s for s, _ in by_set} == {s for s, _ in SETS} and len(by_set) == 2 * len(SETS)
    for s, _ in SETS:
        net, prov = by_set[(s, "net")], by_set[(s, "prov")]
        for k in ("n", "G_free", "P_free", "sign_seeds", "outside_panel"):
            assert net[k] == prov[k], (s, k)  # view-free columns agree
        assert "not seen before the analysis plan" in net["data_label"]
        assert (s, "G") in bt and (s, "P") in bt, s
    assert {s for s, _, _ in panel} - {"set_A_main"} <= {s for s, _ in SETS}  # Set A is in Table 6


def gap_cell(r, arm, mark):
    return (f"{signed(float(r[arm + '_gap_pct']))}{mark} "
            f"[{signed(float(r[arm + '_gap_pct_lo']))}, {signed(float(r[arm + '_gap_pct_hi']))}]")


def heur_cell(r, arm):
    return signed(float(r[arm + "_gap_pct"])) if r[arm + "_gap_pct"] else "--"


def build(by_set, panel, bt):
    v, pv = next((v, pv) for v, pv, _ in VIEWS if v == SHOWN)
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        (r"\caption{Gaps to the all-free baseline on the sets other than Set~A, under the planner's net cost: "
         r"means over the instances of the relative gap to the all-free cost of the instance.}"),
        r"\label{tab:by_set}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrrccr@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Mean relative gap to all-free, \%} & & & \\",
        r"\cmidrule(lr){3-6}",
        (r" & & Guided PPO & Pure PPO & \multicolumn{2}{c}{Network heuristic} & Share & Breakthr. & "
         r"Sign test \\"),
        r"\cmidrule(lr){5-6}",
        r"Set & $n$ & [95\% interval] & [95\% interval] & $H=10$ & $H=30$ & free & infections & W/L/T \\",
        r"\midrule",
    ]
    holm = {}  # the sign-test Holm p moves to the note (the table fits the text width without scaling)
    for s, label in SETS:
        r = by_set[(s, v)]
        marks = {arm: ("$^{*}$" if panel.get((s, pv, arm), 1.0) < 0.05 else "") for arm in ("G", "P")}
        cells = [label, r["n"], gap_cell(r, "G", marks["G"]), gap_cell(r, "P", marks["P"]),
                 heur_cell(r, "H10"), heur_cell(r, "H30"),
                 f"{float(r['G_free']):.2f}/{float(r['P_free']):.2f}", f"{bt[(s, 'G')]:,.0f}/{bt[(s, 'P')]:,.0f}"]
        if s == POINT_TO_TABLE8:
            cells.append(r"Table~\ref{tab:supp_gf}")
        else:
            holm[s] = float(r["sign_p_holm"])
            sig = "$^{\\dagger}$" if holm[s] < 0.05 else ""
            cells.append(f"{r['sign_wins']}/{r['sign_losses']}/{r['sign_ties']}{sig}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    half = len(SETS) // 2
    tg_rows = [" & ".join([label, by_set[(s, v)]["n"], gap_cell(by_set[(s, v)], "TG", "")]) for s, label in SETS]
    lines += [r"\par\medskip", r"\begin{tabular}{@{}lrr@{\hspace{14pt}}lrr@{}}",
              r"\multicolumn{6}{@{}l}{\emph{Trust-gated PPO (ten agents; outside the panel tests): mean relative gap to "
              r"all-free, \%}} \\",
              r"\toprule", r"Set & $n$ & [95\% interval] & Set & $n$ & [95\% interval] \\", r"\midrule"]
    lines += [a + " & " + b + r" \\" for a, b in zip(tg_rows[:half], tg_rows[half:])]
    lines += [r"\bottomrule", r"\end{tabular}"]
    body = "\n".join(lines)
    sig = [s for s, p in holm.items() if p < 0.05]
    assert sig, "no dagger: the note sentence would be idle"
    holm_text = r"$^{\dagger}$Holm $p<0.05$ over the 17 sign tests (Table~\ref{tab:supp_set_tests})"

    # the note names these groups of sets in words; the assertions tie the words to the data
    no_panel = {s for s, _ in SETS if not any((s, pv, a) in panel for _, pv, _ in VIEWS for a in "GP")}
    assert no_panel == {"set_A_prime", "set_E_scale_N5000", "set_E_scale_N10000", "set_G_K10", "set_G_K15",
                        "set_G_K20"}, no_panel
    ten = {s for s, _ in SETS if by_set[(s, "net")]["sign_seeds"] == "10"}
    assert ten == {"set_A_prime", "set_B_stable", "set_B_borderline", "set_B_unstable", "set_C_threshold_grid",
                   "set_D_topology_grid", "set_E_scale_N1000", "set_F_lowprev"}, ten
    assert {by_set[(s, "net")]["sign_seeds"] for s, _ in SETS} - {"10"} == {"5"}
    assert sum(int(by_set[(s, "net")]["n"]) for s in ten) == 704
    outside = {s for s, _ in SETS if by_set[(s, "net")]["outside_panel"] == "True"}
    assert outside == no_panel - {"set_A_prime"}, outside
    zeros = []
    if re.search(r"\$-\$0\.0(?!\d)", body):
        zeros.append("a signed $-$0.0 is a negative value that rounds to zero")
    if re.search(r"\+0\.0(?!\d)", body):
        zeros.append("a signed +0.0 is a positive value that rounds to zero")
    if re.search(r"[\[ ]0\.0[,\]]", body):
        zeros.append("0.0 is exactly zero")
    assert len(SETS) + 1 == 17   # the 17 sign tests that the note names
    note = (
        "Gaps below $-100$\\%: negative net costs. Intervals resample the agents, "
        "then the instances" + "".join("; " + z for z in zeros) + ". "
        "$^{*}$Bonferroni $p<0.05$ against all free in the panel test. "
        "Share free, breakthrough infections (per episode): Guided PPO/Pure PPO. "
        "Sign test: ten agents each on A$'$, B, C, D, E ($N=1000$) and F, five elsewhere; "
        f"{holm_text}. --: not evaluated."
    )
    lines += [r"\par\smallskip", r"\begin{minipage}{\textwidth}", r"\footnotesize " + note, r"\end{minipage}",
              r"\end{table}"]
    return lines


def write(name_, lines):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f"{name_}.tex"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))  # CRLF, as the main-text table fragments
    os.replace(tmp, path)
    print("wrote", path)


def main():
    by_set, panel, bt = load()
    check(by_set, panel, bt)
    write("by_set_r1", build(by_set, panel, bt))


if __name__ == "__main__":
    main()
