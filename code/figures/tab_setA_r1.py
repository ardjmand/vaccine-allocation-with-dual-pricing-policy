"""
Main Table 7: the policies on the benchmark (Set A) under four cost views.

    python -B figures/tab_setA_r1.py        # run from code/

Writes two \\input-ready floats to exhibits/tables/:
- setA_r1.tex: 12 rows: eight fixed policies, the three training methods (Guided PPO and pure PPO with all ten
  agents, D3; Trust-gated PPO with its ten agents) and pure PPO trained on the provision-cost reward (three agents),
  with ranks among the 12 rows under the net, provision, payer and societal views;
- setA_r1_fallback.tex: a shorter form that the article does not use (the payer view moves to Table S7.1; the
  composite score, the myopic rule and pure PPO trained on the provision-cost reward leave the table; the ranks are
  recomputed among the remaining rows).

Inputs (read only): POLICIES_CSV and GAPS_CSV below, setA_summary.json. Gaps are mean differences over the mean all-free cost.

Trust-gated PPO ran on Set A in the parity runs. Its rows come from NEW_POLICIES_CSV and NEW_GAPS_CSV, which
`revision1.r2p_setA setA` writes by running `results_tables setA` unchanged with the parity labels; every other row
is read from the stored files, which stay unchanged. Without the new files, the cells of TGI30 and every rank (the
ranks run over all 12 rows) print \\pend{PARITY...}.
"""

import csv
import json
import os
import re

from figure_utils import DISPLAY_NAMES, REPO, REV_EVAL_DIR

TABLE_DIR = REPO / "exhibits" / "tables"
SUMMARY = REV_EVAL_DIR / "summary"
POLICIES_CSV = SUMMARY / "setA_policies.csv"
GAPS_CSV = SUMMARY / "setA_gaps_af.csv"
NEW_POLICIES_CSV = SUMMARY / "r2p_setA_policies.csv"   # the same files with the parity rows added
NEW_GAPS_CSV = SUMMARY / "r2p_setA_gaps_af.csv"

FIXED = ["all_free", "all_paid", "composite_score", "threshold_rule_paid", "threshold_rule_free",
         "network_heuristic_H1_sub10", "network_heuristic", "network_heuristic_H30"]
LEARNED = ["P10", "G10", "TGI30", "T21a"]
PARITY = {"TGI30"}
FALLBACK_DROP = {"composite_score", "network_heuristic_H1_sub10", "T21a"}
VIEWS = ["net", "provision", "payer", "societal"]
RANK_HEAD = {"net": "Net", "provision": "Prov.", "payer": "Payer", "societal": "Soc."}
WRAP = {"T21a"}  # its display name is set on two lines so that the table fits the text width
AGENTS = {"P10": 10, "G10": 10, "TGI30": 10, "T21a": 3}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def name(row):
    text = DISPLAY_NAMES[row]
    if row == "network_heuristic":
        text += " (H = 10)"  # the H = 30 heuristic is in the same table
    return re.sub(r"H = (\d+)", r"$H=\1$", text)


def signed(x, dec=1, bound=False):
    """Typeset number with sign: $-$2.3 or +2.5; a value that rounds to zero keeps its sign ($-$0.0). An interval
    bound (bound=True) that is not zero but rounds to zero gets up to three more decimals, so that its sign shows
   ."""
    if bound and round(x, dec) == 0:
        dec = next((d for d in range(dec + 1, dec + 4) if round(x, d) != 0), dec)
    s = f"{abs(x):,.{dec}f}"
    if x == 0:
        return s
    return ("$-$" if x < 0 else "+") + s


def plain(x, dec=0):
    """Costs in whole units, as Table S7.1 prints them."""
    s = f"{abs(x):,.{dec}f}"
    return ("$-$" + s) if x < 0 and float(s.replace(",", "")) != 0 else s


def pend(key):
    return rf"\pend{{{key}}}"


def zero_note(lines):
    """Clause for the note when a nonzero interval end rounds to zero and keeps its sign."""
    signs = [s for s in ("$-$0.0", "+0.0") if any(re.search(re.escape(s) + r"(?!\d)", l) for l in lines)]
    if not signs:
        return ""
    return "; a signed " + " or ".join(signs) + " is a nonzero value that rounds to zero"


def ranks(means):
    """1 = lowest mean; ties share the better rank (method 'min')."""
    return {k: 1 + sum(v < means[k] for v in means.values()) for k in means}


def load():
    pol = {r["row"]: r for r in read_csv(POLICIES_CSV)}
    gaps = {(r["row"], r["view"]): r for r in read_csv(GAPS_CSV)}
    if NEW_POLICIES_CSV.exists():   # only the parity rows are taken from the new files
        pol.update({r["row"]: r for r in read_csv(NEW_POLICIES_CSV) if r["row"] in PARITY})
        gaps.update({(r["row"], r["view"]): r for r in read_csv(NEW_GAPS_CSV) if r["row"] in PARITY})
    with open(SUMMARY / "setA_summary.json", encoding="utf-8") as f:
        summ = json.load(f)
    return pol, gaps, summ


def check(pol, gaps, summ):
    have = [r for r in FIXED + LEARNED if r in pol]
    assert set(FIXED + LEARNED) - set(have) <= PARITY, set(FIXED + LEARNED) - set(have)
    for r in have:
        assert int(pol[r]["n_instances"]) == summ["n_instances"] and int(pol[r]["n_episodes"]) == 10, r
        if r in AGENTS:
            assert int(pol[r]["n_seeds"]) == AGENTS[r], (r, pol[r]["n_seeds"])
        for view in ("net", "provision"):
            if r != "all_free":
                g = gaps[(r, view)]
                assert abs(float(g["mean_a"]) - float(pol[r][f"mean_{view}"])) < 1e-6, (r, view)
                assert abs(float(g["mean_b"]) - float(pol["all_free"][f"mean_{view}"])) < 1e-6, (r, view)
    assert summ["deployable_const_equals_all_free_on_every_instance"]


def build(rows, pol, gaps, summ, fallback):
    views = [v for v in VIEWS if not (fallback and v == "payer")]
    complete = all(r in pol for r in rows)
    rk = {v: ranks({r: float(pol[r][f"mean_{v}"]) for r in rows}) for v in views} if complete else None
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        (r"\caption{Policies on the benchmark (Set~A; "
         f"{summ['n_instances']} instances, {pol['all_free']['n_episodes']} paired episodes each). "
         f"Ranks run over the {len(rows)} policies under "
         + ("four cost views.}" if len(views) == 4 else "three cost views.}")),
        r"\label{tab:headline_set_A}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lr" + "rr" + "r" * len(views) + "rr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Gap, \% of the mean all-free} & " + " & " * len(views) + r" & \\",
        (r" & Mean & \multicolumn{2}{c}{cost [95\% interval]} & "
         f"\\multicolumn{{{len(views)}}}{{c}}{{Rank}} & Breakthr. & Share \\\\"),
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-" + str(4 + len(views)) + "}",
        "Policy & net cost & Net & Prov. & " + " & ".join(RANK_HEAD[v] for v in views)
        + r" & infections & free \\",
        r"\midrule",
    ]
    for r in rows:
        if r == LEARNED[0]:
            lines.append(r"\midrule")
        label, cont = name(r), None
        if r in WRAP:  # too long for one line: break after the comma, continue on an indented line
            head, tail = name(r).split(", ", 1)
            label, cont = head + ",", r"\quad " + tail
        if r not in pol:   # parity runs
            k = f"PARITY.setA.{r}"
            cells = [label, pend(f"{k}.net.mean")]
            cells += [f"{pend(f'{k}.{v}.pct')} [{pend(f'{k}.{v}.pct_lo')}, {pend(f'{k}.{v}.pct_hi')}]"
                      for v in ("net", "prov")]
        else:
            p = pol[r]
            cells = [label, plain(float(p["mean_net"]))]
            for view in ("net", "provision"):
                if r == "all_free":
                    cells.append("--")
                    continue
                g = gaps[(r, view)]
                cells.append(f"{signed(100 * float(g['share_af']))} "
                             f"[{signed(100 * float(g['share_af_low']), bound=True)}, "
                             f"{signed(100 * float(g['share_af_high']), bound=True)}]")
        cells += [str(rk[v][r]) if rk else pend(f"PARITY.setA.rank.{r}.{v}") for v in views]
        if r not in pol:
            cells += [pend(f"PARITY.setA.{r}.breakthroughs"), pend(f"PARITY.setA.{r}.free")]
        else:
            cells += [f"{float(pol[r]['breakthroughs']):,.0f}", f"{float(pol[r]['free_frac']):.2f}"]
        lines.append(" & ".join(cells) + r" \\")
        if cont:
            lines.append(cont + " &" * (len(cells) - 1) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]

    agents = ("ten agents per training method, three for the provision-cost reward" if "T21a" in rows
              else "ten agents per training method")
    note = (f"Net: planner's net cost; Prov., Soc.: provision-cost and societal views. Gap: \\% of the mean all-free "
            f"cost{zero_note(lines)}. "
            f"Learned rows: {agents}. Breakthrough infections and share free: means per episode.")
    if fallback:
        # a cross-reference token, not a typed number (the article does not use this shorter form)
        note += (" Table~[[SUPP:tab:headline_set_A_detail]] of the supplementary material gives all policies and "
                 "the payer view.")
    lines += [r"\par\smallskip", r"\begin{minipage}{\textwidth}", r"\footnotesize " + note,
              r"\end{minipage}", r"\end{table}"]
    return lines


def write(name_, lines):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f"{name_}.tex"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))  # CRLF, as the main-text table fragments
    os.replace(tmp, path)
    print("wrote", path)


def main():
    pol, gaps, summ = load()
    check(pol, gaps, summ)
    rows = FIXED + LEARNED
    write("setA_r1", build(rows, pol, gaps, summ, fallback=False))
    write("setA_r1_fallback", build([r for r in rows if r not in FALLBACK_DROP], pol, gaps, summ, fallback=True))
    for r in ("G10", "P10"):
        for view in ("net", "provision"):
            g = gaps[(r, view)]
            print(f"{r} - all_free ({view}): {100 * float(g['share_af']):.2f} "
                  f"[{100 * float(g['share_af_low']):.2f}, {100 * float(g['share_af_high']):.2f}]")
    print("waiting for the parity runs:", sorted(set(rows) - set(pol)) or "none")


if __name__ == "__main__":
    main()
