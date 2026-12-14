"""
Main Table 9 of revision 1: eligibility policies against the age-tiered subsidy rule on
the calibrated influenza instance, under the planner's net cost and both illness accountings.

    python -B figures/tab_case_policies_r1.py      # run from code/

Reads RUN/eval/case/163f9d/report/full/case_stats.csv (revision1.case_analysis report; net view) and
RUN/eval/summary/case_claims.json.
Writes exhibits/tables/tab_S8_case_all.tex and exhibits/tables/case_policies_r1.tex.

Rows: the 16 planned comparisons with the rule (Bonferroni x38), with identical policies merged into one row; the
three planned direct comparisons of Guided PPO; two descriptive rows outside the family, with 95% intervals.
Every (row, accounting) that case_claims.json lists under split_results gets a dagger.
"""

import json
import os

import pandas as pd

from figure_utils import DISPLAY_NAMES, REPO, REV_EVAL_DIR

CALIB = "163f9d"
REPORT = REV_EVAL_DIR / "case" / CALIB / "report" / "full"
CLAIMS = REV_EVAL_DIR / "summary" / "case_claims.json"
TABLE = REPO / "exhibits" / "tables" / "case_policies_r1.tex"
SUPP_TABLE = REPO / "exhibits" / "tables" / "tab_S8_case_all.tex"
REF = "age_tiered"
ACC = [("pop", "Population-average illness cost"), ("age", "Age-specific illness cost")]

# (row policy, policies merged into it, note letter); the merged sets must equal case_claims identical_policies
FAMILY = [("all_free", ["deployable_const", "G_published"], "a"), ("all_paid", ["network_heuristic_H1_sub10",
           "network_heuristic_H2"], "b"), ("random", [], ""), ("half_free", ["high_risk_free"], "d"),
          ("composite_score", ["price_sensitive_free"], "c"), ("largest_groups_free", [], ""),
          ("most_infected_free", [], ""), ("network_heuristic_H5", [], ""), ("network_heuristic", [], ""),
          ("P", [], ""), ("G", [], "")]
DIRECT = ["network_heuristic", "composite_score", "all_free"]
DESCRIPTIVE = ["network_heuristic_H30", "TGI30"]
AGENTS = {"P": 5, "G": 5, "TGI30": 10}


def name(key):
    text = DISPLAY_NAMES[key]
    if key == "network_heuristic":
        text += " (H = 10)"                       # the H = 30 heuristic is in the same table
    if key in AGENTS:
        text += f" ({AGENTS[key]} agents)"
    return text.replace("H = ", "$H=").replace(")", "$)") if "H = " in text else text


def signed(x, dec=0):
    r = round(x, dec)
    s = f"{abs(r):,.{dec}f}"
    return s if r == 0 else ("$-$" if r < 0 else "+") + s


def bound(x):
    """An interval end. One that is not zero but rounds to zero gets up to three more decimals, so that its sign
    shows, and keeps its sign past that; float noise below 1e-9 prints 0."""
    if abs(x) < 1e-9:
        return "0"
    for dec in range(4):
        if round(x, dec) != 0:
            return signed(x, dec)
    return ("$-$" if x < 0 else "+") + "0"


def cell(r, sep=" "):
    """Mean [interval]; sep="~" in the note keeps the mean and its interval on one line."""
    return f"{signed(r['mean'])}{sep}[{bound(r['bca_lo'])},{sep}{bound(r['bca_hi'])}]"


def write(lines, path=TABLE, crlf=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    eol = "\r\n" if crlf else "\n"
    tmp.write_bytes((eol.join(lines) + eol).encode("ascii"))
    os.replace(tmp, path)
    print("wrote", path)


def main():
    st_all = pd.read_csv(REPORT / "case_stats.csv")
    st, sp = st_all[st_all.view == "net"], st_all[st_all.view == "prov"]
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    rep = json.loads((REPORT / "report.json").read_text(encoding="utf-8"))
    assert rep["calib_hash"] == CALIB and rep["test_episodes"] == 1000 and rep["bonferroni"] == 38
    assert claims["meta"]["report_written"] == rep["written"], "case_claims.json is older than the report"
    assert claims["unchanged_since_pre_t13"]["all_identical"] and claims["tgi30"]["status"] == "completed"
    assert len(claims["tgi30"]["seeds_with_rows"]) == 10

    groups = {frozenset([k, *m]) for k, m, _ in FAMILY if m}
    assert groups == {frozenset(g) for g in claims["identical_policies"]}, "merged rows differ from case_claims"
    splits = {s.split(" (")[0] + "|" + s.split("(")[1].split(",")[0] for s in claims["split_results"]}

    def stat(policy, against, acc, frame=st):
        r = frame[(frame.policy == policy) & (frame.against == against) & (frame.accounting == acc)]
        assert len(r) == 1, (policy, against, acc)
        return r.iloc[0]

    for key, merged, _ in FAMILY:              # merged policies have identical paired differences
        for m in merged:
            for acc, _ in ACC:
                a = stat(key, REF, acc)
                if m == "G_published":         # descriptive (95%): same episodes, so the same mean
                    assert abs(stat(m, REF, acc)["mean"] - a["mean"]) < 1e-6
                else:
                    b = stat(m, REF, acc)
                    assert all(abs(a[c] - b[c]) < 1e-6 for c in ("mean", "bca_lo", "bca_hi", "win_rate"))
    for c in claims["comparisons"]:            # provision twins: none reversed
        assert not c["twin_reversed"], c["comparison"]
        n_ = c["net"]
        if n_["bca_lo"] > 0 or n_["bca_hi"] < 0:   # a difference whose interval excludes 0 keeps its sign
            assert (n_["mean"] < 0) == (c["prov"]["mean"] < 0), c["comparison"]
    # readings that change under the provision-cost view (V5a, V5b): exactly these two, both population-average
    changed = {(c["policy"], c["against"], c["accounting"]) for c in claims["comparisons"]
               if c["reading_net"] != c["reading_prov"]}
    assert changed == {("network_heuristic", REF, "pop"), ("G", REF, "pop")}, changed

    def row(label, policy, against, family):
        cells = [label]
        for acc, _ in ACC:
            r = stat(policy, against, acc)
            assert bool(r["in_family"]) == family and int(r["bonferroni"]) == (38 if family else 1)
            assert int(r["n"]) == 1000
            dagger = r"$^{\dagger}$" if f"{policy} - {against}|{acc}" in splits else ""
            cells += [cell(r), f"{100 * r['win_rate']:.1f}{dagger}"]
        return " & ".join(cells) + r" \\"

    body = [r"\multicolumn{5}{@{}l}{\emph{Planned comparisons with the rule (38 tests with the direct "
            r"comparisons)}} \\"]
    for key, merged, letter in FAMILY:
        body.append(row(name(key) + (f"$^{{\\mathrm{{{letter}}}}}$" if letter else ""), key, REF, True))
    body += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Planned direct comparisons: Guided PPO (5 agents) "
             r"against}} \\"]
    for other in DIRECT:
        body.append(row(r"\quad " + name(other), "G", other, True))
    body += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Descriptive rows, outside the planned tests}} \\"]
    for key in DESCRIPTIVE:
        body.append(row(name(key), key, REF, False))

    comp = pd.read_csv(REPORT / "case_comparison.csv")
    ref_mean = {a: comp[(comp.policy == REF) & (comp.accounting == a)]["mean"].iloc[0] for a, _ in ACC}
    ties = {k: int(stat(k, REF, "pop")["ties"]) for k in ("random", "G", "network_heuristic_H30")}
    assert all(int(stat(k, REF, "age")["ties"]) == v for k, v in ties.items())
    other_ties = [(k, a) for k, _, _ in FAMILY for a, _ in ACC if int(stat(k, REF, a)["ties"]) and k not in ties]
    other_ties += [(o, a) for o in DIRECT for a, _ in ACC if int(stat("G", o, a)["ties"])]
    other_ties += [(k, a) for k in DESCRIPTIVE for a, _ in ACC if int(stat(k, REF, a)["ties"]) and k not in ties]
    assert not other_ties, other_ties
    h10 = stat("network_heuristic", REF, "pop")          # its interval just reaches 0 (V5a)
    assert h10["bca_lo"] < 0 < h10["bca_hi"] and h10["t_lo"] < 0 < h10["t_hi"]
    h10p, gp = stat("network_heuristic", REF, "pop", sp), stat("G", REF, "pop", sp)
    assert h10p["bca_lo"] > 0 and gp["sign_p_adj"] >= 0.05 and int(gp["bonferroni"]) == 38
    assert all(v["prov"]["split"] for v in claims["tgi30"]["vs_reference"])

    note = (
        "Difference: policy minus the rule, mean paired difference; in the direct comparisons, Guided PPO minus the "
        "other policy. Intervals: level $1-0.05/38$ in the planned comparisons and 95\\% in the descriptive rows. "
        "Wins: percentage of episodes with a negative difference; "
        f"ties: {ties['random']} episodes for Random, {ties['G']} for Guided PPO and "
        f"{ties['network_heuristic_H30']} for the network heuristic ($H=30$). $^{{\\dagger}}$Split result: the "
        "sign test (Bonferroni factor 38; unadjusted in the descriptive rows) finds a majority of episodes in one "
        "direction, while the mean difference points the other way or its interval includes 0. Notes a--d: as in "
        "Table~\\ref{tab:supp_case_views}."
    )
    caption = (
        "Eligibility policies against the age-tiered subsidy rule on the calibrated influenza instance (1,000 "
        "paired episodes), under the planner's net cost with two accountings of illness costs.")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:case_policies}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for _, t in ACC) + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Policy & Difference [interval] & Wins (\%) & Difference [interval] & Wins (\%) \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize " + note,
        r"\end{minipage}",
        r"\end{table}",
    ]
    # The full table, with every policy, goes to the supplement
    supp_caption = caption.replace("Eligibility policies against", "Every eligibility policy against")
    supp = [ln.replace(caption, supp_caption).replace(r"\label{tab:case_policies}", r"\label{tab:supp_case_all}")
            for ln in lines]
    assert supp_caption != caption and not any("[[SUPP" in ln for ln in supp)
    write(supp, SUPP_TABLE, crlf=False)

    # ... and the main text keeps a short table (main Table 9): all-free and the three training methods against the rule,
    # each with its 95% BCa interval (the adjusted intervals stay in Table S8.11), the median paired difference and the
    # agents that act exactly as all-free in every episode. Source: RUN/eval/summary/r53_case4.csv (revision1.r53_analyses
    # case), checked against case_stats.csv below.
    c4 = pd.read_csv(REV_EVAL_DIR / "summary" / "r53_case4.csv")
    c4 = c4[c4.view == "net"].set_index(["policy", "accounting"])
    short_rows = [("all_free", "All free"), ("TGI30", name("TGI30").split(" (")[0]), ("P", name("P").split(" (")[0]),
                  ("G", name("G").split(" (")[0])]
    body_s = []
    for key, label in short_rows:
        cells = [label]
        for acc, _ in ACC:
            r, s = c4.loc[(key, acc)], stat(key, REF, acc)
            assert int(r["n"]) == 1000 and abs(r["mean_diff"] - s["mean"]) < 1e-6 and abs(r["median_diff"] - s["median"]) < 1e-6
            assert abs(r["ref_mean"] - ref_mean[acc]) < 1e-6
            if key == "TGI30":                           # stored at 95% already (descriptive row, factor 1)
                assert abs(r["bca95_lo"] - s["bca_lo"]) < 1e-6 and abs(r["bca95_hi"] - s["bca_hi"]) < 1e-6
            else:                                        # the adjusted interval of Table S8.11 (factor 38)
                assert abs(r["adjusted_lo"] - s["bca_lo"]) < 1e-6 and int(s["bonferroni"]) == 38
            cells += [f"{signed(r['mean_diff'])} [{bound(r['bca95_lo'])}, {bound(r['bca95_hi'])}]",
                      signed(r["median_diff"])]
        n_af = c4.loc[(key, "pop"), "agents_all_free_every_episode"]
        assert key == "all_free" or int(c4.loc[(key, "pop"), "agents"]) == AGENTS[key]
        cells.append("--" if key == "all_free" else f"{int(n_af)} of {AGENTS[key]}")
        body_s.append(" & ".join(cells) + r" \\")
    note_s = (
        "Difference: policy minus rule, mean over the paired episodes, in units of \\$20 (negative: the policy costs "
        "less); 95\\% bias-corrected and accelerated bootstrap intervals. The rule's mean cost is "
        f"{ref_mean['pop']:,.1f} (population-average) and {ref_mean['age']:,.1f} (age-specific)."
    )
    caption_s = ("Eligibility policies against the age-tiered subsidy rule on the calibrated influenza instance "
                 "(1,000 paired episodes).")
    lines_s = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{{caption_s}}}",
        r"\label{tab:case_policies}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for _, t in ACC) + r" & Agents acting \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Policy & Difference [95\% interval] & Median & Difference [95\% interval] & Median & as all free \\",
        r"\midrule",
        *body_s,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize " + note_s,
        r"\end{minipage}",
        r"\end{table}",
    ]
    write(lines_s)

    # Key numbers for the manifest
    for key in ["all_free", "P", "G", "network_heuristic", "network_heuristic_H30", "TGI30", "composite_score"]:
        for acc, _ in ACC:
            r = stat(key, REF, acc)
            print(f"{key:22s} {acc}: {r['mean']:9.1f} [{r['bca_lo']:9.1f}, {r['bca_hi']:9.1f}] win {r['win_rate']:.3f}"
                  f" sign p adj {r['sign_p_adj']:.2g} M={int(r['bonferroni'])}")
    for o in DIRECT:
        for acc, _ in ACC:
            r = stat("G", o, acc)
            print(f"G - {o:18s} {acc}: {r['mean']:9.1f} [{r['bca_lo']:9.1f}, {r['bca_hi']:9.1f}] win {r['win_rate']:.3f}")


if __name__ == "__main__":
    main()
