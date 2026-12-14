"""
Supplement Section S17 (trust-gated guidance).

    python -B figures/tab_S17_trust_r1.py                       # run from code/; about a second
    python -B figures/tab_S17_trust_r1.py --holm b --out <dir>   # Table S17.1 with Holm-note option (b) or (c)

Writes to exhibits/tables/ (the default run):
- tab_S17_1_trust_tests.tex: Trust-gated PPO against its teacher (H = 30) and against pure PPO, per set of the
  second test set, both views (S-TG1 to S-TG4, fixed before the runs; option (a), the default, has no Holm note);
- tab_S17_3_trust_h10.tex: the exploratory trust-gated agents with the H = 10 teacher, as found;
- tab_S17_4_trust_descriptive.tex: descriptive comparisons, arm facts and the learners-only split.
With --holm b|c, only Table S17.1 is written, to --out. The label-pool facts and the label-episode time are
text of Section S17.

Inputs, read only: RUN/eval/trust/S-TG.json, TGI10x.json and
descriptive.json (only the comparisons and blocks listed in ALLOWED and used below), and RUN/eval/summary/
trust_extra.json, trust_train_facts.json and label_time.json. No table prints a subset mean of the H = 10 heuristic or of the
all-free baseline.
"""

import argparse
import json
import math
import re
from pathlib import Path

from figure_utils import DISPLAY_NAMES
from revision1.settings import EVAL_DIR
from supp_tex_r1 import SUMMARY, TABLE_DIR, cig, num, write_fragment

TRUST = EVAL_DIR / "trust"
SETS = [("X_A", "A"), ("X_B_stable", "B-stable"), ("X_B_borderline", "B-borderline"),
        ("X_B_unstable", "B-unstable"), ("X_C", "C"), ("X_D", "D"), ("X_E1000", "E ($N=1000$)"), ("X_F", "F")]
ALLOWED = {"GH", "PENT05", "all_free"}  # descriptive.json comparisons that may be reported
HOLM_NOTES = {  # option (a), the default, has no Holm note: the text of Section S17 states the family
    "b": ("Holm over the nine tests fixed for this family before the runs. The four reported here concern the agents "
          "with the $H=30$ teacher. The other five involved arms that were not run in the planned form; they enter "
          "with $p=1$, which can only raise the adjusted $p$. The exploratory agents of "
          r"Table~\ref{tab:supp_trust_h10} are outside this family."),
    "c": ("Holm over these four tests; the analysis plan had fixed nine tests for this family, five of them for arms "
          "with the $H=10$ teacher that were not run in the planned form, and the use of four is a dated deviation "
          "from the plan."),
}


def tex(name):
    """A display name with its horizon typeset as math ("Guided PPO ($H=30$ teacher)")."""
    return re.sub(r"H = (\d+)", r"$H=\1$", name)


def dn(key):
    return tex(DISPLAY_NAMES[key])


H10 = tex(DISPLAY_NAMES["network_heuristic"] + " (H = 10)")  # the H = 30 heuristic is in the same tables
H30 = dn("network_heuristic_H30")
G10 = dn("G10_teacher")  # the ten guided agents with the H = 10 teacher (G_s1-5 and GN_s1-5)
TIE = "tie: within $10^{-6}$ of the instance's mean all-free cost"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct_ci(r):
    """Difference with its interval; a bound that rounds to zero gets more decimals, so that its sign shows."""
    return f"{num(100 * r['rel_diff'], 2)} {cig(100 * r['ci_rel'][0], 100 * r['ci_rel'][1], 2)}"


def wlt(r):
    return f"{r['wins']}/{r['losses']}/{r['ties']}"


def pval(p):
    """The printed form of a p-value: two significant digits from 0.001 up,
    a power of ten below."""
    if p >= 1e-3:
        r = float(f"{p:.2g}")
        return f"{r:.{max(0, 1 - math.floor(math.log10(r)))}f}"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def agreement(whole, lo, hi, last, sign=""):
    """Agreement with the teacher, in percent, in one form for Tables S17.2 and S17.3: the whole run, the range
    over the runs, and the last 10,240 steps."""
    return (f"{num(100 * whole, 1)}{sign} (runs {num(100 * lo, 1)}--{num(100 * hi, 1)}; "
            f"last 10{{,}}240 steps {num(100 * last, 1)})")


def holm(pvals):
    """Holm-adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def table(label, caption, colspec, head, rows, note, size=r"\footnotesize", sep="3pt", after=()):
    """One float: caption, label, the tabular, optional further lines (a second tabular), and the note."""
    return "\n".join([
        r"\begin{table}[!htbp]", r"\centering",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        size, rf"\setlength{{\tabcolsep}}{{{sep}}}",
        rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        *after,
        r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}",
        r"\end{table}"])


VIEW_HEAD = [r" & & \multicolumn{2}{c}{Planner's net cost} & \multicolumn{2}{c}{Provision-cost view} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Set & $n$ & \makecell{Difference,\\\% [95\% int.]} & W/L/T & \makecell{Difference,\\\% [95\% int.]} & "
             r"W/L/T \\"]


def per_set_rows(net, prov, extra=None):
    """Rows per set and for all instances; extra(set_key) gives cells inserted after n."""
    out = []
    for key, lab in SETS + [(None, r"All")]:
        a = net["per_set"][key] if key else net
        b = prov["per_set"][key] if key else prov
        assert a["n"] == b["n"] and (key is not None or a["n"] == 704)
        cells = [lab, str(a["n"])] + (extra(key) if extra else []) + [pct_ci(a), wlt(a), pct_ci(b), wlt(b)]
        out.append(" & ".join(cells) + r" \\")
    return out


def test_rows(ncols, items):
    """Rows of the seed-level tests: (label, net cell, provision cell)."""
    pad = " & " * (ncols - 6)
    return [rf"\multicolumn{{2}}{{l}}{{{lab}}}{pad} & \multicolumn{{2}}{{l}}{{{a}}} & \multicolumn{{2}}{{l}}{{{b}}} \\"
            for lab, a, b in items]


def t_s17_1(stg, option):
    tests = {t["id"]: t for t in stg["tests"]}
    ids = [f"S-TG{i}" for i in range(1, 10)]
    assert stg["holm_m"] == 9 and len(tests) == 9 and stg["n_instances"] == 704
    done = [i for i in ids if tests[i]["completed"]]
    assert done == ids[:4] and all(tests[i]["p"] == 1.0 for i in ids[4:])
    h9 = dict(zip(ids, holm([tests[i]["p"] for i in ids])))
    assert all(abs(h9[i] - tests[i]["p_holm"]) < 1e-12 for i in ids)  # reproduces the frozen Holm values
    h4 = dict(zip(done, holm([tests[i]["p"] for i in done])))
    hp = h4 if option == "c" else h9
    for i in done:
        t = tests[i]
        assert t["A"] == "TGI30" and t["mean_AF"] == tests["S-TG1"]["mean_AF"] and not t["twin_reversed"]
    pairs = [("(a) Against the teacher, the network heuristic with $H=30$", "S-TG1", "S-TG2"),
             ("(b) Against pure \\ac{PPO}, ten agents", "S-TG3", "S-TG4")]
    rows = []
    for title, net_id, prov_id in pairs:
        net, prov = tests[net_id], tests[prov_id]
        assert net["view"] == "net" and prov["view"] == "prov"
        rows.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
        rows += per_set_rows(net, prov)
        rows += test_rows(6, [(r"Seed-level $p$", pval(net["p"]), pval(prov["p"])),
                              (r"Holm-adjusted $p$", pval(hp[net_id]), pval(hp[prov_id]))])
        if net_id == "S-TG1":
            rows.append(r"\midrule")
    caption = ("Trust-gated PPO (ten agents) against its teacher, the network heuristic with $H=30$, and against pure "
               "\\ac{PPO} on the second test set (704 instances), per set and in both cost views.")
    note = ("Difference: Trust-gated PPO minus the comparator, \\% of the set's mean all-free cost. "
            f"W/L/T: Trust-gated PPO cheaper, costlier or tied ({TIE}).")
    if option in HOLM_NOTES:
        note += " " + HOLM_NOTES[option]
    return table("tab:supp_trust_tests", caption, "lrrrrr", VIEW_HEAD, rows, note)


def t_s17_3(x, facts, pool):
    comps = {(c["B"], c["view"]): c for c in x["comparisons"]}
    assert x["n_instances"] == 704 and x["status"].startswith("exploratory")
    rows = []
    pairs = [("(a) Against the teacher, the network heuristic with $H=10$", "network_heuristic"),
             ("(b) Against pure \\ac{PPO}, ten agents", "P10")]
    for title, b in pairs:
        net, prov = comps[(b, "net")], comps[(b, "prov")]
        assert net["A"] == "TGI10x" and net["completed"] and prov["completed"]
        rows.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
        rows += per_set_rows(net, prov)
        rows += test_rows(6, [(r"Seed-level $p$", pval(net["p"]), pval(prov["p"]))])
        if b == "network_heuristic":
            rows.append(r"\midrule")
    f = facts["arms"]["TGI10x"]["pooled"]
    rng = facts["arms"]["TGI10x"]["pooled"]["range_over_runs"]
    h10 = pool["pool_split"]["H10"]
    assert f["runs"] == 10 and h10["trusted"] + h10["untrusted"] == pool["n_seeds"]
    facts_rows = [
        ("Training instances trusted in the label episodes",
         f"{num(h10['trusted'])} of {num(pool['n_seeds'])} ({num(100 * h10['trusted_share'], 1)}\\%)"),
        ("Training episodes per run", f"{num(rng['draws'][0])}--{num(rng['draws'][1])}"),
        ("Trusted share of the training episodes",
         f"{num(100 * f['trusted_share_of_draws'], 1)}\\% (runs {num(100 * rng['trusted_share_of_draws'][0], 1)}"
         f"--{num(100 * rng['trusted_share_of_draws'][1], 1)})"),
        ("Agreement with the teacher at trusted training states",
         agreement(f["agreement_whole_run"], *rng["agreement_whole_run"], f["agreement_last_10240_steps"], "\\%")),
        ("Free designations at untrusted training states",
         f"{num(100 * f['untrusted_free_share'], 1)}\\% (runs {num(100 * rng['untrusted_free_share'][0], 1)}"
         f"--{num(100 * rng['untrusted_free_share'][1], 1)})")]
    # Panel (c) is its own tabular, so that its long cells do not widen the columns of panels (a) and (b)
    facts_tab = [r"\par\medskip", r"\begin{tabular}{ll}", r"\toprule",
                 r"\multicolumn{2}{l}{\emph{(c) Training facts (training data)}} \\", r"\midrule",
                 *[f"{a} & {b} " + r"\\" for a, b in facts_rows], r"\bottomrule", r"\end{tabular}"]
    caption = ("Exploratory: trust-gated agents with the network heuristic with $H=10$ as teacher (ten agents), against "
               "their teacher and against pure \\ac{PPO} on the second test set.")
    note = "Difference, W/L/T and seed-level $p$ as in Table~\\ref{tab:supp_trust_tests}."
    return table("tab:supp_trust_h10", caption, "lrrrrr", VIEW_HEAD, rows, note, after=facts_tab)


def t_s17_4(desc, extra, facts):
    comps = {}
    for c in desc["comparisons"]:
        if c["B"] in ALLOWED:  # only the comparisons that the table reports
            comps[(c["B"], c["view"])] = c
    for c in extra["intervals"]["tests"]:
        assert c["A"] == "TGI30" and c["B"] == "G10"
        comps[("G10", c["view"])] = c
    seeds = desc["arms_used"]
    names = {  # the comparator cell: its name on the net-cost line, the number of agents on the provision line
        "GH": (dn("GH"), f"{len(seeds['GH'])} agents"),
        "PENT05": (DISPLAY_NAMES["PENT05"], f"{len(seeds['PENT05'])} agents"),
        "all_free": (DISPLAY_NAMES["all_free"], ""),
        "G10": (G10, f"{len(seeds['G10'])} agents"),
    }
    head_a = (r"Comparator & View & \makecell{Difference,\\\% [95\% int.]} & W/L/T & $p$ \\")
    rows_a = []
    for key in ["GH", "PENT05", "all_free", "G10"]:
        a, b = comps[(key, "net")], comps[(key, "prov")]
        assert a["A"] == b["A"] == "TGI30" and a["mean_AF"] == b["mean_AF"]
        first, second = names[key]
        rows_a.append(" & ".join([first, "Net cost", pct_ci(a), wlt(a), pval(a["p"])]) + r" \\")
        rows_a.append(" & ".join([second, "Provision", pct_ci(b), wlt(b), pval(b["p"])]) + r" \\[2pt]")
    af_mean = comps[("all_free", "net")]["mean_AF"]

    # (b) arm facts
    vals, free, bok = desc["arm_values"], desc["free_share"], desc["best_of_k_on_V"]
    agree = desc["agreement_with_teacher"]["arms"]["TGI30"]
    tf = facts["arms"]["TGI30"]["pooled"]  # the same agreement values, with the range over the runs
    assert (tf["agreement_whole_run"], tf["agreement_last_10240_steps"]) == (agree["whole_run"],
                                                                             agree["last_10240_steps"])
    arm_rows = []
    for key, lab in [("TGI30", DISPLAY_NAMES["TGI30"]), ("P10", DISPLAY_NAMES["P10"]),
                     ("G10", G10), ("GH", dn("GH")),
                     ("PENT05", DISPLAY_NAMES["PENT05"]), ("network_heuristic_H30", H30),
                     ("network_heuristic", H10), ("all_free", DISPLAY_NAMES["all_free"]),
                     ("all_paid", DISPLAY_NAMES["all_paid"])]:
        n = len(seeds[key]) if key in bok else None
        best = (f"{num(bok[key]['u9']['net'], 1)} / {num(bok[key]['u9']['prov'], 1)}" if key in bok else "--")
        if key in bok:
            assert bok[key]["n_selection_files"] == n
        arm_rows.append(" & ".join([lab, str(n) if n else "--", num(vals[key]["net"]["mean"], 1),
                                    num(vals[key]["prov"]["mean"], 1), f"{free[key]:.2f}", best]) + r" \\")
    assert abs(vals["all_free"]["net"]["mean"] - af_mean) < 1e-6

    # (c) learners-only split: no mean of the H = 10 heuristic or of all-free on a subset
    sp = extra["split"]
    assert set(sp["learners"]) == {"TGI30", "G10", "P10"}
    split_rows = []
    for view, vlab in [("net", "Net cost"), ("prov", "Provision")]:
        for part, plab in [("t_plus", "heuristic beat all free"), ("t_minus", "other instances")]:
            s = sp["views"][view][part]
            assert set(s["mean"]) == {"TGI30", "G10", "P10"}
            cells = [f"{vlab}: {plab}", str(s["n"])] + [num(s["mean"][k], 1) for k in ["TGI30", "G10", "P10"]]
            for d in ["TGI30 - G10", "TGI30 - P10", "G10 - P10"]:
                x = s["learner_differences"][d]
                cells.append(rf"\makecell[tr]{{{num(x['mean_diff'], 1)}\\{x['wins']}/{x['losses']}/{x['ties']}}}")
            split_rows.append(" & ".join(cells) + r" \\")
        assert sp["views"][view]["t_plus"]["n"] + sp["views"][view]["t_minus"]["n"] == 704
    assert sp["views"]["net"]["t_plus"]["n"] == desc["t_split"]["n_t_plus"]["net"]

    caption = ("Trust-gated PPO against other policies on the second test set (a), each policy's mean cost and behavior "
               "(b), and the three learners on two subsets of instances (c).")
    note = (
        "(a) Difference and W/L/T as in Table~\\ref{tab:supp_trust_tests}; $p$: exact "
        "permutation test against an arm, exact Wilcoxon signed-rank test against all free. (c) Mean cost per "
        "episode; each difference in units, with its W/L/T below it.")
    head_b = (r"Policy & Agents & \makecell{Mean,\\net cost} & \makecell{Mean,\\provision} & \makecell{Share\\free} & "
              r"\makecell{Best agent on V,\\net / provision} \\")
    head_c = (r"View: instances & $n$ & \makecell{" + DISPLAY_NAMES["TGI30"].replace(" ", r"\\", 1) + r" (1)} & "
              r"\makecell{" + G10.replace(" (", r"\\(", 1).replace("$ ", r"$\\", 1) + r" (2)} & \makecell{"
              + DISPLAY_NAMES["P10"].replace(" ", r"\\", 1) + r" (3)} & (1) $-$ (2) & (1) $-$ (3) & (2) $-$ (3) \\")
    return "\n".join([
        r"\begin{table}[!htbp]", r"\centering",
        rf"\caption{{{caption}}}", r"\label{tab:supp_trust_descriptive}",
        r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrr}", r"\toprule",
        r"\multicolumn{5}{l}{\emph{(a) Trust-gated PPO against other policies}} \\", r"\midrule", head_a, r"\midrule",
        *rows_a, r"\bottomrule", r"\end{tabular}",
        r"\par\medskip",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"\multicolumn{6}{l}{\emph{(b) Mean cost and behavior}} \\", r"\midrule", head_b, r"\midrule",
        *arm_rows, r"\bottomrule", r"\end{tabular}",
        r"\par\medskip",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.2\linewidth}rrrrrrr}", r"\toprule",
        r"\multicolumn{8}{l}{\emph{(c) Learners only, by where the network heuristic with $H=10$ beat all free}} \\",
        r"\midrule", head_c, r"\midrule", *split_rows, r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}",
        r"\end{table}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holm", choices=["a", "b", "c"], default="a", help="wording of the Holm note")
    ap.add_argument("--out", type=Path, help="folder for Table S17.1 with --holm b or c")
    args = ap.parse_args()
    stg = load(TRUST / "S-TG.json")
    if args.holm != "a":
        args.out.mkdir(parents=True, exist_ok=True)
        out = args.out / f"tab_S17_1_trust_tests_holm_{args.holm}.tex"
        out.write_text(t_s17_1(stg, args.holm) + "\n", encoding="utf-8", newline="\n")
        print(f"  table: {out}")
        return
    x = load(TRUST / "TGI10x.json")
    desc = load(TRUST / "descriptive.json")
    extra = load(SUMMARY / "trust_extra.json")
    facts = load(SUMMARY / "trust_train_facts.json")
    pool = load(SUMMARY / "label_time.json")
    assert TABLE_DIR.name == "tables"
    write_fragment("tab_S17_1_trust_tests", t_s17_1(stg, "a"))
    write_fragment("tab_S17_3_trust_h10", t_s17_3(x, facts, pool))
    write_fragment("tab_S17_4_trust_descriptive", t_s17_4(desc, extra, facts))


if __name__ == "__main__":
    main()
