"""
Supplement Section S14 (revision 1): tests of the decaying-weight design (Guided PPO).

    python -B -m figures.tab_S14_guidance_r1        (from code/)

Reads the frozen test record RUN/eval/guidance/*.json (read only; never written) and, from RUN/eval/summary,
design_intervals.csv, srule4_ci.json, descriptive_u8.csv, descriptive_items.json, encoder.csv, rewiring.csv,
label_time.json and trust_train_facts.json, and, for the Trust-gated PPO rows of Tables S14.2,
S14.6 and S14.10 (descriptive, outside every family), r2p_first_firsttest_tg.json and r2p_first_overview.csv
(revision1.r2p_first gf and overview). Of family S-rule it reports S-rule4 (Holm over the m = 4 tests fixed
for the family).
Writes to exhibits/tables/:
  tab_S14_components_r1  Table S14.1: components of the decaying-weight design and of trust-gated guidance
  tab_S14_gf_r1          the primary family (six tests, both views)
  tab_S14_gf_details_r1  further statistics of the primary family
  tab_S14_gf_sets_r1     the primary family per set of the first test set
  tab_S14_checks_r1      the families of checks and patterns
  tab_S14_teacher_r1     the families of teacher, tuning and rule tests
  tab_S14_reliability_r1 the families of reliability and learning speed
  tab_S14_sets_r1        the per-set sign tests
  tab_S14_designs_r1     the design tests at 100,000 steps and amendments (h) and (i)
  tab_S14_overview_r1    the descriptive overview on the first test set
  tab_S14_items_r1       further descriptive comparisons
No table prints a mean of the H = 10 heuristic or of all-free on the instances where the heuristic beat
all-free.
"""

import math
import re

import pandas as pd

from figures.table_utils_r1 import (GUIDANCE_DIR, SUMMARY_DIR, load_json, num, pct, pval, tex_name, wlt,
                                    write_table)

H10 = tex_name("Network heuristic (H = 10)", is_key=False)
H30 = tex_name("network_heuristic_H30")
# A table that shows the H = 30-teacher guided arm next to the H = 10 arm names
# both teachers, "Guided PPO (H = 10 teacher)" and "Guided PPO (H = 30 teacher)"; elsewhere the H = 10 arm is plain
# "Guided PPO". Tables S14.1, S14.2, S14.3 and S14.10 use these two names (Table S14.6 sets its own, as before).
G10T, GHT = tex_name("G10_teacher"), tex_name("GH")
TG = tex_name("TGI30")                                       # Trust-gated PPO (ten agents)
TG_FIRST = SUMMARY_DIR / "r2p_first_firsttest_tg.json"       # revision1.r2p_first gf
assert (G10T, GHT) == tuple(tex_name(f"Guided PPO (H = {h} teacher)", is_key=False) for h in (10, 30))
XL = r">{\raggedright\arraybackslash}X"        # the wrapping description column of a tabularx table
SETS = {"set_A_prime": r"Set A$'$", "set_B_stable": "Set B, stable", "set_B_borderline": "Set B, borderline",
        "set_B_unstable": "Set B, unstable", "set_C_threshold_grid": "Set C", "set_D_topology_grid": "Set D",
        "set_E_scale_N300": "Set E, $N=300$", "set_E_scale_N500": "Set E, $N=500$",
        "set_E_scale_N1000": "Set E, $N=1000$", "set_E_scale_N2000": "Set E, $N=2000$",
        "set_E_scale_N5000": "Set E, $N=5000$", "set_E_scale_N10000": "Set E, $N=10{,}000$",
        "set_F_lowprev": "Set F", "set_G_K10": "Set G, 10 groups", "set_G_K15": "Set G, 15 groups",
        "set_G_K20": "Set G, 20 groups"}
NUM_WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 10: "ten"}
IN_TEXT = {"PRIOR": "the fixed prior", "NOISY": "the teacher with label errors", "KLc": "the constant weight",   # the
           "KICK": "the kickstarting form", "BCT": "behavior cloning", "DAG": "imitation only",           # designs in
           "SHAPE": "shaping"}                                                                             # running text


def family(name):
    """Tests of one frozen family file by view and id."""
    d = load_json(GUIDANCE_DIR / f"{name}.json")
    return d, {v: {t["id"]: t for t in tests} for v, tests in d["views"].items()}


def seeds(t):
    """Agents per arm of a test, first vs second; a fixed rule (one label without a training seed) has none (--)."""
    n = [str(len(a)) if any(re.search(r"_s\d+$", lab) for lab in a) else "--" for a in t["arms"]]
    return "--" if set(n) == {"--"} else " vs ".join(n)


NOISE = 1e-9   # a smaller bound is float noise around an exact 0


def interval(lo, hi, d=0):
    """[lo, hi]. A bound that is not zero but rounds to zero gets up to three more decimals, so that its sign
    shows."""
    def bound(x):
        nd = d
        if round(x, d) == 0 and abs(x) >= NOISE:
            nd = next((k for k in range(d + 1, d + 4) if round(x, k) != 0), d + 3)
            if round(x, nd) == 0:   # past three more decimals the bound keeps its sign
                return f"${'-' if x < 0 else ''}{0:.{nd}f}$"
        return num(x, nd)
    if lo is None or hi is None:
        return "--"
    return f"[{bound(lo)}, {bound(hi)}]"


def ci_pct(lo_hi, d=1):
    return interval(100 * lo_hi[0], 100 * lo_hi[1], d)


def two(value, below):
    """A right-aligned cell of two lines: the value, then its interval (or a short note)."""
    return rf"\makecell[r]{{{value}\\{{}}{below}}}"


def share_ci(t):
    return two(num(t["s_d"], 2), interval(*t["wilson_s_d"], 2))


def gf_result(t, view):
    if view == "net":
        if t.get("confirmed_method"):
            return "Confirmed"
        if t.get("confirmed"):
            return "Agents only"
        return "No (twin opposite)" if t.get("twin_reversed") else "No"
    if t["p_inst_holm"] < 0.05:   # the provision family has an instance-level rule only
        if t["sign"] < 0:
            return "Opposite"
        return "Yes" if t["p_meth_holm"] < 0.05 else "Yes (agents only)"
    return "No"


GF_RESULTS = {   # the values of the Result column, by view; the decision rules are in the text of Section S14
    "net": {"Confirmed", "Agents only", "No (twin opposite)", "No"},
    "prov": {"Yes", "Yes (agents only)", "Opposite", "No"}}


def two_lines(res):
    """A result with a parenthesis on two lines ('Yes', then '(agents only)'), so that the first column stays wide."""
    return r"\makecell[l]{" + res.replace(" (", r"\\(") + "}" if " (" in res else res


def gf_result_note(results):
    assert all(results[v] <= GF_RESULTS[v] for v in GF_RESULTS)
    return ("Twin opposite: the provision-view twin had Holm $p<0.05$ in the other direction. "
            if "No (twin opposite)" in results["net"] else "")


def sec_result(t):
    """Result of a secondary test under its family's rule: Holm p < 0.05 in the stated direction (one-sided
    tests: Yes, or Opposite when significant the other way); two-sided tests name the arm that the result
    favors."""
    if t.get("confirmed_both_views") is not None:
        return "Yes" if t["confirmed_both_views"] else "No"
    if t.get("p_holm", 1) >= 0.05:
        return "No"
    if t.get("two_sided"):
        return "Yes, first" if t.get("sign", 0) > 0 else "Yes, second"
    return "Yes" if t.get("sign", 0) > 0 else "Opposite"


def lc(s):
    """Lower-case the first letter only (names may hold \\ac{...})."""
    return s[:1].lower() + s[1:]


RESULT_NOTE = (r"Result: Holm $p<0.05$ in the stated direction (Yes) or the other (Opposite); with no direction fixed, "
               r"Yes names the favored arm.")


# ----------------------------------------------------------------------------------------- primary family
GF_NAMES = {"GF1": "Pattern", "GF2": "Teacher beat all free", "GF2-": r"\quad Other instances (outside the family)",
            "GF3": r"Set A$'$", "GF4": "All eight sets", "GF5": r"Potential-guided \ac{PPO}",
            "GF6": r"Guided \ac{PPO} ($H=30$ teacher)"}


def gf_arm(gf, tid):
    """The trained arm of a primary-family test, read from its agent labels (G and GN are both the H = 10 arm)."""
    arms = {lab.rsplit("_s", 1)[0] for lab in gf["net"][tid]["arms"][0]}
    return "G" if arms <= {"G", "GN"} else "/".join(sorted(arms))


def gf_table():
    d, gf = family("GF")
    dp, sprov = family("S-prov")
    assert all(sprov["prov"][k]["p_inst_holm"] == gf["prov"][k]["p_inst_holm"] for k in gf["prov"])
    tg = load_json(TG_FIRST)
    n_tg = len(tg["conventions"]["arms"]["TGI30"])
    body = [r"Test & $n$ & W/L/T & \makecell[r]{Statistic\\{}[95\% interval]} & "
            r"\makecell[r]{Mean $x$ (\%)\\{}[95\% interval]} & \makecell[r]{Median\\$x$ (\%)} & "
            r"\makecell[r]{Holm\\$p$} & \makecell[r]{Seed-level\\Holm $p$} & Result \\"]
    results = {"net": set(), "prov": set()}
    for view, title in (("net", f"Planner's net cost (net-cost family; Holm, $m={d['holm_m']}$)"),
                        ("prov", f"Provision-cost view (provision-view twins; Holm, $m={dp['holm_m']}$)")):
        body += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{title}}}}} \\"]
        for tid in ("GF1", "GF2", "GF2-", "GF3", "GF4", "GF5", "GF6"):
            if tid == "GF2-":
                t = gf[view]["GF2"]["t_minus"]
                body.append(f"{GF_NAMES[tid]} & {t['n']} & {wlt(t['wins'], t['losses'], t['ties'])} & {share_ci(t)} & "
                            f"-- & -- & -- & -- & -- \\\\")
                continue
            t = gf[view][tid]
            if tid == "GF1":
                stat, mean_x, med, w = two(num(t["statistic"], 2), "(correlation)"), "--", "--", "--"
            else:
                stat = share_ci(t)
                mean_x = two(pct(t["mean_x"], 1, sign=True), ci_pct(t["mean_x_ci"]))
                med, w = pct(t["median_x"], 1, sign=True), wlt(t["wins"], t["losses"], t["ties"])
            res = gf_result(t, view)
            results[view].add(res)
            body.append(f"{GF_NAMES[tid]} & {t['n']} & {w} & {stat} & {mean_x} & {med} & {pval(t['p_inst_holm'])} & "
                        f"{pval(t['p_meth_holm'])} & {two_lines(res)} \\\\")
        # Trust-gated PPO minus Pure PPO on the split rows and all eight sets, descriptive (no test, outside
        # both families). Main Table 8 holds its other rows; all five rows here would not fit on one page.
        body.append(rf"\multicolumn{{9}}{{l}}{{{TG} ({NUM_WORDS[n_tg]} agents) minus Pure \ac{{PPO}}, split by the same "
                    rf"teacher ($H=10$); descriptive, no test}} \\")
        for tid in ("GF2", "GF2-", "GF4"):
            t = tg["gf"][view]["T-" if tid == "GF2-" else tid]
            assert t["n"] == (gf[view]["GF2"]["t_minus"] if tid == "GF2-" else gf[view][tid])["n"]
            mean_x = two(pct(t["mean_x"], 1, sign=True), ci_pct(t["mean_x_ci"]))
            name = r"\quad Other instances" if tid == "GF2-" else r"\quad " + GF_NAMES[tid]
            body.append(f"{name} & {t['n']} & {wlt(t['wins'], t['losses'], t['ties'])} & {share_ci(t)} & {mean_x} & "
                        f"{pct(t['median_x'], 1, sign=True)} & -- & -- & -- \\\\")
    n_seeds = {tid: [len(a) for a in gf["net"][tid]["arms"]] for tid in gf["net"]}
    assert n_seeds["GF5"][0] == n_seeds["GF6"][0] and gf_arm(gf, "GF6") == "GH"
    assert all(gf_arm(gf, tid) == "G" for tid in ("GF1", "GF2", "GF3", "GF4"))   # the H = 10 arm (the note says so)
    note = (f"The first four tests and the other instances use {G10T}; the last two arms have {NUM_WORDS[n_seeds['GF5'][0]]} agents each. "
            f"$x$: (arm $-$ Pure \\ac{{PPO}}) over the instance's all-free cost. Statistic: decided win share. "
            f"Holm $p$ of the pattern: permutation test. {gf_result_note(results)}Other instances: "
            f"unadjusted sign test $p={pval(gf['net']['GF2']['t_minus']['p_inst']).strip('$')}$ (net) and "
            f"${pval(gf['prov']['GF2']['t_minus']['p_inst']).strip('$')}$ (provision).")
    write_table("tab_S14_gf_r1",
                r"Guidance tests on the first test set, under both cost views: each trained arm against Pure "
                r"\ac{PPO}.",
                "tab:supp_gf", "\n".join(body), XL + "rrrrrrrl", note=note, tabularx=True, tabcolsep="4pt")
    return gf


def gf_details_table(gf):
    body = [r"Test & View & $p$ & \makecell[r]{Bonferroni\\$p$} & \makecell[r]{Seed-level\\$p$} & "
            r"\makecell[r]{Win share\\{}[95\% interval]} & \makecell[r]{Stratified\\Wilcoxon $p$} & "
            r"\makecell[r]{Agents 6--10:\\W/L/T} & \makecell[r]{Agents 6--10:\\seed-level $p$} \\", r"\midrule"]
    for tid in ("GF1", "GF2", "GF3", "GF4", "GF5", "GF6"):
        for view, vname in (("net", "Net"), ("prov", "Provision")):
            t = gf[view][tid]
            ns = t["new_seeds_alone"]
            share = two(num(t['s'], 2), interval(*t['s_ci'], 2))
            wil, new_wlt = pval(t['p_wilcoxon_strat']), wlt(ns['wins'], ns['losses'], ns['ties'])
            if tid == "GF1":   # the pattern uses the pool of the test on all eight sets: these cells repeat it
                g4, ns4 = gf[view]["GF4"], gf[view]["GF4"]["new_seeds_alone"]
                assert (t["s"], t["p_wilcoxon_strat"], new_wlt) == (
                    g4["s"], g4["p_wilcoxon_strat"], wlt(ns4["wins"], ns4["losses"], ns4["ties"]))
                share = wil = new_wlt = "--"
            body.append(f"{GF_NAMES[tid] if view == 'net' else ''} & {vname} & {pval(t['p_inst'])} & "
                        f"{pval(t['p_inst_bonferroni'])} & {pval(t['p_seed'])} & {share} & {wil} & {new_wlt} & "
                        f"{pval(ns['p_seed'])} \\\\")
    strict = {v: gf[v]["GF2"]["t_plus_strict"] for v in ("net", "prov")}
    eq = {v: gf[v]["GF4"]["s_equal_set_weights"] for v in ("net", "prov")}
    # The two five-agent arms have no agents 6--10: their columns compare all five agents with agents 6--10 of Pure PPO.
    assert all(gf[v][t]["new_seeds_alone"]["arms"][0] == gf[v][t]["arms"][0] and len(gf[v][t]["arms"][0]) == 5
               and gf[v][t]["new_seeds_alone"]["arms"][1] == gf[v]["GF4"]["new_seeds_alone"]["arms"][1]
               for v in ("net", "prov") for t in ("GF5", "GF6"))
    note = (f"Stratified Wilcoxon: signed-rank test within sets, sets weighted "
            f"$1/(n+1)$ ($n$: untied instances). --: as the test on all eight sets. Potential-guided \\ac{{PPO}}, "
            f"{GHT}: all five agents against agents 6--10 of Pure \\ac{{PPO}}. Teacher beat all free by more than "
            f"{abs(strict['net']['threshold']) * 100:.0f}\\% of the all-free cost: {strict['net']['n']} instances, W/L/T "
            f"{wlt(strict['net']['wins'], strict['net']['losses'], strict['net']['ties'])} (net); {strict['prov']['n']} instances, W/L/T "
            f"{wlt(strict['prov']['wins'], strict['prov']['losses'], strict['prov']['ties'])} (provision). Equal set "
            f"weights: win share on all eight sets {num(eq['net'], 3)} (net) and {num(eq['prov'], 3)} (provision).")
    write_table("tab_S14_gf_details_r1",
                "Further statistics of the guidance tests of Table~\\ref{tab:supp_gf}: unadjusted and "
                "Bonferroni-adjusted $p$, win share, stratified Wilcoxon test and agents 6--10 alone.",
                "tab:supp_gf_details", "\n".join(body), XL + "lrrrrrrr", note=note, tabularx=True, tabcolsep="4pt")


def gf_sets_table(gf):
    sets = list(gf["net"]["GF4"]["per_set"])
    body = [r"Set & $n$ & \makecell[r]{Correlation:\\net / provision} & \makecell[r]{Teacher beat\\all free (net)} & "
            r"\makecell[r]{Teacher beat all\\free (provision)} & \makecell[r]{All instances\\(net)} & "
            r"\makecell[r]{Decided win\\share (net)} & \makecell[r]{All instances\\(provision)} \\", r"\midrule"]
    for s in sets:
        a, b = gf["net"]["GF4"]["per_set"][s], gf["prov"]["GF4"]["per_set"][s]
        tn, tp = gf["net"]["GF2"]["t_plus_per_set"][s], gf["prov"]["GF2"]["t_plus_per_set"][s]
        body.append(f"{SETS[s]} & {a['n']} & {num(gf['net']['GF1']['rho_per_set'][s], 2)} / "
                    f"{num(gf['prov']['GF1']['rho_per_set'][s], 2)} & "
                    f"{tn['n_t_plus']}; {wlt(tn['wins'], tn['losses'], tn['ties'])} & "
                    f"{tp['n_t_plus']}; {wlt(tp['wins'], tp['losses'], tp['ties'])} & "
                    f"{wlt(a['wins'], a['losses'], a['ties'])} & {num(a['s_d'], 2)} & "
                    f"{wlt(b['wins'], b['losses'], b['ties'])} \\\\")
    note = (r"Guided \ac{PPO} against Pure \ac{PPO}. Teacher beat all free: the number of such instances, then W/L/T "
            r"on them.")
    write_table("tab_S14_gf_sets_r1", "The guidance tests per set of the first test set.",
                "tab:supp_gf_sets", "\n".join(body), "lrrrrrrr", note=note, tabcolsep="4pt")


# ------------------------------------------------------------------------------------- secondary families
def checks_table():
    dc, chk = family("S-chk")
    dp, pat = family("S-pat")
    results = set()   # the printed values of the Result column
    body = [r"Test & $n$ & \makecell[r]{Estimate\\{}[95\% interval]} & \makecell[r]{Holm\\$p$} & "
            r"\makecell[r]{Provision view:\\estimate} & \makecell[r]{Provision\\Holm $p$} & Result \\"]

    def pattern_desc(t, other):
        return (f"Pattern of Guided \\ac{{PPO}} ({num(t['rho_bar_guided'], 2)}) minus that of {other} "
                f"({num(t['rho_bar_other'], 2)})")

    def delta(t):
        return two(num(t["statistic"], 2), interval(*t["delta_ci"], 2))

    # S-chk4: only the difference of the seed medians and the ordering are printed. The seed values themselves are
    # (seed - all free) / all free where the H = 10 teacher beat all free; next to the mean of (G10 - H10) / AF there
    # (Table S14.6), they would give the H = 10 heuristic against all free on that subset.
    def order(view):
        g4, p4 = chk[view]["S-chk4"]["seed_values"]
        return "every guided agent below every pure agent" if max(g4) < min(p4) else "the agent values overlap"
    order4 = (f"both views: {order('net')}" if order("net") == order("prov")
              else f"net cost: {order('net')}; provision view: {order('prov')}")
    rows = [
        ("S-chk", "S-chk1", pattern_desc(chk["net"]["S-chk1"], "the no-teacher control"), delta),
        ("S-chk", "S-chk2", pattern_desc(chk["net"]["S-chk2"], r"Potential-guided \ac{PPO}"), delta),
        ("S-chk", "S-chk3", f"Agents 6--10 alone on Set A$'$, decided win share "
                            f"({wlt(chk['net']['S-chk3']['wins'], chk['net']['S-chk3']['losses'], chk['net']['S-chk3']['ties'])})",
         share_ci),
        ("S-chk", "S-chk4", f"Teacher beat all free: agent means of $x_{{\\mathrm{{AF}}}}$, median of the guided agents "
                            f"minus median of the pure agents (\\%; {order4})",
         lambda t: num(100 * t["statistic"], 1)),
        ("S-pat", "S-pat1", r"Set C: correlation of $x$ with the paid uptake", lambda t: num(t["statistic"], 2)),
        ("S-pat", "S-pat2", r"Set D: $x$ at mean degree 4 minus $x$ at 10, rank-biserial",
         lambda t: num(t["rank_biserial"], 2)),
        ("S-pat", "S-pat3", r"Set B: median $x$, stable minus unstable stratum (\%)",
         lambda t: num(100 * t["statistic"], 1)),
        ("S-pat", "S-pat4", r"Set B: correlation of $x$ with the mean-field error", lambda t: num(t["statistic"], 2)),
    ]
    titles = {"S-chk": f"Checks of the net-cost family (Holm, $m={dc['holm_m']}$; the net cost decides)",
              "S-pat": f"Where the guided agents gain (Holm, $m={dp['holm_m']}$; both views must pass)"}
    current = None
    for fam_name, tid, desc, est in rows:
        if fam_name != current:
            body += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{titles[fam_name]}}}}} \\"]
            current = fam_name
        fam = chk if fam_name == "S-chk" else pat
        t, tp = fam["net"][tid], fam["prov"][tid]
        n = "+".join(str(x) for x in t["n"]) if isinstance(t.get("n"), list) else t.get("n", 704)
        results.add(sec_result(t))
        body.append(f"{desc} & {n} & {est(t)} & {pval(t['p_holm'])} & {est(tp)} & {pval(tp['p_holm'])} & "
                    f"{sec_result(t)} \\\\")
    assert results <= {"Yes", "No"}   # no legend: Yes and No under the rules in the block titles
    note = (r"No-teacher control, Potential-guided \ac{PPO}: five agents each. $x$: (Guided \ac{PPO} $-$ Pure "
            r"\ac{PPO}) over the instance's all-free cost; $x_{\mathrm{AF}}$: (agent $-$ all free) over it. Mean-field "
            r"error: relative error of the group-level prediction of cumulative infections at epoch 10 (all-paid "
            r"vector). Tests: bootstrap (pattern differences), exact Mann--Whitney (teacher beat all free; Set B), "
            r"permutation within blocks or strata (Set C; mean-field error), Wilcoxon (Set D).")
    write_table("tab_S14_checks_r1",
                r"Checks of the guidance tests of Table~\ref{tab:supp_gf} and patterns of where the guided agents gain.",
                "tab:supp_checks_patterns", "\n".join(body), XL + "rrrrrl", note=note, tabularx=True, tabcolsep="4pt")


def teacher_table():
    dt, teach = family("S-teach")
    du, tune = family("S-tune")
    dr, rule = family("S-rule")
    ci4 = load_json(SUMMARY_DIR / "srule4_ci.json")
    body = [r"Test & Agents & $n$ & W/L/T & \makecell[r]{Mean $x$ (\%)\\{}[95\% interval]} & \makecell[r]{Holm\\$p$} & "
            r"\makecell[r]{Provision\\view: W/L/T;\\Holm $p$} & \makecell[r]{Provision\\view:\\mean $x$} & Result \\"]
    # This table names both teachers of the decaying-weight design, so both guided arms carry their teacher
    #: "Guided PPO (H = 10 teacher)" and "Guided PPO (H = 30 teacher)".
    g10, gh = tex_name("G10_teacher"), tex_name("GH")
    assert (g10, gh) == tuple(tex_name(f"Guided PPO (H = {h} teacher)", is_key=False) for h in (10, 30))

    def res(t):   # the result on two lines when it names an arm, so that the description column stays wide
        r = sec_result(t)
        return rf"\makecell[l]{{{r.replace(', ', ',' + chr(92) * 2)}}}" if ", " in r else r
    blocks = [
        (f"The teacher with the longer horizon (Holm, $m={dt['holm_m']}$)", teach, [
            ("S-teach1", f"{gh} against its teacher"),
            ("S-teach2", f"{gh} against {g10}"),
            ("S-teach3", f"{H30} against all free")]),
        (f"Tuned pure \\ac{{PPO}} (Holm, $m={du['holm_m']}$)", tune, [
            ("S-tune1", f"{g10} against Tuned pure \\ac{{PPO}}, Set A$'$"),
            ("S-tune2", r"Potential-guided \ac{PPO} against Tuned pure \ac{PPO}")]),
        # m counts every test fixed for the family; the article reports S-rule4 only.
        (f"{g10} against its teacher where the teacher beat all free (Holm, $m={dr['holm_m']}$)", rule, [
            ("S-rule4", f"{g10} against its teacher where the teacher beat all free")]),
    ]
    for title, fam, tests in blocks:
        body += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{title}}}}} \\"]
        for tid, desc in tests:
            t, tp = fam["net"][tid], fam["prov"][tid]
            w, wp = wlt(t["wins"], t["losses"], t["ties"]), wlt(tp["wins"], tp["losses"], tp["ties"])
            if tid == "S-rule4":
                c = ci4["views"]
                assert (c["net"]["wins"], c["net"]["n_t_plus"]) == (t["wins"], t["n"])
                m, mp = (two(pct(c[v]["mean_x"], 1, sign=True), ci_pct(c[v]["ci_mean_x"])) for v in ("net", "prov"))
            else:
                m, mp = pct(t["mean_x"], 1, sign=True), pct(tp["mean_x"], 1, sign=True)
            desc += " (no direction fixed)" if t.get("two_sided") else ""
            wp = two(wp, pval(tp["p_holm"]))   # the provision view: W/L/T, then its Holm p (descriptive)
            body.append(f"{desc} & {seeds(t)} & {t['n']} & {w} & {m} & {pval(t['p_holm'])} & {wp} & {mp} & "
                        f"{res(t)} \\\\")
    # Trust-gated PPO against its own teacher on all instances (descriptive; revision1.r2p_first gf)
    tgt = load_json(TG_FIRST)["teacher"]
    t, tp = tgt["net"], tgt["prov"]
    assert t["arms"][1] == ["network_heuristic_H30"] and t["n"] == tp["n"] == teach["net"]["S-teach1"]["n"]
    m, mp = (two(pct(x["mean_x"], 1, sign=True), ci_pct(x["ci_mean_x"])) for x in (t, tp))
    body += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{TG} against its teacher (descriptive, no test)}}}} \\",
             f"{TG} against its teacher, the {lc(H30)} & {seeds(t)} & {t['n']} & {wlt(t['wins'], t['losses'], t['ties'])} & "
             f"{m} & -- & {two(wlt(tp['wins'], tp['losses'], tp['ties']), '--')} & {mp} & -- \\\\"]
    note = (f"The net cost decides; provision-view numbers are descriptive. $x$: (first $-$ second arm) over the "
            f"instance's all-free cost. $m$: every test fixed for the family, shown or not. " + RESULT_NOTE)
    write_table("tab_S14_teacher_r1",
                "The teacher with the longer horizon, tuned pure PPO, Guided PPO against its teacher where the "
                "teacher beat all free, and Trust-gated PPO against its teacher.".replace("PPO", r"\ac{PPO}"),
                "tab:supp_teacher_tests", "\n".join(body), XL + "rrrrrrrl", note=note, tabularx=True, tabcolsep="4pt")


def reliability_table():
    dr, rel = family("S-rel")
    ds, speed = family("S-speed")
    results = set()   # the printed values of the Result column
    body = [r"Test & Estimate & \makecell[r]{Guided\\agents} & \makecell[r]{Pure\\agents} & \makecell[r]{Holm\\$p$} & "
            r"\makecell[r]{Provision\\view:\\estimate} & \makecell[r]{Provision\\Holm $p$} & Result \\", r"\midrule",
            rf"\multicolumn{{8}}{{l}}{{\emph{{Reliability on Set A$'$ (Holm, $m={dr['holm_m']}$; the net cost "
            r"decides)}} \\"]

    def rng(v, scale=100, d=1):
        return interval(scale * min(v), scale * max(v), d)

    def res(t):   # the result on two lines when it names an arm, so that the description column stays wide
        r = sec_result(t)
        results.add(r)
        return rf"\makecell[l]{{{r.replace(', ', ',' + chr(92) * 2)}}}" if ", " in r else r
    rel_rows = [("R1", r"Share of instances more than 1\% below all free (\%)", lambda t: num(100 * t["statistic"], 1)),
                ("R2", r"Share of instances more than 1\% above all free (\%)", lambda t: num(100 * t["statistic"], 1)),
                ("R3", "Share of agents whose mean is not below the all-free mean", lambda t: num(t["statistic"], 2)),
                ("R4", r"Spread of the agent means relative to all free (\%)", lambda t: num(100 * t["statistic"], 2)),
                ("R5", r"Mean of the worst 10\% of instances relative to all free (\%)",
                 lambda t: two(num(100 * t["statistic"], 1), ci_pct(t["ci"])))]
    for tid, desc, est in rel_rows:
        t, tp = rel["net"][tid], rel["prov"][tid]
        if tid == "R3":
            g, p = (f"{t['not_below'][k]} of {len(t['arms'][k])}" for k in (0, 1))
        elif "seed_values" in t:
            g, p = rng(t["seed_values"][0]), rng(t["seed_values"][1])
        else:
            g = p = "--"
        body.append(f"{desc} & {est(t)} & {g} & {p} & {pval(t['p_holm'])} & {est(tp)} & {pval(tp['p_holm'])} & "
                    f"{res(t)} \\\\")
    assert dr["decides"].startswith("net cost") and ds["decides"].startswith("net cost")
    body += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\emph{{Learning speed on V, agents 6--10 (Holm, $m={ds['holm_m']}$; "
                          r"the net cost decides)}} \\"]
    names = {"L1": r"Guided \ac{PPO}: steps until below all free (thousands)",
             "L2": r"Guided \ac{PPO}: mean net cost on V over training",
             "L3": r"Potential-guided \ac{PPO}: steps until below all free (thousands)",
             "L4": r"Potential-guided \ac{PPO}: mean net cost on V over training"}
    for tid in ("L1", "L2", "L3", "L4"):
        t, tp = speed["net"][tid], speed["prov"][tid]
        steps = t["metric"] == "steps_to_af"

        def vals(t, arm):
            v = [t["values"][x] for x in arm]
            never = sum(x is None for x in v)
            v = [x for x in v if x is not None]
            if steps:
                s = interval(min(v) / 1000, max(v) / 1000, 1) if v else ""
                return s + ("; " if s and never else "") + (f"never: {never}" if never else "")
            return two(f"[{num(min(v))},", f"{num(max(v))}]")   # a cost range on two lines

        def est(t):
            if t.get("statistic") is not None:
                return num(t["statistic"])
            nv = [sum(t["values"][x] is None for x in arm) for arm in t["arms"]]
            return f"never: {nv[0]}; {nv[1]}" if any(nv) else "--"
        a, b = t["arms"]
        body.append(f"{names[tid]} & {est(t)} & {vals(t, a)} & {vals(t, b)} & {pval(t['p_holm'])} & {est(tp)} & "
                    f"{pval(tp['p_holm'])} & {res(t)} \\\\")
    steps_rows = [tid for tid in ("L1", "L2", "L3", "L4") if speed["net"][tid]["metric"] == "steps_to_af"]
    assert all(speed[v][tid].get("statistic") is None for v in ("net", "prov") for tid in steps_rows)
    assert results <= {"Yes, first", "Yes, second", "No"}   # the legend below defines these values only
    # Potential-guided PPO has five agents: its rows compare all five with agents 6--10 of Pure PPO (the note says so).
    assert all(len(speed[v][t]["arms"][0]) == 5 and speed[v][t]["arms"][0][0].startswith("SH150")
               and speed[v][t]["arms"][1] == speed[v]["L1"]["arms"][1] for v in ("net", "prov") for t in ("L3", "L4"))
    note = (r"Estimate: guided minus pure (shares: difference of agent means; mean net cost: difference of medians); "
            r"agent columns: ranges. Tests: exact Mann--Whitney (shares and learning speed), Fisher's exact, "
            r"Brown--Forsythe, two-level bootstrap. Steps: first checkpoint below all free on V; agents that never "
            r"reach it rank last (never: guided; pure). Potential-guided \ac{PPO}: all five agents against agents "
            r"6--10 of Pure \ac{PPO}. Result: Yes if Holm $p<0.05$, naming the favored arm.")
    write_table("tab_S14_reliability_r1",
                r"Reliability of the guided agents on Set A$'$ and learning speed on V.",
                "tab:supp_reliability_speed", "\n".join(body), XL + "rrrrrrl", note=note, tabularx=True, tabcolsep="4pt")


def sets_table():
    _, ss = family("S-set")
    body = [r"Set & Agents & $n$ & W/L/T & \makecell[r]{Decided win share\\{}[95\% interval]} & "
            r"\makecell[r]{Mean\\$x$ (\%)} & \makecell[r]{Holm\\$p$} & \makecell[r]{Provision\\view: W/L/T} & "
            r"\makecell[r]{Provision\\Holm $p$} \\", r"\midrule"]
    for k in range(1, 18):
        t, tp = ss["net"][f"S-set{k}"], ss["prov"][f"S-set{k}"]
        name = SETS.get(t["set"], "All 16 sets, pooled")
        sd = seeds(t) if t.get("arms") else "--"
        body.append(f"{name} & {sd} & {t['n']} & {wlt(t['wins'], t['losses'], t['ties'])} & {share_ci(t)} & "
                    f"{pct(t['mean_x'], 1, sign=True)} & {pval(t['p_holm'])} & "
                    f"{wlt(tp['wins'], tp['losses'], tp['ties'])} & {pval(tp['p_holm'])} \\\\")
    # The Set A' row is the GF3 test of the primary family (main Table 8), which Holm adjusts over its own six tests
    # in each view; the note gives those values, so that the 17-test values of the row are not read as the paper's
    # Set A' result.
    dg, gf = family("GF")
    dp, _ = family("S-prov")
    for v in ("net", "prov"):
        a, g = ss[v]["S-set1"], gf[v]["GF3"]
        assert a["set"] == "set_A_prime" and (a["n"], a["wins"], a["losses"], a["ties"]) == (
            g["n"], g["wins"], g["losses"], g["ties"]) and abs(a["p"] - g["p_inst"]) < 1e-15
    assert dg["holm_m"] == dp["holm_m"]
    ap = {v: pval(gf[v]["GF3"]["p_inst_holm"]).strip("$") for v in ("net", "prov")}
    note = (f"The net cost decides; provision-view numbers are descriptive. $x$: (Guided \\ac{{PPO}} $-$ Pure "
            f"\\ac{{PPO}}) over the instance's all-free cost. "
            f"Set A$'$ in its own family of {NUM_WORDS[dg['holm_m']]} tests (Table~\\ref{{tab:supp_gf}}): Holm "
            f"$p={ap['net']}$ (net) and ${ap['prov']}$ (provision).")
    write_table("tab_S14_sets_r1", r"Guided \ac{PPO} against Pure \ac{PPO} on each set.",
                "tab:supp_set_tests", "\n".join(body), "lrrrrrrrr", note=note, tabcolsep="4pt")


def designs_table():
    d, des = family("S-des")
    di = pd.read_csv(SUMMARY_DIR / "design_intervals.csv")
    arms = di[(di["row"] == "arm") & (di["group"] == "design")].set_index(["arm", "view"])
    h, i = load_json(GUIDANCE_DIR / "amend_h_T21a.json"), load_json(GUIDANCE_DIR / "amend_i_PMLP.json")
    body = [r"Variant & Agents & \makecell[r]{Difference (\%)\\{}[95\% interval]} & W/L/T & "
            r"\makecell[r]{Holm\\$p$} & \makecell[r]{Seed-level\\$p$} & \makecell[r]{Provision view:\\difference (\%)} & "
            r"\makecell[r]{Provision\\Holm $p$} & Result \\", r"\midrule",
            rf"\multicolumn{{9}}{{l}}{{\emph{{Designs against Guided \ac{{PPO}} at 100,000 steps ("
            rf"Holm, $m={d['holm_m']}$; the net cost decides)}}}} \\"]
    assert des["net"]["S-des1"]["two_sided"] is False   # the family's rule: Guided PPO cheaper, agent level
    n_g, n_o = (len(a) for a in des["net"]["S-des1"]["arms"])
    floor = 2 / math.comb(n_g + n_o, n_o)   # the smallest p of the exact two-sided seed-level test
    # Analysis plan: every design result is agent-level; Holm over the family multiplies the smallest p by m, so
    # no seed-level design test can pass (G4V2-1). Every passed design test therefore reads "Yes (agents only)".
    assert d["holm_m"] * floor >= 0.05
    for k in range(1, d["holm_m"] + 1):
        t, tp = des["net"][f"S-des{k}"], des["prov"][f"S-des{k}"]
        a, ap = arms.loc[(t["design"], "net")], arms.loc[(t["design"], "prov")]
        assert abs(a["mean_diff"] + t["mean_diff"]) < 1e-6
        rel = two(pct(a["rel_diff"], 1, sign=True), ci_pct((a["ci_rel_lo"], a["ci_rel_hi"])))
        relp = two(pct(ap["rel_diff"], 1, sign=True), ci_pct((ap["ci_rel_lo"], ap["ci_rel_hi"])))
        res = "Yes (agents only)" if t["confirmed"] else "No"
        body.append(f"{tex_name(t['design'])} & {seeds(t)} & {rel} & {wlt(a['wins'], a['losses'], a['ties'])} & "
                    f"{pval(t['p_holm'])} & {pval(t['p_seed_level_mw'])} & {relp} & {pval(tp['p_holm'])} & "
                    f"{two_lines(res)} \\\\")
    body += [r"\midrule", r"\multicolumn{9}{l}{\emph{Two further rules on Set~A}} \\"]
    hp, hn = h["prov"], h["net"]

    def h_cell(v):   # amendment (h): mean difference over the mean all-free cost, with its interval
        return two(pct(v["rel_diff"], 1, sign=True),
                   interval(100 * v["ci"][0] / v["mean_AF"], 100 * v["ci"][1] / v["mean_AF"], 1))
    body.append(rf"\multicolumn{{9}}{{l}}{{(h) {tex_name('T21a')}, against all free}} \\")
    body.append(f" & {len(h['labels'])} vs -- & {h_cell(hn)} & "
                f"{wlt(hn['wins'], hn['losses'], hn['ties'])} & -- & -- & {h_cell(hp)} & -- & "
                f"{'Yes' if h['confirmed'] else 'No'} \\\\")
    margin = r"\makecell[l]{" + ("Not within" if not i["inside_margin"] else "Within") + r"\\$\pm2$\%}"
    body.append(rf"\multicolumn{{9}}{{l}}{{(i) {tex_name('PMLP')}, against {lc(tex_name('P100'))}}} \\")
    body.append(f" & {len(i['labels'][0])} vs "
                f"{len(i['labels'][1])} & {two(pct(i['rel_diff'], 1, sign=True), ci_pct(i['ci_rel']))} & "
                f"{wlt(i['wins'], i['losses'], i['ties'])} & -- & -- & -- & -- & {margin} \\\\")
    first, last = map(int, re.search(r"episodes (\d+)-(\d+)", arms["data"].iloc[0]).groups())
    assert arms["data"].nunique() == 1 and i["episodes"] == last - first + 1
    note = (f"Set A, episodes {first}--{last} ((h): 0--{h['episodes'] - 1}). Design differences: variant minus Guided "
            f"\\ac{{PPO}} over the mean all-free cost. Seed-level $p$: exact Mann--Whitney over agent means. (h): "
            f"provision-view W/L/T {wlt(hp['wins'], hp['losses'], hp['ties'])}; its rule also needs a negative mean. "
            r"Result of a design: Yes if Holm $p<0.05$ with Guided \ac{PPO} cheaper.")
    write_table("tab_S14_designs_r1",
                r"Design tests at 100,000 steps against Guided \ac{PPO}, and two checks on Set A: pure \ac{PPO} with the "
                r"provision-cost reward (h) and without edges (i).",
                "tab:supp_design_tests", "\n".join(body), XL + "rrrrrrrl", note=note, tabularx=True, tabcolsep="4pt")


# ------------------------------------------------------------------------------------- descriptive results
OVERVIEW = ["network_heuristic_H30", "G10", "PRIOR150", "GH", "PENT05", "SH150", "network_heuristic", "P10",
            "composite_score", "all_paid", "all_free"]


def overview_name(key, teacher=False):
    """teacher: the table also shows the H = 30-teacher arm, so the H = 10 arm carries its teacher."""
    names = {"G10": G10T if teacher else r"Guided \ac{PPO}", "P10": r"Pure \ac{PPO}", "network_heuristic": H10}
    return names.get(key, tex_name(key))


def overview_table():
    u = pd.read_csv(SUMMARY_DIR / "descriptive_u8.csv")
    u = u[u["set"] == "all"]
    pol = u[u["row"] == "policy or arm"].set_index(["arm", "view"])
    pairs = u[u["row"] == "pair (A-B)"].set_index(["arm", "view"])
    items = load_json(SUMMARY_DIR / "descriptive_items.json")["items"]["twelve_policies_and_arms"]
    arms_n = {k: len(v) for k, v in items["training_arms"].items()}
    body = [r"Policy or arm & Agents & \makecell[r]{Net cost:\\mean $x$ (\%)} & \makecell[r]{Net cost:\\cheaper (\%)} & "
            r"\makecell[r]{Provision view:\\mean $x$ (\%)} & \makecell[r]{Provision view:\\cheaper (\%)} & "
            r"\makecell[r]{Share\\free} \\", r"\midrule"]
    assert "GH" in OVERVIEW   # the table shows the H = 30-teacher arm, so the H = 10 arm carries its teacher
    # Trust-gated PPO (revision1.r2p_first overview), placed by its net mean x among the rows that are in
    # that order (every row but all paid and all free)
    tgo = pd.read_csv(SUMMARY_DIR / "r2p_first_overview.csv")
    tgo = tgo[(tgo["set"] == "all") & (tgo["row"] == "policy or arm")].set_index(["arm", "view"])
    assert all(abs(tgo.loc[k, "mean_rel_vs_AF"] - pol.loc[k, "mean_rel_vs_AF"]) < 1e-12 for k in pol.index)
    pol = pd.concat([pol, tgo.loc[[("TGI30", "net"), ("TGI30", "prov")]]])
    arms_n["TGI30"] = len(load_json(TG_FIRST)["conventions"]["arms"]["TGI30"])
    net = [pol.loc[(k, "net"), "mean_rel_vs_AF"] for k in OVERVIEW[:-2]]
    assert net == sorted(net) and OVERVIEW[-2:] == ["all_paid", "all_free"]
    rows = list(OVERVIEW)
    rows.insert(sum(x < pol.loc[("TGI30", "net"), "mean_rel_vs_AF"] for x in net), "TGI30")
    for key in rows:
        r, rp = pol.loc[(key, "net")], pol.loc[(key, "prov")]
        body.append(f"{overview_name(key, teacher=True)} & {arms_n.get(key, '--')} & "
                    f"{pct(r['mean_rel_vs_AF'], 1, sign=True)} & "
                    f"{pct(r['beats_AF'], 1)} & {pct(rp['mean_rel_vs_AF'], 1, sign=True)} & {pct(rp['beats_AF'], 1)} & "
                    f"{num(r['free_frac'], 2)} \\\\")
    body += [r"\midrule", r"Pair (first $-$ second) & & \makecell[r]{Mean $x$ (\%)} & W/L/T & "
                          r"\makecell[r]{Mean $x$ (\%)} & W/L/T & \\", r"\midrule"]
    pair_keys = [("G10", "P10"), ("G10", "network_heuristic"), ("G10", "network_heuristic_H30"),
                 ("P10", "network_heuristic"), ("P10", "network_heuristic_H30"),
                 ("network_heuristic_H30", "network_heuristic"), ("GH", "network_heuristic_H30"), ("SH150", "P10")]
    for a, b in pair_keys:
        r, rp = pairs.loc[(f"{a}-{b}", "net")], pairs.loc[(f"{a}-{b}", "prov")]
        ties = lambda q: int(q["n"] - q["wins"] - q["losses"])   # noqa: E731
        body.append(f"{overview_name(a, teacher=True)} $-$ {overview_name(b, teacher=True)} & & "
                    f"{pct(r['mean_rel_vs_AF'], 1, sign=True)} & "
                    f"{wlt(r['wins'], r['losses'], ties(r))} & {pct(rp['mean_rel_vs_AF'], 1, sign=True)} & "
                    f"{wlt(rp['wins'], rp['losses'], ties(rp))} & \\\\")
    note = (r"$x$: (policy $-$ all free), or (first $-$ second), over the instance's all-free cost. Cheaper: \% of "
            r"instances cheaper than all free.")
    write_table("tab_S14_overview_r1",
                f"Overview of the policies and arms run on all {int(pol.loc[('all_free', 'net'), 'n'])} instances of "
                "the first test set, under both cost views.",
                "tab:supp_overview", "\n".join(body), XL + "rrrrrr", note=note, tabularx=True, tabcolsep="4pt")


def items_table():
    it = load_json(SUMMARY_DIR / "descriptive_items.json")["items"]
    body = [r"Comparison & Agents & $n$ & \makecell[r]{Net cost: mean\\difference (\%)} & \makecell[r]{Net cost:\\W/L/T} & "
            r"\makecell[r]{Provision view: mean\\difference (\%)} & \makecell[r]{Provision\\view: W/L/T} \\", r"\midrule",
            rf"\multicolumn{{7}}{{l}}{{\emph{{Set A, episodes 0--4}}}} \\"]

    def row(desc, c, second_fixed=False):   # all free, a fixed rule, has no agents (--)
        n, np_ = c["net"], c["prov"]
        return (f"{desc} & {n['seeds'][0]} vs {'--' if second_fixed else n['seeds'][1]} & {n['n']} & "
                f"{two(pct(n['rel_diff'], 1, sign=True), ci_pct(n['ci_rel']))} & "
                f"{wlt(n['wins'], n['losses'], n['ties'])} & "
                f"{two(pct(np_['rel_diff'], 1, sign=True), ci_pct(np_['ci_rel']))} & "
                f"{wlt(np_['wins'], np_['losses'], np_['ties'])} \\\\")
    k100 = it["at_100k_steps_vs_pure_ppo"]["comparisons"]
    body.append(row(f"{tex_name('G100')} $-$ {lc(tex_name('P100'))}", k100["G100 vs P100"]))
    body.append(row(f"{tex_name('SHAPE')} $-$ {lc(tex_name('P100'))}", k100["SHAPE vs P100"]))
    for arm, c in it["pure_ppo_settings_set_A"]["arms"].items():
        body.append(row(f"{tex_name(arm)} $-$ {lc(tex_name('all_free'))}", c, second_fixed=True))
    body += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{Set A, episodes 0--9}}}} \\"]
    for arm in ("G10", "P10"):
        body.append(row(f"{overview_name(arm)} $-$ {lc(tex_name('all_free'))}", it["ten_seed_rows_set_A"]["arms"][arm],
                        second_fixed=True))
    # Learners and the composite score only, on the instances where the H = 10 heuristic beat all free: no mean of
    # the heuristic or of all free on these instances is printed.
    body += [r"\midrule",
             r"\multicolumn{7}{l}{\emph{First test set, where the network heuristic ($H=10$) beat all free}} \\",
             r" & & $n$ & \makecell[r]{Net cost:\\mean $x$ (\%)} & \makecell[r]{Net cost:\\W/L/T} & "
             r"\makecell[r]{Provision view:\\mean $x$ (\%)} & \makecell[r]{Provision\\view: W/L/T} \\", r"\midrule"]
    _, chk = family("S-chk")
    c = it["guided_vs_composite_on_t_plus"]["views"]
    ctl = {v: chk[v]["S-chk1"]["prior150_vs_p10_on_t_plus"] for v in ("net", "prov")}
    assert all((ctl[v]["n"], c[v]["n_t_plus"]) == (c[v]["n_t_plus"], ctl[v]["wins"] + ctl[v]["losses"] + ctl[v]["ties"])
               for v in ("net", "prov"))
    rows = [(f"{overview_name('G10')} $-$ {lc(tex_name('composite_score'))}", "10 vs --", c),
            (f"{tex_name('PRIOR150')} $-$ {lc(overview_name('P10'))}",
             " vs ".join(str(len(a)) for a in ctl["net"]["arms"]), ctl)]
    for desc, sd, v in rows:
        n, np_ = v["net"], v["prov"]
        body.append(f"{desc} & {sd} & {c['net']['n_t_plus']}; {c['prov']['n_t_plus']} & "
                    f"{pct(n['mean_x'], 1, sign=True)} & {wlt(n['wins'], n['losses'], n['ties'])} & "
                    f"{pct(np_['mean_x'], 1, sign=True)} & {wlt(np_['wins'], np_['losses'], np_['ties'])} \\\\")
    note = (r"Set A rows: mean difference over the mean all-free cost; the capped pure-\ac{PPO} arm is not at matched "
            r"steps. Last rows, $n$: net cost; provision view.")
    write_table("tab_S14_items_r1", "Further comparisons of the guidance study.",
                "tab:supp_descriptive_items", "\n".join(body), XL + "rrrrrr", note=note, tabularx=True, tabcolsep="4pt")


# ------------------------------------------------------------------------------------------- Table S14.1
def components_table():
    _, des = family("S-des")
    _, gf = family("GF")
    _, chk = family("S-chk")
    _, teach = family("S-teach")
    _, tune = family("S-tune")
    di = pd.read_csv(SUMMARY_DIR / "design_intervals.csv")
    arm = di[di["row"] == "arm"].set_index(["arm", "view"])
    enc = pd.read_csv(SUMMARY_DIR / "encoder.csv")
    rew = pd.read_csv(SUMMARY_DIR / "rewiring.csv")
    pool = load_json(SUMMARY_DIR / "label_time.json")
    facts = load_json(SUMMARY_DIR / "trust_train_facts.json")["arms"]["TGI30"]["pooled"]
    D = {t["design"]: t for t in des["net"].values()}
    M = lambda label: f"Section~[[MAIN:{label}]]"   # noqa: E731  (tokens resolved at integration)

    def holm(x):
        return f"Holm $p={pval(D[x]['p_holm']).strip('$')}$"

    def p_(v):
        return pval(v).strip("$")

    def mean(a):
        return f"{pct(a['rel_diff'], 1, sign=True)}\\% {ci_pct((a['ci_rel_lo'], a['ci_rel_hi']))}"

    def vs(*designs):
        """Guided PPO at 100,000 steps against each design under the net cost: the agent-level Wilcoxon test (Holm)
        and the 95% interval of the mean difference (variant minus Guided PPO over the mean all-free cost), one
        sentence per kind of outcome. 'Cheaper on average' only when that interval excludes zero; a significant test whose interval includes zero is stated with that interval."""
        kinds = {}
        for x in designs:
            a, t = arm.loc[(x, "net")], D[x]
            sig, up = t["p_holm"] < 0.05, t["sign"] > 0
            kind = ("avg" if sig and up and a["ci_rel_lo"] > 0 else
                    "inst" if sig and up and a["ci_rel_lo"] <= 0 <= a["ci_rel_hi"] else "ns" if not sig else None)
            assert kind, f"no wording for the outcome of {x}"
            kinds.setdefault(kind, []).append((x, a))
        out = []
        if "avg" in kinds:
            out.append("Cheaper on average than " + " and than ".join(
                f"{IN_TEXT[x]} ({mean(a)}; {holm(x)})" for x, a in kinds["avg"]) + ".")
        if "inst" in kinds:
            g = kinds["inst"]
            out.append(f"The agent-level test favored {G10T} over " + " and over ".join(
                f"{IN_TEXT[x]} ({holm(x)})" for x, _ in g)
                + ", but the 95\\% interval of the mean difference includes zero"
                + (f" ({mean(g[0][1])})." if len(g) == 1 else
                   f" in {'both' if len(g) == 2 else 'each'} (Table~\\ref{{tab:supp_design_tests}})."))
        if "ns" in kinds:
            g = kinds["ns"]
            extra = [f"{IN_TEXT[x]} was cheaper on average ({mean(a)})" if a["ci_rel_hi"] < 0 else
                     f"{G10T} was cheaper on average than {IN_TEXT[x]} ({mean(a)})" if a["ci_rel_lo"] > 0
                     else ("that variant" if len(g) == 1 else IN_TEXT[x]) + " had the lower mean" for x, a in g
                     if a["ci_rel_hi"] < 0 or a["ci_rel_lo"] > 0 or a["rel_diff"] < 0]
            out.append("Not significantly different from " + " or ".join(f"{IN_TEXT[x]} ({holm(x)})" for x, _ in g)
                       + "".join(f"; {e}" for e in extra) + ".")
        return " ".join(out)

    gf6, gf6p, gf5 = gf["net"]["GF6"], gf["prov"]["GF6"], gf["net"]["GF5"]
    s1 = chk["net"]["S-chk1"]
    te1, te1p = teach["net"]["S-teach1"], teach["prov"]["S-teach1"]
    t1, tp1 = tune["net"]["S-tune1"], tune["prov"]["S-tune1"]
    settings = di[(di["row"] == "arm") & (di["group"] == "setting") & (di["view"] == "net")]
    above = settings[settings["ci_rel_lo"] > 0]["arm"].tolist()
    below = settings[settings["ci_rel_hi"] < 0]["arm"].tolist()
    enc_g = enc[(enc["reference"] == "G100") & (enc["view"] == "net")]
    enc_open = ((enc_g["margin_class"] == "undecided") & (enc_g["pct_lo"] < 0) & (enc_g["pct_hi"] > 0)).all()
    rw = rew[(rew["arm"] == "G") & (rew["f"] == 1.0) & (rew["view"] == "net")]
    trusted_share = pool["pool_split"]["H30"]["trusted_share"]
    draws = facts["range_over_runs"]["draws"]
    n_pool = num(pool["n_seeds"]).strip("$")

    settings_result = ("Descriptive. " + ("Interval above zero: " + ", ".join(lc(tex_name(x)) for x in above) + "; "
                                          if above else "")
                       + ("interval below zero: " + ", ".join(lc(tex_name(x)) for x in below) + "; " if below else "")
                       + ("the other intervals include zero" if (above or below) else "every interval includes zero")
                       + r" (Figure~\ref{fig:supp_forest}).")
    rows = [
        ("Teacher's knowledge of the state",
         f"Labels of the network heuristic for the learner's state: the reward alone gives a weak signal about when a "
         f"paid designation lowers the net cost ({M('subsec:training_objective')}).",
         f"{tex_name('PRIOR')}; {lc(tex_name('NOISY'))}; {lc(tex_name('PRIOR150'))}",
         f"{vs('PRIOR', 'NOISY')} The no-teacher control showed the same pattern (correlation "
         f"{num(s1['rho_bar_other'], 2)} against {num(s1['rho_bar_guided'], 2)}; Holm $p={p_(s1['p_holm'])}$)."),
        ("Lookahead depth of the teacher",
         f"$H=10$. At $H=1$ the heuristic designates paid every group with susceptible members "
         f"(Section~\\ref{{supp:horizon}}); a longer horizon counts infections averted after the first interval "
         f"({M('subsec:heuristic_mpc')}).",
         r"Other horizons and the myopic rule as policies (Section~\ref{supp:horizon}); " + tex_name("GH"),
         f"{tex_name('GH')} minus Pure \\ac{{PPO}}: mean per-instance gap {pct(gf6['mean_x'], 1, sign=True)}\\% "
         f"{ci_pct(gf6['mean_x_ci'])} of the all-free cost; provision view {pct(gf6p['mean_x'], 1, sign=True)}\\% "
         f"{ci_pct(gf6p['mean_x_ci'])} (sign test favoring Pure \\ac{{PPO}}, Holm $p={p_(gf6p['p_inst_holm'])}$). "
         f"Minus its teacher: {pct(te1['mean_x'], 1, sign=True)}\\% and {pct(te1p['mean_x'], 1, sign=True)}\\% "
         f"(Holm $p={p_(te1['p_holm'])}$)."),
        ("Coupling of teacher and learner",
         f"Divergence to the teacher's soft labels on the learner's own states; the learner acts. The penalty is "
         f"bounded, and its pull weakens as the learner becomes confident ({M('subsec:training_objective')}).",
         f"{tex_name('BCT')}; {lc(tex_name('DAG'))}; {lc(tex_name('KICK'))}; {lc(tex_name('SHAPE'))}; "
         f"{tex_name('SH150')}",
         f"{vs('BCT', 'KICK', 'DAG', 'SHAPE')} {tex_name('SH150')} minus Pure \\ac{{PPO}} on the first test set: mean "
         f"per-instance gap {pct(gf5['mean_x'], 1, sign=True)}\\% {ci_pct(gf5['mean_x_ci'])} of the all-free cost "
         f"(sign test, Holm $p={p_(gf5['p_inst_holm'])}$; seed level, Holm $p={p_(gf5['p_meth_holm'])}$: "
         f"{lc(gf_result(gf5, 'net'))})."),
        ("Decaying weight",
         f"The teacher's model is the mean-field approximation, so its advice loses value as the learner gains "
         f"experience ({M('subsec:training_objective')}).",
         tex_name("KLc"),
         vs("KLc")),
        ("Guidance settings",
         r"One value of each, not tuned (Table~\ref{tab:supp_recipe}; Section~\ref{supp:guidance} for the "
         r"temperature).",
         "Two values of each setting, two agents each",
         settings_result),
        ("Graph encoder",
         f"Two graph-convolution layers: the group embedding can carry the local infection pressure "
         f"({M('subsec:gnn')}).",
         f"{tex_name('MLP')}; {lc(tex_name('MLPDEG'))}; {lc(tex_name('GAT'))}; edge rewiring",
         (r"No encoder comparison settled within $\pm2$\% (Section~\ref{supp:gnn_spec}): each interval included zero "
          r"and reached past the margin." if enc_open else r"See Section~\ref{supp:gnn_spec}.")
         + (" Complete rewiring changed the guided agents' net cost by less than 2\\%." if rw["inside_margin"].all()
            else "")),
        ("Recipe of the comparator",
         r"Pure \ac{PPO} with the recipe of the guided agents and no guidance term: the arms differ only in that term.",
         r"Three other settings (Table~\ref{tab:supp_runs}); the best on V with two more agents",
         f"{G10T} minus {lc(tex_name('PENT05'))} on Set A$'$: mean per-instance difference "
         f"{pct(t1['mean_x'], 1, sign=True)}\\% (Holm $p={p_(t1['p_holm'])}$); provision view "
         f"{pct(tp1['mean_x'], 1, sign=True)}\\% (Holm $p={p_(tp1['p_holm'])}$, descriptive)."),
    ]
    tg = [
        ("Trust label",
         f"Trusted if the teacher beats all free under both views in a pair of label episodes "
         f"({pct(trusted_share, 1)}\\% of instances)."),
        ("Imitation weight", "Fixed at 1 on the trusted instances until training ends."),
        ("Cross-entropy",
         r"To the teacher's designation, with no temperature, in place of the divergence to soft labels, which leaves "
         r"a confident learner to the reward signal (Section~\ref{supp:guidance})."),
        ("Pull toward free",
         r"On the other instances, weight $\Upsilon=0.3$, chosen by a short pilot on the validation set."),
        ("Teacher",
         r"The network heuristic with $H=30$, chosen on the validation set by a rule fixed in advance "
         r"(Table~\ref{tab:supp_runs})."),
        ("Instance pool",
         f"Draws from {n_pool} instances labeled before training ({num(draws[0])} to {num(draws[1])} per run)."),
    ]
    # A block title has a rule above it only, as in the other S14 tables; the arm's name says its teacher.
    body = [r"Component & Choice and reason & Experiments & Result \\", r"\midrule",
            rf"\multicolumn{{4}}{{l}}{{\emph{{Decaying-weight design: {G10T}}}}} \\"]
    body += [f"{c} & {r} & {t} & {res} \\\\" for c, r, t, res in rows]
    body += [r"\midrule",
             r"\multicolumn{4}{l}{\emph{Trust-gated guidance (teacher: $H=30$): no component has an ablation of its "
             r"own; only $\Upsilon$ and $H$ were tuned}} \\"]
    span = r"\multicolumn{3}{>{\raggedright\arraybackslash}p{0.84\textwidth}}"
    body += [f"{c} & {span}{{{r}}} \\\\" for c, r in tg]
    data = di["data"].unique()
    assert len(data) == 1 and data[0].startswith("Set A, episodes 0-4")
    # The checkpoints, the agent-level test and its Holm family are in the text of Section S14 (the
    # paragraph on Table S14.9), so the note keeps the sign convention and the data of the rows only.
    note = (f"Design and setting percentages: variant minus {G10T} at 100,000 steps over the mean all-free cost. "
            f"Designs, settings, encoders, rewiring: Set A, episodes 0--4; other tests: first test set.")
    write_table("tab_S14_components_r1",
                "Components of the two guidance designs: the choice, the reason for it and the experiments that test it.",
                "tab:supp_components", "\n".join(body),
                r">{\raggedright\arraybackslash}p{0.12\textwidth}>{\raggedright\arraybackslash}p{0.27\textwidth}"
                r">{\raggedright\arraybackslash}p{0.16\textwidth}>{\raggedright\arraybackslash}X",
                note=note, tabularx=True, tabcolsep="4pt")



if __name__ == "__main__":
    components_table()
    gf = gf_table()
    gf_details_table(gf)
    gf_sets_table(gf)
    checks_table()
    teacher_table()
    reliability_table()
    sets_table()
    designs_table()
    overview_table()
    items_table()
