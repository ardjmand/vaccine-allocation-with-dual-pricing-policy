"""
Supplement Section S8 tables of revision 1 and the case-study note of Section S16.

    python -B figures/tab_S8_case_r1.py      # run from code/; a few seconds

Writes to exhibits/tables/:
- tab_S8_1_case_params.tex     Table S8.1  inputs of the instance, how each was set, and its source
- tab_S8_2_case_coverage.tex   Table S8.2  coverage against CDC, and the age shares of cases
- tab_S8_3_case_views.tex      Table S8.3  four cost views (intervals for the payer and societal views only; those
                                           of the net cost and the provision-cost view are in Table 9 and S8.8)
                                           and three illness-cost weightings
- tab_S8_4_case_tails.tex      Table S8.4  wins, tails, sign and Wilcoxon tests, fade-out and outbreak episodes
                                           (planner's net cost); its note gives the net-cost means and intervals
                                           of the best constant vectors, which Table 9 does not list
- tab_S8_5_case_seeds.tex      Table S8.5  behavior of each agent, and the inputs outside the training ranges
- tab_S8_6_case_by_age.tex     Table S8.6  coverage and infections by age group
- tab_S8_7_case_mechanism.tex  Table S8.7  all-free and Guided PPO against the rule by age: averted infections
                                           and value (the Guided PPO pair is here, not in S8.4: S8.4 fills a page);
                                           also pure PPO and Trust-gated PPO (RUN/eval/summary/
                                           r53_case_mechanism.csv of revision1.r53_analyses case)
- tab_S8_8_case_provision.tex  Table S8.8  the provision-cost twin of Table 9
- tab_S8_9_case_provision_tails.tex  Table S8.9  the provision-cost twin of Table S8.4
- tab_S8_10_case_own_tail.tex  Table S8.10 the upper tail of each policy's own cost (S8.4(b) before G6F1)
- S16_case_r1.tex              a paragraph for Section S16: the submitted agent on the case
All tables fit the text width at scriptsize or larger without scaling (V5b: no exhibit text below 7 pt).

Inputs (read only): RUN/eval/case/163f9d/report/full/*.csv and report.json (revision1.case_analysis report),
RUN/eval/case/163f9d/calibration.json, fit_report.json and oracle.json, RUN/eval/summary/case_claims.json.
Table S8.1 also rebuilds the instance from case_study.calibration.build_calibration_r1 at the fitted uptake rate
and checks that its hash equals the instance hash of the evaluated rows. Sources in Table S8.1 are the verified
sources of the supplement; a value without a verified source reads "set in this study".
"""

import json

import numpy as np
import pandas as pd

from figure_utils import DISPLAY_NAMES, REV_EVAL_DIR
from supp_tex_r1 import MINUS, num, pval, write_fragment
from supp_tex_r1 import cig as ci   # interval ends with the bound rule, unsigned as before

CALIB = "163f9d"
CASE = REV_EVAL_DIR / "case" / CALIB
REPORT = CASE / "report" / "full"
REF = "age_tiered"
GROUPS = ["0-4", "5-17", "18-49", "50-64", "65+"]
AGES = ["0--4", "5--17", "18--49", "50--64", "65+"]
ACC = {"pop": "Population-average illness cost", "age": "Age-specific illness cost"}
AGENTS = {"P": 5, "G": 5, "TGI30": 10}
# Rows of the policy tables: identical policies share one row (case_claims identical_policies); notes a-f.
# The rows of the planned comparisons come first, then the descriptive rows (outside the x38 family), as in Table 9.
PLANNED = [("all_free", "a"), ("all_paid", "b"), ("random", ""), ("half_free", "d"), ("composite_score", "c"),
           ("largest_groups_free", ""), ("most_infected_free", ""), ("network_heuristic_H5", ""),
           ("network_heuristic", ""), ("P", ""), ("G", "")]
DESCRIPTIVE = [("network_heuristic_H30", ""), ("TGI30", ""), ("oracle_pop", "e"), ("oracle_age", "f")]
ROWS = PLANNED + DESCRIPTIVE
DESC_HEAD = r"\emph{Descriptive rows, outside the planned tests}"
VFC_PRICE = (13, 20)   # the price list gives $13.41-19.92 per influenza dose
CDC = r"\acs{CDC}"   # an acronym of the article; the S8 text uses \ac{CDC} once before the floats
MERGED = {"all_free": ["deployable_const", "G_published"], "all_paid": ["network_heuristic_H1_sub10", "network_heuristic_H2"],
          "composite_score": ["price_sensitive_free"], "half_free": ["high_risk_free"]}
DIRECT = ["network_heuristic", "composite_score", "all_free"]


# ---------------------------------------------------------------- shared

def load():
    rd = lambda f: pd.read_csv(REPORT / f)  # noqa: E731
    d = {k: rd(f"case_{k}.csv") for k in ("stats", "comparison", "views", "by_age", "observed", "mechanism",
                                         "seeds", "ranges", "coverage")}
    d["report"] = json.loads((REPORT / "report.json").read_text(encoding="utf-8"))
    d["claims"] = json.loads((REV_EVAL_DIR / "summary" / "case_claims.json").read_text(encoding="utf-8"))
    for f in ("calibration", "fit_report", "oracle"):
        d[f] = json.loads((CASE / f"{f}.json").read_text(encoding="utf-8"))
    rep, cl = d["report"], d["claims"]
    assert rep["calib_hash"] == CALIB and rep["test_episodes"] == 1000 and rep["instance_hash"] == "4c1411d81a01"
    assert cl["meta"]["report_written"] == rep["written"] and cl["unchanged_since_pre_t13"]["all_identical"]
    assert cl["tgi30"]["status"] == "completed" and len(cl["tgi30"]["seeds_with_rows"]) == 10
    groups = {frozenset([k, *m]) for k, m in MERGED.items()}
    assert groups == {frozenset(g) for g in cl["identical_policies"]}
    assert d["oracle"]["oracle_pop"] == "01111" and d["oracle"]["oracle_age"] == "11011"
    return d


def name(key, letter=""):
    if key == "oracle_pop":
        text = "Best constant vector, population-average"
    elif key == "oracle_age":
        text = "Best constant vector, age-specific"
    else:
        text = DISPLAY_NAMES[key] + (" (H = 10)" if key == "network_heuristic" else "")
        text += f" ({AGENTS[key]} agents)" if key in AGENTS else ""
    text = text.replace("H = 5", "$H=5$").replace("H = 10", "$H=10$").replace("H = 30", "$H=30$")
    return text + (rf"$^{{\mathrm{{{letter}}}}}$" if letter else "")


def name_two(key, letter=""):
    """The label over the two rows (Pop., Age) of a policy, so that the long names of the best constant
    vectors do not widen the table (V5b: the tables must fit at scriptsize without scaling)."""
    text = name(key, letter)
    head = "Best constant vector, "
    return (head.rstrip(), r"\quad " + text[len(head):]) if text.startswith(head) else (text, "")


def sgn(x, dec=0):
    """Signed number: a plus sign for positive values, the typeset minus for negative ones."""
    s = num(x, dec)
    return s if s.startswith(MINUS) or round(x, dec) == 0 else "+" + s


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def table(caption, label, colspec, blocks, note, size=r"\footnotesize", tabcolsep="4pt", stretch=None):
    """One float; blocks = list of (header lines, body lines) set as consecutive tabulars of the same float."""
    out = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size,
           rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}"] + ([rf"\renewcommand{{\arraystretch}}{{{stretch}}}"] if stretch else [])
    for i, (head, body) in enumerate(blocks):
        spec = colspec[i] if isinstance(colspec, list) else colspec
        if i:
            out.append(r"\par\medskip")
        out += [r"\begin{adjustbox}{max width=\textwidth}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head,
                r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    out += [r"\par\smallskip", r"\parbox{\linewidth}{\footnotesize " + note + "}", r"\end{table}"]
    return "\n".join(out)


NOTE_MERGED = (r"Policies with identical actions share a row: $^{\mathrm{a}}$also the constant vector chosen on V; "
               r"$^{\mathrm{b}}$also the myopic rule and the network heuristic ($H=2$); $^{\mathrm{c}}$also the "
               r"price-sensitive-free rule; $^{\mathrm{d}}$also the high-risk-free rule. Best constant vectors, chosen "
               r"on 100 separate selection episodes: $^{\mathrm{e}}$chosen under population-average costs, only ages "
               r"0--4 paid; $^{\mathrm{f}}$chosen under age-specific costs, only ages 18--49 paid.")


# ---------------------------------------------------------------- Table S8.1

def s8_1(d):
    from case_study import data_sources as ds
    from case_study.calibration import build_calibration_r1, calibrate_d_per_group, implied_d_r1
    from revision1 import case_eval as ce
    eta = d["calibration"]["eta"]
    cal = build_calibration_r1(eta)
    assert ce.instance_hash(cal) == d["report"]["instance_hash"], "the rebuilt instance is not the evaluated one"
    g = d["fit_report"]["graph"]
    sel = d["fit_report"]["selected"]["main"]
    assert g["no_price_threshold"] and g["eta_below_mu"] and not d["calibration"]["threshold_exists"]
    assert abs(sel["eta"] - eta) < 1e-12
    ranges = d["ranges"].set_index("input")
    assert abs(ranges.loc["C_illness", "case"] - cal.C_illness) < 1e-9 and abs(ranges.loc["e", "case"] - eta) < 1e-12
    v0 = cal.init_counts_by_group["V"]
    cov0 = ds.coverage_end_of_month_r1()[9][0]
    assert abs(100 * cov0[0] - ds._COVERAGE_PUBLISHED["6 Months - 4 Years"][9][0]) < 1e-9   # 0-4: ages 6 mo-4 y
    obs = d["observed"]
    assert np.allclose(obs[obs.measure.str.startswith("input")].observed.to_numpy(), cov0)
    implied = d["fit_report"]["d_implied_by_october"]
    assert np.allclose([implied[g] for g in GROUPS], implied_d_r1(eta))   # the definition the note states
    wtp = ds.willingness_to_pay_dollars()
    assert np.allclose(cal.d, calibrate_d_per_group()) and np.allclose(cal.d, 20.0 / wtp)
    unit = 20.0
    cIg = ds.illness_cost_by_group_dollars_r1()
    assert np.allclose(cal.C_illness_by_group, cIg / unit) and abs(cal.C_illness * unit - ds.illness_cost_single_dollars_r1()) < 1e-6
    per = 1 / ds.recovery_rates_per_day()
    assert np.allclose(cal.delta, ds.recovery_rates_per_day())
    assert np.allclose(cal.gamma, (1 - ds.vaccine_efficacy_r1()) * cal.beta)
    assert cal.p_paid * unit == ds.retail_paid_price_dollars() == 45.0 and cal.C_free_vax * unit == 35.0
    assert ds.value_of_statistical_life_year_dollars() == 200000.0 and ds.basic_R0_target() == 1.30

    j = lambda xs, dec=2: ", ".join(num(x, dec) for x in xs)  # noqa: E731
    dol = lambda xs: r"\$" + ", ".join(num(x, 0) for x in xs)  # noqa: E731
    sec =lambda t: rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{t}}}}} \\"  # noqa: E731
    row = lambda *c: " & ".join(c) + r" \\"  # noqa: E731
    S = "Set in this study"
    body = [
        sec("Population and contact graph"),
        row(r"Group sizes $N_g$ (persons)", ", ".join(str(int(x)) for x in cal.group_sizes),
            "Data (population shares)", r"\citep{cdc2025flupast}"),
        row(r"Group-mixing matrix $B$ (contacts per day; see the note)", r"$5\times5$",
            "Set in this study (collapsed by hand)", r"\citep{prem2021projecting}"),
        row("Contacts per day used to set the infection rates", num(ds.CONTACTS_PER_DAY_R1, 0), S, ""),
        row("Contact graph: one stochastic block model, fixed",
            f"{num(g['edges'], 0)} edges; mean degree {num(g['mean_degree'], 1)}",
            f"Set in this study (graph seed {g['graph_seed']})", ""),
        row(r"$\rho(D_\beta A D_\delta^{-1})$; $\rho(D_\kappa A D_\delta^{-1})$ on the fixed graph",
            f"{num(g['rho_unvax'], 2)}; {num(g['rho_vax'], 2)}", "Derived", ""),
        row(r"Infection-mode decay rate $\mu$ (per day)", rf"{num(g['mu'], 4)} ($\eta<\mu$)",
            "Derived", ""),
        sec("Epidemic"),
        row(r"Target reproduction number $R_0$", num(ds.basic_R0_target(), 2), "Set in this study (near the review median)",
            r"\citep{biggerstaff2014estimates}"),
        row("Relative susceptibility (before normalization)", j(ds.SUSCEPTIBILITY_FACTORS_R1), S, ""),
        row(r"Infection rate $\beta_g$ (per infected neighbor per day)", j(cal.beta, 4), "Derived", ""),
        row(r"Infectious period (days), the inverse of $\delta_g$", j(per, 1), S, ""),
        row("Vaccine effectiveness, used against infection", j(ds.vaccine_efficacy_r1()),
            "Data", r"\citep{cdc2023fluve}"),
        row(r"Breakthrough rate $\kappa_g=(1-\text{effectiveness})\,\beta_g$", j(cal.gamma, 4), "Derived", ""),
        row("Initial infections (persons)", str(cal.init_counts_by_group["I"]), S, ""),
        row("Initially vaccinated persons by group", ", ".join(str(int(x)) for x in v0),
            "Data (end-of-September coverage)", r"\citep{cdc2026influenza}"),
        sec("Uptake and price"),
        row(r"Baseline uptake rate $\eta$ (per day)", num(eta, 4),
            "Fitted (October coverage of the free groups)", r"\citep{cdc2026influenza}"),
        row(r"Price sensitivity $d_g$ (per unit); in brackets, the $1/e$ price (see the note)",
            f"{j(cal.d)} (\\${', '.join(num(x, 0) for x in wtp)})", S, ""),
        row(r"Price sensitivity implied by October data (adults)",
            f"18--49: {num(implied['18-49'], 2)}; 50--64: {num(implied['50-64'], 2)}", "Derived (from the cited data)",
            r"\citep{cdc2026influenza}"),
        row(r"Posted price $\bar p$", rf"\$45 ({num(cal.p_paid, 2)} units)", S, ""),
        sec(r"Costs (one monetary unit is \$20, set in this study)"),
        row(r"Provision cost per dose $c_V$", rf"\$35 ({num(cal.C_free_vax, 2)} units)",
            "Set in this study (see the note)", r"\citep{cdcvfc}"),
        row("Direct cost per infection by group", dol(ds.direct_cost_per_case_dollars_r1()), S, ""),
        row("Deaths per symptomatic illness, 2022--2023", ", ".join(sci(x) for x in ds.case_fatality_rate_r1()),
            "Data", r"\citep{cdc2025flupast}"),
        row("Life expectancy at ages 2, 11, 34, 57, 75 (years)", j(ds.remaining_life_expectancy_r1(), 1),
            "Data (the ages were set in this study)", r"\citep{arias2023united}"),
        row("Value of a life-year", r"\$" + num(ds.value_of_statistical_life_year_dollars(), 0), S, ""),
        row("Illness cost per infection by group (age-specific accounting)",
            dol(cIg), "Derived", ""),
        row(r"Illness cost per infection $c_I$ (population-average accounting)",
            rf"\${num(cal.C_illness * unit, 0)} ({num(cal.C_illness, 1)} units)", "Derived (weights from data)",
            r"\citep{cdc2025flupast}"),
        sec("Calendar"),
        row("Horizon (one epoch per day)", f"{ds.HORIZON_DAYS_R1} days from 1 October 2022", S, ""),
    ]
    Bm = ds.contact_matrix_per_day()
    note = (
        "Group-mixing matrix $B$ (contacts per day of a row-group member with column-group members): "
        + "; ".join("(" + ", ".join(num(x, 1) for x in r) + ")" for r in Bm) + ". "
        "Vaccine effectiveness: test-negative estimates against outpatient visits for any influenza A; we chose "
        "among the estimates of the source. Illness cost per infection by group: direct cost plus the value of a "
        "life-year times the remaining life expectancy times the deaths per illness; every infection event counts "
        "as one symptomatic illness. The $1/e$ price is \\$20 divided by $d_g$. Implied by October data: the $d_g$ "
        "at which the paid uptake rate at the posted price equals the observed October uptake rate of the "
        "unvaccinated. Provision cost: the cited price list supports only the vaccine part (about "
        f"\\${VFC_PRICE[0]}--{VFC_PRICE[1]} per dose); the administration fee has no source.")
    caption = ("Inputs of the calibrated influenza instance (United States, 2022--2023 season), how each was set, and "
               "its source. Values by group are in the order 0--4, 5--17, 18--49, 50--64 and 65+.")
    return table(caption, "tab:case_params",
                 r"@{}>{\raggedright\arraybackslash}p{0.39\linewidth}>{\raggedright\arraybackslash}p{0.30\linewidth}"
                 r">{\raggedright\arraybackslash}p{0.21\linewidth}l@{}",
                 [([r"Quantity & Value & How set & Source \\"], body)], note, tabcolsep="3pt", stretch="0.94")


# ---------------------------------------------------------------- Table S8.2

def s8_2(d):
    obs, cov = d["observed"], d["coverage"]
    cdc = cov[cov.source == "CDC"].set_index(["policy", "group"])

    def o(measure, group, policy="age_tiered"):
        r = obs[(obs.measure == measure) & (obs.group == group) & (obs.policy.fillna("") == policy)]
        assert len(r) == 1, (measure, group, policy)
        return r.iloc[0]

    P = lambda x: num(100 * x, 1)  # noqa: E731
    head = [r" & \multicolumn{2}{c}{End of September} & \multicolumn{3}{c}{End of October} & "
            r"\multicolumn{3}{c}{End of November} & \multicolumn{2}{c}{November increase} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
            rf"Group & {CDC} & Model & {CDC} [95\% interval] & Model & Error & {CDC} [95\% interval] & Model & Error & "
            r"Error & Within 5 \\"]
    body = [r"\multicolumn{11}{@{}l}{\emph{Age-tiered subsidy rule (adults paid)}} \\"]
    for g, a in zip(GROUPS, AGES):
        sep = o("input: coverage end of September (day 0)", g)
        nov = o("November level", g)
        if g in ("18-49", "50-64"):
            octr = o("validation 2: adult coverage end of October", g)
            inc = ["--", "--"]
        else:
            octr = o("calibration: coverage end of October", g)
            i = o("validation 1: November increment", g)
            inc = [sgn(i.error_pp, 1), "yes" if i.passes in (True, "True") else "no"]
        c10, c11 = cdc.loc[("calibration", g)], cdc.loc[("validation", g)]
        assert abs(c10.value - octr.observed) < 1e-9 and abs(c11.value - nov.observed) < 1e-9
        body.append(" & ".join([a, P(sep.observed), P(sep.simulated), f"{P(c10.value)} [{P(c10.lo)}, {P(c10.hi)}]",
                                P(octr.simulated), sgn(octr.error_pp, 1), f"{P(c11.value)} [{P(c11.lo)}, {P(c11.hi)}]",
                                P(nov.simulated), sgn(nov.error_pp, 1), *inc]) + r" \\")
    body.append(r"\multicolumn{11}{@{}l}{\emph{All groups free (the reading in which adults pay nothing)}} \\")
    for g, a in zip(("18-49", "50-64"), ("18--49", "50--64")):
        oc = o("validation 2: adult coverage end of October", g, "all_free")
        nv = o("validation 2: adult coverage end of November", g, "all_free")
        body.append(" & ".join([a, "", "", "", P(oc.simulated), sgn(oc.error_pp, 1), "", P(nv.simulated),
                                sgn(nv.error_pp, 1), "", ""]) + r" \\")

    # (b) age shares of cases and infection levels
    sh = lambda m: obs[obs.measure == m].set_index("group")  # noqa: E731
    prim = sh("case share: persons infected at least once (primary)")
    sec_ = sh("case share: infection events (secondary)")
    lvl = sh("infection events per person over the horizon (descriptive)")
    tvd_p = sh("case share TVD (pp): persons infected at least once (primary)").loc["all"]
    tvd_s = sh("case share TVD (pp): infection events (secondary)").loc["all"]
    cs = d["claims"]["case_shares"]
    assert abs(cs["case share TVD (pp): persons infected at least once (primary)"]["model_tvd_pp"] - tvd_p.simulated) < 1e-9
    assert bool(tvd_p.closer_than_population)
    head2 = [r" & \multicolumn{5}{c}{Share of cases (\%)} & \multicolumn{2}{c}{Infections per person} \\",
             r"\cmidrule(lr){2-6}\cmidrule(l){7-8}",
             rf"Group & {CDC} & Population & Model, persons [95\% interval] & Error & Model, events & Model, 50 days & "
             rf"{CDC}, season \\"]
    body2 = []
    for g, a in zip(GROUPS, AGES):
        p, s, lv = prim.loc[g], sec_.loc[g], lvl.loc[g]
        body2.append(" & ".join([a, P(p.observed), P(p.population_share), f"{P(p.simulated)} [{P(p.lo)}, {P(p.hi)}]",
                                 sgn(p.error_pp, 1), P(s.simulated), num(lv.simulated, 3), num(lv.observed, 3)]) + r" \\")
    body2.append(r"\midrule")
    body2.append(" & ".join([rf"\multicolumn{{2}}{{@{{}}l}}{{Distance from {CDC} (points)}}", num(tvd_p.population_share, 1),
                             f"{num(tvd_p.simulated, 1)} [{num(tvd_p.lo, 1)}, {num(tvd_p.hi, 1)}]", "",
                             num(tvd_s.simulated, 1), "", ""]) + r" \\")
    from case_study import data_sources as ds
    published = ds.coverage_end_of_month_r1()
    for month, role in ((10, "calibration"), (11, "validation")):
        x = cdc.loc[(role, "5-17")]
        assert np.allclose([x.value, x.lo, x.hi], published[month][:, 1])
        y = cdc.loc[(role, "0-4")]            # 0-4: the published row for ages 6 months-4 years (G6V1-6)
        assert np.allclose([100 * y.value, 100 * y.lo, 100 * y.hi], ds._COVERAGE_PUBLISHED["6 Months - 4 Years"][month])
    note = (
        f"Error: model minus {CDC}, percentage points. (a) Model: mean over 50 episodes. {CDC}: estimates with 95\\% "
        "intervals \\citep{cdc2026influenza}; for ages 5--17, half-widths combined as independent errors. "
        "(b) Model: 1,000 test episodes, initial infections excluded; events: shares of infection events. "
        f"{CDC}: symptomatic illnesses \\citep{{cdc2025flupast}}.")
    caption = (f"Coverage of the calibrated instance against {CDC} by age group at the ends of September, October and "
               "November 2022 (a), and the age shares of cases (b).")
    return table(caption, "tab:supp_case_coverage", ["@{}lrrrrrrrrrr@{}", "@{}lrrrrrrr@{}"],
                 [([r"\multicolumn{11}{@{}l}{(a) Coverage, \%} \\", *head], body),
                  ([r"\multicolumn{8}{@{}l}{(b) Age shares of cases} \\", *head2], body2)], note,
                 size=r"\scriptsize", tabcolsep="3pt")


# ---------------------------------------------------------------- Table S8.3

def s8_3(d):
    v = d["views"]
    views = [("net", "Planner's net cost"), ("prov", "Provision-cost view"), ("payer", "Payer view"),
             ("soc", "Societal view")]

    def r(pol, acc, view, w="cases"):
        x = v[(v.policy == pol) & (v.accounting == acc) & (v.view == view) & (v.weighting == w)]
        assert len(x) == 1, (pol, acc, view, w)
        return x.iloc[0]

    for key, merged in MERGED.items():
        for m in merged:
            for acc in ACC:
                for view, _ in views:
                    assert abs(r(m, acc, view).D_mean - r(key, acc, view).D_mean) < 1e-6
    cell = lambda x: f"{sgn(x.D_mean)} {ci(x.D_lo, x.D_hi)}"  # noqa: E731
    # the net cost and the provision-cost view print the mean only: their adjusted intervals are in Table 9 and
    # Table S8.8, so the table repeats no interval (V5b: the table fits at scriptsize without scaling). The net-cost
    # intervals of the best constant vectors, which Table 9 does not list, are in the note of Table S8.4 (G6V1-1).
    MEAN_ONLY = ("net", "prov")
    head = [" & " + " & ".join(t for _, t in views) + r" \\"]
    blocks = []
    for k, (acc, title) in enumerate(ACC.items()):
        body = [r"Age-tiered subsidy rule (mean cost) & "
                + " & ".join(num(r(REF, acc, view)["mean"], 1) for view, _ in views) + r" \\", r"\midrule"]
        for key, letter in ROWS:
            if (key, letter) == DESCRIPTIVE[0]:
                body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{{DESC_HEAD}}} \\")
            body.append(name(key, letter) + " & " + " & ".join(
                sgn(r(key, acc, view).D_mean) if view in MEAN_ONLY else cell(r(key, acc, view)) for view, _ in views)
                + r" \\")
        blocks.append(([rf"\multicolumn{{5}}{{@{{}}l}}{{({'ab'[k]}) {title}}} \\", *head], body))
    weights = [("cases", "Case shares (main)"), ("population", "Population shares"),
               ("model_reference", "Model's infection shares")]
    cI = {w: r(REF, "pop", "net", w).c_illness for w, _ in weights}
    head_c = [r"\multicolumn{4}{@{}l}{(c) Weighting of the population-average illness cost, planner's net cost} \\",
              " & " + " & ".join(t for _, t in weights) + r" \\",
              " & " + " & ".join(rf"$c_I={num(cI[w], 1)}$" for w, _ in weights) + r" \\"]
    body_c = [r"Age-tiered subsidy rule (mean cost) & " + " & ".join(num(r(REF, "pop", "net", w)["mean"], 1)
                                                                      for w, _ in weights) + r" \\", r"\midrule"]
    # Fixed vectors only, under their own names: no merge note a or c (the submitted agent and the composite
    # score act like a fixed vector on this instance, but they are not fixed vectors; V5a, V5b)
    for key, letter in [("all_free", ""), ("all_paid", ""), ("half_free", "d"), ("price_sensitive_free", ""),
                        ("oracle_pop", "e"), ("oracle_age", "f")]:
        body_c.append(name(key, letter) + " & " + " & ".join(cell(r(key, "pop", "net", w)) for w, _ in weights)
                      + r" \\")
    note = (
        "Entries: mean paired difference, policy minus the rule. Intervals: paired 95\\% percentile bootstrap "
        "(10,000 resamples, unadjusted). (c) Model's infection shares: the shares of infection events under the "
        "rule. " + NOTE_MERGED)
    caption = ("Cost views and weightings of the illness cost on the calibrated instance (1,000 paired episodes): every "
               "policy under four cost views (a, b), and three weightings for the fixed vectors (c).")
    spec = r"@{}lrrrr@{}"
    return table(caption, "tab:supp_case_views", [spec, spec, r"@{}lrrr@{}"], blocks + [(head_c, body_c)],
                 note, size=r"\scriptsize", tabcolsep="2.5pt", stretch="0.88")


# ---------------------------------------------------------------- Table S8.4

def view_stats(d, view):
    """The rows of case_stats for one cost view, and the case_claims comparisons keyed by (policy, against,
    accounting); checks that the net split marks of case_claims equal its split_results list."""
    claims = d["claims"]
    comps = {(c["policy"], c["against"], c["accounting"]): c for c in claims["comparisons"]}
    listed = {s.split(" (")[0] + "|" + s.split("(")[1].split(",")[0] for s in claims["split_results"]}
    assert {f"{p} - {a}|{acc}" for (p, a, acc), c in comps.items() if c["net"]["split"]} == listed
    st = d["stats"][d["stats"].view == view]

    def get(pol, against, acc):
        x = st[(st.policy == pol) & (st.against == against) & (st.accounting == acc)]
        assert len(x) == 1, (pol, against, acc)
        x = x.iloc[0]
        assert (int(x.bonferroni) == 38) == bool(x.in_family) and int(x.n) == 1000
        c = comps[(pol, against, acc)][view]
        assert abs(c["mean"] - x["mean"]) < 1e-6 and abs(c["win_rate"] - x.win_rate) < 1e-9
        return x, c["split"]
    return get


def wins(x, split):
    return f"{100 * x.win_rate:.1f}" + (r"$^{\dagger}$" if split else "")


def diff_rows(d, view, with_wins):
    """Two rows (Pop., Age) per comparison under one cost view: the planned comparisons with the rule, the planned
    direct comparisons of Guided PPO, then the descriptive rows, as in Table 9. Columns: wins (optional, with the
    split mark of the view), tails, tests (p of the descriptive rows unadjusted, *) and the outbreak split."""
    get = view_stats(d, view)

    def line(label, pol, against, acc):
        x, split = get(pol, against, acc)
        star = "" if int(x.bonferroni) == 38 else "*"
        cells = [label, "Pop." if acc == "pop" else "Age"] + ([wins(x, split)] if with_wins else [])
        cells += [sgn(x.p90), sgn(x.p95), sgn(x.cvar95), sgn(x.cvar_best5), pval(x.sign_p_adj) + star,
                  pval(x.wilcoxon_p_adj) + star, sgn(x.rank_biserial, 2), sgn(x.fade_out_mean), sgn(x.outbreak_mean)]
        return " & ".join(cells) + r" \\"

    ncol = 12 if with_wins else 11
    body = []
    for key, letter in PLANNED:
        labels = name_two(key, letter)
        body += [line(labels[i], key, REF, acc) for i, acc in enumerate(ACC)]
    body += [r"\midrule", rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{Planned direct comparisons: Guided PPO (5 "
             r"agents) against}} \\"]
    for other in DIRECT:
        body += [line(r"\quad " + name(other) if i == 0 else "", "G", other, acc) for i, acc in enumerate(ACC)]
    body += [r"\midrule", rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{{DESC_HEAD}}} \\"]
    for key, letter in DESCRIPTIVE:
        labels = name_two(key, letter)
        body += [line(labels[i], key, REF, acc) for i, acc in enumerate(ACC)]
    k = 3 if with_wins else 2      # columns before the tails
    head = [" & & " + ("Wins & " if with_wins else "") + r"\multicolumn{4}{c}{Difference, policy minus rule} & "
            r"\multicolumn{3}{c}{Tests} & \multicolumn{2}{c}{Mean difference} \\",
            rf"\cmidrule(lr){{{k + 1}-{k + 4}}}\cmidrule(lr){{{k + 5}-{k + 7}}}\cmidrule(l){{{k + 8}-{k + 9}}}",
            r"Policy & Costs & " + (r"(\%) & " if with_wins else "") + r"P90 & P95 & Worst 5\% & Best 5\% & "
            r"Sign $p$ & Wilcoxon $p$ & $r$ & Fade-out & Outbreak \\"]
    return head, body, ncol


NOTE_SPLIT = "$^{\\dagger}$Split result, as defined in Table~\\ref{tab:supp_case_all}. "
NOTE_TAILS = (
    "P90, P95: percentiles of the difference; worst (best) 5\\%: mean of its largest (smallest) 5\\%. Sign and "
    "Wilcoxon $p$: two-sided paired tests, ties dropped, Bonferroni factor 38; *: unadjusted. $r$: matched-pairs "
    "rank-biserial correlation. ")


def s8_4(d):
    head, body, ncol = diff_rows(d, "net", with_wins=True)
    # G6V1-1: Table 9 has no rows for the best constant vectors, so their net-cost means and 95% BCa intervals (the
    # intervals that decide their reading and split mark) stand in this note; the S8 text points here
    st, v = d["stats"], d["views"]

    def bca(pol, acc):
        x = st[(st.policy == pol) & (st.against == REF) & (st.accounting == acc) & (st.view == "net")]
        assert len(x) == 1, (pol, acc)
        x = x.iloc[0]
        assert not bool(x.in_family) and int(x.bonferroni) == 1 and int(x.n) == 1000 and x.bca_hi < 0
        y = v[(v.policy == pol) & (v.accounting == acc) & (v.view == "net") & (v.weighting == "cases")]
        assert len(y) == 1 and abs(y.D_mean.iloc[0] - x["mean"]) < 1e-6     # the mean that Table S8.3 prints
        return f"{sgn(x['mean'])} {ci(x.bca_lo, x.bca_hi)}"
    note = (
        "Pop., Age: population-average and age-specific illness costs. Direct comparisons: Guided PPO minus the other "
        "policy. Best constant vectors, mean difference [95\\% "
        f"interval]: {bca('oracle_pop', 'pop')} (population-average vector) and {bca('oracle_age', 'pop')} "
        f"(age-specific vector) under population-average costs; {bca('oracle_pop', 'age')} and "
        f"{bca('oracle_age', 'age')} under age-specific costs. Wins: \\% of episodes with a negative difference. "
        + NOTE_SPLIT + NOTE_TAILS + "Notes a--f: as in Table~\\ref{tab:supp_case_views}.")
    caption = ("Tails, tests and the split by outbreak size on the calibrated instance, under the planner's net "
               "cost: paired differences from the age-tiered subsidy rule.")
    return table(caption, "tab:supp_case_tails", "@{}llrrrrrrrrrr@{}", [(head, body)], note, size=r"\scriptsize",
                 tabcolsep="2.4pt", stretch="0.86")


# ---------------------------------------------------------------- Table S8.8

def s8_8(d):
    """The provision-cost twin of Table 9 for every row: mean difference with the interval of Table 9, and wins
    with the split mark of this view. The twin
    of Table S8.4 is Table S8.9."""
    get = view_stats(d, "prov")
    v = d["views"]
    ref = {acc: v[(v.policy == REF) & (v.accounting == acc) & (v.view == "prov") & (v.weighting == "cases")]["mean"]
           for acc in ACC}
    assert all(len(x) == 1 for x in ref.values())

    def row(label, pol, against):
        cells = [label]
        for acc in ACC:
            x, split = get(pol, against, acc)
            # interval ends unsigned, as in every other supplement table (G6V1-9)
            cells += [f"{sgn(x['mean'])} {ci(x.bca_lo, x.bca_hi)}", wins(x, split)]
        return " & ".join(cells) + r" \\"

    head_a = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for t in ACC.values()) + r" \\",
              r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
              r"Policy & Difference [interval] & Wins (\%) & Difference [interval] & Wins (\%) \\"]
    body_a = [row(name(k, letter), k, REF) for k, letter in PLANNED]
    body_a += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Planned direct comparisons: Guided PPO (5 agents) "
               r"against}} \\"] + [row(r"\quad " + name(o), "G", o) for o in DIRECT]
    body_a += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{{DESC_HEAD}}} \\"]
    body_a += [row(name(k, letter), k, REF) for k, letter in DESCRIPTIVE]
    cs = d["claims"]["comparisons"]       # the readings that differ from Table 9 (V5a, V5b): exactly these two
    assert {(c["policy"], c["accounting"]) for c in cs if c["reading_net"] != c["reading_prov"]} == \
        {("network_heuristic", "pop"), ("G", "pop")}
    assert all((c["net"]["mean"] < 0) == (c["prov"]["mean"] < 0) for c in cs
               if c["net"]["bca_lo"] > 0 or c["net"]["bca_hi"] < 0)
    note = (
        "Differences: policy minus the rule (direct comparisons: Guided PPO minus the other policy). Intervals and "
        "wins as in Table~\\ref{tab:supp_case_all}. " + NOTE_SPLIT + "Notes a--f: as in "
        "Table~\\ref{tab:supp_case_views}.")
    caption = ("The provision-cost view on the calibrated instance: mean paired differences from the age-tiered "
               "subsidy rule and the share of episodes won.")
    return table(caption, "tab:supp_case_provision", "@{}lrrrr@{}", [(head_a, body_a)], note, size=r"\scriptsize",
                 tabcolsep="3pt")


def s8_9(d):
    """The provision-cost twin of Table S8.4: tails, tests and the outbreak split, for every row."""
    head, body, ncol = diff_rows(d, "prov", with_wins=False)
    note = ("Columns, direct comparisons and *: as in Table~\\ref{tab:supp_case_tails}. Notes a--f: as in "
            "Table~\\ref{tab:supp_case_views}.")
    caption = ("Tails, tests and the split by outbreak size on the calibrated instance, under the provision-cost "
               "view: paired differences from the age-tiered subsidy rule.")
    return table(caption, "tab:supp_case_provision_tails", "@{}llrrrrrrrrr@{}", [(head, body)], note,
                 size=r"\scriptsize", tabcolsep="2.5pt", stretch="0.86")


# ---------------------------------------------------------------- Table S8.10

def s8_10(d):
    """The upper tail of each policy's own cost (panel b of Table S8.4 before G6F1; moved so that Table S8.4 fits on
    one page at scriptsize without scaling)."""
    comp = d["comparison"]

    def c(pol, acc):
        x = comp[(comp.policy == pol) & (comp.accounting == acc)]
        assert len(x) == 1
        return x.iloc[0]
    head = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for t in ACC.values()) + r" \\",
            r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r"Policy & Worst 5\% & Minus the rule [95\% interval] & Worst 5\% & Minus the rule [95\% interval] \\"]
    body = ["Age-tiered subsidy rule & " + " & ".join(f"{num(c(REF, a).cvar95)} & --" for a in ACC) + r" \\",
            r"\midrule"]
    for key, letter in ROWS:
        if (key, letter) == DESCRIPTIVE[0]:
            body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{{DESC_HEAD}}} \\")
        body.append(name(key, letter) + " & " + " & ".join(
            f"{num(c(key, a).cvar95)} & {sgn(c(key, a).cvar95_minus_ref)} "
            f"{ci(c(key, a).cvar95_minus_ref_lo, c(key, a).cvar95_minus_ref_hi)}" for a in ACC) + r" \\")
    note = (
        "Worst 5\\%: mean of the policy's 5\\% highest net costs over the 1,000 test episodes (units of \\$20); "
        "minus the rule: this mean minus the rule's, with a paired 95\\% percentile bootstrap interval (10,000 "
        "resamples). Notes a--f: as in Table~\\ref{tab:supp_case_views}.")   # R5 task d: name the method of the producer (case_analysis.policy_table)
    caption = ("Upper tail of each policy's own cost on the calibrated instance, under the planner's net cost.")
    return table(caption, "tab:supp_case_own_tail", "@{}lrrrr@{}", [(head, body)], note, size=r"\scriptsize",
                 tabcolsep="3pt")


# ---------------------------------------------------------------- Table S8.5

def s8_5(d):
    se = d["seeds"].set_index("label")
    rg = d["ranges"].set_index("input")
    arms = [("G", 5, "Guided PPO"), ("P", 5, "Pure PPO"), ("TGI30", 10, "Trust-gated PPO")]
    labels = [f"{a}_s{i}" for a, n, _ in arms for i in range(1, n + 1)] + ["G_published"]
    assert set(se.index) == set(labels) and (se.episodes == 1000).all()
    head = [r" & \multicolumn{5}{c}{Share of epochs free, by group} & Status & Paid & Equal to & "
            r"\multicolumn{2}{c}{Minus the rule} & \multicolumn{2}{c}{Minus all free} \\",
            r"\cmidrule(lr){2-6}\cmidrule(lr){10-11}\cmidrule(l){12-13}",
            "Agent & " + " & ".join(AGES) + r" & changes & doses & all free & Pop. & Age & Pop. & Age \\"]
    body = []
    for a, n, title in arms:
        body.append(rf"\multicolumn{{13}}{{@{{}}l}}{{\emph{{{title}{' (descriptive)' if a == 'TGI30' else ''}}}}} \\")
        for i in range(1, n + 1):
            body.append(seed_row(se.loc[f"{a}_s{i}"], f"Agent {i}"))
    names = {"C_illness": r"Illness cost per infection $c_I$ (units)", "C_free_vax": r"Provision cost $c_V$ (units)",
             "p_paid": r"Posted price $\bar p$ (units)", "e": r"Baseline uptake rate $\eta$ (per epoch)",
             "beta_mean": r"Mean infection rate (per infected neighbor per epoch)",
             "delta_mean": "Mean recovery rate (per epoch)",
             "gamma_beta_ratio": "Ratio of breakthrough to infection rate",
             "d_mean": "Mean price sensitivity (per unit)", "avg_deg": "Mean degree of the contact graph",
             "C_illness / C_free_vax": r"Ratio $c_I/c_V$"}
    body_b = []
    for k, t in names.items():
        x = rg.loc[k]
        body_b.append(" & ".join([t, num(x.case, DEC[k]), f"{rng(x.train_low)}--{rng(x.train_high)}",
                                  "yes" if bool(x.outside) else "no"]) + r" \\")
    init = rg.loc["initial state (I, V fractions)"]
    assert "I 0.005, V 0.109" in init.note
    body_b.append(r"Initial infected and vaccinated shares & 0.005; 0.109 & Dirichlet(1,1,1) draws & no, a corner \\")
    gh = d["claims"]["gh_not_run"]
    assert gh["by_design"] and not gh["test_folders"]
    # Guided PPO agents 2 and 3 print alike (V5a): agent 3 designates every group paid at every epoch (= all-paid),
    # agent 2 designates ages 5-17 free in a few epochs
    per = d["claims"]["seeds"]["per_seed"]
    s2, s3 = se.loc["G_s2"], se.loc["G_s3"]
    assert all(s3[f"free_share_{g}"] == 0 for g in GROUPS) and per["G_s3"]["same_mean_cost_as_all_paid"]
    assert [g for g in GROUPS if s2[f"free_share_{g}"] > 0] == ["5-17"] and s2["free_share_5-17"] < 1e-3
    assert not per["G_s2"]["same_mean_cost_as_all_paid"]
    # means over persons in panel (b) (V5a): the price sensitivity weighted by group size, against the plain mean
    from case_study import data_sources as ds
    d_g, n_g = 20.0 / ds.willingness_to_pay_dollars(), ds.group_sizes_r1(1000)
    assert abs((n_g * d_g).sum() / n_g.sum() - rg.loc["d_mean", "case"]) < 1e-9
    note = (
        "(a) Status changes: per group and episode, mean over the groups. Paid doses: per episode. Equal to all free: "
        "episodes with the all-free actions. Minus the rule, minus all free: mean paired difference in the net cost, "
        "under population-average (Pop.) and age-specific (Age) illness costs.")
    caption = ("Behavior of each trained agent on the calibrated instance (a), and the inputs of the instance against "
               "the training ranges (b).")
    return table(caption, "tab:supp_case_seeds", ["@{}lrrrrrrrrrrrr@{}", "@{}lrrl@{}"],
                 [([r"\multicolumn{13}{@{}l}{(a) Agents} \\", *head], body),
                  ([r"\multicolumn{4}{@{}l}{(b) Inputs of the instance} \\",
                    r"Input & Instance & Training range & Outside \\"], body_b)],
                 note, size=r"\scriptsize", tabcolsep="3pt")


DEC = {"C_illness": 1, "C_free_vax": 2, "p_paid": 2, "e": 4, "beta_mean": 4, "delta_mean": 3, "gamma_beta_ratio": 2,
       "d_mean": 2, "avg_deg": 1, "C_illness / C_free_vax": 1}


def rng(x):
    return f"{round(float(x), 2):g}"


def seed_row(x, label):
    shares = [f"{x[f'free_share_{g}']:.2f}" for g in GROUPS]
    changes = np.mean([x[f"status_changes_{g}"] for g in GROUPS])    # per group, as in the main text (V5b)
    return " & ".join([label, *shares, num(changes, 2), num(x.paid_doses_per_episode, 1),
                       num(x.episodes_equal_to_all_free, 0), sgn(x.D_vs_reference_pop), sgn(x.D_vs_reference_age),
                       sgn(x.D_vs_all_free_pop), sgn(x.D_vs_all_free_age)]) + r" \\"


# ---------------------------------------------------------------- Table S8.6

def s8_6(d):
    ba = d["by_age"]

    def get(pol, col):
        x = ba[ba.policy == pol].set_index("group").loc[GROUPS, col].to_numpy()
        assert len(x) == 5
        return x

    for key, merged in MERGED.items():
        for m in merged:
            for col in ("coverage_day50_projected", "infections_per_person"):
                assert np.allclose(get(m, col), get(key, col))
    head = [r" & \multicolumn{6}{c}{Coverage at day 50 (\%)} & \multicolumn{6}{c}{Infection events per 100 persons} \\",
            r"\cmidrule(lr){2-7}\cmidrule(l){8-13}",
            "Policy & " + " & ".join(AGES) + " & Range & " + " & ".join(AGES) + r" & Range \\"]
    body = []
    for key, letter in [("age_tiered", "")] + ROWS:
        if (key, letter) == DESCRIPTIVE[0]:
            body.append(rf"\multicolumn{{13}}{{@{{}}l}}{{{DESC_HEAD}}} \\")
        cv, inf = 100 * get(key, "coverage_day50_projected"), 100 * get(key, "infections_per_person")
        lab = DISPLAY_NAMES[REF] if key == REF else name(key, letter)
        body.append(" & ".join([lab, *(num(v, 1) for v in cv), num(cv.max() - cv.min(), 1),
                                *(num(v, 1) for v in inf), num(inf.max() - inf.min(), 1)]) + r" \\")
        if key == REF:
            body.append(r"\midrule")
    note = (
        "Coverage at day 50: after an early stop, the remaining first doses are added in expectation, with the last "
        "designation held. Range: largest minus smallest value over the groups. Notes a--f: as in "
        "Table~\\ref{tab:supp_case_views}.")
    caption = ("Coverage and infections by age group on the calibrated instance under every policy. A narrower range "
               "means more equal outcomes across the five age groups.")
    return table(caption, "tab:supp_case_by_age", "@{}lrrrrrrrrrrrr@{}", [(head, body)], note, size=r"\scriptsize",
                 tabcolsep="3pt")


# ---------------------------------------------------------------- Table S8.7

def s8_7(d):
    mech, stp, mc, one = d["mechanism"], d["stats"], d["claims"]["mechanism_all_free"], d["claims"]["one_percent_rule"]
    assert one["rule_met"] and one["consistent"]     # Guided PPO acts differently from all-free: its pair is reported
    fmt = lambda x, dec=0: f"{sgn(x.estimate, dec)} {ci(x.lo, x.hi, dec)}"  # noqa: E731

    # Pure PPO and Trust-gated PPO: rows of r53_case_mechanism.csv (revision1.r53_analyses case, the same
    # case_analysis.mechanism call); its all-free and Guided PPO rows equal those of case_mechanism.csv
    m53 = pd.read_csv(REV_EVAL_DIR / "summary" / "r53_case_mechanism.csv")
    for pair in ("all_free - age_tiered", "G - age_tiered"):
        a_, b_ = m53[m53.pair == pair], mech[mech.pair == pair]
        assert list(a_.row + "|" + a_.quantity) == list(b_.row + "|" + b_.quantity)
        assert np.allclose(a_[["estimate", "lo", "hi"]], b_[["estimate", "lo", "hi"]], rtol=1e-12, atol=1e-9,
                           equal_nan=True)

    def getter(pair):
        m = (m53 if pair in ("P - age_tiered", "TGI30 - age_tiered") else mech)
        m = m[m.pair == pair]

        def mv(row, quantity):
            x = m[(m.row == row) & (m.quantity == quantity)]
            assert len(x) == 1, (pair, row, quantity)
            return x.iloc[0]
        return mv

    def panel(pair, policy):
        mv = getter(pair)
        body = [" & ".join([a, fmt(mv(g, "averted infections"), 2), fmt(mv(g, "averted value (population-average)")),
                            fmt(mv(g, "averted value (age-specific)"))]) + r" \\" for g, a in zip(GROUPS, AGES)]
        out_, forg = mv("subsidy outlay change", "dose side"), mv("receipts forgone", "dose side")
        net = {acc: mv("net saving", f"accounting {acc}") for acc in ACC}
        for acc, x in net.items():   # the net saving is the paired mean difference with the sign reversed
            assert abs(stp[(stp.policy == policy) & (stp.against == REF) & (stp.accounting == acc)
                           & (stp.view == "net")]["mean"].iloc[0] + x.estimate) < 1e-6
        body += [r"\midrule", f"Increase in subsidy outlay & & {fmt(out_)} & {fmt(out_)}" + r" \\",
                 f"Receipts forgone & & {fmt(forg)} & {fmt(forg)}" + r" \\",
                 f"Net saving & & {fmt(net['pop'])} & {fmt(net['age'])}" + r" \\"]
        return mv, body, net

    mv, body_a, net = panel("all_free - age_tiered", "all_free")
    _, body_b, net_g = panel("G - age_tiered", "G")
    _, body_c, _ = panel("P - age_tiered", "P")
    _, body_d, _ = panel("TGI30 - age_tiered", "TGI30")
    assert net["pop"].lo > 0 and net["age"].lo > 0 and net_g["pop"].hi < 0 and net_g["age"].hi < 0
    assert all(abs(mv(g, "averted infections").estimate - mc["averted_infections_per_episode"][g]) < 1e-9 for g in GROUPS)
    vp, va = (mv("v* (value of a life-year at zero saving)", f"accounting {a}") for a in ("pop", "age"))
    assert [vp.lo, vp.hi] == mc["v_star_dollars"]["pop"]["band"] and [va.lo, va.hi] == mc["v_star_dollars"]["age"]["band"]
    n65 = mv("n* (averted 65+ infections at zero age-specific saving)", "accounting age")
    a65 = mv("65+", "averted infections")
    dollars = lambda x, r=0: r"\$" + num(round(x, r), 0)  # noqa: E731
    note = (
        "Paired bootstrap 95\\% intervals (10,000 resamples). Averted infections: rule minus policy. (a) The saving "
        f"is zero at a value of a life-year of about {dollars(vp.estimate, -2)} under population-average and about "
        f"{dollars(va.estimate, -2)} under age-specific costs. Under age-specific costs, it would vanish only if "
        f"all-free added about {num(-n65.estimate, 2)} infection events at ages 65+ per episode (95\\% interval "
        f"{num(-n65.hi, 2)} to {num(-n65.lo, 2)}) instead of averting {num(a65.estimate, 2)}.")
    caption = ("All free and the three training methods against the age-tiered subsidy rule on the calibrated "
               "instance, by age group: averted infections, their value under both accountings of illness costs, "
               "and the dose side.")
    head = [r"Group & Averted infections & Averted value, population-average & Averted value, age-specific \\"]
    return table(caption, "tab:supp_case_mechanism", "@{}lrrr@{}",
                 [([r"\multicolumn{4}{@{}l}{(a) All free} \\", *head], body_a),
                  ([r"\multicolumn{4}{@{}l}{(b) Guided PPO (5 agents)} \\", *head], body_b),
                  ([r"\multicolumn{4}{@{}l}{(c) Pure PPO (5 agents)} \\", *head], body_c),
                  ([r"\multicolumn{4}{@{}l}{(d) Trust-gated PPO (10 agents)} \\", *head], body_d)], note)


# ---------------------------------------------------------------- Section S16 note

def s16(d):
    se = d["seeds"].set_index("label").loc["G_published"]
    comp = d["comparison"]
    assert int(se.episodes_equal_to_all_free) == int(se.episodes) == 1000 and se.paid_doses_per_episode == 0
    assert all(abs(comp[(comp.policy == "G_published") & (comp.accounting == a)][c].iloc[0]
                   - comp[(comp.policy == "all_free") & (comp.accounting == a)][c].iloc[0]) < 1e-9
               for a in ACC for c in ("D_mean", "cvar95"))
    assert ["G_published", "all_free", "deployable_const"] in d["claims"]["identical_policies"]
    text = ("On the calibrated influenza instance of Section~[[MAIN:subsec:case_study]] of the main text, the submitted "
            "guided agent designates every group free at every epoch of all 1,000 test episodes and buys no paid dose. "
            "Its actions, and hence its costs, equal those of the all-free baseline in every episode. Its case-study "
            "results are therefore those of the all-free row of Table~[[MAIN:tab:case_policies]] of the main text, of "
            "Table~\\ref{tab:supp_case_views} (panels (a) and (b)) and of Tables~\\ref{tab:supp_case_tails}, "
            "\\ref{tab:supp_case_by_age}, \\ref{tab:supp_case_provision}, \\ref{tab:supp_case_provision_tails} and "
            "\\ref{tab:supp_case_own_tail}, and those of panel (a) of Table~\\ref{tab:supp_case_mechanism}; "
            "Table~\\ref{tab:supp_case_seeds} lists its behavior. The submitted pure \\ac{PPO} agent was not evaluated "
            "on this instance.")
    return text


def main():
    d = load()
    write_fragment("tab_S8_1_case_params", s8_1(d))
    write_fragment("tab_S8_2_case_coverage", s8_2(d))
    write_fragment("tab_S8_3_case_views", s8_3(d))
    write_fragment("tab_S8_4_case_tails", s8_4(d))
    write_fragment("tab_S8_5_case_seeds", s8_5(d))
    write_fragment("tab_S8_6_case_by_age", s8_6(d))
    write_fragment("tab_S8_7_case_mechanism", s8_7(d))
    write_fragment("tab_S8_8_case_provision", s8_8(d))
    write_fragment("tab_S8_9_case_provision_tails", s8_9(d))
    write_fragment("tab_S8_10_case_own_tail", s8_10(d))
    write_fragment("S16_case_r1", s16(d))


if __name__ == "__main__":
    main()
