"""
Claim checks of the case study. Read only.

    python -m revision1.case_claims       # writes RUN/eval/summary/case_claims.json

Reads the full case report (RUN/eval/case/163f9d/report/full/*.csv and report.json) and the test rows of the guided
seeds (for the 1% rule). For every comparison and illness accounting it states what the text may say under the claim
rules of the plan (Section 9): the mean paired difference decides ("cheaper on average" only when the interval of the
report lies below 0; for the x38 family the Bonferroni-adjusted BCa interval, for descriptive rows the unadjusted one);
"cheaper in most episodes" needs the (adjusted) sign test below 0.05 and a win share above one half. A comparison is a
split result when the two readings point in different directions. Each comparison carries its provision-cost twin,
from case_stats.csv (the interval of the decision) and from case_views.csv (95% percentile interval).

It also records the identical policies, the fade-out split, the 1% rule of the guided-agent mechanism pair, the seed
behaviour, the mechanism by age, that GH was not run by design, the trust-gated rows once they exist, the case numbers that the article states,
and whether every row of the report other than the trust-gated rows is byte-identical to the copy taken before T13
(RUN/eval/summary/case_report_pre_t13). Nothing is copied to exhibits/figures/data. Run it again after T13.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1 import case_analysis as ca, case_eval as ce  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

H = "163f9d"
REPORT = ce.CASE_DIR / H / "report" / "full"
PRE_T13 = EVAL_DIR / "summary" / "case_report_pre_t13"
OUT = EVAL_DIR / "summary" / "case_claims.json"
ALPHA = 0.05
CSVS = ["case_stats.csv", "case_comparison.csv", "case_views.csv", "case_seeds.csv", "case_mechanism.csv",
        "case_observed.csv"]
GROUPS = ca.GROUPS

# What the article states, at its own precision: (comparison, accounting, field, value)
PLAN = [
    ("all_free - age_tiered", "pop", "mean", -1866), ("all_free - age_tiered", "pop", "lo", -2601),
    ("all_free - age_tiered", "pop", "hi", -1183), ("all_free - age_tiered", "pop", "average", "cheaper"),
    ("all_free - age_tiered", "pop", "win_pct", 40.9), ("all_free - age_tiered", "pop", "split", True),
    ("all_free - age_tiered", "age", "mean", -1402), ("all_free - age_tiered", "age", "win_pct", 36.4),
    ("all_free - age_tiered", "age", "split", True),
    ("P - age_tiered", "pop", "mean", -1788), ("P - age_tiered", "pop", "average", "cheaper"),
    ("P - age_tiered", "age", "mean", -1316), ("P - age_tiered", "age", "average", "cheaper"),
    ("G - age_tiered", "pop", "mean", 589), ("G - age_tiered", "pop", "lo", 88), ("G - age_tiered", "pop", "hi", 1119),
    ("G - age_tiered", "pop", "average", "costlier"), ("G - age_tiered", "pop", "win_pct", 56.9),
    ("G - age_tiered", "pop", "split", True), ("G - age_tiered", "age", "mean", 531),
    ("G - age_tiered", "age", "win_pct", 59.2), ("G - age_tiered", "age", "split", True),
    ("composite_score - age_tiered", "pop", "mean", -1517), ("composite_score - age_tiered", "pop", "average", "cheaper"),
    ("network_heuristic - age_tiered", "pop", "mean", 592), ("network_heuristic - age_tiered", "pop", "lo", -4),
    ("network_heuristic - age_tiered", "pop", "hi", 1198),
    ("network_heuristic - age_tiered", "pop", "average", "not distinguishable"),
    ("network_heuristic - age_tiered", "pop", "win_pct", 66.7), ("network_heuristic - age_tiered", "age", "average", "costlier"),
    ("network_heuristic - age_tiered", "age", "win_pct", 68.4),
    ("G - network_heuristic", "pop", "average", "not distinguishable"), ("G - network_heuristic", "pop", "loss_pct", 65.5),
    ("G - network_heuristic", "pop", "sign_p_adj", "2.6e-21"), ("G - network_heuristic", "age", "loss_pct", 66.4),
    ("G - composite_score", "pop", "average", "costlier"), ("G - composite_score", "age", "average", "costlier"),
    ("G - composite_score", "age", "win_pct", 58.8), ("G - all_free", "pop", "average", "costlier"),
    ("G - all_free", "age", "average", "costlier"), ("G - all_free", "age", "win_pct", 57.8),
    ("network_heuristic_H30 - age_tiered", "pop", "mean", -1779),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def num(x):
    """JSON-safe float (None for NaN)."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def reading(r):
    """Average and majority readings of one row of case_stats.csv."""
    lo, hi = r["bca_lo"], r["bca_hi"]
    if pd.isna(lo):
        return dict(average="identical", majority="no majority", split=False)
    avg = "cheaper" if hi < 0 else ("costlier" if lo > 0 else "not distinguishable")
    sig = r["sign_p_adj"] < ALPHA
    maj = ("cheaper" if sig and r["wins"] / r["n"] > 0.5 else "costlier" if sig and r["losses"] / r["n"] > 0.5
           else "no majority")
    return dict(average=avg, majority=maj, split=maj != "no majority" and avg != maj)


def row_dict(r):
    keys = ("n", "bonferroni", "mean", "bca_lo", "bca_hi", "wins", "losses", "ties", "win_rate", "sign_p_adj",
            "wilcoxon_p_adj", "median", "fade_out_share", "fade_out_mean", "outbreak_mean")
    return {**{k: num(r[k]) for k in keys}, "loss_rate": num(r["losses"] / r["n"]), **reading(r)}


def phrase(c):
    avg = {"cheaper": "cheaper on average", "costlier": "costlier on average",
           "not distinguishable": "not distinguishable on average", "identical": "identical"}[c["average"]]
    if c["majority"] == "no majority":
        return avg + "; no majority of episodes"
    return f"{avg}; {c['majority']} in most episodes" + (" (split result)" if c["split"] else "")


def comparisons(st, views):
    out = []
    for (comp, acc), g in st.groupby(["comparison", "accounting"], sort=False):
        net, prov = g[g["view"] == "net"].iloc[0], g[g["view"] == "prov"].iloc[0]
        v = views[(views["policy"] == net["policy"]) & (views["accounting"] == acc) & (views["view"] == "prov")
                  & (views["weighting"] == "cases")]
        twin_views = (dict(D_mean=num(v["D_mean"].iloc[0]), D_lo=num(v["D_lo"].iloc[0]), D_hi=num(v["D_hi"].iloc[0]),
                           interval="95% percentile, unadjusted") if net["against"] == ca.REF and len(v) else None)
        n, p = row_dict(net), row_dict(prov)
        out.append(dict(comparison=comp, policy=net["policy"], against=net["against"], kind=net["kind"],
                        in_family=bool(net["in_family"]), accounting=acc,
                        interval="Bonferroni x38 BCa" if net["in_family"] else "95% BCa, descriptive",
                        claim=net["claim"], confirmed=None if pd.isna(net["confirmed"]) else bool(net["confirmed"]),
                        twin_reversed=None if pd.isna(net["twin_reversed"]) else bool(net["twin_reversed"]),
                        net=n, prov=p, prov_twin_views=twin_views, reading_net=phrase(n), reading_prov=phrase(p)))
    return out


def identical_groups(st):
    """Policies with equal paired differences against the reference under every accounting and view."""
    g = st[st["against"] == ca.REF]
    key = {pol: tuple(np.round(x.sort_values(["accounting", "view"])["mean"].to_numpy(), 9)) + tuple(
        x.sort_values(["accounting", "view"])[["wins", "losses"]].to_numpy().ravel()) for pol, x in g.groupby("policy")}
    groups = {}
    for pol, k in key.items():
        groups.setdefault(k, []).append(pol)
    return [sorted(v) for v in groups.values() if len(v) > 1]


def one_percent_rule(mech):
    """The guided-agent mechanism pair enters only if G's actions differ from all-free's in at least 1% of epochs."""
    steps = []
    for s in ca.ARMS["G"]:
        df = ca.read_rows(ce.test_dir(H, s), range(ca.N_TEST))
        steps += [st for a in df["actions"] for st in a.split(";")]
    share = float(np.mean([st != "11111" for st in steps]))
    return dict(share_of_epochs_not_all_free=share, epochs=len(steps), rule_met=share >= 0.01,
                pair_in_mechanism_table="G - age_tiered" in set(mech["pair"]),
                consistent=(share >= 0.01) == ("G - age_tiered" in set(mech["pair"])))


def seeds_summary(sd, st):
    d_paid = {acc: float(st[(st["comparison"] == "all_paid - age_tiered") & (st["accounting"] == acc)
                            & (st["view"] == "net")]["mean"].iloc[0]) for acc in ca.ACCOUNTINGS}
    rows = {}
    for _, r in sd.iterrows():
        shares = [float(r[f"free_share_{g}"]) for g in GROUPS]
        rows[r["label"]] = dict(
            mean_free_share=float(np.mean(shares)), free_share_by_group=dict(zip(GROUPS, shares)),
            paid_doses_per_episode=float(r["paid_doses_per_episode"]), episodes=int(r["episodes"]),
            episodes_equal_to_all_free=int(r["episodes_equal_to_all_free"]),
            D_vs_reference={acc: float(r[f"D_vs_reference_{acc}"]) for acc in ca.ACCOUNTINGS},
            D_vs_all_free={acc: float(r[f"D_vs_all_free_{acc}"]) for acc in ca.ACCOUNTINGS},
            same_mean_cost_as_all_free=all(abs(r[f"D_vs_all_free_{acc}"]) < 1e-6 for acc in ca.ACCOUNTINGS),
            same_mean_cost_as_all_paid=all(abs(r[f"D_vs_reference_{acc}"] - d_paid[acc]) < 1e-6 for acc in ca.ACCOUNTINGS))
    arms = {}
    for arm in ("G", "P", "TGI30"):
        labs = [lab for lab in rows if lab.rsplit("_s", 1)[0] == arm]
        if labs:
            arms[arm] = dict(seeds=labs, all_free_in_every_episode=[lab for lab in labs
                                                                     if rows[lab]["episodes_equal_to_all_free"] == rows[lab]["episodes"]],
                             same_mean_cost_as_all_paid=[lab for lab in labs if rows[lab]["same_mean_cost_as_all_paid"]],
                             no_free_designation_65plus=[lab for lab in labs if rows[lab]["free_share_by_group"]["65+"] == 0])
    return dict(per_seed=rows, per_arm=arms)


def mechanism_all_free(mech):
    m = mech[mech["pair"] == "all_free - age_tiered"].set_index(["row", "quantity"])
    avert = {g: float(m.loc[(g, "averted infections"), "estimate"]) for g in GROUPS}
    total = sum(avert.values())
    vstar = {acc: dict(estimate=float(m.loc[("v* (value of a life-year at zero saving)", f"accounting {acc}"), "estimate"]),
                       band=[float(m.loc[("v* (value of a life-year at zero saving)", f"accounting {acc}"), k])
                             for k in ("lo", "hi")]) for acc in ca.ACCOUNTINGS}
    nstar = m.loc[("n* (averted 65+ infections at zero age-specific saving)", "accounting age")]
    return dict(averted_infections_per_episode=avert, total=total,
                share_in_newly_free_adults_18_64=(avert["18-49"] + avert["50-64"]) / total,
                v_star_dollars=vstar, n_star=dict(estimate=float(nstar["estimate"]), lo=float(nstar["lo"]),
                                                  hi=float(nstar["hi"])))


def case_shares(obs):
    t = obs[obs["measure"].str.startswith("case share TVD")]
    return {r["measure"]: dict(model_tvd_pp=float(r["simulated"]), lo=float(r["lo"]), hi=float(r["hi"]),
                               population_shares_tvd_pp=float(r["population_share"])) for _, r in t.iterrows()}


def tgi30(comps, cp, rep, seeds):
    rows = [c for c in comps if c["policy"] == "TGI30"]
    seed_labs = [lab for lab in seeds["per_seed"] if lab.startswith("TGI30_s")]
    notes = [n for n in rep["notes"] if "TGI30" in n]
    status = ("completed" if rows else "not completed" if seed_labs else "not yet run")
    own = cp[cp["policy"] == "TGI30"]
    return dict(status=status, role="descriptive rows outside the x38 family; no rank; no direct pair",
                seeds_with_rows=seed_labs, notes=notes, vs_reference=rows,
                own_cost={r["accounting"]: dict(mean=num(r["mean"]), se=num(r["se"]), median=num(r["median"]),
                                                p90=num(r["p90"]), p95=num(r["p95"]), cvar95=num(r["cvar95"]),
                                                rank_empty=bool(pd.isna(r["rank"]))) for _, r in own.iterrows()})


def plan_checks(comps, groups, st, mech_af, shares):
    look = {(c["comparison"], c["accounting"]): c["net"] for c in comps}
    out = []
    for comp, acc, field, want in PLAN:
        r = look.get((comp, acc))
        got = None if r is None else {
            "mean": round(r["mean"]), "lo": round(r["bca_lo"]), "hi": round(r["bca_hi"]), "average": r["average"],
            "split": r["split"], "win_pct": round(100 * r["win_rate"], 1), "loss_pct": round(100 * r["loss_rate"], 1),
            "sign_p_adj": f"{r['sign_p_adj']:.1e}"}[field]
        out.append(dict(statement=f"{comp} ({acc}): {field} = {want}", observed=got, ok=got == want))
    for grp in (["composite_score", "price_sensitive_free"], ["all_free", "deployable_const", "G_published"]):
        out.append(dict(statement=f"identical policies: {', '.join(grp)}", observed=[g for g in groups if set(grp) <= set(g)],
                        ok=any(set(grp) <= set(g) for g in groups)))
    af = st[(st["comparison"] == "all_free - age_tiered") & (st["accounting"] == "pop") & (st["view"] == "net")].iloc[0]
    out.append(dict(statement="fade-out episodes under the reference: 38.8%", observed=round(100 * af["fade_out_share"], 1),
                    ok=round(100 * af["fade_out_share"], 1) == 38.8))
    out.append(dict(statement="all-free, outbreak-episode mean (population accounting): -3,365",
                    observed=round(af["outbreak_mean"]), ok=round(af["outbreak_mean"]) == -3365))
    for acc, band in (("pop", [20000.0, 30000.0]), ("age", [30000.0, 40000.0])):
        got = mech_af["v_star_dollars"][acc]["band"]
        out.append(dict(statement=f"all-free v* band ({acc}): ${band[0]:,.0f}-${band[1]:,.0f}", observed=got, ok=got == band))
    want = {"18-49": 8.4, "50-64": 2.1, "65+": 0.69, "0-4": 0.76, "5-17": 3.0}
    got = {g: round(v, 2 if want[g] < 1 else 1) for g, v in mech_af["averted_infections_per_episode"].items()}
    out.append(dict(statement="averted infections per episode by age (all-free against the age-tiered rule): "
                              "8.4 (18-49), 2.1 (50-64), 0.69 (65+), 0.76 (0-4), 3.0 (5-17)", observed=got, ok=got == want))
    prim = shares["case share TVD (pp): persons infected at least once (primary)"]
    out.append(dict(statement="age shares of cases against CDC: TVD 14.7 pp",
                    observed=dict(model=round(prim["model_tvd_pp"], 1), population_shares=round(prim["population_shares_tvd_pp"], 1)),
                    ok=round(prim["model_tvd_pp"], 1) == 14.7,
                    note="14.7 pp is the distance of the population shares from CDC's case shares; the model's own "
                         "distance (primary measure) is the 'model' value"))
    return out


def unchanged_since_pre_t13():
    """Every line of the current report that is not a trust-gated row equals the copy taken before T13."""
    if not PRE_T13.exists():
        return dict(available=False)
    files = {}
    for f in sorted(PRE_T13.glob("*.csv")):
        old = f.read_bytes().split(b"\n")
        new = [x for x in (REPORT / f.name).read_bytes().split(b"\n") if not x.startswith(b"TGI30")]
        files[f.name] = old == new
    return dict(available=True, snapshot=str(PRE_T13), files=files, all_identical=all(files.values()))


def main():
    st = pd.read_csv(REPORT / "case_stats.csv")
    cp = pd.read_csv(REPORT / "case_comparison.csv")
    views = pd.read_csv(REPORT / "case_views.csv")
    sd = pd.read_csv(REPORT / "case_seeds.csv")
    mech = pd.read_csv(REPORT / "case_mechanism.csv")
    obs = pd.read_csv(REPORT / "case_observed.csv")
    rep = json.loads((REPORT / "report.json").read_text(encoding="utf-8"))

    comps = comparisons(st, views)
    groups = identical_groups(st)
    seeds = seeds_summary(sd, st)
    mech_af = mechanism_all_free(mech)
    shares = case_shares(obs)
    checks = plan_checks(comps, groups, st, mech_af, shares)
    out = dict(
        meta=dict(description="Claim checks of the case study, read from the full report; descriptive "
                              "summary of what the text may say, no new statistic.",
                  script_sha256=sha(__file__), created=datetime.now().isoformat(timespec="seconds"),
                  report_written=rep["written"], report_test_episodes=rep["test_episodes"],
                  bonferroni=rep["bonferroni"], calib_hash=rep["calib_hash"],
                  inputs={name: sha(REPORT / name) for name in CSVS + ["report.json"]},
                  data_labels=["case study, instance 163f9d: the x38 family and its decision rule were fixed in "
                               "the case-study plan before the case runs; the learned rows were first read on 2026-12-07",
                               "G_s1-5 and P_s1-5 are the original seeds (their Set A rows are data seen before the "
                               "analysis plan); their case rows were made after the case-study plan fixed the family",
                               "TGI30 rows: pre-committed in the analysis plan "
                               "(2026-12-10 16:33); descriptive, outside the x38 family"],
                  rules="average: interval of the report below 0 (cheaper) or above 0 (costlier), else not "
                        "distinguishable; majority: (adjusted) sign test p < 0.05 and win (loss) share above 0.5; "
                        "split: a majority whose direction differs from the average reading"),
        comparisons=comps,
        split_results=[f"{c['comparison']} ({c['accounting']}, net): {c['reading_net']}" for c in comps if c["net"]["split"]],
        identical_policies=groups,
        fade_out=dict(reference_fade_out_share=rep["fade_out_share_reference"], rule="at most 20 infection events "
                      "under the reference (initial infections excluded)"),
        one_percent_rule=one_percent_rule(mech),
        seeds=seeds,
        mechanism_all_free=mech_af,
        case_shares=shares,
        gh_not_run=dict(by_design=True, missing_in_report=[m for m in rep["missing"] if m.startswith("GH_")],
                        test_folders=[p.name for p in (ce.CASE_DIR / H / "test").glob("GH_*")],
                        note="CASE_GH_JOBS = False in revision1/jobs.py: the optional GH rows were not run"),
        threshold_rules=[n for n in rep["notes"] if n.startswith("threshold rules")],
        tgi30=tgi30(comps, cp, rep, seeds),
        plan_checks=checks,
        unchanged_since_pre_t13=unchanged_since_pre_t13())
    if not atomic_write_text(OUT, json.dumps(out, indent=2, default=lambda o: o.item())):   # numpy scalars
        raise SystemExit(f"could not write {OUT}")
    bad = [c for c in checks if not c["ok"]]
    print(f"{len(comps)} comparisons, {len(out['split_results'])} split results (net view); identical groups {groups}")
    print(f"1% rule: share {out['one_percent_rule']['share_of_epochs_not_all_free']:.3f}, consistent "
          f"{out['one_percent_rule']['consistent']}; TGI30: {out['tgi30']['status']}; unchanged since the pre-T13 copy: "
          f"{out['unchanged_since_pre_t13'].get('all_identical')}")
    print(f"plan checks: {len(checks) - len(bad)} of {len(checks)} agree")
    for c in bad:
        print(f"  differs: {c['statement']}; observed {c['observed']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
