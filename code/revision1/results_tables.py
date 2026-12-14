"""
Result tables of revision 1, computed from the evaluation part files.

    python -B -m revision1.results_tables setA                # Set A: four views, components, breakthroughs, ranks
    python -B -m revision1.results_tables threshold-subset    # threshold rules on Set A, all instances and where the threshold exists
    python -B -m revision1.results_tables per-set             # learners against H = 10 and all-free on each panel set
    python -B -m revision1.results_tables breakthrough-check  # the breakthrough rule against the case recorder; counts per set
    python -B -m revision1.results_tables exact               # gaps to the exact optimum on the 20 small instances
    python -B -m revision1.results_tables const               # deployable and oracle constant vectors on Set A
    python -B -m revision1.results_tables horizon             # horizon sweep on Sets A-F; myopic rule against H = 10

Run from code/. Reads the part files RUN/eval/sets/<set>/<block>/<label>/<instance>.csv (through
figures/figure_utils.load_parts), the problem sets, RUN/eval/stats (per-set), RUN/eval/exact (exact) and the
case-study chunks (breakthrough-check). Writes RUN/eval/summary only. Each command takes seconds to two minutes.

Conventions:
- Views of an episode: net = total_cost (illness + subsidy outlay - receipts); provision = net + c_V x paid doses;
  payer = illness + subsidy outlay (no receipts); societal = illness + c_V x all doses. c_V is the instance's
  Problem.C_free_vax. The all-free baseline costs the same in every view.
- Breakthroughs (V -> I) = illness_cost / C_illness - total_infections (total_infections counts S -> I only);
  'breakthrough-check' tests this rule against the case recorder's direct V -> I counts.
- A policy's cost on an instance is its mean over the instance's episodes; an arm averages its seeds. A
  comparison pairs the two policies on the same episodes (the first five for arms that ran five).
- Intervals: two-level bootstrap, 10,000 draws (seeds of each arm, then instances; a fixed policy has one
  column, so its interval is an instance bootstrap), from revision1.analysis.two_level_draws. 'share_af' is a
  difference over the mean all-free cost.
- Wins, losses and ties: a tie is |difference| <= 1e-6 x the all-free cost of the instance.
- Tests: two-sided paired Wilcoxon signed-rank tests on instance means, with ties set to zero and dropped (as
  in amendment (h)). Each output names its correction. The panel tests themselves stay in revision1.analysis.
- Set A was opened before the analysis plan: its rows carry seen_before_plan = True.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

from revision1.analysis import (PANEL, PANEL_FACTOR, PANEL_SETS, SEEN_BEFORE_PLAN, arm_of,  # noqa: E402
                                two_level_draws)
from revision1.guidance_tests import holm  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text  # noqa: E402
import figure_utils as fu  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
STATS = EVAL_DIR / "stats"
VIEWS = ("net", "provision", "payer", "societal")
TIE_REL = 1e-6
SET_A = "set_A_main"
# Rows of the Set A table of the main text; its rank columns use these rows
TABLE6 = ["all_free", "all_paid", "composite_score", "network_heuristic", "network_heuristic_H30",
          "network_heuristic_H1_sub10", "threshold_rule_paid", "threshold_rule_free", "G", "P", "T21a"]
SUBMITTED = {"G_published", "P_published"}
HORIZON_ROWS = ["all_paid", "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5",
                "network_heuristic_H30", "G", "P"]
HORIZON_FAMILY = ["all_paid", "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5",
                  "network_heuristic_H30"]   # fixed horizons compared with H = 10 (Bonferroni over these five)
SCALE_SETS = ["set_A_prime", "set_E_scale_N5000", "set_E_scale_N10000", "set_G_K10", "set_G_K15", "set_G_K20",
              "small_exact"]
CASE = "163f9d"
EXACT_DIR = EVAL_DIR / "exact"


# ---------------------------------------------------------------- loading

def problems(set_name):
    """Problem objects of a set by instance ID (RUN/problem_sets/bench first, as evaluate_sets.load_set)."""
    from rl.evaluation import ProblemSet
    for folder in (SETS_DIR / "bench", SETS_DIR):
        path = folder / f"{set_name}.pkl"
        if path.exists():
            return {p.problem_id: p for p in ProblemSet.load(path)}
    raise SystemExit(f"problem set {set_name} not found under {SETS_DIR}")


def load(set_name, labels=None, block="test", complete=True):
    """Episode rows with the four views, the breakthrough count and the all-free-action flag, plus the checks
    of the rows: max |illness / C_illness - nearest integer|, the smallest breakthrough count, and max
    |subsidy outlay - c_V x free doses| relative to the outlay."""
    df = fu.load_parts(set_name, labels=labels, block=block, complete=complete)
    probs = problems(set_name)
    c_i = df["instance"].map({k: float(p.C_illness) for k, p in probs.items()})
    events = df["illness_cost"] / c_i
    df["infection_events"] = events.round()
    df["breakthroughs"] = df["infection_events"] - df["total_infections"]
    df["payer_cost"] = df["illness_cost"] + df["free_vax_cost"]
    df["societal_cost"] = df["illness_cost"] + df["c_v"] * (df["vax_free"] + df["vax_paid"])
    df["provision_charge"] = df["c_v"] * df["vax_paid"]
    df["all_free_actions"] = df["actions"].str.replace(";", "").str.fullmatch("1+").fillna(False).astype(float)
    outlay_dev = (df["free_vax_cost"] - df["c_v"] * df["vax_free"]).abs() / df["free_vax_cost"].abs().clip(lower=1.0)
    checks = dict(rows=int(len(df)), max_event_rounding=float((events - events.round()).abs().max()),
                  min_breakthroughs=int(df["breakthroughs"].min()), max_outlay_rel_dev=float(outlay_dev.max()))
    return df, checks


VIEW_COL = {"net": "net_cost", "provision": "provision_cost", "payer": "payer_cost", "societal": "societal_cost"}


def table(df, col, episodes=None):
    """Instance x label mean of `col`, over the given episodes (default: all)."""
    d = df if episodes is None else df[df["episode"].isin(episodes)]
    return d.pivot_table(index="instance", columns="label", values=col, aggfunc="mean")


def seed_no(label):
    return int(label.rsplit("_s", 1)[1])


def units(labels):
    """Report rows of a block: each fixed label, each arm (seeds grouped by analysis.arm_of) and the ten-seed
    arms G10 (G + GN) and P10 (P + PN). Perturbation and shadow labels (with '__') are not rows."""
    base = [lab for lab in labels if "__" not in lab]
    seeded = [lab for lab in base if re.search(r"_s\d+$", lab)]
    out = {lab: [lab] for lab in base if lab not in seeded}
    for arm in sorted({arm_of(lab) for lab in seeded}):
        out[arm] = sorted((lab for lab in seeded if arm_of(lab) == arm), key=seed_no)
    for ten, a, b in (("G10", "G", "GN"), ("P10", "P", "PN")):
        if a in out and b in out:
            out[ten] = out[a] + out[b]
    return out


def unit_episodes(df, labs):
    """The episodes that every label of a row ran (the same for each of its labels)."""
    eps = {lab: tuple(sorted(df.loc[df["label"] == lab, "episode"].unique())) for lab in labs}
    assert len(set(eps.values())) == 1, f"labels {labs} ran different episodes"
    return list(next(iter(eps.values())))


# ---------------------------------------------------------------- comparisons

def counts(d, af):
    tie = np.abs(d) <= TIE_REL * np.abs(af)
    return int(((d < 0) & ~tie).sum()), int(((d > 0) & ~tie).sum()), int(tie.sum())


def wilcoxon_p(d, af):
    """Two-sided Wilcoxon p; ties (the tie rule) are set to zero and dropped, as in amendment (h). A seed mean of
    identical costs can differ from them in the last bit, so exact zeros alone would miss such ties."""
    dz = np.where(np.abs(d) <= TIE_REL * np.abs(af), 0.0, d)
    return float(stats.wilcoxon(dz, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(dz != 0) else 1.0


def compare(t, a_cols, b_cols, seed=0):
    """Policy A minus policy B on the instance x label table t (one view, one episode set): means, the
    two-level 95% interval, the share of the mean all-free cost, wins/losses/ties of A and the Wilcoxon p."""
    A, B, af = t[a_cols].to_numpy(), t[b_cols].to_numpy(), t["all_free"].to_numpy()
    assert not (np.isnan(A).any() or np.isnan(B).any()), f"missing instances in {a_cols} or {b_cols}"
    d = A.mean(1) - B.mean(1)
    bd, bs = two_level_draws(A, B, af, seed=seed)
    w, l, ties = counts(d, af)
    return dict(n_instances=len(d), n_seeds_a=A.shape[1], n_seeds_b=B.shape[1], mean_a=float(A.mean()),
                mean_b=float(B.mean()), mean_diff=float(d.mean()), ci_low=float(np.percentile(bd, 2.5)),
                ci_high=float(np.percentile(bd, 97.5)), share_af=float(d.mean() / af.mean()),
                share_af_low=float(np.percentile(bs, 2.5)), share_af_high=float(np.percentile(bs, 97.5)),
                median_diff=float(np.median(d)), wins=w, losses=l, ties=ties, p_wilcoxon=wilcoxon_p(d, af))


def write_csv(name, df):
    if not atomic_write_text(SUMMARY / name, df.to_csv(index=False)):
        raise SystemExit(f"could not write {name}")
    print(f"wrote {SUMMARY / name} ({len(df)} rows)")


def write_json(name, obj):
    if not atomic_write_text(SUMMARY / name, json.dumps(obj, indent=2, default=float)):
        raise SystemExit(f"could not write {name}")
    print(f"wrote {SUMMARY / name}")


def threshold_exists(df, probs):
    """Per instance: the threshold rules used the threshold (their two fallbacks took the same actions in every
    episode), and the threshold_exists flag stored in the problem metadata at generation time."""
    acts = df[df["label"].isin(["threshold_rule_paid", "threshold_rule_free"])].pivot_table(
        index=["instance", "episode"], columns="label", values="actions", aggfunc="first")
    same = (acts["threshold_rule_paid"] == acts["threshold_rule_free"]).groupby("instance").all()
    meta = pd.Series({k: bool(p.metadata["threshold_exists"]) for k, p in probs.items()})
    return same, meta.reindex(same.index)


# ---------------------------------------------------------------- setA

COMPONENTS = ["illness_cost", "free_vax_cost", "paid_vax_revenue", "provision_charge", "total_infections",
              "breakthroughs", "infection_events", "vax_free", "vax_paid", "free_frac", "switches",
              "peak_infected", "final_vaccinated", "final_infected", "episode_length", "all_free_actions"]


def cmd_setA(_):
    labels = [lab for lab in sorted(p.name for p in (EVAL_DIR / "sets" / SET_A / "test").iterdir() if p.is_dir())
              if "__" not in lab]
    df, checks = load(SET_A, labels=labels)
    probs = problems(SET_A)
    rows = units(labels)
    eps_all = sorted(df["episode"].unique())
    tabs = {}

    def tab(col, eps):
        key = (col, tuple(eps))
        if key not in tabs:
            tabs[key] = table(df, col, eps)
        return tabs[key]

    pol, gaps, seeds = [], [], []
    for name, labs in rows.items():
        eps = unit_episodes(df, labs)
        kind = "submitted" if name in SUBMITTED else ("arm" if re.search(r"_s\d+$", labs[0]) else "fixed")
        rec = dict(row=name, kind=kind, n_seeds=len(labs) if kind == "arm" else 0, labels=";".join(labs),
                   n_instances=int(df.loc[df["label"].isin(labs), "instance"].nunique()), n_episodes=len(eps),
                   episodes=f"{eps[0]}-{eps[-1]}", in_panel=name in PANEL, in_table6=name in TABLE6)
        for v in VIEWS:
            rec[f"mean_{v}"] = float(tab(VIEW_COL[v], eps)[labs].mean(1).mean())
        for c in COMPONENTS:
            rec[c] = float(tab(c, eps)[labs].mean(1).mean())
        rec["breakthrough_share"] = rec["breakthroughs"] / rec["infection_events"]
        if kind == "arm":
            sm = tab("net_cost", eps)[labs].mean(0)
            rec.update(seed_min_net=float(sm.min()), seed_max_net=float(sm.max()))
            for lab in labs if name not in ("G10", "P10") else []:   # their seeds are listed under G, GN, P, PN
                s = dict(row=name, label=lab, n_episodes=len(eps))
                for v in VIEWS:
                    s[f"mean_{v}"] = float(tab(VIEW_COL[v], eps)[lab].mean())
                for c in COMPONENTS:
                    s[c] = float(tab(c, eps)[lab].mean())
                d = (tab("net_cost", eps)[lab] - tab("net_cost", eps)["all_free"]).to_numpy()
                w, l, ties = counts(d, tab("net_cost", eps)["all_free"].to_numpy())
                s.update(net_wins_af=w, net_losses_af=l, net_ties_af=ties)
                seeds.append(s)
        pol.append(rec)
        if name == "all_free":
            continue
        for v in VIEWS:
            t = tab(VIEW_COL[v], eps)
            r = compare(t, labs, ["all_free"])
            r["p_panel17"] = np.nan
            if name in ("G", "P"):   # the panel's own convention (analysis.paired_tests): raw differences, x17
                d = (t[labs].mean(1) - t["all_free"]).to_numpy()
                r["p_panel17"] = min(1.0, PANEL_FACTOR * float(stats.wilcoxon(d, zero_method="wilcox").pvalue))
            gaps.append(dict(row=name, kind=kind, view=v, n_episodes=len(eps), **r))
    pol, gaps = pd.DataFrame(pol), pd.DataFrame(gaps)
    for v in VIEWS:
        for col, members in ((f"rank_panel_{v}", PANEL), (f"rank_table6_{v}", TABLE6)):
            sel = pol["row"].isin(members)
            assert sel.sum() == len(members), f"rows missing for {col}"
            pol.loc[sel, col] = pol.loc[sel, f"mean_{v}"].rank(method="min")
    for frame in (pol, gaps):
        frame.insert(0, "seen_before_plan", True)
    seeds = pd.DataFrame(seeds)
    seeds.insert(0, "seen_before_plan", True)
    same, meta = threshold_exists(df, probs)
    dep_same = bool((tab("net_cost", eps_all)["deployable_const"] == tab("net_cost", eps_all)["all_free"]).all())
    summary = dict(
        set=SET_A, block="test", seen_before_plan=True, n_instances=len(probs), episodes=f"{eps_all[0]}-{eps_all[-1]}",
        row_checks=checks, deployable_const_equals_all_free_on_every_instance=dep_same,
        threshold_share=dict(rule_based=float(same.mean()), n_exists=int(same.sum()), metadata=float(meta.mean()),
                             agree=int((same == meta).sum())),
        rank_sets=dict(panel=PANEL, table6=TABLE6, method="min (ties share the better rank)"),
        notes=["Set A test rows are data seen before the analysis plan.",
               "p_panel17 (G and P against all-free): the panel's Wilcoxon on raw differences times 17, in every "
               "view; in the net and provision views it equals the stats and panel-ext results. p_wilcoxon applies "
               "the tie rule first.",
               "Arms with episodes 0-4 are compared with all-free on episodes 0-4.",
               "P100 has one seed label here (P100_s5); amendment (i) pairs it with P_s1-P_s4."])
    write_csv("setA_policies.csv", pol)
    write_csv("setA_gaps_af.csv", gaps)
    write_csv("setA_seeds.csv", seeds)
    write_json("setA_summary.json", summary)
    show = pol[pol["row"].isin(TABLE6)].set_index("row").loc[TABLE6]
    print(show[["mean_net", "mean_provision", "mean_payer", "mean_societal", "breakthroughs", "free_frac",
                "rank_table6_net", "rank_panel_net"]].round(3).to_string())
    print(json.dumps({k: summary[k] for k in ("row_checks", "threshold_share",
                                              "deployable_const_equals_all_free_on_every_instance")}, indent=1))


# ---------------------------------------------------------------- threshold-subset

def cmd_threshold_subset(_):
    labels = ["threshold_rule_paid", "threshold_rule_free", "network_heuristic", "all_free"] + \
             [f"G_s{k}" for k in range(1, 6)]
    df, checks = load(SET_A, labels=labels)
    same, meta = threshold_exists(df, problems(SET_A))
    gs = [f"G_s{k}" for k in range(1, 6)]
    comparators = {"G": gs, "network_heuristic": ["network_heuristic"], "all_free": ["all_free"]}
    # Nine distinct tests per view: both rules on all 100 instances (6); where the threshold exists the two
    # rules take the same actions, so one row (3). Bonferroni and Holm over these nine, per view.
    plan = [("all", rule, c) for rule in ("threshold_rule_paid", "threshold_rule_free") for c in comparators] + \
           [("threshold_exists", "threshold_rule_paid", c) for c in comparators]
    panel = pd.read_csv(STATS / f"{SET_A}_test_vs_G.csv").set_index("other")
    out = {}
    for view in ("net", "provision"):
        t = table(df, VIEW_COL[view])
        res = []
        for subset, rule, c in plan:
            tt = t if subset == "all" else t.loc[same[same].index]
            r = compare(tt, [rule], comparators[c])
            r.update(subset=subset, rule=rule if subset == "all" else "threshold_rule (either fallback)", comparator=c)
            if subset == "all" and c == "G" and view == "net":
                r["panel_p_bonferroni17_G_vs_rule"] = float(panel.loc[rule, "p_bonferroni"])
            res.append(r)
        for r, ph in zip(res, holm([r["p_wilcoxon"] for r in res])):
            r.update(p_bonferroni=min(1.0, len(res) * r["p_wilcoxon"]), p_holm=float(ph))
        out[view] = res
    result = dict(
        set=SET_A, block="test", seen_before_plan=True, row_checks=checks,
        threshold_exists=dict(n_instances=int(len(same)), n_rule_based=int(same.sum()), share=float(same.mean()),
                              n_metadata=int(meta.sum()), agree=int((same == meta).sum()),
                              rule="the two fallbacks took the same actions in every episode"),
        family=("The threshold rule (rule minus comparator) against the guided agent (mean over G_s1-G_s5), "
                "the H = 10 heuristic and all-free; on all instances for both fallbacks, and on the instances "
                "where the threshold exists (both fallbacks coincide there). Two-sided paired Wilcoxon tests on "
                "instance means, Bonferroni and Holm over these nine tests in each view. Defined after Set A was "
                "opened; descriptive, not a family of the analysis plan."),
        results=out)
    write_json("threshold_subset.json", result)
    for view, res in out.items():
        print(view)
        print(pd.DataFrame(res)[["subset", "rule", "comparator", "n_instances", "mean_a", "mean_b", "mean_diff",
                                 "ci_low", "ci_high", "wins", "losses", "ties", "p_wilcoxon", "p_bonferroni"]]
              .round(4).to_string(index=False))


# ---------------------------------------------------------------- per-set

def cmd_per_set(_):
    """Both learners against the H = 10 heuristic, all-free and each other on every panel set, in the net and
    provision views: the panel tests (Bonferroni x17, Holm) of 'analysis stats' and 'analysis panel-ext',
    joined with the two-level intervals of panel-ext."""
    rows = []
    for s in PANEL_SETS:
        ext = pd.read_csv(STATS / f"{s}_panelext.csv")
        tl = ext[ext["part"] == "two_level"].set_index(["view", "arm", "other"])
        for ref in ("G", "P"):
            net = pd.read_csv(STATS / f"{s}_test_vs_{ref}.csv").assign(view="net")
            prov = ext[(ext["part"] == "panel_provision") & (ext["arm"] == ref)].rename(columns={"mean_arm": "mean_ref"})
            for view, frame in (("net", net), ("provision", prov)):
                for o in ("network_heuristic", "all_free", "P" if ref == "G" else "G"):
                    r = frame.set_index("other").loc[o]
                    two = tl.loc[(view, ref, o)]
                    sig = r["p_bonferroni"] < 0.05
                    rows.append(dict(
                        set=s, seen_before_plan=(s, "test") in SEEN_BEFORE_PLAN, view=view, arm=ref, other=o,
                        n_instances=int(r["n_instances"]), mean_arm=r["mean_ref"], mean_other=r["mean_other"],
                        mean_diff=r["mean_diff"], two_level_low=two["ci_low"], two_level_high=two["ci_high"],
                        share_af=two["share_af"], share_af_low=two["share_af_low"], share_af_high=two["share_af_high"],
                        win_rate=r["win_rate"], rank_biserial=r["rank_biserial"], p_wilcoxon=r["p_wilcoxon"],
                        p_bonferroni17=r["p_bonferroni"], p_holm17=r["p_holm"],
                        result=("cheaper" if r["rank_biserial"] < 0 else "costlier") if sig else "not significant",
                        two_level_excludes_zero=bool(two["ci_high"] < 0 or two["ci_low"] > 0)))
    out = pd.DataFrame(rows)
    write_csv("learner_tests_by_set.csv", out)
    print(out[(out["arm"] == "G") & (out["other"] != "P")][["set", "view", "other", "mean_diff", "two_level_low",
                                                            "two_level_high", "p_bonferroni17", "result"]]
          .round(4).to_string(index=False))


# ---------------------------------------------------------------- breakthrough-check (S3-9)

def case_rows():
    from revision1 import case_eval as ce
    cal = ce.calibration_for(ce.load_calibration(CASE))
    files = sorted((ce.CASE_DIR / CASE / "test").glob("*/ep*.csv"))
    df = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("label", "episode", "illness_cost", "total_infections",
                                                            "breakthroughs") or c.startswith("v_to_i_"),
                                dtype={"label": str}) for f in files], ignore_index=True)
    return df, float(cal.C_illness), len(files)


def cmd_breakthrough_check(_):
    df, c_i, n_files = case_rows()
    events = df["illness_cost"] / c_i
    rule = events.round() - df["total_infections"]
    recorder = df[[c for c in df.columns if c.startswith("v_to_i_")]].sum(1)
    case = dict(case=CASE, block="test", C_illness=c_i, files=n_files, rows=int(len(df)),
                labels=int(df["label"].nunique()), max_event_rounding=float((events - events.round()).abs().max()),
                mismatches_rule_vs_recorder=int((rule != recorder).sum()),
                mismatches_rule_vs_breakthroughs_column=int((rule != df["breakthroughs"]).sum()),
                total_breakthroughs=int(recorder.sum()), passed=bool((rule == recorder).all()
                                                                     and (rule == df["breakthroughs"]).all()))
    print(json.dumps(case, indent=1))
    rows, block_checks = [], []
    for s in PANEL_SETS + SCALE_SETS:
        base = EVAL_DIR / "sets" / s
        for block in sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("ep")):
            d, chk = load(s, block=block, complete=False)
            block_checks.append(dict(set=s, block=block, **chk))
            seen = (s, block) in SEEN_BEFORE_PLAN
            inst = d.groupby(["label", "instance"])[["total_infections", "breakthroughs", "infection_events"]].mean()
            per = inst.groupby("label").mean()
            per["n_instances"] = inst.groupby("label").size()
            per["n_episodes"] = d.groupby("label")["episode"].nunique()
            for lab, r in per.iterrows():
                rows.append(dict(set=s, block=block, seen_before_plan=seen, row=lab, kind="label", **r.to_dict()))
            for name, labs in units(list(per.index)).items():
                if len(labs) > 1 or re.search(r"_s\d+$", labs[0]):
                    m = per.loc[labs].mean()
                    rows.append(dict(set=s, block=block, seen_before_plan=seen, row=name, kind="arm",
                                     total_infections=m["total_infections"], breakthroughs=m["breakthroughs"],
                                     infection_events=m["infection_events"],
                                     n_instances=int(per.loc[labs, "n_instances"].min()),
                                     n_episodes=int(per.loc[labs, "n_episodes"].min())))
            print(f"{s}/{block}: {chk}")
    out = pd.DataFrame(rows).rename(columns={"total_infections": "new_infections"})
    out["breakthrough_share"] = out["breakthroughs"] / out["infection_events"]
    bc = pd.DataFrame(block_checks)
    result = dict(
        rule="breakthroughs = round(illness_cost / C_illness) - total_infections",
        case_check=case,
        benchmark_checks=dict(blocks=len(bc), rows=int(bc["rows"].sum()),
                              max_event_rounding=float(bc["max_event_rounding"].max()),
                              min_breakthroughs=int(bc["min_breakthroughs"].min()),
                              max_outlay_rel_dev=float(bc["max_outlay_rel_dev"].max()), per_block=block_checks),
        notes=["The case recorder counts V -> I events directly; on the benchmark sets only the integrality of "
               "illness_cost / C_illness and nonnegative counts are checked.",
               "Variant blocks (test__sirv, test__btv, test__cap05, test__cap10) use the base-class cost "
               "accounting (revision1.variants), so the same rule applies.",
               "Selection and gate blocks (ep*) are not counted."])
    write_json("breakthrough_check.json", result)
    write_csv("breakthroughs_by_set.csv", out)


# ---------------------------------------------------------------- exact

def cmd_exact(_):
    opt = {json.loads(f.read_text())["instance"]: json.loads(f.read_text())["expected_optimal_cost"]
           for f in EXACT_DIR.glob("small_*.json")}
    fixed = {json.loads(f.read_text())["instance"]: json.loads(f.read_text())["expected_cost"]
             for f in EXACT_DIR.glob("fixed_small_*.json")}
    df, checks = load("small_exact")
    ids = sorted(df["instance"].unique())
    assert sorted(opt) == ids, "exact solutions and simulated instances differ"
    have_fixed = sorted(fixed) == ids
    o = np.array([opt[i] for i in ids])
    g = df.groupby(["label", "instance"])["net_cost"]
    mean, var, n_ep = g.mean().unstack("instance")[ids], g.var(ddof=1).unstack("instance")[ids], g.count().unstack("instance")[ids]
    se2 = var / n_ep                                    # squared Monte Carlo SE of each instance mean
    acts = df.groupby(["label", "instance"])["actions"].agg(lambda a: set(";".join(a).split(";")))
    rows = []
    rowdefs = list(units(list(mean.index)).items())
    rowdefs += [(lab, [lab]) for lab in mean.index if re.search(r"_s\d+$", lab)]   # each learner seed alone
    for name, labs in rowdefs:
        m = mean.loc[labs].to_numpy().mean(0)           # per instance, mean over seeds
        se_i = np.sqrt(se2.loc[labs].to_numpy().sum(0)) / len(labs)
        gap = m - o
        kind = "seed" if re.search(r"_s\d+$", name) else ("arm" if re.search(r"_s\d+$", labs[0]) else "fixed")
        rec = dict(row=name, kind=kind, n_seeds=len(labs) if kind != "fixed" else 0, n_instances=len(ids), n_episodes=int(n_ep.loc[labs].to_numpy().min()), mean_sim=float(m.mean()),
                   mean_opt=float(o.mean()), gap=float(gap.mean()), gap_mc_se=float(np.sqrt((se_i ** 2).sum()) / len(ids)),
                   gap_share_of_opt=float(gap.mean() / o.mean()),
                   n_within_2se=int((np.abs(gap) <= 2 * se_i).sum()))
        if len(labs) > 1:
            sg = mean.loc[labs].to_numpy().mean(1) - o.mean()
            rec.update(seed_gap_min=float(sg.min()), seed_gap_max=float(sg.max()))
        if have_fixed and len(labs) == 1:
            const = [acts.loc[(labs[0], i)] for i in ids]
            if all(len(c) == 1 for c in const):          # the same vector in every epoch of every episode
                ex = np.array([fixed[i][next(iter(c))] for i, c in zip(ids, const)])
                z = (m - ex) / np.sqrt(se2.loc[labs[0]].to_numpy())
                rec.update(constant_vector=True, exact_cost=float(ex.mean()), exact_gap=float((ex - o).mean()),
                           sim_minus_exact=float((m - ex).mean()),
                           sim_minus_exact_se=float(np.sqrt(se2.loc[labs[0]].to_numpy().sum()) / len(ids)),
                           n_abs_z_above_2=int((np.abs(z) > 2).sum()), chi2_p=float(stats.chi2.sf((z ** 2).sum(), len(ids))))
        if name == "exact_optimal":
            z = gap / se_i
            rec.update(n_abs_z_above_2=int((np.abs(z) > 2).sum()), chi2_p=float(stats.chi2.sf((z ** 2).sum(), len(ids))))
        rows.append(rec)
    if have_fixed:
        best = np.array([min(fixed[i].values()) for i in ids])
        assert np.all(o <= best + 1e-9 * np.maximum(1, np.abs(best))), "the optimum exceeds a constant vector"
        rows.append(dict(row="best_constant_exact", kind="exact", n_seeds=0, n_instances=len(ids), mean_opt=float(o.mean()),
                         exact_cost=float(best.mean()), exact_gap=float((best - o).mean()),
                         gap_share_of_opt=float((best - o).mean() / o.mean()), constant_vector=True))
    out = pd.DataFrame(rows)
    ex = out.set_index("row").loc["exact_optimal"]
    summary = dict(
        set="small_exact", n_instances=len(ids), episodes=int(ex["n_episodes"]), row_checks=checks,
        fixed_vector_pass=have_fixed,
        simulator_check=dict(sim_minus_exact=float(ex["gap"]), mc_se=float(ex["gap_mc_se"]),
                             within_one_se=bool(abs(ex["gap"]) <= ex["gap_mc_se"]),
                             n_abs_z_above_2=int(ex["n_abs_z_above_2"]), chi2_p=float(ex["chi2_p"])),
        notes=["gap = simulated mean cost minus the exact expected optimum (planner's net cost), averaged over the "
               "20 instances; gap_mc_se is the Monte Carlo SE from the episode variance.",
               "Rows with constant_vector = True took one action vector in every epoch of every episode of each "
               "instance; exact_cost is that vector's exact expected cost (exact_small --fixed), so exact_gap has "
               "no Monte Carlo error, and sim_minus_exact checks the simulator against the exact chain.",
               "gap_share_of_opt divides by the mean optimum, which is small; prefer the absolute gap.",
               "The instances (N = 10, three groups) lie outside the training range of the learners."])
    write_csv("exact_gaps.csv", out)
    write_json("exact_summary.json", summary)
    print(out[["row", "mean_sim", "gap", "gap_mc_se", "n_within_2se", "exact_gap", "sim_minus_exact",
               "sim_minus_exact_se", "n_abs_z_above_2"]].round(3).to_string(index=False))
    print(json.dumps(summary["simulator_check"], indent=1))


# ---------------------------------------------------------------- const

def cmd_const(_):
    dep = json.loads((EVAL_DIR / "deployable_const.json").read_text(encoding="utf-8"))
    oracle = json.loads((EVAL_DIR / "oracle_choice.json").read_text(encoding="utf-8"))
    gs, ps = [f"G_s{k}" for k in range(1, 6)], [f"P_s{k}" for k in range(1, 6)]
    gn, pn = [f"GN_s{k}" for k in range(1, 6)], [f"PN_s{k}" for k in range(1, 6)]
    fixed = ["threshold_rule_paid", "threshold_rule_free", "all_free", "network_heuristic", "network_heuristic_H30"]
    df, checks = load(SET_A, labels=["oracle_const", "deployable_const"] + fixed + gs + ps + gn + pn)
    sel, _ = load(SET_A, labels=sorted({f"const_{b}" for b in oracle.values()}), block="ep100")
    sel_cost = sel.groupby(["label", "instance"])["net_cost"].mean()
    sel_mean = float(np.mean([sel_cost[(f"const_{b}", i)] for i, b in oracle.items()]))
    others = {"G": gs, "P": ps, "G10": gs + gn, "P10": ps + pn, **{f: [f] for f in fixed}}
    rows = []
    for view in ("net", "provision"):
        t = table(df, VIEW_COL[view])
        for vec in ("oracle_const", "deployable_const"):
            for name, cols in others.items():
                if vec == "deployable_const" and name == "all_free":
                    continue
                rows.append(dict(seen_before_plan=True, view=view, vector=vec, other=name, **compare(t, [vec], cols)))
    out = pd.DataFrame(rows)
    t = table(df, "net_cost")
    acts = df[df["label"].isin(["deployable_const", "all_free"])].pivot_table(
        index=["instance", "episode"], columns="label", values="actions", aggfunc="first")
    choice = pd.Series(oracle).value_counts()
    summary = dict(
        set=SET_A, block="test", seen_before_plan=True, row_checks=checks,
        deployable=dict(dep, equals_all_free_cost=bool((t["deployable_const"] == t["all_free"]).all()),
                        equals_all_free_actions=bool((acts["deployable_const"] == acts["all_free"]).all())),
        oracle=dict(n_instances=len(oracle), n_distinct_vectors=int(len(choice)),
                    share_all_free=float(choice.get("11111", 0) / len(oracle)),
                    share_all_paid=float(choice.get("00000", 0) / len(oracle)),
                    choices=choice.to_dict(), selection_mean_net=sel_mean,
                    test_mean_net=float(t["oracle_const"].mean()),
                    selection="the cheapest of the 32 constant vectors on episodes 100-104 of each instance"),
        notes=["Descriptive: the oracle needs the true instance and 160 selection episodes; Wilcoxon p is "
               "unadjusted.", "Set A test rows are data seen before the analysis plan."])
    write_csv("const_vectors.csv", out)
    write_json("const_summary.json", summary)
    print(out[["view", "vector", "other", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "wins", "losses",
               "ties", "p_wilcoxon"]].round(3).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("deployable", "oracle")}, indent=1, default=str))


# ---------------------------------------------------------------- horizon

def cmd_horizon(_):
    rows, myopic = [], {}
    for s in PANEL_SETS:
        labels = ["all_free", "network_heuristic"] + [r for r in HORIZON_ROWS if r not in ("G", "P")] + \
                 [f"{a}_s{k}" for a in ("G", "P") for k in range(1, 6)]
        df, _ = load(s, labels=labels)
        free = df.groupby("label")["free_frac"].mean()
        for view in ("net", "provision"):
            t = table(df, VIEW_COL[view])
            res = []
            for r in HORIZON_ROWS:
                cols = [f"{r}_s{k}" for k in range(1, 6)] if r in ("G", "P") else [r]
                c = compare(t, cols, ["network_heuristic"])
                h10 = t["network_heuristic"].to_numpy()
                c.update(share_h10=c["mean_diff"] / float(h10.mean()),
                         share_h10_low=c["ci_low"] / float(h10.mean()), share_h10_high=c["ci_high"] / float(h10.mean()),
                         cheaper_than_h10=c["wins"] / c["n_instances"],
                         free_frac=float(free[cols].mean()))
                res.append(dict(set=s, seen_before_plan=(s, "test") in SEEN_BEFORE_PLAN, view=view, row=r, **c))
            fam = [x for x in res if x["row"] in HORIZON_FAMILY]
            for x, ph in zip(fam, holm([x["p_wilcoxon"] for x in fam])):
                x.update(p_bonferroni5=min(1.0, len(fam) * x["p_wilcoxon"]), p_holm5=float(ph))
            res.append(dict(set=s, seen_before_plan=(s, "test") in SEEN_BEFORE_PLAN, view=view,
                            row="network_heuristic", n_instances=len(t), mean_a=float(t["network_heuristic"].mean()),
                            free_frac=float(free["network_heuristic"])))
            rows += res
            if s == SET_A:
                m = next(x for x in res if x["row"] == "network_heuristic_H1_sub10")
                myopic[view] = dict(myopic_minus_h10=m["mean_diff"], ci=[m["ci_low"], m["ci_high"]],
                                    share_of_h10_mean=m["share_h10"], mean_myopic=m["mean_a"], mean_h10=m["mean_b"],
                                    h10_cheaper=m["losses"], myopic_cheaper=m["wins"], ties=m["ties"],
                                    share_h10_cheaper=m["losses"] / m["n_instances"], n_instances=m["n_instances"],
                                    p_wilcoxon=m["p_wilcoxon"], p_bonferroni5=m["p_bonferroni5"])
    out = pd.DataFrame(rows)
    out["share_h10_note"] = "difference over the mean H = 10 cost; the interval scales the cost interval by that mean"
    write_csv("horizon_setA.csv", out[out["set"] == SET_A])
    write_csv("horizon_sets.csv", out)
    write_json("myopic_vs_H10.json", dict(
        set=SET_A, block="test", seen_before_plan=True, episodes="0-9", results=myopic,
        notes=["myopic rule = network heuristic with H = 1 and ten Euler sub-steps (network_heuristic_H1_sub10)",
               "interval: bootstrap over instances (10,000 draws); ties: |difference| <= 1e-6 x the all-free cost",
               "p_bonferroni5: over the five fixed horizons compared with H = 10 on Set A in the same view "
               "(all-paid, myopic rule, H = 2, H = 5, H = 30); descriptive, not a family of the analysis plan"]))
    print(out[(out["view"] == "net") & (out["row"] != "network_heuristic")][
        ["set", "row", "mean_a", "mean_diff", "ci_low", "ci_high", "share_h10", "cheaper_than_h10", "free_frac"]]
        .round(3).to_string(index=False))
    print(json.dumps(myopic, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("setA", "threshold-subset", "per-set", "breakthrough-check", "exact", "const", "horizon"):
        sub.add_parser(name)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    {"setA": cmd_setA, "threshold-subset": cmd_threshold_subset, "per-set": cmd_per_set,
     "breakthrough-check": cmd_breakthrough_check, "exact": cmd_exact, "const": cmd_const,
     "horizon": cmd_horizon}[args.cmd](args)


if __name__ == "__main__":
    main()
