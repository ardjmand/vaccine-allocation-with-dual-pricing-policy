"""
Learning-curve data on the validation set V for the revision.

    python -B -m revision1.curves_r1          # run from code/; about a minute
    python -B -m revision1.curves_r1 mw       # C5 seed-level tests -> curve_tests.json; seconds (see mw)

Reads, for every training run except the runs of the short pilot that chose the pull weight (PIL*, not read):
eval/val/ppo_<run>/step_*.csv (each saved checkpoint on V: 30 instances x 2 paired episodes), the V
references eval/val/_reference/<policy>.csv, train/logs/ppo_<run>/training_*.jsonl and
eval/selection/ppo_<run>.json. Writes to eval/summary:

- curves_per_run.csv: run, arm, step, the V cost under the planner's net cost and under the provision view,
  the free share on V, the training-log values at the same step and 'selected' (the checkpoint chosen on V).
- curves_arm.csv: per arm and step, the number of seeds and the median, quartiles, minimum and maximum over
  the seeds of the V costs and the free share, and the median of the training-log values.
- curves_reference.csv: the V cost of all-free, all-paid, the composite score and the network heuristic
  with H = 10 and H = 30, in both views.
- curve_steps.json: per run, the first checkpoint whose V cost is below that of all-free and that of the
  H = 10 heuristic, in both views; per arm, the range over the seeds and the first step at which the arm's
  median is below each reference; the chosen checkpoints; the checks of the jsonl logs; the labels.

Implementation choices (one per line):
- V cost of a checkpoint: mean over the 60 V episodes (= mean over the instances of the 2-episode means).
- Provision view: net cost + c_V x paid doses, c_V = Problem.C_free_vax of the V instance.
- 'Below': the first checkpoint strictly below the reference's V mean (the rule of guidance_tests.fam_speed L1);
  never below: None.
- An arm is the run name without its seed suffix (analysis.arm_of): G and GN, P and PN stay separate arms.
- The arm median over seeds is taken at each exact step; the 150k runs share the 15 checkpoint steps.
- Training-log values: the jsonl row with timesteps equal to the checkpoint step (the last one if repeated):
  mean_reward (mean episode return of the last 100 finished training episodes, the sum of the rewards
  -cost / N), entropy (mean over the update's minibatches of the mean per-group Bernoulli entropy, nats,
  at most ln 2 = 0.693), guidance_weight and kl_coef (absent in the pure-PPO logs: empty), and
  mean_free_group_frac (free share of the training designations).
- Labels: the original seeds G_s1-5 and P_s1-5 are data seen before the analysis plan; TGI10x is exploratory.
"""

import hashlib
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figures.figure_utils import load_parts  # noqa: E402
from revision1.analysis import VAL_DIR, arm_of, val_c_v  # noqa: E402
from revision1.evaluate_sets import EPISODES  # noqa: E402
from revision1.guidance_tests import AF_V_MEAN, CURVE_STEPS, exact_mw, plain  # noqa: E402
from revision1.settings import EVAL_DIR, TRAIN_DIR, atomic_write_text  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
SELECTION_DIR = EVAL_DIR / "selection"
REFERENCES = {"all_free": "all_free", "all_paid": "all_paid", "composite_score": "composite_score",
              "network_heuristic": "network_heuristic", "network_heuristic_H30": "network_heuristic_H30"}
TARGETS = ("all_free", "network_heuristic")          # steps to these V costs
LOG_KEYS = ["mean_reward", "entropy", "guidance_weight", "kl_coef", "mean_free_group_frac"]
SEEN_BEFORE_PLAN = ("G", "P")                         # the original seeds
EXPLORATORY = ("TGI10x",)
VIEWS = {"net": "v_cost_net", "prov": "v_cost_prov"}


def pilot(name):
    return name.removeprefix("ppo_").startswith("PIL")


def v_costs(df, c_v):
    """Mean net cost, provision cost and free share of each step (or of the whole reference file)."""
    assert df["instance"].map(c_v).notna().all(), "instance outside V"
    df = df.assign(prov=df["total_cost"] + df["instance"].map(c_v) * df["vax_paid"])
    return df


def run_curve(run, c_v):
    files = sorted((VAL_DIR / run).glob("step_*.csv"))
    df = v_costs(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), c_v)
    n = df.groupby("step").size()
    assert (n == 60).all() and (df.groupby("step")["instance"].nunique() == 30).all(), f"{run}: V incomplete"
    g = df.groupby("step").agg(v_cost_net=("total_cost", "mean"), v_cost_prov=("prov", "mean"),
                               v_free_share=("free_frac", "mean")).reset_index()
    g.insert(0, "arm", arm_of(run))
    g.insert(0, "run", run.removeprefix("ppo_"))
    return g


def log_values(run, steps):
    """Training-log values at the checkpoint steps, and the checks of the jsonl files."""
    files = sorted((TRAIN_DIR / "logs" / run).glob("training_*.jsonl"))
    rows = [json.loads(x) for f in files for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    ts = [r["timesteps"] for r in rows]
    repeated = sorted({t for t in ts if ts.count(t) > 1})
    last = {r["timesteps"]: r for r in rows}     # the last row of a repeated step
    vals = pd.DataFrame([{k: last[s].get(k) if s in last else None for k in LOG_KEYS} for s in steps], dtype=float)
    check = dict(jsonl_files=len(files), rows=len(rows), repeated_timesteps=repeated,
                 checkpoint_steps_without_log_row=[int(s) for s in steps if s not in last])
    return vals, check


def first_below(steps, costs, ref):
    below = np.flatnonzero(np.asarray(costs) < ref)
    return int(steps[below[0]]) if len(below) else None


def summarize(vals):
    """[min, max] over seeds (None if a seed never gets below)."""
    vals = list(vals)
    if any(v is None for v in vals):
        return dict(range=None, never=sum(v is None for v in vals), values=vals)
    return dict(range=[min(vals), max(vals)], never=0, values=vals)


def main():
    c_v = val_c_v()
    refs = {}
    for name, f in REFERENCES.items():
        df = v_costs(pd.read_csv(VAL_DIR / "_reference" / f"{f}.csv"), c_v)
        assert len(df) == 60 and df["instance"].nunique() == 30, name
        refs[name] = dict(net=df["total_cost"].mean(), prov=df["prov"].mean(), free_share=df["free_frac"].mean())
    assert abs(refs["all_free"]["net"] - AF_V_MEAN) < 5e-4, refs["all_free"]["net"]

    runs = sorted(p.name for p in VAL_DIR.iterdir() if p.is_dir() and not p.name.startswith("_") and not pilot(p.name))
    per_run, checks, steps_out, selected = [], {}, {}, {}
    for run in runs:
        g = run_curve(run, c_v)
        vals, checks[g["run"][0]] = log_values(run, g["step"].tolist())
        g = pd.concat([g, vals.add_prefix("train_")], axis=1)
        sel_file = SELECTION_DIR / f"{run}.json"
        sel = json.loads(sel_file.read_text(encoding="utf-8")) if sel_file.exists() else None
        view = "prov" if sel and sel.get("view") == "provision" else "net"
        best = int(g.loc[g[VIEWS[view]].idxmin(), "step"])
        if sel:
            assert sel["selected_step"] == best, (run, sel["selected_step"], best)
            selected[g["run"][0]] = dict(step=sel["selected_step"], v_cost=sel["selected_cost"], view=view,
                                        final_step=sel["final_step"], final_v_cost=sel["final_cost"])
        g["selected"] = g["step"] == (sel["selected_step"] if sel else -1)
        arm = g["arm"][0]
        g["seen_before_plan"] = arm in SEEN_BEFORE_PLAN
        g["exploratory"] = arm in EXPLORATORY
        per_run.append(g)
        st = g["step"].to_numpy()
        steps_out[g["run"][0]] = {f"{t}_{v}": first_below(st, g[col], refs[t][v]) for t in TARGETS for v, col in VIEWS.items()}
    per_run = pd.concat(per_run, ignore_index=True)

    def q(p):
        return lambda x: x.quantile(p)
    agg = {}
    for col in ["v_cost_net", "v_cost_prov", "v_free_share"]:
        agg.update({f"{col}_median": (col, "median"), f"{col}_q25": (col, q(0.25)), f"{col}_q75": (col, q(0.75)),
                    f"{col}_min": (col, "min"), f"{col}_max": (col, "max")})
    agg.update({f"train_{k}_median": (f"train_{k}", "median") for k in LOG_KEYS})
    arms = per_run.groupby(["arm", "step"]).agg(n_seeds=("run", "nunique"), **agg).reset_index()
    flags = per_run.groupby("arm")[["seen_before_plan", "exploratory"]].first().reset_index()
    arms = arms.merge(flags, on="arm")

    arm_steps = {}
    for arm, a in arms.groupby("arm"):
        members = sorted(per_run.loc[per_run["arm"] == arm, "run"].unique(), key=lambda r: int(r.rsplit("_s", 1)[1]))
        full = a[a["n_seeds"] == len(members)]
        out = dict(runs=members, seen_before_plan=arm in SEEN_BEFORE_PLAN, exploratory=arm in EXPLORATORY,
                   checkpoint_steps=sorted(int(s) for s in a["step"]),
                   steps_with_all_seeds=len(full))
        for t in TARGETS:
            for v, col in VIEWS.items():
                key = f"{t}_{v}"
                out[key] = dict(seeds=summarize(steps_out[r][key] for r in members),
                                median_first_below=first_below(full["step"].to_numpy(), full[f"{col}_median"], refs[t][v]))
        sel = [selected[r]["step"] for r in members if r in selected]
        out["selected_steps"] = [min(sel), max(sel)] if sel else None
        arm_steps[arm] = out

    ref_df = pd.DataFrame([dict(policy=k, v_cost_net=v["net"], v_cost_prov=v["prov"], v_free_share=v["free_share"])
                           for k, v in refs.items()])
    res = dict(
        what="steps to the V cost of all-free and of the H = 10 heuristic, per run and per arm; chosen checkpoints",
        rule="first checkpoint whose mean V cost (30 instances x 2 episodes) is strictly below the reference's V mean; "
             "None if never (guidance_tests.fam_speed L1)",
        references={k: v for k, v in refs.items() if k in TARGETS},
        labels=dict(seen_before_plan=f"arms {list(SEEN_BEFORE_PLAN)}: the original seeds, data seen before the analysis plan",
                    exploratory=f"arms {list(EXPLORATORY)}: exploratory",
                    excluded="the pilot runs (PIL*) are not read"),
        per_run=steps_out, per_arm=arm_steps, selected=selected,
        jsonl_checks=dict(resumed_runs_named_in_plan={r: checks[r] for r in ("GN_s2", "PEP4_s1")},
                          runs_with_repeated_timesteps=sorted(r for r, c in checks.items() if c["repeated_timesteps"]),
                          runs_with_more_than_one_file=sorted(r for r, c in checks.items() if c["jsonl_files"] > 1),
                          runs_with_checkpoint_steps_without_log_row=sorted(
                              r for r, c in checks.items() if c["checkpoint_steps_without_log_row"])),
        n_runs=len(runs), created=datetime.now().isoformat(timespec="seconds"))

    for name, df in (("curves_per_run.csv", per_run), ("curves_arm.csv", arms), ("curves_reference.csv", ref_df)):
        if not atomic_write_text(SUMMARY / name, df.to_csv(index=False, lineterminator="\n")):
            raise SystemExit(f"could not write {SUMMARY / name}")
        print(f"wrote {SUMMARY / name}")
    out = SUMMARY / "curve_steps.json"
    if not atomic_write_text(out, json.dumps(plain(res), indent=1)):
        raise SystemExit(f"could not write {out}")
    print(f"wrote {out}: {len(runs)} runs (pilot runs not read)")
    for arm in ("GN", "PN", "SH150", "TGI30", "G", "P"):
        a = arm_steps.get(arm)
        if a:
            print(f"  {arm:6s} to all-free (net) {a['all_free_net']['seeds']['range']}, to H10 (net) "
                  f"{a['network_heuristic_net']['seeds']['range']} (never {a['network_heuristic_net']['seeds']['never']}); "
                  f"median below H10 at {a['network_heuristic_net']['median_first_below']}; selected {a['selected_steps']}")


# ---------------------------------------------------------------- mw: seed-level exact Mann-Whitney tests

MW_ARMS = {"G": [f"G_s{i}" for i in range(1, 6)], "P": [f"P_s{i}" for i in range(1, 6)]}
MW_SET = "set_A_main"
MW_SPEC = "the analysis plan, Section 12.8"
MW_LABEL = "data seen before the analysis plan"


def u_by_pairs(a, b):
    """Second route to the exact p: for every split of the pooled values, U of the first group counted pair by
    pair (a tie counts 1/2); the same two-sided rule. Returns p, the observed U of a and the number of splits."""
    x = np.concatenate([a, b])
    U = []
    for idx in itertools.combinations(range(len(x)), len(a)):
        rest = np.setdiff1d(np.arange(len(x)), idx)
        xa, xb = x[list(idx)][:, None], x[rest][None, :]
        U.append(float(((xa > xb) + 0.5 * (xa == xb)).sum()))
    U = np.array(U)
    u = U[0]                                    # the first split, (0, ..., n_a - 1), is a itself
    return float(min(1.0, 2 * min((U >= u).mean(), (U <= u).mean()))), u, len(U)


def mw_test(values, show):
    """Exact two-sided Mann-Whitney test of G against P on per-seed values (np.inf: never; it ranks last)."""
    seeds = MW_ARMS["G"] + MW_ARMS["P"]
    a, b = (np.array([values[s] for s in MW_ARMS[k]], dtype=float) for k in ("G", "P"))
    na, nb = len(a), len(b)
    p, sign, ranks = exact_mw(a, b)
    p_pairs, u, n_splits = u_by_pairs(a, b)
    assert abs(p - p_pairs) < 1e-12 and abs(ranks[:na].sum() - na * (na + 1) / 2 - u) < 1e-9, (p, p_pairs, u)
    tied = len(np.unique(np.concatenate([a, b]))) < na + nb
    if tied:
        p_scipy = "not used: tied values (scipy's exact method assumes no ties); checked by the pair-by-pair enumeration"
    else:
        p_scipy = float(stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue)
        assert abs(p - p_scipy) < 1e-12, (p, p_scipy)
    return dict(values={s: show(values[s]) for s in seeds}, ranks=dict(zip(seeds, ranks)),
                median_G=show(np.median(a)), median_P=show(np.median(b)),
                rank_sum_G=ranks[:na].sum(), rank_sum_P=ranks[na:].sum(), U_G=u, U_P=na * nb - u,
                n_splits=n_splits, tied_values=tied, lower_ranks="G" if sign > 0 else ("P" if sign < 0 else "neither"),
                p=p, checks=dict(p_pair_by_pair_enumeration=p_pairs, p_scipy_exact=p_scipy))


def mw():
    """C5: two seed-level exact Mann-Whitney tests,
    G_s1-5 against P_s1-5, two-sided, no correction. Data seen before the analysis plan (Section 1(a)):
    reported beside the descriptive numbers, never as confirmatory. Writes eval/summary/curve_tests.json.

    (i) Share free: per seed, the free designations over all designations (group-epochs) in the Set A test
        episodes, from the part files (load_parts); the test jobs ran the checkpoint chosen on V. The mean of
        the per-episode shares (behavior_seeds.csv; instances and episodes weigh equally) is recomputed, must
        equal that file, and is given with its own p.
    (ii) Steps to all-free on V: per seed, the training steps of the first V checkpoint whose net cost is
        strictly below all-free's exact V mean (10,175.459), as in L1; a run that never gets there ranks last,
        and such runs share a mid-rank. Taken from curve_steps.json and recomputed from curves_per_run.csv.
    Test: guidance_tests.exact_mw (every split of the 10 values, mid-ranks, p = min(1, 2 x the smaller tail)),
    checked by u_by_pairs and, where no value is tied, by scipy's exact test.
    """
    seeds = MW_ARMS["G"] + MW_ARMS["P"]
    df = load_parts(MW_SET, seeds)
    keys = {lab: set(zip(g["instance"], g["episode"])) for lab, g in df.groupby("label")}
    first = keys[seeds[0]]
    assert all(k == first for k in keys.values()) and len(df) == len(seeds) * len(first), "labels differ"
    assert {e for _, e in first} == set(range(EPISODES[MW_SET])) and df["seen_before_plan"].all(), "not the test episodes"
    epochs = df["actions"].str.split(";")
    assert (epochs.map(len) == df["episode_length"]).all() and epochs.map(lambda t: all(len(x) == 5 for x in t)).all()
    df = df.assign(free=df["actions"].str.count("1"), designations=5 * df["episode_length"])
    assert ((df["free"] / df["designations"] - df["free_frac"]).abs() < 1e-9).all(), "designations and free_frac differ"
    tot = df.groupby("label")[["free", "designations"]].sum()
    share = (tot["free"] / tot["designations"]).to_dict()
    ep_mean = df.groupby(["label", "instance"])["free_frac"].mean().groupby("label").mean()
    beh = pd.read_csv(SUMMARY / "behavior_seeds.csv")
    beh = beh[beh["scope"] == MW_SET].set_index("label")["share_free"]
    assert (ep_mean - beh.reindex(ep_mean.index)).abs().max() < 1e-12, "behavior_seeds.csv differs from the part files"

    cs = json.loads((SUMMARY / "curve_steps.json").read_text(encoding="utf-8"))
    assert abs(cs["references"]["all_free"]["net"] - AF_V_MEAN) < 5e-4
    cpr = pd.read_csv(SUMMARY / "curves_per_run.csv")
    steps = {}
    for s in seeds:
        c = cpr[cpr["run"] == s].sort_values("step")
        assert c["step"].tolist() == CURVE_STEPS, s
        mine = first_below(c["step"].to_numpy(), c["v_cost_net"], AF_V_MEAN)
        assert mine == cs["per_run"][s]["all_free_net"], (s, mine, cs["per_run"][s]["all_free_net"])
        steps[s] = np.inf if mine is None else mine

    t_share = mw_test(share, float)
    t_ep = mw_test(ep_mean.to_dict(), float)
    t_share.update(
        definition="per seed: free designations over all designations (group-epochs), Set A test episodes "
                   f"0-{EPISODES[MW_SET] - 1}, 100 instances, checkpoint chosen on V",
        source=f"part files eval/sets/{MW_SET}/test/<seed>/*.csv (figures.figure_utils.load_parts)",
        episode_mean_check=dict(definition="mean over instances of the mean over episodes of the per-episode share",
                                source="eval/summary/behavior_seeds.csv (equal to the part files within 1e-12)",
                                values=t_ep["values"], same_ranks=t_ep["ranks"] == t_share["ranks"], p=t_ep["p"]))
    t_steps = mw_test(steps, lambda v: "never" if np.isinf(v) else int(v))
    t_steps.update(
        definition="per seed: training steps of the first V checkpoint whose mean V net cost (30 instances x 2 "
                   f"episodes) is strictly below all-free's exact V mean ({AF_V_MEAN}); never: ranks last, tied",
        source="eval/summary/curve_steps.json (per_run, all_free_net), recomputed from curves_per_run.csv",
        never=[s for s in seeds if np.isinf(steps[s])])
    script = Path(__file__)
    res = dict(
        what="seed-level exact Mann-Whitney tests, guided agents G_s1-5 against pure PPO P_s1-5; two-sided, "
             "no correction; reported beside the descriptive numbers, never as confirmatory",
        specification=MW_SPEC, data_label=MW_LABEL,
        data_label_reason="the analysis plan, Section 1(a): the Set A share free and the V curves were seen "
                          "before these tests were fixed",
        test="exact two-sided Mann-Whitney over all C(10,5) = 252 splits of the 10 seed values; mid-ranks for ties; "
             "p = min(1, 2 x the smaller tail) (guidance_tests.exact_mw, the test of S-speed L1)",
        selected_checkpoint_step={s: cs["selected"][s]["step"] for s in seeds},
        tests=dict(share_free=t_share, steps_to_all_free_on_V=t_steps),
        script=script.name, script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        created=datetime.now().isoformat(timespec="seconds"))
    out = SUMMARY / "curve_tests.json"
    if not atomic_write_text(out, json.dumps(plain(res), indent=1)):
        raise SystemExit(f"could not write {out}")
    print(f"wrote {out} ({MW_LABEL})")
    for k, t in res["tests"].items():
        print(f"  {k}: G {[t['values'][s] for s in MW_ARMS['G']]}, P {[t['values'][s] for s in MW_ARMS['P']]}; "
              f"U_G {t['U_G']:g}, exact two-sided p {t['p']:.4g} (lower ranks: {t['lower_ranks']})")


if __name__ == "__main__":
    if sys.argv[1:] == ["mw"]:
        mw()
    else:
        main()
