"""
Data for the guidance exhibits of the revision.

    python -B -m revision1.guidance_export pattern      # run from code/; about a minute
    python -B -m revision1.guidance_export intervals    # about a minute

pattern writes eval/summary/pattern.csv: for each of the 704 instances of the first test set (U8), the
    teacher quality TQ = (H10 - all-free) / all-free on the gate episodes 200-209 and the paired gain
    x = (arm - P10) / all-free of the trained guided agents (G10) and of the no-teacher control (PRIOR150), in
    both views; and eval/summary/pattern_rho.csv: the within-set Spearman correlation of x and TQ per set, and
    its average weighted by the instances per set, for both agents and views (the corner labels of the figure).
intervals writes eval/summary/srule4_ci.json: the two-level 95% interval of the mean of
    x = (G10 - H10) / all-free on the instances where the H = 10 heuristic beat all-free on the gate episodes
    (S-rule4: the teacher against the trained guided agents), per view, relative numbers only;
    and eval/summary/design_intervals.csv: on Set A (episodes 0-4; data seen before the analysis plan), the
    seven teacher-use designs, the six guidance settings and pure PPO at 100k steps, each against the guided
    agent at 100k steps (G100): the paired mean difference with its two-level 95% interval, as cost and as a
    share of the mean all-free cost, and the seed means (rows 'seed').

Implementation choices (one per line):
- pattern and S-rule4 read U8 with revision1.guidance_tests.Data, so the files are checked as in families GF and S-rule.
- From the cutoff of guidance_tests (2026-12-16 23:59) its late-seed rule applies as in guidance_tests.main.
- TQ: guidance_tests.gate_tq; arm values: the mean over the seeds of the instance means over the test episodes.
- Spearman: guidance_tests.spearman (mid-ranks); the average is guidance_tests.rho_bar (weights: instances per set).
- S-rule4 interval: guidance_tests.two_level over the G10 seeds, then the T+ instances within each set; 10,000
  draws from default_rng(0); the statistic is the mean of x over the drawn instances (S-rule.json mean_x).
- S-rule4 reports no mean of all-free or of the H = 10 heuristic on T+.
- Design intervals: revision1.descriptive.versus (seeds of each arm resampled separately, then the 100 instances).
- A two-seed setting gives a degenerate seed level in the bootstrap: those intervals are marked descriptive.
- Not at matched steps: imitation only (DAG) trains to 60k steps; P100 mixes checkpoints chosen at or below
  61,440 steps with one 100k-capped seed (amendment_tests.P100).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.amendment_tests import P100  # noqa: E402
from revision1.descriptive import VIEWS as COLS, arm_matrix, table, versus  # noqa: E402
from revision1.guidance_tests import (AF, CUTOFF, DESIGNS, G10, G100, GATE, H, P10, PRIOR150, U8, Data,  # noqa: E402
                                      Refused, gate_tq, groups_of, plain, rho_bar, run_root_source, seeds,
                                      spearman, take, tie_counts, two_level)
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
VIEWS = ("net", "prov")
SETTINGS = ["LAM03", "LAM3", "ANN30", "ANN80", "TEMP05", "TEMP2"]   # wave 3: the six guidance settings
WHAT = {"PRIOR": "no teacher: fixed prior P(free) = 0.336", "NOISY": "teacher with 30% label errors",
        "KLc": "constant KL weight 0.3", "KICK": "kickstarting: cross-entropy to the teacher's actions, same decaying weight",
        "BCT": "behaviour cloning on teacher trajectories for 40k steps, then PPO",
        "DAG": "imitation only (DAgger-style), 60k steps", "SHAPE": "potential-based reward shaping, no KL",
        "LAM03": "initial KL weight 0.3", "LAM3": "initial KL weight 3", "ANN30": "KL weight reaches 0 at 30k steps",
        "ANN80": "KL weight reaches 0 at 80k steps", "TEMP05": "teacher temperature 0.5", "TEMP2": "teacher temperature 2",
        "P100": "pure PPO, checkpoints chosen on V with the 100k cap"}
STEPS_NOTE = {"DAG": "not at matched steps: trained to 60k steps",
              "P100": "not at matched steps: P_s1-P_s4 chosen at or below 61,440 steps; P100_s5 chosen with the 100k cap"}
SEEN = "Set A, episodes 0-4: data seen before the analysis plan"


def u8_data(sets, labels):
    """guidance_tests.Data on U8 with the test labels and the gate block of H10 and all-free."""
    d = Data(run_root_source(), CUTOFF if datetime.now() >= CUTOFF else None)
    d.need(sets, labels)
    d.need(sets, [AF, H], GATE)
    d.check()
    return d


def use_all(d, arms):
    use = {name: d.use(labels, U8) for name, labels in arms.items()}
    short = [name for name, u in use.items() if u is None]
    if short or not d.done(AF, U8) or not d.done(H, U8, GATE) or not d.done(AF, U8, GATE):
        raise Refused(f"Refused: too few complete files at the cutoff ({short}); nothing was written.")
    return use


def write_csv(df, name):
    if not atomic_write_text(SUMMARY / name, df.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {SUMMARY / name}")
    print(f"wrote {SUMMARY / name}")


# ---------------------------------------------------------------- pattern

def pattern():
    d = u8_data(U8, G10 + P10 + PRIOR150 + [AF])
    use = use_all(d, {"G10": G10, "P10": P10, "PRIOR150": PRIOR150})
    sid = d.set_ids(U8)
    out = pd.DataFrame({"set": [U8[j] for j in sid], "instance": [i for s in U8 for i in d.instances(s)]})
    rho = []
    for v in VIEWS:
        af, tq = d.col(U8, AF, v), gate_tq(d, U8, v)
        p = d.mat(U8, use["P10"], v).mean(1)
        out[f"tq_{v}"] = tq
        for agent, arm in (("guided", "G10"), ("control", "PRIOR150")):
            x = (d.mat(U8, use[arm], v).mean(1) - p) / af
            out[f"x_{agent}_{v}"] = x
            for j, g in enumerate(groups_of(sid)):
                rho.append(dict(agent=agent, arm=arm, view=v, set=U8[j], n=len(g), rho=float(spearman(x[g], tq[g]))))
            rho.append(dict(agent=agent, arm=arm, view=v, set="all (weighted by instances per set)", n=len(x),
                            rho=float(rho_bar([(x[g], tq[g]) for g in groups_of(sid)]))))
    out["t_plus_net"], out["t_plus_prov"] = out["tq_net"] < 0, out["tq_prov"] < 0
    write_csv(out, "pattern.csv")
    write_csv(pd.DataFrame(rho), "pattern_rho.csv")
    print(f"{len(out)} instances; seeds: {', '.join(f'{k} {len(v)}' for k, v in use.items())}")


# ---------------------------------------------------------------- intervals

def srule4():
    d = u8_data(U8, G10 + [AF, H])
    use = use_all(d, {"G10": G10})
    sid = d.set_ids(U8)
    views = {}
    for v in VIEWS:
        tplus = gate_tq(d, U8, v) < 0
        A = d.mat(U8, use["G10"], v)[tplus]
        h, af, groups = d.col(U8, H, v)[tplus], d.col(U8, AF, v)[tplus], groups_of(sid[tplus])
        a = A.mean(1)
        x = (a - h) / af
        w, l, t = tie_counts(a, h, af)
        bs = two_level(np.random.default_rng(0), [A], groups,
                       lambda means, draws: take((means[0] - h[:, None]) / af[:, None], draws).mean(0))
        views[v] = dict(n_t_plus=int(tplus.sum()), wins=w, losses=l, ties=t, mean_x=x.mean(),
                        median_x=float(np.median(x)), ci_mean_x=np.percentile(bs, [2.5, 97.5]).tolist(),
                        per_set_n_t_plus={U8[j]: int((sid[tplus] == j).sum()) for j in np.unique(sid[tplus])})
    res = dict(test="S-rule4 (secondary family S-rule, Holm m = 4; its p-values are in eval/guidance/S-rule.json)",
               what="the H = 10 heuristic (the teacher) against the trained guided agents (G10, 10 seeds) on the first "
                    "test set, on T+: the instances where the H = 10 heuristic beat all-free on the gate episodes",
               x="(G10 - network_heuristic) / all_free per instance; wins: G10 cheaper; mean_x > 0: the teacher cheaper",
               interval="two-level bootstrap: the G10 seeds, then the T+ instances within each set; 10,000 draws from "
                        "default_rng(0); 2.5 and 97.5 percentiles of the mean of x",
               guard="relative numbers only; no mean of all-free or of the H = 10 heuristic on T+",
               seeds=use["G10"], views=views, created=datetime.now().isoformat(timespec="seconds"))
    out = SUMMARY / "srule4_ci.json"
    if not atomic_write_text(out, json.dumps(plain(res), indent=1)):
        raise SystemExit(f"could not write {out}")
    print(f"wrote {out}")
    for v, r in views.items():
        print(f"  S-rule4 ({v}): n {r['n_t_plus']}, W/L/T {r['wins']}/{r['losses']}/{r['ties']}, mean x "
              f"{100 * r['mean_x']:.1f}% [{100 * r['ci_mean_x'][0]:.1f}%, {100 * r['ci_mean_x'][1]:.1f}%]")


def designs():
    arms = {**{x: ("design", seeds(x, 3)) for x in DESIGNS}, **{x: ("setting", seeds(x, 2)) for x in SETTINGS},
            "P100": ("pure PPO", P100)}
    labels = G100 + [lab for _, labs in arms.values() for lab in labs] + ["all_free"]
    tab, _ = table("set_A_main", labels, episodes=range(5))
    rows = []
    for arm, (group, labs) in arms.items():
        for v in VIEWS:
            c = COLS[v]
            af = tab["all_free"][c].to_numpy()
            r = versus(arm_matrix(tab, labs, c), arm_matrix(tab, G100, c), af)
            note = "descriptive: two seeds give a degenerate seed level" if len(labs) == 2 else ""
            base = dict(group=group, arm=arm, what=WHAT[arm], view=v, n_instances=r["n"], reference="G100",
                        steps_note=STEPS_NOTE.get(arm, ""), data=SEEN)
            rows.append(dict(base, row="arm", label=arm, n_seeds=len(labs), mean_diff=r["mean_diff"],
                             rel_diff=r["rel_diff"], ci_abs_lo=r["ci_abs"][0], ci_abs_hi=r["ci_abs"][1],
                             ci_rel_lo=r["ci_rel"][0], ci_rel_hi=r["ci_rel"][1], wins=r["wins"], losses=r["losses"],
                             ties=r["ties"], interval_note=note))
            g100 = r["mean_B"]
            for lab, m in zip(labs, r["seed_means_A"]):
                rows.append(dict(base, row="seed", label=lab, n_seeds=1, mean_diff=m - g100,
                                 rel_diff=(m - g100) / r["mean_AF"]))
    df = pd.DataFrame(rows)
    write_csv(df, "design_intervals.csv")
    show = df[(df["row"] == "arm") & (df["view"] == "net")]
    for _, r in show.iterrows():
        print(f"  {r['arm']:7s} {100 * r['rel_diff']:6.2f}% [{100 * r['ci_rel_lo']:6.2f}%, {100 * r['ci_rel_hi']:6.2f}%]")


def intervals():
    srule4()
    designs()


def main():
    ap = argparse.ArgumentParser(description="Data for the guidance exhibits (C14, C17)")
    ap.add_argument("command", choices=["pattern", "intervals"])
    args = ap.parse_args()
    try:
        pattern() if args.command == "pattern" else intervals()
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
