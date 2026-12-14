"""
Descriptive overview of the first test set and the descriptive-only items. The overview is the committed form of the scratch script
overview_u8.py of 2026-12-07.

    python -B -m revision1.descriptive overview     # run from code/; about 2 minutes
    python -B -m revision1.descriptive items        # about a minute

overview writes eval/summary/descriptive_u8.csv: on each set of the first test set (U8: A', B-stable,
    B-borderline, B-unstable, C, D, E at N = 1000, F; 704 instances), the mean cost of six fixed policies and six
    training arms in both views, the mean ratio to all-free, the share of instances below all-free and the free
    share; then eight pairwise comparisons (mean difference, mean ratio to all-free, wins/losses and the decided
    share). Rows with set 'all' pool the eight sets with equal weight per instance.
items writes eval/summary/descriptive_items.json:
    (1) the twelve policies and arms of the overview, and the check that the deployable vector is all-free;
    (2) the trained guided agents (G10) against the composite score on the instances where the H = 10
        heuristic beat all-free on the gate episodes (T+), per view, relative numbers only;
    (3) the guided agent (G100) and potential shaping (SHAPE) against pure PPO (P100) at 100k steps, Set A;
    (4) the pure-PPO settings PENT05, PLR3 and PEP4 on Set A;
    (5) the 10-seed rows of Set A (G10 and P10 against all-free).
    Every Set A item is data seen before the analysis plan. All items are descriptive (no test family).

Implementation choices (one per line):
- Part files are read with figures.figure_utils.load_parts (pilot runs refused); views: net cost and provision view.
- Instance value of a label: mean over its episodes; arm value: mean over its seeds of the instance values.
- Every label of a comparison must have the same episodes and episode seeds per instance (paired), else refused.
- Ratio to all-free per instance: (arm - all_free) / all_free; 'below all-free': ratio < -1e-6 (overview_u8.py).
- Wins/losses/ties: tie when |diff| <= 1e-6 x all-free of the instance.
- Pooled rows: means weighted by the instances per set; the decided share pools wins and losses over the sets.
- T+ in view v: gate-block (episodes 200-209) mean of network_heuristic below all_free's (guidance_tests.gate_tq).
- Item (2) reports no mean of all-free or of the H = 10 heuristic on T+. The guided agents
  against the deployable vector on T+ is not computed: the deployable vector is all-free on every instance, so it
  would be an all-free subset result.
- Set A items use episodes 0-4 when one arm has 5 episodes (the 100k-step arms and the pure-PPO settings);
  P100 = P_s1-P_s4 (chosen checkpoints at or below 100,352 steps) and P100_s5 (amendment_tests.P100).
- Intervals: two-level bootstrap (guidance_tests.two_level: the seeds of each arm, then the instances), 10,000
  draws from default_rng(0); relative numbers are shares of the mean all-free cost (trust_tests.boot_stat).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figures.figure_utils import load_parts  # noqa: E402
from revision1.amendment_tests import P100  # noqa: E402
from revision1.guidance_tests import (G10, G100, GATE, GATE_EPISODES, GATE_OFFSET, GH, P10, PRIOR150, SH150, U8,  # noqa: E402
                                      Refused, plain, seeds, sign_p, tie_counts, two_level, wilson)
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402
from revision1.trust_tests import boot_stat  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
SET_A = "set_A_main"
AF, H10, H30 = "all_free", "network_heuristic", "network_heuristic_H30"
FIXED = [H10, H30, AF, "all_paid", "composite_score", "deployable_const"]
TRAINED = {"G10": G10, "P10": P10, "GH": GH, "SH150": SH150, "PRIOR150": PRIOR150, "PENT05": seeds("PENT05", 3)}
ARMS = {**TRAINED, **{p: [p] for p in FIXED}}
PAIRS = [("G10", "P10"), ("G10", H10), ("G10", H30), ("P10", H10), ("P10", H30), (H30, H10), ("GH", H30), ("SH150", "P10")]
VIEWS = {"net": "net_cost", "prov": "provision_cost"}
TIE_REL = 1e-6
SEEN = "Set A: data seen before the analysis plan"


def table(set_name, labels, block="test", episodes=None):
    """Instance means of each label (net, prov, free), checked for pairing. Returns {label: DataFrame}, ids."""
    df = load_parts(set_name, labels, block)
    if episodes is not None:
        df = df[df["episode"].isin(episodes)]
    key = df.groupby("label")[["instance", "episode", "episode_seed"]].apply(
        lambda g: tuple(map(tuple, g.sort_values(["instance", "episode"]).to_numpy())))
    if key.nunique() != 1:
        raise Refused(f"Refused: {set_name}/{block}: the labels do not share their episodes and seeds: "
                      f"{sorted(key.index[key != key.iloc[0]])[:5]}")
    ids = list(dict.fromkeys(df["instance"]))   # problem-set order (load_parts sorts by it)
    m = df.groupby(["label", "instance"])[["net_cost", "provision_cost", "free_frac"]].mean()
    return {lab: m.loc[lab].reindex(ids) for lab in labels}, ids


def arm_matrix(tab, labels, col):
    return np.column_stack([tab[lab][col].to_numpy() for lab in labels])


def versus(A, B, af):
    """Arm A against arm B (instances x seeds; a fixed policy is one column) with a two-level interval."""
    a, b = A.mean(1), B.mean(1)
    w, l, t = tie_counts(a, b, af)
    bs = two_level(np.random.default_rng(0), [A, B], [np.arange(len(af))], boot_stat(af, False))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return dict(n=len(af), seeds=[A.shape[1], B.shape[1]], mean_A=a.mean(), mean_B=b.mean(), mean_AF=af.mean(),
                mean_diff=(a - b).mean(), rel_diff=(a - b).mean() / af.mean(), mean_x=((a - b) / af).mean(),
                wins=w, losses=l, ties=t, p_sign=sign_p(w, l), ci_abs=[lo[0], hi[0]], ci_rel=[lo[1], hi[1]],
                seed_means_A=A.mean(0), seed_means_B=B.mean(0))


# ---------------------------------------------------------------- overview

def overview():
    rows = []
    labels = [lab for labs in ARMS.values() for lab in labs]
    for s in U8:
        tab, ids = table(s, labels)
        n = len(ids)
        val = {arm: {v: arm_matrix(tab, labs, c).mean(1) for v, c in VIEWS.items()} for arm, labs in ARMS.items()}
        free = {arm: arm_matrix(tab, labs, "free_frac").mean(1) for arm, labs in ARMS.items()}
        for arm in ARMS:
            for v in VIEWS:
                af, x = val[AF][v], val[arm][v]
                rel = (x - af) / af
                rows.append(dict(set=s, arm=arm, view=v, n=n, mean_cost=x.mean(), mean_rel_vs_AF=rel.mean(),
                                 beats_AF=(rel < -TIE_REL).mean(), free_frac=free[arm].mean(), wins=None, losses=None))
        for a, b in PAIRS:
            for v in VIEWS:
                af, dd = val[AF][v], val[a][v] - val[b][v]
                w, l, _ = tie_counts(val[a][v], val[b][v], af)
                rows.append(dict(set=s, arm=f"{a}-{b}", view=v, n=n, mean_cost=dd.mean(), mean_rel_vs_AF=(dd / af).mean(),
                                 beats_AF=w / max(w + l, 1), free_frac=None, wins=w, losses=l))
        print(f"{s}: {n} instances")
    out = pd.DataFrame(rows)
    pooled = []
    for (arm, v), g in out.groupby(["arm", "view"], sort=False):
        pair = g["wins"].notna().all()
        w, l = (int(g["wins"].sum()), int(g["losses"].sum())) if pair else (None, None)
        pooled.append(dict(set="all", arm=arm, view=v, n=int(g["n"].sum()),
                           mean_cost=np.average(g["mean_cost"], weights=g["n"]),
                           mean_rel_vs_AF=np.average(g["mean_rel_vs_AF"], weights=g["n"]),
                           beats_AF=w / max(w + l, 1) if pair else np.average(g["beats_AF"], weights=g["n"]),
                           free_frac=None if pair else np.average(g["free_frac"], weights=g["n"]), wins=w, losses=l))
    out = pd.concat([out, pd.DataFrame(pooled)], ignore_index=True)
    out.insert(3, "row", np.where(out["wins"].notna(), "pair (A-B)", "policy or arm"))
    path = SUMMARY / "descriptive_u8.csv"
    if not atomic_write_text(path, out.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")
    show = out[(out["set"] == "all") & (out["row"] == "policy or arm")].pivot(index="arm", columns="view", values="mean_rel_vs_AF")
    print((100 * show).round(2).to_string())


# ---------------------------------------------------------------- items

def item_twelve():
    dep = json.loads((EVAL_DIR / "deployable_const.json").read_text(encoding="utf-8"))
    same = {}
    for s in U8 + [SET_A]:
        df = load_parts(s, [AF, "deployable_const"])
        a, d = (df[df["label"] == lab].set_index(["instance", "episode"]).sort_index() for lab in (AF, "deployable_const"))
        assert (a["episode_seed"] == d["episode_seed"]).all()
        same[s] = dict(max_abs_diff_net=float((a["total_cost"] - d["total_cost"]).abs().max()),
                       identical_actions=bool((a["actions"] == d["actions"]).all()))
    return dict(fixed_policies=FIXED, training_arms={k: v for k, v in TRAINED.items()}, n=len(FIXED) + len(TRAINED),
                deployable_vector=dict(bits=dep["bits"], chosen_on_V_among=dep["n_vectors"],
                                       equals_all_free=dep["bits"] == "11111" and all(
                                           x["max_abs_diff_net"] == 0 and x["identical_actions"] for x in same.values()),
                                       per_set=same))


def item_composite_tplus():
    parts = {v: [] for v in VIEWS}    # per view: (set, G10, composite, all-free) on T+
    for s in U8:
        tab, ids = table(s, G10 + ["composite_score", AF])
        gate, _ = table(s, [H10, AF], GATE, range(GATE_OFFSET, GATE_OFFSET + GATE_EPISODES))
        for v, c in VIEWS.items():
            tplus = (gate[H10][c] < gate[AF][c]).reindex(ids).to_numpy()
            parts[v].append((s, arm_matrix(tab, G10, c).mean(1)[tplus], tab["composite_score"][c].to_numpy()[tplus],
                             tab[AF][c].to_numpy()[tplus]))
    out = {}
    for v, rows in parts.items():
        per = {}
        for s, g, comp, af in rows:
            ws, ls, ts = tie_counts(g, comp, af)
            per[s] = dict(n_t_plus=len(g), wins=ws, losses=ls, ties=ts)
        g, comp, af = (np.concatenate(z) for z in list(zip(*rows))[1:])
        w, l, t = tie_counts(g, comp, af)
        x = (g - comp) / af
        out[v] = dict(n_t_plus=len(g), wins=w, losses=l, ties=t, s=w / len(g), s_d=w / (w + l) if w + l else None,
                      wilson_s_d=wilson(w, w + l), p_sign=sign_p(w, l), mean_x=x.mean(), median_x=float(np.median(x)),
                      per_set=per)
    return dict(what="trained guided agents (G10, 10 seeds) against the composite score on T+ of the first test set",
                rule="T+ in view v: gate-block (episodes 200-209) mean of network_heuristic < that of all_free in view v",
                x="(G10 - composite) / all_free per instance; wins: G10 cheaper",
                guard="relative numbers only; no mean of all-free or of the H = 10 heuristic on T+. "
                      "The guided agents against the deployable vector on T+ is not computed: the deployable "
                      "vector is all-free on every instance (item 1).",
                views=out)


def set_a(labels, episodes):
    return table(SET_A, labels, episodes=episodes)[0]


def item_100k():
    shape = seeds("SHAPE", 3)
    tab = set_a(G100 + shape + P100 + [AF], range(5))
    out = {}
    for name, labs in (("G100 vs P100", G100), ("SHAPE vs P100", shape)):
        out[name] = {v: versus(arm_matrix(tab, labs, c), arm_matrix(tab, P100, c), tab[AF][c].to_numpy())
                     for v, c in VIEWS.items()}
    return dict(data=SEEN + "; episodes 0-4", labels=dict(G100=G100, SHAPE=shape, P100=P100),
                note="P100 is not at matched steps: P_s1-P_s4 are their checkpoints chosen on V (at or below 100,352 "
                     "steps) and P100_s5 is P_s5's checkpoint chosen on V with the 100k cap", comparisons=out)


def item_pure_settings():
    arms = {"PENT05": seeds("PENT05", 3), "PLR3": ["PLR3_s1"], "PEP4": ["PEP4_s1"]}
    tab = set_a([lab for labs in arms.values() for lab in labs] + [AF], range(5))
    out = {}
    for arm, labs in arms.items():
        out[arm] = dict(seeds=labs, free_share=arm_matrix(tab, labs, "free_frac").mean(),
                        **{v: versus(arm_matrix(tab, labs, c), tab[AF][c].to_numpy()[:, None], tab[AF][c].to_numpy())
                           for v, c in VIEWS.items()})
    return dict(data=SEEN + "; episodes 0-4", against="all_free", arms=out,
                note="PLR3 and PEP4 have one seed each: their intervals resample the instances only")


def item_ten_seed():
    tab = set_a(G10 + P10 + [AF], range(10))
    out = {}
    for arm, labs in (("G10", G10), ("P10", P10)):
        out[arm] = dict(seeds=labs, free_share=arm_matrix(tab, labs, "free_frac").mean(),
                        **{v: versus(arm_matrix(tab, labs, c), tab[AF][c].to_numpy()[:, None], tab[AF][c].to_numpy())
                           for v, c in VIEWS.items()})
    out["G10 vs P10"] = {v: versus(arm_matrix(tab, G10, c), arm_matrix(tab, P10, c), tab[AF][c].to_numpy())
                         for v, c in VIEWS.items()}
    return dict(data=SEEN + "; episodes 0-9; the five original seeds of each arm were also seen before the plan",
                against="all_free", arms=out)


def items():
    res = dict(status="descriptive only; no test family", items={
        "twelve_policies_and_arms": item_twelve(),
        "guided_vs_composite_on_t_plus": item_composite_tplus(),
        "at_100k_steps_vs_pure_ppo": item_100k(),
        "pure_ppo_settings_set_A": item_pure_settings(),
        "ten_seed_rows_set_A": item_ten_seed()},
        not_computed={"the six guidance settings against the guided agent at 100k steps":
                          "in design_intervals.csv (revision1.guidance_export intervals)",
                      "the guided agents against the deployable vector on T+": "not computed (see item 2)"},
        created=datetime.now().isoformat(timespec="seconds"))
    path = SUMMARY / "descriptive_items.json"
    if not atomic_write_text(path, json.dumps(plain(res), indent=1)):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")
    it = res["items"]
    print(f"twelve: n = {it['twelve_policies_and_arms']['n']}; deployable = all-free: "
          f"{it['twelve_policies_and_arms']['deployable_vector']['equals_all_free']}")
    for v, x in it["guided_vs_composite_on_t_plus"]["views"].items():
        print(f"G10 vs composite on T+ ({v}): n {x['n_t_plus']}, W/L/T {x['wins']}/{x['losses']}/{x['ties']}")


def main():
    ap = argparse.ArgumentParser(description="Descriptive overview of the first test set and descriptive items (C15)")
    ap.add_argument("command", choices=["overview", "items"])
    args = ap.parse_args()
    try:
        overview() if args.command == "overview" else items()
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
