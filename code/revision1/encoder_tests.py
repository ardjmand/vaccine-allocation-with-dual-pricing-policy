"""
Value of the graph encoder on the main benchmark (Set A): encoders against graph convolution at matched
steps with the +-2% margin, and rewiring of the observed edges.
No simulation: the script reads the part files.

    python -B -m revision1.encoder_tests        # run from code/; about a minute

Comparisons (Set A, the five paired episodes 0-4 that every label has; net cost and its provision-view
twin; two-level bootstrap with 10,000 resamples, as revision1.robustness.compare):
- Encoders trained with guidance for 100k steps, each against the guided agent at the same step count
  (G100 = G100_s1-s5, checkpoint 100,352 of G_s1-s5, chosen on V with the 100k cap): the no-edge encoder
  (MLP_s1-s5), the no-edge encoder with node degree (MLPDEG_s1-s3) and graph attention (GAT_s1-s3). The
  arms have their own seeds, so each arm's seeds are resampled on their own, then the instances.
- Pure PPO with the no-edge encoder (PMLP_s1-s3) against pure PPO at the 100k cap (P_s1-s4 and P100_s5):
  amendment (i), recomputed as a check against RUN/eval/guidance/amend_i_PMLP.json (read only).
- Rewiring of the observed edges (the simulator keeps the true graph): each rewired label against its own
  unperturbed episodes 0-4, seeds paired: the guided agents G_s1-s5 at f = 0.1, 0.25, 0.5 and 1 for both
  rewiring types; pure PPO (P_s1-s5), the H = 10 network heuristic, graph attention and the degree encoder
  at f = 1.
- The +-2% rule: two variants count
  as tied only when the whole 95% interval of the paired difference, as a share of the reference mean
  cost, lies within +-2%. Descriptive; outside every family of the analysis plan.

Outputs (RUN/eval/summary/): encoder.csv, rewiring.csv and encoder_tests.json (metadata, data labels, the
amendment-(i) check and the branch of the Section 7.8 interpretation that the rule selects).
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revision1.robustness import (DATA_LABELS, EPISODES, N_BOOT, SET, VIEWS, check_pairing, compare, counts, load,
                                  matrix, pairing_reference, script_hash, seen)
from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text
from rl.evaluation import ProblemSet

MARGIN = 0.02
OUT = EVAL_DIR / "summary"
AMEND_I = EVAL_DIR / "guidance" / "amend_i_PMLP.json"
ARMS = {
    "G100": [f"G100_s{i}" for i in range(1, 6)],
    "MLP": [f"MLP_s{i}" for i in range(1, 6)],
    "MLPDEG": [f"MLPDEG_s{i}" for i in range(1, 4)],
    "GAT": [f"GAT_s{i}" for i in range(1, 4)],
    "PMLP": [f"PMLP_s{i}" for i in range(1, 4)],
    "P100": ["P_s1", "P_s2", "P_s3", "P_s4", "P100_s5"],
    "G": [f"G_s{i}" for i in range(1, 6)],
    "P": [f"P_s{i}" for i in range(1, 6)],
    "network_heuristic": ["network_heuristic"],
}
ENCODERS = [("MLP", "G100"), ("MLPDEG", "G100"), ("GAT", "G100"), ("PMLP", "P100")]
REWIRING = [("G", f) for f in ("0.1", "0.25", "0.5", "1.0")] + [(a, "1.0") for a in ("P", "network_heuristic", "GAT",
                                                                                   "MLPDEG")]
TYPES = {"rewire_deg": "degree-preserving", "rewire_rand": "random"}
BRANCHES = {
    "A": "the no-edge and degree encoders are tied with graph convolution, and full rewiring of both types is tied",
    "B": "the no-edge encoder is costlier beyond the margin, and full degree-preserving rewiring raises the cost "
         "(interval above 0)",
    "C": "the no-edge and degree encoders are costlier (intervals above 0), and full rewiring of both types is tied",
}


def margin_class(lo, hi):
    """Reading of a 95% interval of the relative difference under the +-2% rule."""
    if -MARGIN <= lo and hi <= MARGIN:
        return "tied"
    if lo > MARGIN:
        return "costlier beyond the margin"
    if hi < -MARGIN:
        return "cheaper beyond the margin"
    if lo > 0:
        return "costlier, not beyond the margin"
    if hi < 0:
        return "cheaper, not beyond the margin"
    return "undecided"  # the interval holds 0 and reaches past the margin


def summary(s, d, af):
    lower, higher, ties = counts(d, af)
    return dict(mean_variant=s["mean_a"], mean_reference=s["mean_b"], diff=s["diff"], diff_lo=s["diff_lo"],
                diff_hi=s["diff_hi"], pct=100 * s["rel"], pct_lo=100 * s["rel_lo"], pct_hi=100 * s["rel_hi"],
                inside_margin=bool(-MARGIN <= s["rel_lo"] and s["rel_hi"] <= MARGIN),
                margin_class=margin_class(s["rel_lo"], s["rel_hi"]), n_lower=lower, n_higher=higher, n_ties=ties)


def episode_costs(df, labs):
    """total_cost of every (seed, instance, episode), in that order."""
    return np.concatenate([df[df["label"] == lab].sort_values(["instance", "episode"])["total_cost"].to_numpy()
                           for lab in labs])


def branches(enc, rew, view):
    """The branches of the encoder comparison whose conditions hold in one view (a list)."""
    e = {r["variant"]: r for r in enc if r["view"] == view}
    w = {r["rewiring"]: r for r in rew if r["view"] == view and r["arm"] == "G" and r["f"] == 1.0}
    rew_tied = all(w[t]["margin_class"] == "tied" for t in TYPES.values())
    out = []
    if e["MLP"]["margin_class"] == "tied" and e["MLPDEG"]["margin_class"] == "tied" and rew_tied:
        out.append("A")
    if e["MLP"]["margin_class"] == "costlier beyond the margin" and w["degree-preserving"]["pct_lo"] > 0:
        out.append("B")
    if e["MLP"]["pct_lo"] > 0 and e["MLPDEG"]["pct_lo"] > 0 and rew_tied:
        out.append("C")
    return out


def main():
    t0 = time.time()
    amend_hash = hashlib.sha256(AMEND_I.read_bytes()).hexdigest()
    c_i = {p.problem_id: float(p.C_illness) for p in ProblemSet.load(SETS_DIR / "bench" / f"{SET}.pkl").problems}
    rew_labels = [f"{lab}__{t}-{f}" for a, f in REWIRING for t in TYPES for lab in ARMS[a]]
    df = load("test", sorted({lab for a in ARMS for lab in ARMS[a]} | {"all_free"}) + rew_labels, c_i)
    n_paired = check_pairing(df, pairing_reference(df))
    af = matrix(df, ["all_free"], "net_cost")[0]  # tie scale (all-free has no paid doses: same in both views)

    enc, kept = [], {}
    for variant, ref in ENCODERS:
        for view, col in VIEWS.items():
            s, d = kept[variant, view] = compare(matrix(df, ARMS[variant], col), matrix(df, ARMS[ref], col),
                                                 paired=False)
            enc.append(dict(variant=variant, reference=ref, variant_labels=";".join(ARMS[variant]),
                            reference_labels=";".join(ARMS[ref]), n_seeds_variant=len(ARMS[variant]),
                            n_seeds_reference=len(ARMS[ref]), view=view, **summary(s, d, af),
                            share_free_variant=float(matrix(df, ARMS[variant], "free_frac").mean()),
                            share_free_reference=float(matrix(df, ARMS[ref], "free_frac").mean()),
                            uses_data_seen_before_plan=seen(*[("test", lab) for lab in ARMS[variant] + ARMS[ref]])))

    rew = []
    for arm, f in REWIRING:
        for t, name in TYPES.items():
            pert = [f"{lab}__{t}-{f}" for lab in ARMS[arm]]
            same = episode_costs(df, pert) == episode_costs(df, ARMS[arm])
            for view, col in VIEWS.items():
                s, d = compare(matrix(df, pert, col), matrix(df, ARMS[arm], col), paired=True)
                rew.append(dict(arm=arm, rewiring=name, f=float(f), labels=";".join(pert), n_seeds=len(pert), view=view,
                                **summary(s, d, af),
                                share_free_base=float(matrix(df, ARMS[arm], "free_frac").mean()),
                                share_free_rewired=float(matrix(df, pert, "free_frac").mean()),
                                n_episodes_unchanged=int(same.sum()), n_episodes=int(same.size),
                                uses_data_seen_before_plan=seen(*[("test", lab) for lab in ARMS[arm]])))

    # Amendment (i) check: the same estimate, interval and counts as the frozen file
    frozen = json.loads(AMEND_I.read_text(encoding="utf-8"))
    s, d = kept["PMLP", "net"]
    lower, higher, ties = counts(d, af)
    got = dict(mean_PMLP=s["mean_a"], mean_P100=s["mean_b"], mean_diff=s["diff"], rel_diff=s["rel"],
               ci_rel=[s["rel_lo"], s["rel_hi"]], wins=lower, losses=higher, ties=ties)
    dev = max(float(np.max(np.abs(np.subtract(got[k], frozen[k])))) for k in got)
    check_i = dict(recomputed=got, frozen={k: frozen[k] for k in got}, max_abs_deviation=dev, passed=dev < 1e-9,
                   frozen_sha256_before=amend_hash, frozen_sha256_after=hashlib.sha256(AMEND_I.read_bytes()).hexdigest())
    if not check_i["passed"] or check_i["frozen_sha256_after"] != amend_hash:
        raise SystemExit(f"amendment (i) check failed: {json.dumps(check_i, indent=1)}")

    for name, rows in (("encoder.csv", enc), ("rewiring.csv", rew)):
        if not atomic_write_text(OUT / name, pd.DataFrame(rows).to_csv(index=False)):
            raise SystemExit(f"could not write {name}")
    mlp, deg = (next(r["pct"] for r in enc if r["variant"] == v and r["view"] == "net") for v in ("MLP", "MLPDEG"))
    branch_net = branches(enc, rew, "net")
    meta = dict(
        script="code/revision1/encoder_tests.py", script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helpers="code/revision1/robustness.py", helpers_sha256=script_hash(),
        created=time.strftime("%Y-%m-%d %H:%M:%S"), plan="the encoder comparison of the revision",
        set=SET, episodes=EPISODES, n_boot=N_BOOT, margin=MARGIN, views=VIEWS, arms=ARMS,
        bootstrap="two-level (seeds, then instances), default_rng(0) per comparison; encoder arms resample their "
        "own seeds (variant, then reference); rewired runs resample seeds together with their unperturbed runs",
        rule="tied only when the whole 95% interval of (variant - reference) / reference mean lies within +-2% "
        "(amendment (i)); descriptive, outside every family",
        data_labels=DATA_LABELS, paired_episodes=n_paired, amendment_i_check=check_i,
        branch_rules=BRANCHES, branch_net=branch_net, branch_provision=branches(enc, rew, "provision"),
        degree_share_of_gap_closed=(mlp - deg) / mlp if "B" in branch_net else None,  # the Branch B slot only
        outputs=["encoder.csv", "rewiring.csv"], seconds=round(time.time() - t0, 1))
    if not atomic_write_text(OUT / "encoder_tests.json", json.dumps(meta, indent=1)):
        raise SystemExit("could not write encoder_tests.json")
    print(json.dumps({k: meta[k] for k in ("amendment_i_check", "branch_net", "branch_provision",
                                           "degree_share_of_gap_closed", "paired_episodes")}, indent=1))


if __name__ == "__main__":
    main()
