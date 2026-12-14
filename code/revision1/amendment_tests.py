"""Tests fixed in amendments (h) and (i) of the guidance analysis.

(h) T21a: pure PPO trained on the provision-cost reward against all-free on Set A, provision view.
(i) PMLP: pure PPO with the no-edge encoder against pure PPO with checkpoints chosen on V with the
    100k cap (P100 = P_s1-P_s4, whose chosen checkpoints are at or below 100,352 steps, and P100_s5),
    Set A, episodes 0-4, net cost, +-2% margin.

Run from code/:  python -m revision1.amendment_tests
Writes eval/guidance/amend_h_T21a.json and eval/guidance/amend_i_PMLP.json. Both results were computed
twice, independently, before this script was written.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.evaluation import ProblemSet  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text  # noqa: E402

TEST = EVAL_DIR / "sets" / "set_A_main" / "test"
INSTANCES = [f"random_{i:04d}" for i in range(100)]
TIE_REL = 1e-6      # a tie is |A_i - B_i| <= 1e-6 x AF_i
N_BOOT = 10_000
MARGIN = 0.02       # amendment (i)
T21A = ["T21a_s1", "T21a_s2", "T21a_s3"]
PMLP = ["PMLP_s1", "PMLP_s2", "PMLP_s3"]
P100 = ["P_s1", "P_s2", "P_s3", "P_s4", "P100_s5"]


def load(label, episodes, c_v):
    """Instance x episode rows of one label; None when a file or an episode is missing."""
    files = [TEST / label / f"{i}.csv" for i in INSTANCES]
    if not all(f.exists() for f in files):
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["episode"].isin(episodes)]
    if len(df) != len(INSTANCES) * len(episodes) or df.duplicated(["instance", "episode"]).any():
        return None
    df["prov"] = df["total_cost"] + df["instance"].map(c_v) * df["vax_paid"]
    return df.sort_values(["instance", "episode"]).reset_index(drop=True)


def means(df, col):
    return df.groupby("instance")[col].mean().reindex(INSTANCES).to_numpy()


def counts(d, af):
    tie = np.abs(d) <= TIE_REL * af
    return dict(wins=int(((d < 0) & ~tie).sum()), losses=int(((d > 0) & ~tie).sum()), ties=int(tie.sum()))


def test_h(af, arms):
    """Amendment (h): Wilcoxon on T21a seed mean - AF, ties set to zero and dropped; two-level bootstrap."""
    out = {}
    for view, col in (("prov", "prov"), ("net", "total_cost")):
        a = means(af, col)
        S = np.vstack([means(x, col) for x in arms])               # seeds x instances
        d = S.mean(axis=0) - a
        dz = np.where(np.abs(d) <= TIE_REL * a, 0.0, d)            # the Section 3 tie rule, as in strat_wilcoxon
        w = stats.wilcoxon(dz, zero_method="wilcox", alternative="two-sided")
        rng = np.random.default_rng(0)
        boot = np.empty(N_BOOT)
        for k in range(N_BOOT):
            s = rng.integers(0, len(arms), len(arms))
            i = rng.integers(0, len(a), len(a))
            boot[k] = (S[s][:, i].mean(axis=0) - a[i]).mean()
        out[view] = dict(mean_T21a=float(S.mean()), mean_AF=float(a.mean()), mean_diff=float(d.mean()),
                         rel_diff=float(d.mean() / a.mean()), median_diff=float(np.median(d)),
                         ci=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                         wilcoxon_stat=float(w.statistic), p=float(w.pvalue), **counts(d, a),
                         seed_means=[float(x) for x in S.mean(axis=1)])
    out["free_frac_T21a"] = float(np.mean([x["free_frac"].mean() for x in arms]))
    out["confirmed"] = bool(out["prov"]["p"] < 0.05 and out["prov"]["mean_diff"] < 0)
    return out


def test_i(af, arms_a, arms_b):
    """Amendment (i): two-level bootstrap of mean(PMLP - P100) / mean(P100), net cost, episodes 0-4."""
    a5 = means(af, "total_cost")
    A = np.vstack([means(x, "total_cost") for x in arms_a])
    B = np.vstack([means(x, "total_cost") for x in arms_b])
    d = A.mean(axis=0) - B.mean(axis=0)
    rng = np.random.default_rng(0)
    boot = np.empty(N_BOOT)
    for k in range(N_BOOT):
        sa = rng.integers(0, len(arms_a), len(arms_a))
        sb = rng.integers(0, len(arms_b), len(arms_b))
        i = rng.integers(0, len(a5), len(a5))
        q = B[sb][:, i].mean(axis=0)
        boot[k] = (A[sa][:, i].mean(axis=0) - q).mean() / q.mean()
    lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    return dict(mean_PMLP=float(A.mean()), mean_P100=float(B.mean()), mean_diff=float(d.mean()),
                rel_diff=float(d.mean() / B.mean()), ci_rel=[lo, hi], inside_margin=bool(-MARGIN <= lo and hi <= MARGIN),
                **counts(d, a5), seed_means_PMLP=[float(x) for x in A.mean(axis=1)],
                seed_means_P100=[float(x) for x in B.mean(axis=1)],
                free_frac_PMLP=float(np.mean([x["free_frac"].mean() for x in arms_a])),
                free_frac_P100=float(np.mean([x["free_frac"].mean() for x in arms_b])))


def main():
    c_v = {p.problem_id: float(p.C_free_vax) for p in ProblemSet.load(SETS_DIR / "bench" / "set_A_main.pkl")}
    out_dir = EVAL_DIR / "guidance"
    plan = "amendments (h) and (i) of the guidance analysis"

    ep10 = range(10)
    af = load("all_free", ep10, c_v)
    arms = [load(x, ep10, c_v) for x in T21A]
    if af is None or any(x is None for x in arms):
        res = dict(test="amendment (h)", completed=False, p=1.0, reason="a T21a seed or all-free is incomplete")
    else:
        assert all((x["episode_seed"].values == af["episode_seed"].values).all() for x in arms), "episodes not paired"
        res = dict(test="amendment (h)", completed=True, labels=T21A, episodes=10, **test_h(af, arms))
    atomic_write_text(out_dir / "amend_h_T21a.json", json.dumps(dict(plan=plan, **res), indent=1))
    print(json.dumps(res, indent=1))

    ep5 = range(5)
    af5 = load("all_free", ep5, c_v)
    a, b = [load(x, ep5, c_v) for x in PMLP], [load(x, ep5, c_v) for x in P100]
    if af5 is None or any(x is None for x in a + b):
        res = dict(test="amendment (i)", completed=False, reason="a PMLP or P100 label is incomplete")
    else:
        assert all((x["episode_seed"].values == af5["episode_seed"].values).all() for x in a + b), "episodes not paired"
        res = dict(test="amendment (i)", completed=True, labels=[PMLP, P100], episodes=5, **test_i(af5, a, b))
    atomic_write_text(out_dir / "amend_i_PMLP.json", json.dumps(dict(plan=plan, **res), indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
