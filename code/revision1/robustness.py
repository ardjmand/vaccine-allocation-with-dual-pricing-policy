"""
Robustness summaries on the main benchmark (Set A): degraded information, misspecified price
sensitivity and model variants. No simulation: the script reads the part files.

    python -B -m revision1.robustness        # run from code/; about 1-2 minutes

Inputs (read only): RUN/eval/sets/set_A_main/<block>/<label>/<instance>.csv, episodes 0-4 (the five
paired episodes of every robustness run), and the Set A problem pickle (c_I, for the breakthroughs).

Outputs (RUN/eval/summary/):
- robust_change.csv: each perturbed policy against its own unperturbed episodes 0-4: misreport 0.1
  and 0.25 and a one-epoch delay (G, P, H = 10); d x0.5, x0.8, x1.25, x1.5 and lognormal noise 0.5
  (the same three, the threshold rule with paid fallback, the price-sensitive rule, the composite score).
- robust_gap_af.csv: each policy's paired gap to all-free under each condition: the unperturbed base,
  each perturbation (all-free reads no information, so its base episodes serve), and the model variants
  sirv, btv, cap05 and cap10 (all-free runs under the same variant).
- robust_variants.csv: per model variant (G, all-free, all-paid, composite score, H = 10 with the base
  mean field, and the matching heuristic): mean cost under the base model and the variant, ranks, share
  free, doses, breakthroughs and the share of designations changed.
- robust.json: metadata, data labels and checks (pairing by episode seed, breakthrough rule).

Statistics:
- A learner's cost on an instance is the mean over its seeds (G = G_s1-s5, P = P_s1-s5, each at the
  checkpoint chosen on V) of each seed's mean over episodes 0-4; a fixed policy has one row.
- Two-level bootstrap with 10,000 resamples (generator default_rng(0) for every comparison): seeds,
  resampled together when both sides are the same agents, then instances. 95% percentile intervals of
  the mean difference and of the ratio of mean costs.
- Both ratio forms: the ratio of mean costs, and the mean of per-instance ratios. The per-instance ratio
  pert_i / base_i - 1 is used only where base_i > 0; the other instances are counted.
- Paired two-sided Wilcoxon signed-rank test on the instance differences; a difference with
  |d| <= 1e-6 x the instance's all-free cost is a tie, set to zero and dropped. Outside every family of
  the analysis plan.
- Both views: the planner's net cost, and the provision view (net cost plus c_V per paid dose).
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "figures"))
import figure_utils as fu  # noqa: E402
from rl.evaluation import ProblemSet  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text  # noqa: E402

SET = "set_A_main"
EPISODES = list(range(5))
N_BOOT = 10_000
TIE_REL = 1e-6  # tie rule of the analysis plan
VIEWS = {"net": "net_cost", "provision": "provision_cost"}
SEEDS = {"G": [f"G_s{i}" for i in range(1, 6)], "P": [f"P_s{i}" for i in range(1, 6)]}
# Unperturbed Set A rows opened before the analysis plan;
# keyed by (block, label)
SEEN_BEFORE_PLAN = {("test", lab) for lab in SEEDS["G"] + SEEDS["P"] + ["all_free", "all_paid", "composite_score",
                                                                        "network_heuristic"]}
DATA_LABELS = ("Set A (main benchmark), test episodes 0-4. Opened before the analysis plan (data seen before the "
               "analysis plan): the unperturbed Set A rows of G_s1-s5, P_s1-s5, all-free, all-paid, the composite "
               "score and the H = 10 heuristic; a row that uses any of them "
               "has uses_data_seen_before_plan = True. The perturbed, variant, encoder and rewired runs were not "
               "opened before the plan.")
INFO = ["misreport-0.1", "misreport-0.25", "delay-1"]
DSPEC = ["dbias-0.5", "dbias-0.8", "dbias-1.25", "dbias-1.5", "dnoise-0.5"]
POLICIES = {spec: ["G", "P", "network_heuristic"] for spec in INFO}
POLICIES.update({spec: ["G", "P", "network_heuristic", "threshold_rule_paid", "price_sensitive_free",
                        "composite_score"] for spec in DSPEC})
VARIANTS = ["sirv", "btv", "cap05", "cap10"]
VARIANT_POLICIES = ["G", "all_free", "all_paid", "composite_score", "network_heuristic"]  # + the matching heuristic
OUT = EVAL_DIR / "summary"


def labels(policy, spec=None):
    """Part-file labels of a policy: the seeds of a learner, else the policy itself; '__<spec>' if perturbed."""
    base = SEEDS.get(policy, [policy])
    return [f"{lab}__{spec}" for lab in base] if spec else list(base)


def instance_ids():
    return list(fu.rev_instances(SET)[0])


def load(block, labs, c_i):
    """Episodes 0-4 of the labels in one block, with breakthroughs and doses; exits unless complete."""
    df = fu.load_parts(SET, labs, block)  # raises unless every label has a part file for every instance
    df = df[df["episode"].isin(EPISODES)].copy()
    n = df.groupby("label").size()
    want = len(instance_ids()) * len(EPISODES)
    bad = [lab for lab in labs if n.get(lab, 0) != want]
    if bad or df.duplicated(["label", "instance", "episode"]).any():
        raise SystemExit(f"{block}: labels without exactly episodes 0-4 on every instance: {bad}")
    events = df["illness_cost"] / df["instance"].map(c_i)  # illness cost is c_I per S->I or V->I event
    df["event_dev"] = (events - events.round()).abs()
    df["breakthroughs"] = events.round() - df["total_infections"]
    df["doses"] = df["vax_free"] + df["vax_paid"]
    return df


def pairing_reference(base):
    """Episode seed of every (instance, episode) of all-free, the reference of the pairing check."""
    af = base[base["label"] == "all_free"]
    return dict(zip(af["instance"] + "#" + af["episode"].astype(str), af["episode_seed"]))


def check_pairing(df, ref):
    """Every episode uses the all-free episode seed of its instance and episode (common random numbers)."""
    key = df["instance"] + "#" + df["episode"].astype(str)
    ok = df["episode_seed"].to_numpy() == key.map(ref).to_numpy()
    if not ok.all():
        raise SystemExit(f"episodes not paired: {sorted(df.loc[~ok, 'label'].unique())}")
    return int(ok.size)


def matrix(df, labs, col):
    """Seeds x instances: each label's mean of `col` over episodes 0-4, instances in problem-set order."""
    m = df[df["label"].isin(labs)].groupby(["label", "instance"])[col].mean().unstack("instance")
    return m.reindex(index=labs, columns=instance_ids()).to_numpy()


def compare(a, b, paired, n_boot=N_BOOT):
    """Mean difference a - b on the same instances, with a two-level bootstrap.

    a, b: seeds x instances (a fixed policy has one row). paired: b holds the same seeds as a (the
    unperturbed episodes of the same agents), so the seeds are resampled together; otherwise each arm's
    seeds are resampled on their own (a, then b), as amendment (i) does. Then the instances.
    Returns the summary (ratio of means as a fraction) and the instance differences.
    """
    rng = np.random.default_rng(0)
    n_a, n = a.shape
    n_b = b.shape[0]
    diff, rel = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        sa = rng.integers(0, n_a, n_a)
        sb = sa if paired else rng.integers(0, n_b, n_b)
        i = rng.integers(0, n, n)
        q = b[sb][:, i].mean(axis=0)
        diff[k] = (a[sa][:, i].mean(axis=0) - q).mean()
        rel[k] = diff[k] / q.mean()
    d = a.mean(axis=0) - b.mean(axis=0)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    rlo, rhi = np.percentile(rel, [2.5, 97.5])
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()), diff=float(d.mean()), diff_lo=float(lo),
                diff_hi=float(hi), rel=float(d.mean() / b.mean()), rel_lo=float(rlo), rel_hi=float(rhi)), d


def counts(d, af):
    """Instances on which the difference is negative, positive, or a tie (|d| <= 1e-6 x all-free)."""
    tie = np.abs(d) <= TIE_REL * af
    return int(((d < 0) & ~tie).sum()), int(((d > 0) & ~tie).sum()), int(tie.sum())


def wilcoxon_p(d, af):
    """Two-sided paired Wilcoxon signed-rank p; ties set to zero and dropped; 1 if every pair is a tie."""
    dz = np.where(np.abs(d) <= TIE_REL * af, 0.0, d)
    return float(stats.wilcoxon(dz, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(dz) else 1.0


def seen(*keys):
    return any(k in SEEN_BEFORE_PLAN for k in keys)


def script_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def change_row(spec, policy, view, base, pert, af):
    """One perturbed policy against its own unperturbed episodes 0-4."""
    lb, lp = labels(policy), labels(policy, spec)
    b, p = matrix(base, lb, VIEWS[view]), matrix(pert, lp, VIEWS[view])
    s, d = compare(p, b, paired=True)
    bi, pi = b.mean(axis=0), p.mean(axis=0)
    pos = bi > 0
    lower, higher, ties = counts(d, af)
    return dict(
        condition=spec, kind="information" if spec in INFO else "price sensitivity", policy=policy,
        seeds=";".join(lb), n_seeds=len(lb), n_instances=len(bi), view=view,
        mean_base=s["mean_b"], mean_perturbed=s["mean_a"], diff=s["diff"], diff_lo=s["diff_lo"],
        diff_hi=s["diff_hi"], pct_ratio_of_means=100 * s["rel"], pct_lo=100 * s["rel_lo"], pct_hi=100 * s["rel_hi"],
        pct_mean_of_ratios=100 * float(np.mean(pi[pos] / bi[pos] - 1)), n_ratio_instances=int(pos.sum()),
        n_lower=lower, n_higher=higher, n_ties=ties, p_wilcoxon=wilcoxon_p(d, af),
        test="paired Wilcoxon signed-rank, two-sided; outside the families",
        bt_base=float(matrix(base, lb, "breakthroughs").mean()), bt_perturbed=float(matrix(pert, lp, "breakthroughs").mean()),
        share_free_base=float(matrix(base, lb, "free_frac").mean()),
        share_free_perturbed=float(matrix(pert, lp, "free_frac").mean()),
        uses_data_seen_before_plan=seen(*[("test", lab) for lab in lb + lp]))


def gap_row(condition, kind, policy, labs, block, df, af_df, af_labels, af_block, view, af):
    """A policy's paired gap to all-free under one condition (all-free from its own block)."""
    x, a = matrix(df, labs, VIEWS[view]), matrix(af_df, af_labels, VIEWS[view])
    s, d = compare(x, a, paired=False)
    wins, losses, ties = counts(d, af)
    return dict(
        condition=condition, kind=kind, policy=policy, labels=";".join(labs), n_seeds=len(labs),
        n_instances=x.shape[1], view=view, mean_policy=s["mean_a"], mean_all_free=s["mean_b"], diff=s["diff"],
        diff_lo=s["diff_lo"], diff_hi=s["diff_hi"], pct_of_all_free=100 * s["rel"], pct_lo=100 * s["rel_lo"],
        pct_hi=100 * s["rel_hi"], pct_mean_relative_gap=100 * float(np.mean(d / a.mean(axis=0))),
        wins=wins, losses=losses, ties=ties, p_wilcoxon=wilcoxon_p(d, af),
        test="paired Wilcoxon signed-rank, two-sided; outside the families",
        bt_policy=float(matrix(df, labs, "breakthroughs").mean()),
        bt_all_free=float(matrix(af_df, af_labels, "breakthroughs").mean()),
        uses_data_seen_before_plan=seen(*[(block, lab) for lab in labs], (af_block, af_labels[0])))


def designations_changed(df_a, labs_a, df_b, labs_b):
    """Share of (group, epoch) designations that differ between two runs of the same episodes, over the
    epochs that both reach; pooled over seeds (labs_a[k] pairs with labs_b[k]), instances and episodes."""
    diff = total = 0
    for la, lb in zip(labs_a, labs_b):
        a = df_a[df_a["label"] == la].set_index(["instance", "episode"])["actions"]
        b = df_b[df_b["label"] == lb].set_index(["instance", "episode"])["actions"].reindex(a.index)
        for sa, sb in zip(a, b):
            ea, eb = sa.split(";") if sa else [], sb.split(";") if sb else []
            for x, y in zip(ea, eb):
                diff += sum(c != e for c, e in zip(x, y))
                total += len(x)
    return diff / total if total else float("nan")


def variant_rows(var, base, vdf):
    """Mean cost, ranks, share free, doses, breakthroughs and designation changes under one variant."""
    match = f"network_heuristic_{var}"
    pols = VARIANT_POLICIES + [match]
    rows = []
    for view, col in VIEWS.items():
        m_base = {p: float(matrix(base, labels(p), col).mean()) for p in VARIANT_POLICIES}
        m_var = {p: float(matrix(vdf, labels(p), col).mean()) for p in pols}
        r_base = pd.Series(m_base).rank(method="min")
        r_var5 = pd.Series({p: m_var[p] for p in VARIANT_POLICIES}).rank(method="min")
        r_var6 = pd.Series(m_var).rank(method="min")
        for p in pols:
            bp = p if p != match else "network_heuristic"  # in the base model the matching heuristic is H = 10
            lb, lv = labels(bp), labels(p)
            rows.append(dict(
                variant=var, policy=p, base_policy=bp, view=view, n_seeds=len(lv), mean_base=m_base[bp],
                mean_variant=m_var[p], rank_base=int(r_base[bp]),
                rank_variant=int(r_var5[p]) if p in r_var5 else None, rank_variant_with_matching=int(r_var6[p]),
                share_free_base=float(matrix(base, lb, "free_frac").mean()),
                share_free_variant=float(matrix(vdf, lv, "free_frac").mean()),
                doses_base=float(matrix(base, lb, "doses").mean()), doses_variant=float(matrix(vdf, lv, "doses").mean()),
                bt_base=float(matrix(base, lb, "breakthroughs").mean()),
                bt_variant=float(matrix(vdf, lv, "breakthroughs").mean()),
                designations_changed=designations_changed(vdf, lv, base, lb),
                uses_data_seen_before_plan=seen(*[("test", lab) for lab in lb])))
    return rows


def main():
    t0 = time.time()
    c_i = {p.problem_id: float(p.C_illness) for p in ProblemSet.load(SETS_DIR / "bench" / f"{SET}.pkl").problems}
    assert instance_ids() == [f"random_{i:04d}" for i in range(100)], "unexpected Set A instance order"
    checks = {}

    base_pols = ["all_free", "G", "P", "network_heuristic", "all_paid", "threshold_rule_paid",
                 "price_sensitive_free", "composite_score"]
    base = load("test", [lab for p in base_pols for lab in labels(p)], c_i)
    ref = pairing_reference(base)
    af = matrix(base, ["all_free"], "net_cost")[0]  # tie scale (all-free has no paid doses: same in both views)
    pert_labels = [lab for spec in INFO + DSPEC for p in POLICIES[spec] for lab in labels(p, spec)]
    pert = load("test", pert_labels, c_i)
    checks["paired_episodes_test_block"] = check_pairing(base, ref) + check_pairing(pert, ref)

    change, gap, var_rows = [], [], []
    for view in VIEWS:
        for p in base_pols[1:]:
            gap.append(gap_row("none", "unperturbed", p, labels(p), "test", base, base, ["all_free"], "test", view, af))
        for spec in INFO + DSPEC:
            kind = "information" if spec in INFO else "price sensitivity"
            for p in POLICIES[spec]:
                change.append(change_row(spec, p, view, base, pert, af))
                gap.append(gap_row(spec, kind, p, labels(p, spec), "test", pert, base, ["all_free"], "test", view, af))

    max_dev, min_bt = [float(base["event_dev"].max()), float(pert["event_dev"].max())], \
        [float(base["breakthroughs"].min()), float(pert["breakthroughs"].min())]
    for var in VARIANTS:
        block = f"test__{var}"
        vdf = load(block, [lab for p in VARIANT_POLICIES + [f"network_heuristic_{var}"] for lab in labels(p)], c_i)
        checks[f"paired_episodes_{block}"] = check_pairing(vdf, ref)
        af_v = matrix(vdf, ["all_free"], "net_cost")[0]
        max_dev.append(float(vdf["event_dev"].max()))
        min_bt.append(float(vdf["breakthroughs"].min()))
        for view in VIEWS:
            for p in [q for q in VARIANT_POLICIES if q != "all_free"] + [f"network_heuristic_{var}"]:
                gap.append(gap_row(var, "model variant", p, labels(p), block, vdf, vdf, ["all_free"], block, view, af_v))
        var_rows += variant_rows(var, base, vdf)
    checks["breakthrough_rule"] = dict(
        rule="breakthroughs = illness_cost / c_I - total_infections (illness cost is c_I per S->I or V->I event)",
        max_deviation_of_events_from_integer=max(max_dev), min_breakthroughs=min(min_bt),
        passed=bool(max(max_dev) < 0.01 and min(min_bt) >= 0))
    if not checks["breakthrough_rule"]["passed"]:
        raise SystemExit(f"breakthrough rule fails: {checks['breakthrough_rule']}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"robust_change.csv": pd.DataFrame(change), "robust_gap_af.csv": pd.DataFrame(gap),
             "robust_variants.csv": pd.DataFrame(var_rows)}
    for name, frame in files.items():
        if not atomic_write_text(OUT / name, frame.to_csv(index=False)):
            raise SystemExit(f"could not write {name}")
    meta = dict(
        script="code/revision1/robustness.py", script_sha256=script_hash(),
        created=time.strftime("%Y-%m-%d %H:%M:%S"), plan="the robustness analysis of the revision",
        set=SET, episodes=EPISODES, n_boot=N_BOOT, bootstrap="two-level (seeds, then instances), default_rng(0) per "
        "comparison; paired seeds resampled together", tie_rule="|d| <= 1e-6 x all-free cost of the instance",
        tests="paired two-sided Wilcoxon signed-rank on instance differences, ties dropped; outside the families of "
        "the analysis plan", views=VIEWS, learners=SEEDS, data_labels=DATA_LABELS,
        mean_of_ratios="pert_i / base_i - 1 over the instances with base_i > 0 (arm-level instance means)",
        not_run=["pure PPO under the model variants", "combined misreport and delay"],
        outputs=sorted(files), checks=checks, seconds=round(time.time() - t0, 1))
    if not atomic_write_text(OUT / "robust.json", json.dumps(meta, indent=1)):
        raise SystemExit("could not write robust.json")
    print(json.dumps(checks, indent=1))
    print(f"wrote {len(change)} change rows, {len(gap)} gap rows, {len(var_rows)} variant rows to {OUT}")


if __name__ == "__main__":
    main()
