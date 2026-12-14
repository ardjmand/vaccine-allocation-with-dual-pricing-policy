"""
Analysis of the revision-1 results (validation curves, checkpoint selection,
paired statistics). Reads the part files written by validate.py and
evaluate_sets.py; writes small summary files next to them.

    python -m revision1.analysis select          # pick one checkpoint per run (validation rule)
    python -m revision1.analysis select --run ppo_G_s1   # the same rule for one finished run
    python -m revision1.analysis curves          # validation curves per arm (median, IQR over seeds)
    python -m revision1.analysis stats set_A_main --reference G   # paired tests on one set
    python -m revision1.analysis panel-ext --all # provision view, two-level intervals, per-seed tests

Protocol (fixed before looking at test results):
- Checkpoint selection: for every run, the checkpoint with the lowest mean
  planner's net cost on the validation set V (30 instances x 2 paired
  episodes); the same rule for every arm. An arm trained on another cost
  (ARM_VIEW) is selected on that cost. The final checkpoint is reported
  as a secondary result.
- A learned arm's per-instance cost is the mean over its seeds' selected
  checkpoints; uncertainty across seeds and instances comes from a two-level
  bootstrap (resample seeds, then instances).
- Tests use instance means (episodes are paired and averaged within an
  instance): Friedman omnibus test over the policies, then two-sided paired
  Wilcoxon signed-rank tests of the reference against each other policy,
  Bonferroni-corrected over that family (Holm-adjusted p-values also
  reported); effect sizes: mean and median
  difference, median relative difference, win rate, matched-pairs
  rank-biserial correlation, paired bootstrap 95% interval of the mean
  difference.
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

from revision1.settings import EVAL_DIR, SETS_DIR, TRAIN_DIR, atomic_write_text  # noqa: E402
from revision1.guidance_tests import holm  # noqa: E402

VAL_DIR = EVAL_DIR / "val"
SETS_EVAL = EVAL_DIR / "sets"
SELECTION_FILE = EVAL_DIR / "checkpoint_selection.json"
SELECTION_DIR = EVAL_DIR / "selection"   # one file per run, written as soon as its validation ends

# Panel of the analysis plan: the 15 fixed policies, the deployable vector, G and P (s1-s5)
PANEL = ["all_free", "all_paid", "random", "half_free", "high_risk_free", "price_sensitive_free", "largest_groups_free",
         "most_infected_free", "composite_score", "network_heuristic", "network_heuristic_H1_sub10",
         "network_heuristic_H2", "network_heuristic_H5", "threshold_rule_paid", "threshold_rule_free",
         "deployable_const", "G", "P"]
PANEL_FACTOR = 17  # Bonferroni factor fixed by the plan; new arms never enter the panel

# Arms trained on a cost other than the planner's net cost; their checkpoints are selected on that cost
ARM_VIEW = {"T21a": "provision"}


def arm_of(run):
    """'ppo_G_s3' -> 'G'; 'ppo_MLPDEG_s1' -> 'MLPDEG'."""
    m = re.match(r"(?:ppo_)?(.+)_s\d+$", run)
    return m.group(1) if m else run


def load_val(run):
    files = sorted((VAL_DIR / run).glob("step_*.csv"))
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def val_c_v():
    """c_V (C_free_vax) of each instance of the validation set V, from the problem set."""
    from rl.evaluation import ProblemSet
    from revision1.make_sets import VAL_NAME
    return {p.problem_id: p.C_free_vax for p in ProblemSet.load(SETS_DIR / f"{VAL_NAME}.pkl")}


def select_run(run):
    """Lowest mean validation cost of one run (None if the run has no validation results).
    Provision view: each episode's net cost plus c_V times its paid doses."""
    df = load_val(run)
    if df is None:
        return None
    view = ARM_VIEW.get(arm_of(run), "net")
    if view == "provision":
        c_v = df["instance"].map(val_c_v())
        assert c_v.notna().all(), f"instances of {run} not in V"
        df = df.assign(total_cost=df["total_cost"] + c_v * df["vax_paid"])
    by_step = df.groupby("step")["total_cost"].mean()
    best = int(by_step.idxmin())
    final = int(by_step.index.max())
    ck_dir = TRAIN_DIR / "checkpoints" / run
    path = next((p for p in [ck_dir / f"checkpoint_{best}.pt", ck_dir / f"final_{best}.pt"] if p.exists()), None)
    final_path = next((p for p in [ck_dir / f"final_{final}.pt", ck_dir / f"checkpoint_{final}.pt"] if p.exists()), None)
    sel = dict(
        arm=arm_of(run), selected_step=best, selected_cost=float(by_step[best]),
        selected_path=str(path) if path else None, final_step=final, final_cost=float(by_step[final]),
        final_path=str(final_path) if final_path else None, n_checkpoints=int(len(by_step)))
    if view != "net":
        sel["view"] = view  # net-cost selection files keep their old form
    return sel


def select_checkpoints(run=None):
    """Lowest mean validation cost per run; writes checkpoint_selection.json. With `run`
    (whose validation job has finished), writes selection/<run>.json for that run alone,
    so that its evaluations can start before the other runs end. The rule is the same."""
    if run:
        sel = select_run(run)
        if sel is None:
            raise SystemExit(f"no validation results for {run}")
        if not atomic_write_text(SELECTION_DIR / f"{run}.json", json.dumps(sel, indent=2)):
            raise SystemExit(f"could not write the selection of {run}")
        return {run: sel}
    selection = {}
    for run_dir in sorted(p for p in VAL_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")):
        sel = select_run(run_dir.name)
        if sel is not None:
            selection[run_dir.name] = sel
    atomic_write_text(SELECTION_FILE, json.dumps(selection, indent=2))
    return selection


def validation_curves():
    """Per arm and step: median and IQR over seeds of the mean validation cost and free share."""
    rows = []
    for run_dir in sorted(p for p in VAL_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")):
        df = load_val(run_dir.name)
        if df is None:
            continue
        g = df.groupby("step").agg(cost=("total_cost", "mean"), free=("free_frac", "mean")).reset_index()
        g["run"], g["arm"] = run_dir.name, arm_of(run_dir.name)
        rows.append(g)
    if not rows:
        return None
    per_run = pd.concat(rows, ignore_index=True)
    # Checkpoint steps differ slightly between runs (rollout boundaries); bin to 10k
    per_run["step_bin"] = (per_run["step"] / 10000).round().astype(int) * 10000
    curves = per_run.groupby(["arm", "step_bin"]).agg(
        n_seeds=("run", "nunique"),
        cost_median=("cost", "median"), cost_q25=("cost", lambda x: x.quantile(0.25)),
        cost_q75=("cost", lambda x: x.quantile(0.75)),
        free_median=("free", "median")).reset_index()
    atomic_write_text(EVAL_DIR / "validation_curves.csv", curves.to_csv(index=False))
    atomic_write_text(EVAL_DIR / "validation_per_run.csv", per_run.to_csv(index=False))
    return curves


def load_set(set_name, block="test"):
    base = SETS_EVAL / set_name / block
    frames = [pd.read_csv(f) for d in base.iterdir() if d.is_dir() for f in d.glob("*.csv")] if base.exists() else []
    return pd.concat(frames, ignore_index=True) if frames else None


def instance_means(df, arms=None):
    """Instance x label table of mean cost. Labels of learned runs 'G_s1' etc. are
    averaged over seeds into their arm when arms=True."""
    m = df.groupby(["instance", "label"])["total_cost"].mean().unstack("label")
    if arms:
        seeded = [c for c in m.columns if re.search(r"_s\d+$", c)]
        for arm in sorted({arm_of(c) for c in seeded}):
            cols = [c for c in seeded if arm_of(c) == arm]
            m[arm] = m[cols].mean(axis=1, skipna=False)  # a seed missing an instance gives NaN
    return m


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_tests(table, reference, others, n_boot=10000, seed=0):
    """Reference vs each other policy on instance means (negative difference = reference cheaper)."""
    rng = np.random.default_rng(seed)
    cols = [reference] + [o for o in others if o in table.columns and o != reference]
    t = table[cols].dropna()
    fried = stats.friedmanchisquare(*[t[c].values for c in cols]) if len(cols) >= 3 else None
    rows = []
    m = PANEL_FACTOR  # fixed at 17, not counted from the columns
    assert len(cols) - 1 == m, f"panel policies missing: {[o for o in others if o not in table.columns]}"
    assert table[cols].notna().all().all(), f"panel policies incomplete: {[c for c in cols if table[c].isna().any()]}"
    for o in cols[1:]:
        d = (t[reference] - t[o]).values
        w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided") if np.any(d != 0) else None
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        rel = d / np.where(np.abs(t[o].values) > 1e-9, np.abs(t[o].values), np.nan)
        rows.append(dict(
            other=o, n_instances=len(d), mean_ref=float(t[reference].mean()), mean_other=float(t[o].mean()),
            mean_diff=float(d.mean()), ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
            median_diff=float(np.median(d)), median_rel_diff=float(np.nanmedian(rel)),
            win_rate=float(np.mean(d < 0)), rank_biserial=rank_biserial(d),
            p_wilcoxon=float(w.pvalue) if w else 1.0,
            p_bonferroni=float(min(1.0, (w.pvalue if w else 1.0) * m))))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_wilcoxon"].values)  # Holm step-down over the family
    meta = dict(reference=reference, n_policies=len(cols), n_instances=int(len(t)),
                friedman_stat=float(fried.statistic) if fried else None,
                friedman_p=float(fried.pvalue) if fried else None)
    return out, meta


def two_level_bootstrap(table, seed_cols_a, other, n_boot=5000, seed=0):
    """Mean difference (arm A averaged over its seeds) minus `other`, resampling seeds then instances."""
    rng = np.random.default_rng(seed)
    A = table[seed_cols_a].values  # instances x seeds
    b = table[other].values
    est = float((A.mean(axis=1) - b).mean())
    n_i, n_s = A.shape
    boot = np.empty(n_boot)
    for k in range(n_boot):
        s = rng.integers(0, n_s, n_s)
        i = rng.integers(0, n_i, n_i)
        boot[k] = (A[np.ix_(i, s)].mean(axis=1) - b[i]).mean()
    return est, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def choose_constant_vectors():
    """Best constant vector per Set A instance on the selection episodes (offset 100),
    and the best single vector on the validation set V (deployable)."""
    sel = load_set("set_A_main", "ep100")
    m = sel[sel["label"].str.startswith("const_")].groupby(["instance", "label"])["total_cost"].mean().unstack()
    oracle = {inst: row.idxmin()[len("const_"):] for inst, row in m.iterrows()}
    atomic_write_text(EVAL_DIR / "oracle_choice.json", json.dumps(oracle, indent=2))
    ref = VAL_DIR / "_reference"
    vals = {f.stem: pd.read_csv(f)["total_cost"].mean() for f in ref.glob("const_*.csv")}
    best = min(vals, key=vals.get)
    atomic_write_text(EVAL_DIR / "deployable_const.json",
                      json.dumps({"label": best, "bits": best[len("const_"):], "val_cost": vals[best],
                                  "n_vectors": len(vals)}, indent=2))
    return oracle, best


# ---------------------------------------------------------------- panel extension
# The provision-view panel, two-level intervals with 10,000 resamples for both learners against every panel
# policy in both views, per-seed Bonferroni passes and,
# on Set A, paired against unpaired interval widths. The net-cost panel itself is the 'stats' command.

PANEL_SETS = ["set_A_main", "set_B_stable", "set_B_borderline", "set_B_unstable", "set_C_threshold_grid",
              "set_D_topology_grid", "set_E_scale_N300", "set_E_scale_N500", "set_E_scale_N1000",
              "set_E_scale_N2000", "set_F_lowprev"]
N_BOOT_EXT = 10_000                           # one resample count for every two-level interval
SEEN_BEFORE_PLAN = {("set_A_main", "test")}   # opened before the analysis plan was written


def problem_c_v(set_name):
    """c_V (C_free_vax) of every instance of a benchmark set, read from its problem set."""
    from rl.evaluation import ProblemSet
    for folder in (SETS_DIR / "bench", SETS_DIR):
        path = folder / f"{set_name}.pkl"
        if path.exists():
            return {p.problem_id: float(p.C_free_vax) for p in ProblemSet.load(path)}
    raise SystemExit(f"problem set {set_name} not found under {SETS_DIR}")


def view_tables(df, set_name):
    """Instance x label mean cost under the planner's net cost and the provision view (net cost plus c_V
    per paid dose); learned arms average their seeds, as in 'stats'."""
    c_v = df["instance"].map(problem_c_v(set_name))
    assert c_v.notna().all(), f"instances of {set_name} without c_V"
    prov = df.assign(total_cost=df["total_cost"] + c_v * df["vax_paid"])
    return {"net": instance_means(df, arms=True), "provision": instance_means(prov, arms=True)}


def seed_cols(table, arm):
    """Seed columns of an arm in seed order ('G' -> G_s1 ... G_s5)."""
    cols = [c for c in table.columns if re.search(r"_s\d+$", c) and arm_of(c) == arm]
    return sorted(cols, key=lambda c: int(c.rsplit("_s", 1)[1]))


def two_level_draws(A, B, af, n_boot=N_BOOT_EXT, seed=0, chunk=1000):
    """Bootstrap draws of mean(A) - mean(B), and of that difference over the mean all-free cost.

    A, B: instances x seeds (a fixed policy has one column). In each draw the seeds of each arm are resampled,
    then the instances; A, B and the all-free costs af share the instance draw.
    """
    rng = np.random.default_rng(seed)
    n, diff, share = len(A), [], []
    for c0 in range(0, n_boot, chunk):
        c = min(chunk, n_boot - c0)
        means = []
        for M in (A, B):
            k = M.shape[1]
            pick = rng.integers(0, k, (k, c))
            means.append(M @ ((pick[None] == np.arange(k)[:, None, None]).sum(1) / k))
        idx = rng.integers(0, n, (n, c))
        diff.append(np.take_along_axis(means[0] - means[1], idx, axis=0).mean(0))
        share.append(diff[-1] / af[idx].mean(0))
    return np.concatenate(diff), np.concatenate(share)


def two_level_row(table, a_cols, b_cols, view, arm, other, seed=0):
    """Mean difference of arm A (mean over its seeds) and B, with two-level 95% intervals, in cost units
    and as a share of the mean all-free cost."""
    A, B, af = table[a_cols].to_numpy(), table[b_cols].to_numpy(), table["all_free"].to_numpy()
    d = A.mean(1) - B.mean(1)
    bd, bs = two_level_draws(A, B, af, seed=seed)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    slo, shi = np.percentile(bs, [2.5, 97.5])
    return dict(part="two_level", view=view, arm=arm, other=other, n_instances=len(d), n_seeds_arm=A.shape[1],
                n_seeds_other=B.shape[1], mean_arm=float(A.mean()), mean_other=float(B.mean()),
                mean_diff=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
                share_af=float(d.mean() / af.mean()), share_af_low=float(slo), share_af_high=float(shi))


def mirrored(row):
    """The same two-level result with the two policies swapped (one set of draws per pair)."""
    return dict(row, arm=row["other"], other=row["arm"], n_seeds_arm=row["n_seeds_other"],
                n_seeds_other=row["n_seeds_arm"], mean_arm=row["mean_other"], mean_other=row["mean_arm"],
                mean_diff=-row["mean_diff"], ci_low=-row["ci_high"], ci_high=-row["ci_low"],
                share_af=-row["share_af"], share_af_low=-row["share_af_high"], share_af_high=-row["share_af_low"])


def seed_rows(table, view, arm):
    """Each seed of `arm` alone against the other 17 panel policies: two-sided paired Wilcoxon signed-rank
    tests on instance means, Bonferroni x17 and Holm within the seed's 17 tests. A seed passes a test when
    its Bonferroni p is below 0.05 and it is the cheaper policy (negative rank-biserial correlation)."""
    rows = []
    for s in seed_cols(table, arm):
        res = []
        for o in [p for p in PANEL if p != arm]:
            d = (table[s] - table[o]).to_numpy()
            p = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
            res.append(dict(part="seed", view=view, arm=arm, seed=s, other=o, n_instances=len(d),
                            mean_arm=float(table[s].mean()), mean_other=float(table[o].mean()),
                            mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                            win_rate=float(np.mean(d < 0)), rank_biserial=rank_biserial(d),
                            p_wilcoxon=p, p_bonferroni=min(1.0, p * PANEL_FACTOR)))
        for r, ph in zip(res, holm([r["p_wilcoxon"] for r in res])):
            r.update(p_holm=float(ph), passes=bool(r["p_bonferroni"] < 0.05 and r["rank_biserial"] < 0))
        rows += res
    return rows


def pairing_widths(tables, n_boot=N_BOOT_EXT, seed=0):
    """Set A: 95% bootstrap interval of the mean difference between each learner (mean over its seeds)
    and each other panel policy, with the instances resampled jointly for both policies (paired, as in every
    test) and separately for each (unpaired). The width ratio says how much the pairing narrows the interval."""
    rows = []
    for view, t in tables.items():
        for ref in ("G", "P"):
            for o in [p for p in PANEL if p != ref]:
                a, b = t[ref].to_numpy(), t[o].to_numpy()
                rng = np.random.default_rng(seed)
                i, j = rng.integers(0, len(a), (n_boot, len(a))), rng.integers(0, len(a), (n_boot, len(a)))
                pl, ph = np.percentile((a[i] - b[i]).mean(1), [2.5, 97.5])
                ul, uh = np.percentile(a[i].mean(1) - b[j].mean(1), [2.5, 97.5])
                rows.append(dict(view=view, reference=ref, other=o, n_instances=len(a), mean_diff=float((a - b).mean()),
                                 paired_low=float(pl), paired_high=float(ph), paired_width=float(ph - pl),
                                 unpaired_low=float(ul), unpaired_high=float(uh), unpaired_width=float(uh - ul),
                                 width_ratio=float((uh - ul) / (ph - pl)) if ph > pl else float("nan")))
    return pd.DataFrame(rows)


def panel_ext(set_name, block="test", skip_done=False):
    """C2 for one set: writes eval/stats/<set>_panelext.csv (long table; column 'part' is panel_provision,
    two_level or seed) and the provision-view Friedman results in <set>_panelext.json."""
    stem = f"{set_name}_panelext" if block == "test" else f"{set_name}_{block}_panelext"
    out = EVAL_DIR / "stats" / f"{stem}.csv"
    if skip_done and out.exists() and out.with_suffix(".json").exists():
        print(f"{set_name}: {out.name} exists, skipped")
        return
    df = load_set(set_name, block)
    if df is None:
        raise SystemExit(f"no results for {set_name}")
    seen = (set_name, block) in SEEN_BEFORE_PLAN
    meta = dict(set=set_name, block=block, seen_before_plan=seen, n_boot=N_BOOT_EXT, panel_factor=PANEL_FACTOR,
                c_v="Problem.C_free_vax of each instance", provision={})
    rows = []
    tables = view_tables(df, set_name)
    for view, t in tables.items():
        arm_cols = {"G": seed_cols(t, "G"), "P": seed_cols(t, "P")}
        assert all(len(c) == 5 for c in arm_cols.values()), f"{set_name}: panel arms need five seeds, got {arm_cols}"
        t = t[PANEL + arm_cols["G"] + arm_cols["P"]]
        assert t.notna().all().all(), f"{set_name} ({view}): panel incomplete"
        if view == "provision":
            for ref in ("G", "P"):
                res, m = paired_tests(t, ref, [p for p in PANEL if p != ref], n_boot=N_BOOT_EXT)
                meta["provision"][ref] = m
                for r in res.to_dict("records"):
                    r["mean_arm"] = r.pop("mean_ref")
                    rows.append(dict(part="panel_provision", view=view, arm=ref, **r))
        for arm in ("G", "P"):
            for o in [p for p in PANEL if p != arm]:
                if (arm, o) == ("P", "G"):
                    continue  # the G-against-P draws give both directions
                rows.append(two_level_row(t, arm_cols[arm], arm_cols.get(o, [o]), view, arm, o))
        rows.append(mirrored(next(r for r in rows if r["part"] == "two_level" and r["view"] == view
                                  and (r["arm"], r["other"]) == ("G", "P"))))
        rows += seed_rows(t, view, "G") + seed_rows(t, view, "P")
    res = pd.DataFrame(rows)
    res.insert(0, "seen_before_plan", seen)
    res.insert(0, "set", set_name)
    if not (atomic_write_text(out, res.to_csv(index=False))
            and atomic_write_text(out.with_suffix(".json"), json.dumps(meta, indent=2))):
        raise SystemExit(f"could not write {out}")
    if set_name == "set_A_main" and block == "test":
        widths = pairing_widths(tables)
        if not atomic_write_text(EVAL_DIR / "stats" / "setA_pairing_widths.csv", widths.to_csv(index=False)):
            raise SystemExit("could not write setA_pairing_widths.csv")
        print(f"pairing: median width ratio unpaired/paired {widths['width_ratio'].median():.2f} "
              f"(range {widths['width_ratio'].min():.2f}-{widths['width_ratio'].max():.2f})")
    tl = res[(res["part"] == "two_level") & res["other"].isin(["all_free", "network_heuristic", "G", "P"])]
    print(f"{set_name}: two-level intervals ({N_BOOT_EXT:,} resamples)")
    print(tl[["view", "arm", "other", "mean_arm", "mean_other", "mean_diff", "ci_low", "ci_high"]]
          .round(1).to_string(index=False))
    passes = res[res["part"] == "seed"].groupby(["view", "arm", "other"])["passes"].sum()
    print("seeds (of 5) passing against all-free and the H = 10 heuristic:")
    print(passes[passes.index.get_level_values("other").isin(["all_free", "network_heuristic"])].to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select").add_argument("--run", help="one finished run, e.g. ppo_G_s1")
    sub.add_parser("oracle")
    sub.add_parser("curves")
    s = sub.add_parser("stats")
    s.add_argument("set_name")
    s.add_argument("--reference", default="G")
    s.add_argument("--block", default="test")
    pe = sub.add_parser("panel-ext")
    pe.add_argument("set_name", nargs="?")
    pe.add_argument("--all", action="store_true", help="the 11 panel sets; a set with output files is skipped")
    pe.add_argument("--block", default="test")
    args = ap.parse_args()
    if args.cmd == "select":
        sel = select_checkpoints(args.run)
        print(pd.DataFrame(sel).T[["arm", "selected_step", "selected_cost", "final_step", "final_cost"]])
    elif args.cmd == "curves":
        print(validation_curves())
    elif args.cmd == "oracle":
        oracle, best = choose_constant_vectors()
        print(f"oracle choices for {len(oracle)} instances; deployable vector {best}")
    elif args.cmd == "panel-ext":
        names = PANEL_SETS if args.all else [args.set_name]
        if not all(names):
            raise SystemExit("give a set name or --all")
        for name in names:
            panel_ext(name, args.block, skip_done=args.all)
    else:
        df = load_set(args.set_name, args.block)
        if df is None:
            raise SystemExit(f"no results for {args.set_name}")
        table = instance_means(df, arms=True)
        others = [p for p in PANEL if p != args.reference]
        res, meta = paired_tests(table, args.reference, others)
        print(json.dumps(meta, indent=2))
        print(res.sort_values("mean_other").to_string(index=False))
        out = EVAL_DIR / "stats" / f"{args.set_name}_{args.block}_vs_{args.reference}.csv"
        atomic_write_text(out, res.to_csv(index=False))
        atomic_write_text(out.with_suffix(".json"), json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
