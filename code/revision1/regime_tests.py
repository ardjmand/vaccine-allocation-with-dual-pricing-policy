"""
Regime tests of the analysis plan, Section 12.3, and the common
definitions of Section 12.2, which by_set.py, threshold_analysis.py and meanfield_summary.py import.

    python -B -m revision1.regime_tests        # run from code/; writes RUN/eval/stats/regime_tests.json

Specification: the analysis plan, Section 12 (fixed 2026-12-10 16:33).
The four regime hypotheses were named (2026-12-02) before Sets B-D were opened; Section 12
specified the tests after Sets B-D were opened (2026-12-07), so the paper labels them "specified
after Sets B-D were opened (2026-12-07)". This script implements Section 12.3 and makes no other
choice. It runs once, and the result is reported whatever it shows.

The 18 tests, in the order of Section 12.3, with one Holm pass (m = 18, family-wise error 0.05):
- H-C1 (RT1-RT4, Set C): within-block Spearman of the gap to all-free and the paid uptake u,
  10,000 permutations of u within the 5 blocks; stated direction rho-bar < 0;
- H-C2 (RT5-RT6, Set C): within-block Spearman of the share free and the mean price sensitivity,
  10,000 permutations of the mean price sensitivity within the blocks; stated direction rho-bar > 0;
- H-D1 (RT7-RT10, Set D): exact Wilcoxon signed-rank test of the gap at mean degree 4 minus the gap at
  mean degree 10 over the 18 (replicate, topology) pairs; stated direction r_rb < 0;
- Set B (RT11-RT18): Kruskal-Wallis test of the gap to all-free and of the gap to the H = 10
  heuristic between the stable, borderline and unstable strata (no direction).
Learners G = G_s1-s5 and P = P_s1-s5, each tested on its own; the 10-seed arms (with GN and PN) are
descriptive. Cost views: net cost, and the provision view (net cost plus c_V per paid dose).

A part file that is missing or holds other episodes than expected stops the script with exit code 2
before anything is computed. The output is written atomically; nothing is written to eval/trust or
eval/guidance.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

from figure_utils import load_parts  # noqa: E402
from revision1 import guidance_tests  # noqa: E402
from revision1.guidance_tests import groups_of, holm, perm_rho, plain, rho_bar, spearman  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

# ---------------------------------------------------------------- Section 12.2: common definitions

SPEC = "the analysis plan, Section 12, fixed 2026-12-10 16:33"
GEN = 20261210          # the permutations of test j draw from numpy.random.default_rng([GEN, j])
N_PERM = 10_000
ZERO = 1e-6             # a paired difference of relative gaps with |delta| <= 1e-6 counts as 0
ALPHA = 0.05
M_REGIME = 18
assert guidance_tests.N_PERM == N_PERM   # perm_rho draws N_PERM permutations

AF, H10, H30 = "all_free", "network_heuristic", "network_heuristic_H30"
VIEWS = ("net", "prov")
VIEW_NAMES = {"net": "net cost", "prov": "provision view"}
SET_A = "set_A_main"
SET_B = ("set_B_stable", "set_B_borderline", "set_B_unstable")
SET_C, SET_D = "set_C_threshold_grid", "set_D_topology_grid"
STATS_DIR, SUMMARY_DIR = EVAL_DIR / "stats", EVAL_DIR / "summary"

SEEDS = {arm: [f"{arm}_s{i}" for i in range(1, 6)] for arm in ("G", "P", "GN", "PN")}
LEARNERS = {"G": SEEDS["G"], "P": SEEDS["P"]}                                  # tested
TEN = {"G": SEEDS["G"] + SEEDS["GN"], "P": SEEDS["P"] + SEEDS["PN"]}           # descriptive

DATA_LABELS = {
    "sets_B_D": "Sets B-D: specified after Sets B-D were opened (2026-12-07); the hypotheses were named "
                "before (2026-12-02). Never 'fixed before'.",
    "set_A": "Set A rows of G_s1-s5, P_s1-s5, all-free and the H = 10 heuristic: data seen before the "
             "analysis plan.",
}


class Refused(Exception):
    """A part file that a script needs is missing or holds other episodes than expected."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata(script, data_labels):
    """The record of Section 12.7: specification, data labels, script hashes, time of writing."""
    return dict(specification=SPEC, data_labels=data_labels,
                script=Path(script).name, script_sha256=sha256(script),
                common_module_sha256=sha256(__file__),
                created=datetime.now().isoformat(timespec="seconds"))


def features(set_name):
    """Instance features of Section 12.2, in problem-set order, from the problem pickle
    (revision1.evaluate_sets.load_set): c_V, c_I, the paid price p_bar, the graph keys, the Set C/D
    grid keys, eta, mu, the threshold flag, d_g and p_threshold_g; u = mean over the groups of
    exp(-d_g p_bar) (the u of S-pat1) and d_bar = mean of d_g."""
    from revision1.evaluate_sets import load_set
    rows, ids = [], []
    for p in load_set(set_name).problems:
        md = p.metadata
        d = np.asarray(md["d_g"], float) if "d_g" in md else None
        ids.append(p.problem_id)
        rows.append(dict(
            c_v=float(p.C_free_vax), c_i=float(p.C_illness), p_bar=float(p.p_paid),
            avg_deg=float(p.avg_deg), topology=str(p.network_type), K=int(p.K),
            block=md.get("grid_block"), rep=md.get("grid_rep"),
            eta=md.get("eta"), mu=md.get("mu"), threshold_exists=md.get("threshold_exists"),
            d_g=d, p_threshold_g=np.asarray(md["p_threshold_g"], float) if "p_threshold_g" in md else None,
            u=float(np.mean(np.exp(-d * p.p_paid))) if d is not None else None,
            d_bar=float(d.mean()) if d is not None else None))
    assert len(set(ids)) == len(ids), f"instance IDs repeat within {set_name}"
    return pd.DataFrame(rows, index=pd.Index(ids, name="instance"))


def group_shares(actions, k):
    """Share of the epochs of one episode in which each group is designated free; NaN without epochs."""
    if not actions:
        return np.full(k, np.nan)
    epochs = actions.split(";")
    assert all(len(a) == k for a in epochs), f"an epoch does not have {k} characters"
    return (np.frombuffer("".join(epochs).encode(), np.uint8).reshape(len(epochs), k) == ord("1")).mean(0)


def episode_table(set_name, labels, ids, block="test", k=None):
    """Per (label, instance): mean net cost, provision cost and share free over the test episodes
    0..EPISODES[set] - 1, the number of episodes without an epoch, and with k the share free of each of
    the k groups (columns f0..f{k-1}). Raises Refused unless every (label, instance) has exactly
    those episodes."""
    from revision1.evaluate_sets import EPISODES
    n_ep = EPISODES[set_name]
    try:
        df = load_parts(set_name, labels, block=block, complete=False)
    except (ValueError, FileNotFoundError) as e:
        raise Refused(f"Refused: {e}")
    df = df[df["instance"].isin(set(ids))].copy()   # e.g. the first 20 instances of the step-size check
    want = {(i, e) for i in ids for e in range(n_ep)}
    bad = []
    for label in labels:
        rows = df.loc[df["label"] == label]
        keys = list(zip(rows["instance"], rows["episode"].astype(int)))
        if len(keys) != len(want) or set(keys) != want:
            bad.append(f"  {set_name}/{block}/{label}: {len(want - set(keys))} expected (instance, episode) "
                       f"rows missing, {len(set(keys) - want)} unexpected, {len(keys) - len(set(keys))} repeated")
    if bad:
        raise Refused("Refused: part files are missing or hold other episodes; nothing was computed.\n"
                      + "\n".join(bad))
    df["no_epoch"] = df["actions"] == ""
    if k:
        shares = np.array([group_shares(a, k) for a in df["actions"]])
        for j in range(k):
            df[f"f{j}"] = shares[:, j]
    cols = dict(net=("net_cost", "mean"), prov=("provision_cost", "mean"), free=("free_frac", "mean"),
                no_epoch=("no_epoch", "sum"), vax_paid=("vax_paid", "sum"))
    cols.update({f"f{j}": (f"f{j}", "mean") for j in range(k or 0)})   # mean skips episodes without epochs
    return df.groupby(["label", "instance"]).agg(**cols)


def mat(tab, labels, col, ids):
    """Instances (in the order of ids) x labels."""
    return tab[col].unstack("label").loc[list(ids), list(labels)].to_numpy(float)


def all_free(tab, ids):
    """AF_i, the same in both views: all-free has no paid doses."""
    assert tab.loc[AF, "vax_paid"].sum() == 0, "all-free has paid doses"
    return mat(tab, [AF], "net", ids)[:, 0]


def gap(tab, labels, ref, view, ids):
    """r_i(X, R) = (X_i - R_i) / AF_i in the view; X is the mean over `labels` (a learner's seeds)."""
    af = all_free(tab, ids)
    x = mat(tab, labels, view, ids).mean(1)
    r = af if ref == AF else mat(tab, [ref], view, ids)[:, 0]
    return (x - r) / af


def perm_test(x, y, grp, j):
    """rho-bar of x and y within the groups, with the two-sided p of 10,000 permutations of y within
    the groups."""
    return perm_rho(np.asarray(x, float), np.asarray(y, float), grp, np.random.default_rng([GEN, j]))


def refuse_on_error(fn):
    """Run fn; a Refused exception prints its report and exits with code 2."""
    try:
        return fn()
    except Refused as e:
        print(e)
        sys.exit(2)


def write_json(path, obj):
    if not atomic_write_text(path, json.dumps(plain(obj), indent=1)):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")


# ---------------------------------------------------------------- Section 12.3: the regime tests

def exact_signed_rank(delta):
    """Exact Wilcoxon signed-rank test: zeros (|delta| <= 1e-6) dropped and counted;
    mid-ranks of |delta|; T+ over all 2^n sign vectors; p = min(1, 2 min(#{T >= T_obs}, #{T <= T_obs}) / 2^n);
    matched-pairs rank-biserial r_rb = (T+ - T-) / (T+ + T-)."""
    delta = np.asarray(delta, float)
    nz = delta[np.abs(delta) > ZERO]
    n = len(nz)
    out = dict(n=len(delta), zeros_dropped=int(len(delta) - n), median_delta=float(np.median(delta)))
    if n == 0:
        return dict(out, t_plus=0.0, rank_biserial=0.0, p=1.0)
    r = stats.rankdata(np.abs(nz))
    t_obs = float(r[nz > 0].sum())
    signs = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    T = signs @ r   # mid-ranks are multiples of 0.5, so the sums are exact
    p = min(1.0, 2 * min(int((T >= t_obs).sum()), int((T <= t_obs).sum())) / 2 ** n)
    t_minus = float(r.sum()) - t_obs
    return dict(out, t_plus=t_obs, rank_biserial=(t_obs - t_minus) / (t_obs + t_minus), p=float(p))


def kruskal(groups):
    """Kruskal-Wallis H with the tie correction over the strata; effect size eps^2 = H / (n - 1).
    H is undefined (None) when every value is the same, e.g. a seed that equals all-free everywhere."""
    n = sum(len(g) for g in groups)
    if np.ptp(np.concatenate(groups)) == 0:
        return dict(n=n, H=None, epsilon_sq=None, p=None, note="every value is the same; H is undefined")
    h, p = stats.kruskal(*groups)
    return dict(n=n, H=float(h), epsilon_sq=float(h / (n - 1)), p=float(p))


def load():
    """Every part file of the 18 tests, checked before anything is computed."""
    f = {s: features(s) for s in SET_B + (SET_C, SET_D)}
    labels = TEN["G"] + TEN["P"] + [AF]
    tabs = {s: episode_table(s, labels + [H10], f[s].index) for s in SET_B}
    tabs[SET_C] = episode_table(SET_C, labels, f[SET_C].index)
    tabs[SET_D] = episode_table(SET_D, labels, f[SET_D].index)
    return f, tabs


def regime_tests(f, tabs):
    fc, fd = f[SET_C], f[SET_D]
    ids_c, ids_d = fc.index, fd.index
    grp_c = groups_of(fc["block"].to_numpy(int))
    assert len(grp_c) == 5 and all(len(g) == 36 for g in grp_c), "Set C: 5 blocks of 36 instances"
    u, d_bar = fc["u"].to_numpy(float), fc["d_bar"].to_numpy(float)
    assert set(fd["avg_deg"]) == {4.0, 7.0, 10.0}
    tests = []

    def add(**t):
        tests.append(t)

    # H-C1: RT1 G net, RT2 G provision, RT3 P net, RT4 P provision
    j = 0
    for arm in ("G", "P"):
        for view in VIEWS:
            j += 1
            y = gap(tabs[SET_C], LEARNERS[arm], AF, view, ids_c)
            rho, p = perm_test(y, u, grp_c, j)
            per_seed = {lab: float(rho_bar([(gap(tabs[SET_C], [lab], AF, view, ids_c)[g], u[g]) for g in grp_c]))
                        for lab in LEARNERS[arm]}
            rho10, p10 = perm_test(gap(tabs[SET_C], TEN[arm], AF, view, ids_c), u, grp_c, j + 100)
            add(id=f"RT{j}", j=j, hypothesis="H-C1", learner=arm, view=view, set=SET_C,
                outcome="r_i(L, AF)", feature="u (mean paid uptake)", n=len(y), statistic_name="rho_bar",
                statistic=rho, direction="rho_bar < 0", in_stated_direction=bool(rho < 0), p=p,
                per_block=[float(spearman(y[g], u[g])) for g in grp_c], per_seed=per_seed,
                ten_seeds=dict(label="descriptive", generator_j=j + 100, statistic=rho10, p=p10))

    # H-C2: RT5 G, RT6 P (the share free has no cost view)
    for arm in ("G", "P"):
        j += 1
        s = mat(tabs[SET_C], LEARNERS[arm], "free", ids_c).mean(1)
        rho, p = perm_test(s, d_bar, grp_c, j)
        per_seed = {lab: float(rho_bar([(mat(tabs[SET_C], [lab], "free", ids_c)[g, 0], d_bar[g]) for g in grp_c]))
                    for lab in LEARNERS[arm]}
        rho10, p10 = perm_test(mat(tabs[SET_C], TEN[arm], "free", ids_c).mean(1), d_bar, grp_c, j + 100)
        add(id=f"RT{j}", j=j, hypothesis="H-C2", learner=arm, view=None, set=SET_C,
            outcome="s_i(L) (share free)", feature="d_bar (mean price sensitivity)", n=len(s),
            statistic_name="rho_bar", statistic=rho, direction="rho_bar > 0", in_stated_direction=bool(rho > 0),
            p=p, per_block=[float(spearman(s[g], d_bar[g])) for g in grp_c], per_seed=per_seed,
            ten_seeds=dict(label="descriptive", generator_j=j + 100, statistic=rho10, p=p10))

    # H-D1: RT7 G net, RT8 G provision, RT9 P net, RT10 P provision (no generator: exact test)
    def deltas(y):
        pairs = {}
        for (rep, top, deg), yi in zip(fd[["rep", "topology", "avg_deg"]].itertuples(index=False), y):
            pairs.setdefault((int(rep), top), {})[deg] = yi
        assert len(pairs) == 18 and all(set(v) == {4.0, 7.0, 10.0} for v in pairs.values())
        return np.array([v[4.0] - v[10.0] for _, v in sorted(pairs.items())])   # degree 7 is not used

    for arm in ("G", "P"):
        for view in VIEWS:
            j += 1
            res = exact_signed_rank(deltas(gap(tabs[SET_D], LEARNERS[arm], AF, view, ids_d)))
            per_seed = {}
            for lab in LEARNERS[arm]:
                r1 = exact_signed_rank(deltas(gap(tabs[SET_D], [lab], AF, view, ids_d)))
                per_seed[lab] = dict(t_plus=r1["t_plus"], rank_biserial=r1["rank_biserial"])
            r10 = exact_signed_rank(deltas(gap(tabs[SET_D], TEN[arm], AF, view, ids_d)))
            add(id=f"RT{j}", j=None, hypothesis="H-D1", learner=arm, view=view, set=SET_D,
                outcome="delta = r(L, AF) at mean degree 4 minus r(L, AF) at mean degree 10",
                n=res["n"], zeros_dropped=res["zeros_dropped"], statistic_name="T_plus",
                statistic=res["t_plus"], rank_biserial=res["rank_biserial"], median_delta=res["median_delta"],
                direction="r_rb < 0", in_stated_direction=bool(res["rank_biserial"] < 0), p=res["p"],
                per_seed=per_seed,
                ten_seeds=dict(label="descriptive", t_plus=r10["t_plus"], rank_biserial=r10["rank_biserial"],
                               zeros_dropped=r10["zeros_dropped"], p=r10["p"]))

    # Set B: RT11-RT14 for G (gap to AF net, provision; gap to H10 net, provision), RT15-RT18 for P
    def strata(labels, ref, view):
        return [gap(tabs[s], labels, ref, view, f[s].index) for s in SET_B]

    for arm in ("G", "P"):
        for ref in (AF, H10):
            for view in VIEWS:
                j += 1
                ys = strata(LEARNERS[arm], ref, view)
                assert [len(y) for y in ys] == [30, 30, 30]
                res = kruskal(ys)
                assert res["H"] is not None, "the outcome is the same on every instance"
                per_seed = {lab: kruskal(strata([lab], ref, view))["H"] for lab in LEARNERS[arm]}
                r10 = kruskal(strata(TEN[arm], ref, view))
                add(id=f"RT{j}", j=None, hypothesis="Set B", learner=arm, view=view, set=list(SET_B),
                    outcome=f"r_i(L, {'AF' if ref == AF else 'H10'})", reference=ref, n=res["n"],
                    statistic_name="H (Kruskal-Wallis)", statistic=res["H"], epsilon_sq=res["epsilon_sq"],
                    direction=None, in_stated_direction=None, p=res["p"],
                    per_stratum={s: dict(median=float(np.median(y)), mean=float(np.mean(y)))
                                 for s, y in zip(SET_B, ys)},
                    per_seed=per_seed,
                    ten_seeds=dict(label="descriptive", statistic=r10["H"], epsilon_sq=r10["epsilon_sq"],
                                   p=r10["p"]))

    assert [t["id"] for t in tests] == [f"RT{i}" for i in range(1, M_REGIME + 1)]
    for t, ph in zip(tests, holm([t["p"] for t in tests])):
        t.update(p_holm=float(ph), p_bonferroni=float(min(1.0, M_REGIME * t["p"])),
                 significant=bool(ph < ALPHA))
    return tests


def decision(tests):
    """Section 12.3, Decision: one result per hypothesis, learner (and Set B outcome)."""
    def verdict(ts):
        sig = [t for t in ts if t["significant"]]
        against = [t for t in sig if t["in_stated_direction"] is False]
        where = lambda xs: " and the ".join(VIEW_NAMES[t["view"]] for t in xs if t["view"])  # noqa: E731
        if against:
            return "significant against the stated direction" + (f" under the {where(against)}" if where(against)
                                                                 else "") + "; not confirmed"
        if sig and len(sig) == len(ts):
            return "confirmed"
        if sig:
            return f"not confirmed (significant under the {where(sig)} only)"
        return "not confirmed"

    out = []
    for hyp, key in (("H-C1", None), ("H-C2", None), ("H-D1", None), ("Set B", "reference")):
        for arm in ("G", "P"):
            sel = [t for t in tests if t["hypothesis"] == hyp and t["learner"] == arm]
            for ref in sorted({t.get(key) for t in sel}, key=str):
                ts = [t for t in sel if t.get(key) == ref]
                row = dict(hypothesis=hyp, learner=arm, tests=[t["id"] for t in ts], result=verdict(ts))
                if key:
                    row["outcome"] = ts[0]["outcome"]
                out.append(row)
    return out


def main():
    argparse.ArgumentParser(description="Regime tests of the analysis plan, Section 12.3").parse_args()
    f, tabs = refuse_on_error(load)
    tests = regime_tests(f, tabs)
    no_epoch = {s: int(t["no_epoch"].sum()) for s, t in tabs.items()}
    res = dict(
        family="regime tests: their own family (Holm over m = 18, family-wise error 0.05; Bonferroni x18 "
               "printed beside each Holm p); they enter no other family",
        **metadata(__file__, [DATA_LABELS["sets_B_D"]]),
        learners=dict(tested=LEARNERS, descriptive_ten_seeds=TEN),
        episodes_without_epoch=no_epoch, holm_m=M_REGIME, tests=tests, decisions=decision(tests))
    write_json(STATS_DIR / "regime_tests.json", res)
    print(f"\n{'test':5s} {'hyp':6s} {'L':2s} {'view':5s} {'n':>4s} {'statistic':>10s} {'p':>9s} {'Holm p':>9s}"
          f" {'Bonf p':>9s}")
    for t in tests:
        print(f"{t['id']:5s} {t['hypothesis']:6s} {t['learner']:2s} {str(t['view']):5s} {t['n']:4d} "
              f"{t['statistic']:10.4f} {t['p']:9.4g} {t['p_holm']:9.4g} {t['p_bonferroni']:9.4g}")
    for d in res["decisions"]:
        print(f"{d['hypothesis']:6s} {d['learner']} {d.get('outcome', ''):12s} {d['result']}")


if __name__ == "__main__":
    main()
