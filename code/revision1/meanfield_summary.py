"""
Mean-field summaries.

    python -B -m revision1.meanfield_summary            # run from code/; all three parts
    python -B -m revision1.meanfield_summary table      # (ii) Table S1.2 and the Figure 3 data
    python -B -m revision1.meanfield_summary gain       # (i) mean-field error against the gain of the guided agents
    python -B -m revision1.meanfield_summary dt         # (iii) step-size check

Outputs in RUN/eval/summary (written atomically):

(ii) mf_table_S1_2.csv and mf_fig3.csv, from the 15 (topology, N) cells of the mean-field validation
    (RUN/eval/meanfield/<topology>_N<N>_metrics.csv and _traj.csv; 5 draws x 2 fixed actions per cell,
    100 episodes each). mf_table_S1_2.csv, one row per grouping, quantity and metric, gives the
    median and the interquartile range (numpy linear interpolation) over the (instance, action) pairs:
    grouping "N" (30 pairs at each N), "N_topology" (10 pairs) and "topology" (50 pairs). Quantities:
    node, group and coarse (each prediction against the mean of the simulated episodes; node is the
    error of the closure), node_vs_group (aggregation to groups), group_vs_coarse (one Euler step per
    decision interval) and simulation. Metrics: rmse_S, rmse_I, rmse_V over epochs 1-50 and rmse_*_10
    over epochs 1-10 (the H = 10 heuristic's lookahead), the signed relative errors relerr_inf and
    relerr_vax of the cumulative infection events and doses per person at epoch 50, and for the
    simulation extinct50_pct (episodes with no one infected at epoch 50, %) and mc_se_I. The columns of
    the metrics files are taken from those files; the others come from the trajectories.
    mf_fig3.csv: panel "traj", the population S, I and V shares at epochs 0-50 for action 11000
    (groups 1 and 2 free) and N = 100, 500 and 2,000, for every (draw, topology): the mean, 2.5 and
    97.5 percentiles of the 100 episodes and the three predictions; panel "rmse", the RMSE of the
    infected share of every (instance, action) pair and prediction. The column representative marks
    the (draw, topology) whose group-level RMSE of the infected share under action 11000, averaged over
    N = 100, 500 and 2,000, is the median of the 15 (a rule fixed before the figure is drawn).

(i) mf_error_gain.json: fixed 2026-12-10 16:33, outside every
    family. Per instance of Set A and the three B strata (190), the error of the coarse group-level
    prediction in the stage cost over the first 10 decision intervals under the all-paid vector
    (RUN/eval/meanfield/bench/<set>/traj.csv, 20 episodes), scaled by the simulated gross flow, against
    the guided agents' gain over the H = 10 heuristic, g_i = (H10_i - G_i) / AF_i on the test episodes
    (G = mean of G_s1-s5). Within-set Spearman, 10,000 permutations of the error within the sets
    (in the order Set A, B-stable, B-borderline, B-unstable); MT1 net cost (j = 51), MT2 provision
    view (j = 52); supported when rho-bar > 0 and p < 0.05 under both views. Descriptive: the same for
    P (j = 53, 54), and the infection error against g under both views of g (j = 55, 56).

(iii) dt_check.csv: the first 20 Set A instances rerun with dt = 0.002 (block test__dt0.002) against
    the same instances and episodes 0-9 of the test block (dt = 0.01), for G_s1, all-free, all-paid and
    the H = 10 heuristic, in both views: the mean cost at each step, the mean paired difference
    (dt = 0.002 minus dt = 0.01) with a 95% percentile interval from 10,000 instance-bootstrap draws
    (numpy.random.default_rng([20261210, 61]); the same draws for every policy and view), the
    difference in % of the dt = 0.01 mean, the rank of each policy at each step and whether the order
    changes. The dt = 0.01 rows are Set A test rows: data seen before the analysis plan.

A missing input file, or a part file with other episodes than expected, stops the script with exit
code 2 before anything is computed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.guidance_tests import groups_of, spearman  # noqa: E402
from revision1.regime_tests import (  # noqa: E402
    AF, DATA_LABELS, GEN, H10, LEARNERS, SET_A, SET_B, SUMMARY_DIR, VIEWS, Refused, episode_table, features, mat,
    metadata, perm_test, refuse_on_error, write_json)
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

MF_DIR = EVAL_DIR / "meanfield"
TOPOLOGIES = ("renyi", "barabasi", "expo")
SIZES = (100, 300, 500, 1000, 2000)
METHODS = ("node", "group", "coarse")
COMPONENTS = {"node_vs_group": ("node", "group"), "group_vs_coarse": ("group", "coarse")}
FIG_SIZES, FIG_ACTION = (100, 500, 2000), "11000"
GAIN_SETS = (SET_A,) + SET_B                  # the order of the within-set groups
GAIN_EPOCH, GAIN_ACTION = 10, "00000"
J_GAIN = {("G", "net"): 51, ("G", "prov"): 52, ("P", "net"): 53, ("P", "prov"): 54}
J_INF = {"net": 55, "prov": 56}
DT_BLOCK, DT_N, DT_LABELS = "test__dt0.002", 20, ("G_s1", AF, "all_paid", H10)
N_BOOT, J_DT = 10_000, 61


def write_csv(df, name):
    path = SUMMARY_DIR / name
    if not atomic_write_text(path, df.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")


# ---------------------------------------------------------------- (ii) Table S1.2 and Figure 3

def load_cells():
    paths = [(MF_DIR / f"{t}_N{n}_metrics.csv", MF_DIR / f"{t}_N{n}_traj.csv") for t in TOPOLOGIES for n in SIZES]
    missing = [str(p) for pair in paths for p in pair if not p.exists()]
    if missing:
        raise Refused("Refused: mean-field cells missing:\n  " + "\n  ".join(missing))
    metrics = pd.concat([pd.read_csv(m, dtype={"action": str}) for m, _ in paths], ignore_index=True)
    traj = pd.concat([pd.read_csv(t, dtype={"action": str}) for _, t in paths], ignore_index=True)
    traj = traj[traj["scope"] == "all"]
    assert len(metrics) == 75 * 2 * 3 and metrics.groupby("N").size().eq(90).all()
    assert (metrics["n_episodes"] == 100).all()
    return metrics, traj


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def pair_metrics(metrics, traj):
    """One row per (instance, action) and quantity; the metrics files give node/group/coarse over
    epochs 1-50 and the simulation columns, the trajectories the rest."""
    rows = []
    keys = ["instance", "draw", "topology", "N", "action"]
    for key, d in traj.groupby(keys, sort=False):
        d = d.sort_values("epoch")
        e50, e10, last = d[d.epoch > 0], d[(d.epoch > 0) & (d.epoch <= 10)], d.iloc[-1]
        assert int(last.epoch) == 50 and len(e50) == 50
        base = dict(zip(keys, key))
        for meth in METHODS:
            m = metrics[(metrics.instance == key[0]) & (metrics.action == key[4]) & (metrics.method == meth)]
            assert len(m) == 1
            m = m.iloc[0]
            rows.append(dict(base, quantity=meth, rmse_S=m.rmse_S, rmse_I=m.rmse_I, rmse_V=m.rmse_V,
                             **{f"rmse_{c}_10": rmse(e10[f"{c}_{meth}"], e10[f"{c}_mean"]) for c in "SIV"},
                             relerr_inf=m.relerr_inf, relerr_vax=m.relerr_vax))
        for comp, (a, b) in COMPONENTS.items():
            rows.append(dict(base, quantity=comp,
                             **{f"rmse_{c}": rmse(e50[f"{c}_{b}"], e50[f"{c}_{a}"]) for c in "SIV"},
                             **{f"rmse_{c}_10": rmse(e10[f"{c}_{b}"], e10[f"{c}_{a}"]) for c in "SIV"},
                             relerr_inf=last[f"cuminf_{b}"] / last[f"cuminf_{a}"] - 1,
                             relerr_vax=last[f"cumvax_{b}"] / last[f"cumvax_{a}"] - 1))
        m = metrics[(metrics.instance == key[0]) & (metrics.action == key[4]) & (metrics.method == "node")].iloc[0]
        rows.append(dict(base, quantity="simulation", extinct50_pct=100 * m.extinct50, mc_se_I=m.mc_se_I))
    return pd.DataFrame(rows)


def table_s1_2(pm):
    metric_cols = [c for c in pm.columns if c.startswith(("rmse_", "relerr_")) or c in ("extinct50_pct", "mc_se_I")]
    rows = []
    for grouping, by in (("N", ["N"]), ("N_topology", ["N", "topology"]), ("topology", ["topology"])):
        for key, d in pm.groupby(by + ["quantity"], sort=False):
            key = dict(zip(by + ["quantity"], key))
            for col in metric_cols:
                v = d[col].dropna().to_numpy(float)
                if not len(v):
                    continue
                q25, med, q75 = np.percentile(v, [25, 50, 75])
                rows.append(dict(grouping=grouping, N=key.get("N"), topology=key.get("topology"),
                                 quantity=key["quantity"], metric=col, n_pairs=len(v), median=med, q25=q25, q75=q75))
    return pd.DataFrame(rows)


def fig3_data(pm, traj):
    g = pm[(pm.quantity == "group") & (pm.action == FIG_ACTION) & pm.N.isin(FIG_SIZES)]
    score = g.groupby(["draw", "topology"])["rmse_I"].mean().sort_values(kind="stable")
    assert len(score) == 15
    rep = score.index[len(score) // 2]   # the median of 15
    t = traj[(traj.action == FIG_ACTION) & traj.N.isin(FIG_SIZES)]
    rows = []
    for c in "SIV":
        base = t[["draw", "topology", "N", "instance", "action", "epoch"]].assign(panel="traj", compartment=c)
        rows.append(base.assign(method="simulation", value=t[f"{c}_mean"], lo=t[f"{c}_lo"], hi=t[f"{c}_hi"]))
        rows += [base.assign(method=m, value=t[f"{c}_{m}"]) for m in METHODS]
    r = pm[pm.quantity.isin(METHODS)]
    rows.append(r[["draw", "topology", "N", "instance", "action"]].assign(
        panel="rmse", compartment="I", method=r["quantity"], value=r["rmse_I"]))
    df = pd.concat(rows, ignore_index=True)
    df["representative"] = (df["draw"] == rep[0]) & (df["topology"] == rep[1])
    cols = ["panel", "draw", "topology", "N", "instance", "action", "epoch", "compartment", "method", "value", "lo",
            "hi", "representative"]
    return df[cols], dict(draw=int(rep[0]), topology=rep[1], score=float(score.loc[rep]))


def run_table():
    metrics, traj = refuse_on_error(load_cells)
    pm = pair_metrics(metrics, traj)
    write_csv(table_s1_2(pm), "mf_table_S1_2.csv")
    fig, rep = fig3_data(pm, traj)
    write_csv(fig, "mf_fig3.csv")
    print(f"representative instance of Figure 3: draw {rep['draw']}, {rep['topology']} "
          f"(mean group-level RMSE of I {rep['score']:.4f})")


# ---------------------------------------------------------------- (i) Section 12.5

def load_gain():
    data = {}
    for s in GAIN_SETS:
        bench = MF_DIR / "bench" / s
        for name in ("metrics.csv", "traj.csv"):   # metrics.csv is written last: it marks a finished job
            if not (bench / name).exists():
                raise Refused(f"Refused: {bench / name} is missing")
        f = features(s)
        tab = episode_table(s, LEARNERS["G"] + LEARNERS["P"] + [AF, H10], f.index)
        tr = pd.read_csv(bench / "traj.csv", dtype={"action": str},
                         usecols=["instance", "action", "epoch", "scope", "cuminf_mean", "cumvax_mean",
                                  "cuminf_coarse", "cumvax_coarse"])
        tr = tr[(tr.scope == "all") & (tr.action == GAIN_ACTION) & (tr.epoch == GAIN_EPOCH)].set_index("instance")
        if tr.index.duplicated().any() or set(tr.index) != set(f.index):
            raise Refused(f"Refused: the bench trajectories of {s} do not hold one row per instance")
        data[s] = (f, tab, tr.loc[f.index])
    return data


def stage_cost_error(f, tr, view):
    """e_i = |C_sim - C_mf| / F_i over the first 10 intervals, all-paid vector, per person."""
    ci, cv, pb = (f[c].to_numpy(float) for c in ("c_i", "c_v", "p_bar"))
    inf_s, vax_s = tr["cuminf_mean"].to_numpy(float), tr["cumvax_mean"].to_numpy(float)
    inf_m, vax_m = tr["cuminf_coarse"].to_numpy(float), tr["cumvax_coarse"].to_numpy(float)
    dose = -pb if view == "net" else cv - pb
    c_sim, c_mf = ci * inf_s + dose * vax_s, ci * inf_m + dose * vax_m
    flow = ci * inf_s + pb * vax_s + (0 if view == "net" else cv * vax_s)
    keep = flow > 0
    return np.divide(np.abs(c_sim - c_mf), flow, out=np.full(len(flow), np.nan), where=keep), keep


def gain(tab, f, arm, view):
    af = mat(tab, [AF], "net", f.index)[:, 0]
    assert tab.loc[AF, "vax_paid"].sum() == 0
    return (mat(tab, [H10], view, f.index)[:, 0] - mat(tab, LEARNERS[arm], view, f.index).mean(1)) / af


def corr_test(xs, ys, keeps, j):
    """rho-bar over the sets of Spearman(g, e) within each set, e permuted within the sets."""
    g = np.concatenate([x[k] for x, k in zip(xs, keeps)])
    e = np.concatenate([y[k] for y, k in zip(ys, keeps)])
    sid = np.concatenate([np.full(k.sum(), i) for i, k in enumerate(keeps)])
    rho, p = perm_test(g, e, groups_of(sid), j)
    per_set = {s: dict(n=int(k.sum()), rho=float(spearman(x[k], y[k])))
               for s, x, y, k in zip(GAIN_SETS, xs, ys, keeps)}
    return dict(j=j, n=int(len(g)), dropped=int(sum((~k).sum() for k in keeps)), rho_bar=rho, p=p, per_set=per_set)


def run_gain():
    data = refuse_on_error(load_gain)
    tests, descriptive = [], {}
    for (arm, view), j in J_GAIN.items():
        errs = [stage_cost_error(f, tr, view) for f, _, tr in data.values()]
        gains = [gain(tab, f, arm, view) for f, tab, _ in data.values()]
        res = corr_test(gains, [e for e, _ in errs], [k for _, k in errs], j)
        res.update(learner=arm, seeds=LEARNERS[arm], view=view)
        if arm == "G":
            res["id"] = "MT1" if view == "net" else "MT2"
            tests.append(res)
        else:
            descriptive[f"P_{view}"] = dict(res, label="descriptive")
    for view, j in J_INF.items():
        inf = []
        for f, _, tr in data.values():
            s, m = tr["cuminf_mean"].to_numpy(float), tr["cuminf_coarse"].to_numpy(float)
            keep = s > 0
            inf.append((np.divide(np.abs(s - m), s, out=np.full(len(s), np.nan), where=keep), keep))
        gains = [gain(tab, f, "G", view) for f, tab, _ in data.values()]
        descriptive[f"infection_error_G_{view}"] = dict(
            corr_test(gains, [e for e, _ in inf], [k for _, k in inf], j), label="descriptive",
            error="|cuminf_mean - cuminf_coarse| / cuminf_mean", gain_view=view)
    supported = all(t["rho_bar"] > 0 and t["p"] < 0.05 for t in tests)
    res = dict(
        analysis="mean-field error in the stage cost against the guided agents' gain over the "
                 "H = 10 heuristic; outside every family",
        **metadata(__file__, [
            DATA_LABELS["set_A"],
            "Set B rows: opened on 2026-12-07. The infection errors of Set B entered S-pat4 (signed, against "
            "G10 - P10). The stage-cost error has not been computed before."]),
        source=dict(trajectories="RUN/eval/meanfield/bench/<set>/traj.csv", scope="all", action=GAIN_ACTION,
                    epoch=GAIN_EPOCH, episodes_per_instance=20, prediction="coarse",
                    gain_episodes="test episodes 0-9", sets=list(GAIN_SETS)),
        tests=tests, supported_both_views=supported,
        decision=("supported (rho-bar > 0 and p < 0.05 under both views)" if supported else
                  "not supported: the causal sentences on the mean-field error leave Sections 7 and 8"),
        descriptive=descriptive)
    write_json(SUMMARY_DIR / "mf_error_gain.json", res)
    for t in tests + list(descriptive.values()):
        print(f"{t.get('id', t.get('label'))} {t['learner'] if 'learner' in t else 'G'} {t.get('view', t.get('gain_view'))}: "
              f"rho-bar {t['rho_bar']:.4f}, p {t['p']:.4g}, n {t['n']}, dropped {t['dropped']}")
    print(res["decision"])


# ---------------------------------------------------------------- (iii) step size

def load_dt():
    f = features(SET_A)
    ids = list(f.index[:DT_N])
    return (episode_table(SET_A, list(DT_LABELS), ids, block="test"),
            episode_table(SET_A, list(DT_LABELS), ids, block=DT_BLOCK), ids)


def run_dt():
    base, fine, ids = refuse_on_error(load_dt)
    draws = np.random.default_rng([GEN, J_DT]).integers(0, len(ids), (len(ids), N_BOOT))
    rows = []
    for view in VIEWS:
        a, b = (mat(t, list(DT_LABELS), view, ids) for t in (base, fine))
        rank_a, rank_b = (pd.Series(x.mean(0)).rank(method="min").astype(int).to_numpy() for x in (a, b))
        for k, label in enumerate(DT_LABELS):
            d = b[:, k] - a[:, k]
            bd, ba = d[draws].mean(0), a[:, k][draws].mean(0)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            plo, phi = np.percentile(100 * bd / ba, [2.5, 97.5])
            rows.append(dict(view=view, policy=label, n_instances=len(ids), episodes=10,
                             mean_dt001=a[:, k].mean(), mean_dt0002=b[:, k].mean(), mean_diff=d.mean(),
                             diff_lo=lo, diff_hi=hi, diff_pct=100 * d.mean() / a[:, k].mean(), diff_pct_lo=plo,
                             diff_pct_hi=phi, rank_dt001=rank_a[k], rank_dt0002=rank_b[k],
                             order_same=bool((rank_a == rank_b).all()),
                             data_label="dt = 0.01 rows: Set A test rows, data seen before the analysis plan; "
                                        "dt = 0.002 rows: new"))
    df = pd.DataFrame(rows)
    write_csv(df, "dt_check.csv")
    print(df[["view", "policy", "mean_dt001", "mean_dt0002", "mean_diff", "diff_lo", "diff_hi", "diff_pct",
              "rank_dt001", "rank_dt0002", "order_same"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def main():
    ap = argparse.ArgumentParser(description="Mean-field summaries (C8)")
    ap.add_argument("part", nargs="?", choices=["table", "gain", "dt", "all"], default="all")
    args = ap.parse_args()
    if args.part in ("table", "all"):
        run_table()
    if args.part in ("gain", "all"):
        run_gain()
    if args.part in ("dt", "all"):
        run_dt()


if __name__ == "__main__":
    main()
