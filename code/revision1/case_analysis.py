"""
Case-study analysis for revision 1.

    python -m revision1.case_analysis fit --base <b>                   # Sections 3.3, 3.6, 3.7; always exits 0
    python -m revision1.case_analysis choose --calib <h>               # best constant vectors (4.2); always exits 0
    python -m revision1.case_analysis report --calib <h> --fixed-only  # every table without the learned rows
    python -m revision1.case_analysis report --calib <h>               # all rows; only once eval/guidance/GF.json exists

fit reads the coverage runs of the 33-value eta grid (case_eval calib) and fits eta: main = October
coverage of the free groups (0-4, 5-17, 65+) under the age-tiered rule; the two readings = all five
groups under the age-tiered rule and under all-free; information only = the free groups at day 50. It
also computes the fixed graph's quantities, the rho percentile among 200 graph draws (seeds
1,000-1,199) and the coverage checks of Section 3.7. It always writes fit_report.json; it writes
calibration.json (<h> = its hash, also copied to case/<h>/) only when the main minimum is interior.

choose picks, under each illness accounting, the constant vector with the lowest mean planner's net
cost on the selection episodes (ties to the lower index in jobs.py's enumeration) -> case/<h>/oracle.json.

report computes Sections 3.7-3.8 and 4.5-4.11 and writes one CSV per table to case/<h>/report/fixed
(--fixed-only: no learned label is read) or case/<h>/report/full. Costs
are in units of $20. D = cost(policy) - cost(reference) per episode; negative D means the policy is
cheaper. The family has 19 comparisons (16 against the age-tiered rule, 3 direct G pairs) x 2 illness
accountings = 38 (42 if a price threshold exists); the mean decides with a Bonferroni-adjusted BCa
interval (100,000 resamples); sign and Wilcoxon p-values are multiplied by the same factor. Other
intervals are 95% percentile bootstrap intervals with 10,000 resamples. The report uses test episodes
0-999, or 0-499 if the family was not complete by 2026-12-09 12:00 (files written later count as missing).

The trust-gated agents with the H = 30 teacher are descriptive rows outside the family: no rank, no direct pair.
Their arm row is the mean over the seeds whose test rows were all written by 2026-12-18 12:00, and it
needs 8 of the 10 seeds; with fewer it is "not completed" and only the seed rows are reported.
"""

import argparse
import json
import math
import os
import sys
import traceback
import zlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":   # the fit builds environments: CPU only (set before torch loads)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread in manual runs too
        os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from case_study import data_sources as ds  # noqa: E402
from case_study.calibration import (  # noqa: E402
    ETA_FIT_GROUPS_R1, ETA_GRID_R1, MONETARY_UNIT_DOLLARS, build_calibration_r1, eta_loss_r1, implied_d_r1,
    select_eta_r1)
from revision1 import case_eval as ce  # noqa: E402
from revision1.analysis import rank_biserial  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

GF_FILE = EVAL_DIR / "guidance" / "GF.json"
FALLBACK = datetime(2026, 12, 9, 12, 0)    # D7: date of the 500-episode fallback
N_TEST, N_FALLBACK = 1000, 500
ALPHA, N_BCA, N_BOOT, TAIL = 0.05, 100_000, 10_000, 0.05
FADE_OUT = 20                              # infection events under the reference (initial infections excluded)
K = 5
GROUPS = ["0-4", "5-17", "18-49", "50-64", "65+"]
FREE_GROUPS, ADULTS = list(ETA_FIT_GROUPS_R1), [2, 3]
ACCOUNTINGS, VIEWS = ("pop", "age"), ("net", "prov", "payer", "soc")
REF = ce.REFERENCE
ARMS = {arm: [f"{arm}_s{i}" for i in range(1, 6)] for arm in ("G", "P", "GH")}
ARMS["TGI30"] = [f"TGI30_s{i}" for i in range(1, 11)]   # T13: ten seeds
T13_CUTOFF, T13_MIN_SEEDS = datetime(2026, 12, 18, 12, 0), 8
NO_RANK = ["TGI30"]                                     # descriptive arm without a rank
FAMILY = ce.STATIC + ["deployable_const", "G", "P"]    # 16, each against the reference
DIRECT = [("G", "network_heuristic"), ("G", "composite_score"), ("G", "all_free")]
DESCRIPTIVE = ["network_heuristic_H30", "oracle_pop", "oracle_age", "G_published", "GH", "TGI30"]
CONSTANT_VECTORS = [REF, "all_free", "all_paid", "half_free", "high_risk_free", "price_sensitive_free",
                    "deployable_const", "oracle_pop", "oracle_age"]
VSLY_GRID = np.arange(0, 1_000_001, 10_000)   # dollars (Section 4.7)
STR_COLS = {c: str for c in ("label", "actions", "last_action", "init_hash", "instance_hash", "code_version",
                             "variant", "run", "daily_ever_vaccinated", "daily_infections")}


# ---------------------------------------------------------------- reading and costing

def read_rows(folder, episodes):
    """Rows of exactly `episodes` (sorted), or None when one is missing or repeated."""
    folder, episodes = Path(folder), list(episodes)
    files = sorted(folder.glob("ep*.csv")) if folder.exists() else []
    if not files:
        return None
    df = pd.concat([pd.read_csv(f, dtype=STR_COLS) for f in files], ignore_index=True)
    df = df[df["episode"].isin(episodes)]
    if len(df) != len(episodes) or df["episode"].nunique() != len(episodes):
        return None
    return df.sort_values("episode").reset_index(drop=True)


def context(calib, variant=None):
    """Cost inputs of one instance (units of $20)."""
    cal = ce.calibration_for(calib, variant)
    return SimpleNamespace(cI=float(cal.C_illness), cIg=np.asarray(cal.C_illness_by_group, float),
                           cV=float(cal.C_free_vax), p=float(cal.p_paid), eta=float(cal.eta),
                           d=np.asarray(cal.d, float), sizes=np.asarray(cal.group_sizes, float),
                           hash=ce.instance_hash(cal))


def by_group(df, key):
    return df[[f"{key}_{g}" for g in range(K)]].to_numpy(float)


def check_rows(df, C, what):
    """Section 4.11: one instance hash (this instance's) and the recorder's counts reproduce the episode's
    illness cost, subsidy outlay and receipts within relative 1e-5. Raises on a failure."""
    if set(df["instance_hash"]) != {C.hash}:
        raise SystemExit(f"{what}: instance hash {sorted(set(df['instance_hash']))}, expected {C.hash}")
    inf = by_group(df, "s_to_i") + by_group(df, "v_to_i")
    for col, val in (("illness_cost", C.cI * inf.sum(1)), ("free_vax_cost", C.cV * by_group(df, "doses_free").sum(1)),
                     ("paid_vax_revenue", C.p * by_group(df, "doses_paid").sum(1))):
        x = df[col].to_numpy(float)
        if np.any(np.abs(x - val) > 1e-5 * np.maximum(1.0, np.abs(x))):
            raise SystemExit(f"{what}: the {col} identity fails")


def cost(d, C, acc, view="net", cI=None, cIg=None, cV=None, window=False):
    """Episode cost under an illness accounting (pop: one cost per infection; age: c_I,g by group) and a
    cost view (net, prov, payer, soc; Section 4.6). window=True adds the calendar-window doses (4.10)."""
    cV = C.cV if cV is None else cV
    illness = (d["inf"].sum(1) * (C.cI if cI is None else cI) if acc == "pop"
               else d["inf"] @ (C.cIg if cIg is None else cIg))
    free, paid = d["doses_free"].sum(1), d["doses_paid"].sum(1)
    if window:
        free, paid = free + d["extra_free"].sum(1), paid + d["extra_paid"].sum(1)
    return {"net": illness + cV * free - C.p * paid, "prov": illness + cV * (free + paid) - C.p * paid,
            "payer": illness + cV * free, "soc": illness + cV * (free + paid)}[view]


def derive(df, C):
    """Per-episode arrays of one label: counts by group, the calendar-window projection (4.10) and the
    cost under every accounting and view."""
    d = {k: by_group(df, k) for k in ("s_to_i", "v_to_i", "ever_infected", "doses_free", "doses_paid",
                                      "ever_vaccinated", "S_end", "S_never_vax_end")}
    d["inf"] = d["s_to_i"] + d["v_to_i"]
    last = np.array([[int(c) for c in s] for s in df["last_action"]], float)
    rate = C.eta * np.where(last == 1, 1.0, np.exp(-C.d * C.p))
    left = np.maximum(ds.HORIZON_DAYS_R1 - df["episode_length"].to_numpy(float), 0.0)[:, None]
    p_dose = 1 - np.exp(-rate * left)   # chance of a further dose by day 50, last action held
    extra = d["S_end"] * p_dose         # expected further doses (every dose costs, repeat doses included)
    d["extra_free"], d["extra_paid"] = extra * last, extra * (1 - last)
    d["cov_stop"] = d["ever_vaccinated"] / C.sizes
    d["cov50"] = (d["ever_vaccinated"] + d["S_never_vax_end"] * p_dose) / C.sizes   # first doses only add coverage
    for acc in ACCOUNTINGS:
        for view in VIEWS:
            d[(acc, view)] = cost(d, C, acc, view)
    return d


def mean_of(dicts):
    """An arm: the mean over its seeds of every per-episode array."""
    return {k: np.mean([d[k] for d in dicts], axis=0) for k in dicts[0]}


# ---------------------------------------------------------------- statistics

def seed_of(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def seed_from(x):
    """Bootstrap seed from the data, so equal paired differences give equal intervals (aliased oracles)."""
    return zlib.crc32(np.ascontiguousarray(x).tobytes())


def boot_means(X, B, seed):
    """B resampled means of X (episodes in the first axis); resampling through count weights."""
    rng, n, out = np.random.default_rng(seed), len(X), []
    for i in range(0, B, 10_000):
        b = min(10_000, B - i)
        idx = rng.integers(0, n, (b, n)) + n * np.arange(b)[:, None]
        out.append(np.bincount(idx.ravel(), minlength=b * n).reshape(b, n).astype(float) @ X / n)
    return np.concatenate(out)


def pct(x, lo=2.5, hi=97.5):
    return [float(v) for v in np.percentile(x, [lo, hi], axis=0)]


def bca(D, level, seed):
    """BCa paired-bootstrap interval of the mean of D (N_BCA resamples)."""
    n, means, theta = len(D), boot_means(D, N_BCA, seed), D.mean()
    z0 = stats.norm.ppf(np.clip((means < theta).mean() + 0.5 * (means == theta).mean(), 1 / N_BCA, 1 - 1 / N_BCA))
    u = (D.sum() - D) / (n - 1)
    u = u.mean() - u
    a = (u ** 3).sum() / (6 * (u ** 2).sum() ** 1.5) if np.any(u) else 0.0
    z = stats.norm.ppf([(1 - level) / 2, (1 + level) / 2])
    return [float(v) for v in np.quantile(means, stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))))]


def q_sorted(S, q):
    pos = q * (S.shape[-1] - 1)
    lo = int(pos)
    return S[..., lo] * (1 - (pos - lo)) + S[..., min(lo + 1, S.shape[-1] - 1)] * (pos - lo)


def tails(S):
    """Quantiles, CVaR on both sides and trimmed means of rows sorted along the last axis."""
    k = math.ceil(TAIL * S.shape[-1])
    return {"median": q_sorted(S, 0.5), "p5": q_sorted(S, 0.05), "p10": q_sorted(S, 0.10),
            "p90": q_sorted(S, 0.90), "p95": q_sorted(S, 0.95),
            "cvar95": S[..., -k:].mean(-1), "cvar_best5": S[..., :k].mean(-1),
            "trim_neg5": S[..., k:].mean(-1), "trim_pos5": S[..., :-k].mean(-1)}


def zero_noise(D):
    """An arm's cost is a mean over five seeds, so an episode where every seed matches the other policy
    leaves float noise (about 1e-11 units) instead of 0. Count |D| < 1e-6 units ($0.00002) as a tie:
    rounding noise stays below 1e-8 units, and a real difference that small has negligible probability
    (one dose in one seed is 0.35 units)."""
    return np.where(np.abs(D) < 1e-6, 0.0, D)


def resample_idx(n, seed):
    return np.random.default_rng(seed).integers(0, n, (N_BOOT, n))


def compare(D, M, fade):
    """Section 4.5 statistics of paired differences D; M = Bonferroni factor (1 for descriptive rows)."""
    D = zero_noise(D)
    n = len(D)
    r = {"n": n, "bonferroni": M, "mean": float(D.mean())}
    if not np.any(D):
        r["identical"] = True
        return r
    seed = seed_from(D)
    level = 1 - ALPHA / M
    r["bca_lo"], r["bca_hi"] = bca(D, level, seed)
    half = stats.t.ppf((1 + level) / 2, n - 1) * D.std(ddof=1) / math.sqrt(n)
    r["t_lo"], r["t_hi"] = r["mean"] - half, r["mean"] + half
    w, l = int((D < 0).sum()), int((D > 0).sum())
    r.update(wins=w, losses=l, ties=n - w - l, win_rate=w / n, tie_rate=(n - w - l) / n)
    r["sign_p"] = float(stats.binomtest(w, w + l).pvalue)
    r["wilcoxon_p"] = float(stats.wilcoxon(D[D != 0]).pvalue)
    r["sign_p_adj"], r["wilcoxon_p_adj"] = min(1.0, M * r["sign_p"]), min(1.0, M * r["wilcoxon_p"])
    r["rank_biserial"] = rank_biserial(D)
    idx = resample_idx(n, seed + 1)
    S = np.sort(D[idx], axis=1)
    point, boot = tails(np.sort(D)), tails(S)
    for s in point:
        r[s] = float(point[s])
        r[f"{s}_lo"], r[f"{s}_hi"] = pct(boot[s])
    r["win_rate_lo"], r["win_rate_hi"] = pct((S < 0).mean(1))
    r["fade_out_share"] = float(fade.mean())
    r["fade_out_mean"] = float(D[fade].mean()) if fade.any() else float("nan")
    r["outbreak_mean"] = float(D[~fade].mean()) if (~fade).any() else float("nan")
    r["cheaper_on_average"], r["costlier_on_average"] = r["bca_hi"] < 0, r["bca_lo"] > 0
    r["cheaper_in_most"] = r["sign_p_adj"] < ALPHA and r["win_rate"] > 0.5
    return r


# ---------------------------------------------------------------- fit (Sections 3.3, 3.6, 3.7)

def load_coverage(b, eta, bits):
    """(episodes, days + 1, K) coverage paths (share vaccinated at least once) of one calibration unit."""
    df = read_rows(ce.cal_dir(b, eta, bits), range(ce.CAL_FIRST, ce.CAL_FIRST + ce.CAL_N))
    if df is None:
        return None
    if set(df["instance_hash"]) != {ce.instance_hash(build_calibration_r1(eta))}:
        raise SystemExit(f"calibration rows of eta {eta}, {bits}: wrong instance hash")
    daily = np.array([[[int(v) for v in day.split(";")] for day in s.split("|")] for s in df["daily_ever_vaccinated"]],
                     float)
    return daily / ds.group_sizes_r1()


def coverage_checks(cov_t, cov_f):
    """Section 3.7 at the main eta: rows observed against simulated (mean over the coverage episodes)
    under the age-tiered rule (cov_t) and all-free (cov_f); errors in percentage points."""
    obs = {m: v[0] for m, v in ds.coverage_end_of_month_r1().items()}   # Sep (day 0), Oct (31), Nov (61)
    sim = {REF: cov_t.mean(0), "all_free": cov_f.mean(0)}
    t = sim[REF]
    rate = lambda c1, c0, days: -np.log((1 - c1) / (1 - c0)) / days  # noqa: E731
    rows = []

    def add(measure, pol, g, o, s, pp=True, **kw):
        rows.append(dict(measure=measure, policy=pol, group=GROUPS[g] if g is not None else "free groups",
                         observed=float(o), simulated=float(s), error_pp=100 * float(s - o) if pp else None, **kw))

    for g in range(K):
        add("input: coverage end of September (day 0)", REF, g, obs[9][g], t[0, g])
    for g in FREE_GROUPS:
        add("calibration: coverage end of October", REF, g, obs[10][g], t[31, g])
    rows.append(dict(measure="calibration: weighted RMSE, October, free groups (pp)", policy=REF, group="free groups",
                     simulated=100 * math.sqrt(eta_loss_r1(t[31]))))
    for g in FREE_GROUPS:
        inc_o, inc_s = obs[11][g] - obs[10][g], t[61, g] - t[31, g]
        add("validation 1: November increment", REF, g, inc_o, inc_s, passes=bool(abs(100 * (inc_s - inc_o)) <= 5))
    for g in range(K):
        add("November level", REF, g, obs[11][g], t[61, g])
        add("November rate among the unvaccinated (per day)", REF, g, rate(obs[11][g], obs[10][g], 30),
            rate(t[61, g], t[31, g], 30), pp=False)
    for pol, s in sim.items():
        for g in ADULTS:
            add("validation 2: adult coverage end of October", pol, g, obs[10][g], s[31, g])
            add("validation 2: adult coverage end of November", pol, g, obs[11][g], s[61, g])
    for g in ADULTS:
        ro, rs = rate(obs[10][g], obs[9][g], 31), rate(t[31, g], t[0, g], 31)
        add("group-split diagnostic: October rate among the unvaccinated (per day)", REF, g, ro, rs, pp=False,
            ratio=float(rs / ro))
    return rows


def graph_quantities(eta):
    """Theorem quantities of the fixed graph, and where its rho_unvax falls among 200 graph draws."""
    import torch
    from case_study.recorder import make_env_r1
    from rl.theorem_analysis import compute_theorem_quantities
    torch.set_num_threads(1)
    cal = build_calibration_r1(eta)
    env = make_env_r1(ce.make_problem(cal), recorder=False)   # the graph comes from graph_seed alone
    q = compute_theorem_quantities(env)
    n_dir = int(env.sim_env.data.edge_index.shape[1])
    out = {"graph_seed": cal.graph_seed, "edges": n_dir // 2, "mean_degree": n_dir / env.sim_env.N,
           **{k: q[k] for k in ("rho_unvax", "rho_vax", "mu", "lambda_max_A", "threshold_exists")},
           "p_threshold_g": q["p_threshold_g"] if q["threshold_exists"] else None,
           "no_price_threshold": bool(not q["threshold_exists"]), "eta_below_mu": bool(eta < q["mu"])}
    rhos = []
    for s in range(1000, 1200):
        cal.graph_seed = s
        rhos.append(compute_theorem_quantities(make_env_r1(ce.make_problem(cal), recorder=False))["rho_unvax"])
    rhos = np.array(rhos)
    out["rho_draws"] = {"seeds": [1000, 1199], "min": float(rhos.min()), "median": float(np.median(rhos)),
                        "max": float(rhos.max()), "percentile_of_fixed": float(100 * (rhos <= q["rho_unvax"]).mean())}
    return out


def cmd_fit(a):
    b = ce.base_hash()
    root = ce.CASE_DIR / f"base_{b}"
    rep = {"base_hash": b, "written": datetime.now().isoformat(timespec="seconds"), "grid": ETA_GRID_R1.tolist()}
    h = None
    try:
        if a.base and a.base != b:
            rep["status"] = f"obsolete: the job was created for base hash {a.base}"
            return
        cov, missing = {}, []
        for eta in ETA_GRID_R1:
            for bits in ce.CAL_VECTORS:
                c = load_coverage(b, eta, bits)
                if c is None:
                    missing.append(f"{ce.eta_tag(eta)}/const_{bits}")
                cov[(ce.eta_tag(eta), bits)] = c
        if missing:
            rep.update(status="incomplete", missing=missing)
            return
        m = {k: v.mean(0) for k, v in cov.items()}
        tags = [ce.eta_tag(e) for e in ETA_GRID_R1]
        curves = {"main": [eta_loss_r1(m[(t, "11001")][31]) for t in tags],
                  "read_tiered": [eta_loss_r1(m[(t, "11001")][31], groups=range(K)) for t in tags],
                  "read_free": [eta_loss_r1(m[(t, "11111")][31], groups=range(K)) for t in tags],
                  "day50_info": [eta_loss_r1(m[(t, "11001")][50], day=50) for t in tags]}
        rep["loss"] = curves
        rep["selected"] = sel = {k: select_eta_r1(ETA_GRID_R1, v) for k, v in curves.items()}
        if sel["main"]["on_edge"]:
            rep["status"] = "edge: the main minimum is on a grid edge; widen the grid (no calibration.json)"
            return
        eta = sel["main"]["eta"]
        rep["graph"] = graph_quantities(eta)
        rep["coverage_checks"] = coverage_checks(cov[(ce.eta_tag(eta), "11001")], cov[(ce.eta_tag(eta), "11111")])
        rep["d_implied_by_october"] = dict(zip(GROUPS, implied_d_r1(eta).tolist()))
        rep["d_set_by_hand"] = dict(zip(GROUPS, build_calibration_r1(eta).d.tolist()))
        calib = {"base_hash": b, "eta": eta, "eta_read_tiered": sel["read_tiered"]["eta"],
                 "eta_read_free": sel["read_free"]["eta"], "eta_day50_info": sel["day50_info"]["eta"],
                 "on_edge": {k: v["on_edge"] for k, v in sel.items()},
                 "threshold_exists": rep["graph"]["threshold_exists"],
                 "instance_hash": ce.instance_hash(build_calibration_r1(eta))}
        text = json.dumps(calib, sort_keys=True)   # one line: the file's bytes equal the text on every platform
        h = ce._sha(text)[:6]
        for path in (ce.CASE_DIR / h / "calibration.json", root / "calibration.json"):   # the gate file last
            if not atomic_write_text(path, text):
                raise SystemExit(f"could not write {path}")
        rep.update(status="ok", calib_hash=h)
    except (Exception, SystemExit):   # the fit always exits 0 (Section 5.4); the error goes to the report
        rep.update(status="error", error=traceback.format_exc())
    finally:
        text = json.dumps(rep, indent=2)
        atomic_write_text(root / "fit_report.json", text)
        if h:
            atomic_write_text(ce.CASE_DIR / h / "fit_report.json", text)
        print(f"fit: {rep.get('status')}" + (f"; eta = {rep['selected']['main']['eta']:.4f}, <h> = {h}" if h else ""))
        if rep.get("error"):
            print(rep["error"])


# ---------------------------------------------------------------- choose (Section 4.2)

def cmd_choose(a):
    try:
        calib = ce.load_calibration(a.calib)
        C = context(calib)
        means, first = {acc: {} for acc in ACCOUNTINGS}, None
        for bits in ce.ALL_BITS:
            df = read_rows(ce.select_dir(a.calib, bits), range(ce.SELECT_FIRST, ce.SELECT_FIRST + ce.SELECT_N))
            if df is None:
                print(f"choose: selection episodes of {bits} incomplete; no oracle.json")
                return
            check_rows(df, C, f"selection {bits}")
            first = df["init_hash"].tolist() if first is None else first
            if df["init_hash"].tolist() != first:
                raise SystemExit("selection episodes: the initial states differ between vectors")
            d = derive(df, C)
            for acc in ACCOUNTINGS:
                means[acc][bits] = float(d[(acc, "net")].mean())
        choice = {f"oracle_{acc}": min(ce.ALL_BITS, key=lambda bits: (means[acc][bits], ce.ALL_BITS.index(bits)))
                  for acc in ACCOUNTINGS}
        atomic_write_text(ce.CASE_DIR / a.calib / "oracle.json", json.dumps(
            {**choice, "episodes": [ce.SELECT_FIRST, ce.SELECT_FIRST + ce.SELECT_N - 1],
             "rule": "lowest mean planner's net cost; ties to the lower index in jobs.py's enumeration",
             "mean_net_cost": means}, indent=2))
        print(f"choose: {choice}")
    except (Exception, SystemExit):   # always exit 0 (Section 5.4): no oracle.json, nothing downstream
        print("choose failed; no oracle.json\n" + traceback.format_exc())


# ---------------------------------------------------------------- report

def test_size(h, labels, sources):
    """Test episodes for the report: 1,000 if the family is complete (by the fallback date when the
    report runs later), else 0-499 after the date (D7). Exits with code 2 when not ready."""
    def missing(n, cutoff=None):
        out = []
        for lab in labels:
            for name in ce.chunk_files(0, n):
                f = ce.test_dir(h, sources[lab]) / name
                if not f.exists() or (cutoff and datetime.fromtimestamp(f.stat().st_mtime) > cutoff):
                    out.append(f"{lab}/{name}")
        return out
    if datetime.now() < FALLBACK:
        miss = missing(N_TEST)
        if not miss:
            return N_TEST, "complete"
    elif not missing(N_TEST, FALLBACK):
        return N_TEST, "complete by the fallback date"
    else:
        miss = missing(N_FALLBACK)
        if not miss:
            return N_FALLBACK, "the family was not complete by 2026-12-09 12:00: episodes 0-499"
    print(f"report: {len(miss)} chunk files missing, e.g. {miss[:5]}")
    raise SystemExit(2)


def comparisons(data, fade, M, family, full):
    """Section 4.5 for every comparison and its provision-cost twin (4.6, rule e)."""
    specs = [(lab, REF, "vs_reference", lab in family) for lab in data if lab != REF]
    if full:
        specs += [(a, b, "direct", True) for a, b in DIRECT if a in data and b in data]
    rows = []
    for a, b, kind, fam in specs:
        for acc in ACCOUNTINGS:
            for view in ("net", "prov"):
                r = compare(data[a][(acc, view)] - data[b][(acc, view)], M if fam else 1, fade)
                rows.append({"comparison": f"{a} - {b}", "policy": a, "against": b, "kind": kind, "in_family": fam,
                             "accounting": acc, "view": view, **r})
    df = pd.DataFrame(rows)
    for (name, acc), g in df.groupby(["comparison", "accounting"]):
        net, prov = g[g["view"] == "net"].iloc[0], g[g["view"] == "prov"].iloc[0]
        i = g.index[g["view"] == "net"][0]
        if not net["in_family"]:   # descriptive rows (unadjusted 95% intervals) carry no claim (Section 4.2)
            df.loc[i, "claim"] = "descriptive"
            continue
        lo, hi = net.get("bca_lo", np.nan), net.get("bca_hi", np.nan)   # NaN when identical: no claim
        claim = "cheaper" if hi < 0 else ("costlier" if lo > 0 else "none")
        reversed_ = ((claim == "cheaper" and prov.get("bca_lo", np.nan) > 0)
                     or (claim == "costlier" and prov.get("bca_hi", np.nan) < 0))
        df.loc[i, "claim"] = claim
        df.loc[i, "twin_reversed"] = reversed_
        df.loc[i, "confirmed"] = claim != "none" and not reversed_
        df.loc[i, "cheaper_under_both_views"] = bool(hi < 0 and prov.get("bca_hi", np.nan) < 0)
    return df


def policy_table(data, stats_df, seeds):
    """Per policy and accounting (planner's net cost): own-cost statistics, rank, the paired intervals of
    [own P95 - reference P95] and [own CVaR95 - reference CVaR95], and the decision columns."""
    rows = []
    for acc in ACCOUNTINGS:
        means = pd.Series({lab: d[(acc, "net")].mean() for lab, d in data.items() if lab not in NO_RANK})
        ranks = means.rank(method="min")
        ref = data[REF][(acc, "net")]
        idx = resample_idx(len(ref), seed_of("own", acc))
        S_ref, own_ref = tails(np.sort(ref[idx], axis=1)), tails(np.sort(ref))
        for lab, d in data.items():
            x = d[(acc, "net")]
            own = tails(np.sort(x))
            row = {"policy": lab, "accounting": acc, "n": len(x), "mean": float(x.mean()),
                   "se": float(x.std(ddof=1) / math.sqrt(len(x))), "rank": int(ranks[lab]) if lab in ranks else None,
                   **{s: float(own[s]) for s in ("median", "p90", "p95", "cvar95")}}
            if lab != REF:
                S = tails(np.sort(x[idx], axis=1))
                for s in ("p95", "cvar95"):
                    row[f"{s}_minus_ref"] = float(own[s] - own_ref[s])
                    row[f"{s}_minus_ref_lo"], row[f"{s}_minus_ref_hi"] = pct(S[s] - S_ref[s])
                st = stats_df[(stats_df["policy"] == lab) & (stats_df["against"] == REF)
                              & (stats_df["accounting"] == acc) & (stats_df["view"] == "net")]
                for c in ("in_family", "mean", "bca_lo", "bca_hi", "median", "win_rate", "sign_p_adj",
                          "wilcoxon_p_adj", "claim", "confirmed", "cheaper_in_most", "identical"):
                    if c in st:
                        row[c if c == "in_family" else f"D_{c}"] = st[c].iloc[0]
            if lab in seeds:   # an arm: range of its seeds' mean differences against the reference
                dm = [float((s[(acc, "net")] - ref).mean()) for s in seeds[lab].values()]
                row["seed_D_min"], row["seed_D_max"] = min(dm), max(dm)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["rank"] = df["rank"].astype("Int64")   # unranked rows stay empty; the ranks print as integers
    return df


def views_table(data, C):
    """Four cost views for every policy, both accountings; the three illness-cost weightings for the
    constant vectors (Section 4.6). Means with 95% t-intervals; paired differences with 95% bootstrap."""
    ref = data[REF]
    w_model = ref["inf"].sum(0) / ref["inf"].sum()   # the model's own infection shares under the reference
    weightings = {"cases": C.cI, "population": float(ds.group_shares_r1() @ C.cIg), "model_reference": float(w_model @ C.cIg)}
    rows = []

    def add(lab, acc, view, weighting, x, r):
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
        D = zero_noise(x - r)
        lo, hi = pct(boot_means(D, N_BOOT, seed_from(D))) if np.any(D) else (0.0, 0.0)
        rows.append(dict(policy=lab, accounting=acc, view=view, weighting=weighting, c_illness=weightings[weighting]
                         if acc == "pop" else None, mean=float(x.mean()), lo=float(x.mean() - half),
                         hi=float(x.mean() + half), D_mean=float(D.mean()), D_lo=lo, D_hi=hi))

    for lab, d in data.items():
        for acc in ACCOUNTINGS:
            for view in VIEWS:
                add(lab, acc, view, "cases", d[(acc, view)], ref[(acc, view)])
        if lab in CONSTANT_VECTORS:
            for wname, cI in weightings.items():
                if wname != "cases":
                    add(lab, "pop", "net", wname, cost(d, C, "pop", cI=cI), cost(ref, C, "pop", cI=cI))
    return pd.DataFrame(rows)


def by_age_table(data, C):
    """Table S8.6: coverage and infections by age group, every policy (means and standard errors)."""
    rows = []
    for lab, d in data.items():
        for g in range(K):
            row = {"policy": lab, "group": GROUPS[g]}
            for name, x in (("coverage_at_stop", d["cov_stop"][:, g]), ("coverage_day50_projected", d["cov50"][:, g]),
                            ("infections_per_person", d["inf"][:, g] / C.sizes[g]),
                            ("ever_infected_share", d["ever_infected"][:, g] / C.sizes[g]),
                            ("free_doses", d["doses_free"][:, g]), ("paid_doses", d["doses_paid"][:, g])):
                row[name], row[f"{name}_se"] = float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))
            rows.append(row)
    return pd.DataFrame(rows)


def case_shares(ref, C):
    """Section 3.8: age shares of cases under the reference against CDC's case shares."""
    cdc, pop = ds.case_shares_r1(), ds.group_shares_r1()
    rows, out = [], {}
    for name, X in (("persons infected at least once (primary)", ref["ever_infected"]),
                    ("infection events (secondary)", ref["inf"])):
        s = X.sum(0) / X.sum()
        B = boot_means(X, N_BOOT, seed_of("shares", name))
        Bs = B / B.sum(1, keepdims=True)
        tvd, tvd_b = 0.5 * np.abs(s - cdc).sum(), 0.5 * np.abs(Bs - cdc).sum(1)
        for g in range(K):
            lo, hi = pct(Bs[:, g])
            rows.append(dict(measure=f"case share: {name}", group=GROUPS[g], observed=float(cdc[g]), simulated=float(s[g]),
                             lo=lo, hi=hi, error_pp=100 * float(s[g] - cdc[g]), population_share=float(pop[g])))
        lo, hi = pct(tvd_b)
        tvd_pop = 0.5 * np.abs(pop - cdc).sum()
        rows.append(dict(measure=f"case share TVD (pp): {name}", group="all", simulated=100 * tvd, lo=100 * lo,
                         hi=100 * hi, population_share=100 * tvd_pop, closer_than_population=bool(tvd < tvd_pop)))
        out[name] = s
    level = (ref["inf"] / C.sizes).mean(0)
    for g in range(K):
        rows.append(dict(measure="infection events per person over the horizon (descriptive)", group=GROUPS[g],
                         observed=float(ds.illnesses_per_person_r1()[g]), simulated=float(level[g])))
    return rows, out["persons infected at least once (primary)"]


def zero_band(A, Bv, grid):
    """Grid values v at which the 95% bootstrap interval of the saving A + v * Bv contains 0."""
    lo, hi = np.percentile(A[:, None] + grid[None, :] * Bv[:, None], [2.5, 97.5], axis=0)
    return grid[(lo <= 0) & (hi >= 0)]


def mechanism(data, C, pairs, sim_shares):
    """Section 4.7: averted infections and value by age, the dose side and the net saving (paired 95%
    bootstrap), the break-even band of the value of a life-year (v*) and of averted 65+ infections (n*)."""
    direct, cfr, le = ds.direct_cost_per_case_dollars_r1(), ds.case_fatality_rate_r1(), ds.remaining_life_expectancy_r1()
    u, wc = MONETARY_UNIT_DOLLARS, ds.case_shares_r1()
    r65 = wc[4] / sim_shares[4]   # CDC 65+ share over the simulated share (re-costing sensitivity)
    rows = []
    for name, lab in pairs:
        P, R = data[lab], data[REF]
        X = np.column_stack([R["inf"] - P["inf"], C.cV * (P["doses_free"].sum(1) - R["doses_free"].sum(1)),
                             C.p * (R["doses_paid"].sum(1) - P["doses_paid"].sum(1))])
        est, B = X.mean(0), boot_means(X, N_BOOT, seed_of("mech", name))
        dI, out_, forg = (lambda m: m[..., :K]), (lambda m: m[..., K]), (lambda m: m[..., K + 1])

        def add(row, quantity, f, unit="units"):
            lo, hi = pct(f(B))
            rows.append(dict(pair=name, row=row, quantity=quantity, unit=unit, estimate=float(f(est)), lo=lo, hi=hi))

        for g in range(K):
            add(GROUPS[g], "averted infections", lambda m, g=g: m[..., g], "infections per episode")
            add(GROUPS[g], "averted value (population-average)", lambda m, g=g: C.cI * m[..., g])
            add(GROUPS[g], "averted value (age-specific)", lambda m, g=g: C.cIg[g] * m[..., g])
        add("subsidy outlay change", "dose side", out_)
        add("receipts forgone", "dose side", forg)
        net = {"pop": lambda m: C.cI * dI(m).sum(-1) - out_(m) - forg(m), "age": lambda m: dI(m) @ C.cIg - out_(m) - forg(m)}
        for acc, f in net.items():
            add("net saving", f"accounting {acc}", f)
            if abs(f(est) + (P[(acc, "net")] - R[(acc, "net")]).mean()) > 1e-6 * max(1.0, abs(f(est))):
                raise SystemExit(f"{name}: the net saving differs from the paired mean")
        add("net saving, 65+ infections rescaled to the CDC share", "accounting age",
            lambda m: dI(m) @ C.cIg + (r65 - 1) * C.cIg[4] * dI(m)[..., 4] - out_(m) - forg(m))
        # The condition: saving(v) = A + v * Bv, linear in the value of a life-year v (dollars)
        lin = {"age": (lambda m: dI(m) @ direct / u - out_(m) - forg(m), lambda m: dI(m) @ (cfr * le) / u),
               "pop": (lambda m: (wc @ direct / u) * dI(m).sum(-1) - out_(m) - forg(m),
                       lambda m: (wc @ (cfr * le) / u) * dI(m).sum(-1))}
        for acc, (A, Bv) in lin.items():
            v_star = float(-A(est) / Bv(est)) if Bv(est) else float("nan")
            band, note = zero_band(A(B), Bv(B), VSLY_GRID), ""
            if band.size <= 1 and 0 <= v_star <= VSLY_GRID[-1]:   # band narrower than the grid: refine around v*
                start = max(0.0, 100 * math.floor((v_star - 20_000) / 100))   # $100 steps on round values
                band = zero_band(A(B), Bv(B), np.arange(start, min(float(VSLY_GRID[-1]), v_star + 20_000) + 1, 100))
                note = " (narrower than the $10,000 grid; refined to $100 steps)"
            rows.append(dict(pair=name, row="v* (value of a life-year at zero saving)", quantity=f"accounting {acc}",
                             unit="dollars", estimate=v_star,
                             lo=float(band.min()) if band.size else float("nan"),
                             hi=float(band.max()) if band.size else float("nan"),
                             note="lo/hi: band of grid values ($0-$1,000,000, step $10,000) whose 95% interval of the "
                                  "saving contains 0" + note))
        nstar = lambda m: (out_(m) + forg(m) - dI(m)[..., :4] @ C.cIg[:4]) / C.cIg[4]  # noqa: E731
        add("n* (averted 65+ infections at zero age-specific saving)", "accounting age", nstar, "infections per episode")
        rows.append(dict(pair=name, row="65+ case-share error (Section 3.8)", quantity="simulated minus CDC", unit="pp",
                         estimate=100 * float(sim_shares[4] - wc[4])))
    return pd.DataFrame(rows)


def sweep_table(h, calib, data, C, notes):
    """Section 4.8: the simulated variants (11111 and H = 10 against 11001) and the re-costings of the
    main test episodes (all-free against the rule). Paired 95% bootstrap intervals."""
    rows = []

    def add(variant, kind, pol, acc, D, a_mean, ref_mean, view="net"):
        lo, hi = pct(boot_means(D, N_BOOT, seed_from(D)))
        rows.append(dict(variant=variant, kind=kind, pair=f"{pol} - {REF}", accounting=acc, view=view, n=len(D),
                         mean_policy=float(a_mean), mean_reference=float(ref_mean), D_mean=float(D.mean()),
                         D_lo=lo, D_hi=hi))

    variants = {"main": {lab: data[lab] for lab in (REF, "all_free", "network_heuristic")}}
    for variant, n in ce.SWEEP_EPISODES.items():
        Cv, d, first = context(calib, variant), {}, None
        for lab in ce.sweep_policies(variant):   # the reference comes first
            df = read_rows(ce.sweep_dir(h, variant, lab), range(n))
            if df is None:
                notes.append(f"sweep {variant}/{lab} incomplete: variant left out")
                break
            check_rows(df, Cv, f"sweep {variant}/{lab}")
            first = df["init_hash"].tolist() if first is None else first
            if df["init_hash"].tolist() != first:
                raise SystemExit(f"sweep {variant}: the initial states differ between policies")
            d[lab] = derive(df, Cv)
        if len(d) == len(ce.sweep_policies(variant)):
            variants[variant] = d
    for variant, d in variants.items():
        for lab in d:
            if lab != REF:
                for acc in ACCOUNTINGS:
                    a, r = d[lab][(acc, "net")], d[REF][(acc, "net")]
                    add(variant, "simulated", lab, acc, a - r, a.mean(), r.mean())

    A, R = data["all_free"], data[REF]
    recost = {}
    for v in (100_000, 400_000):
        recost[f"value of a life-year ${v:,}"] = {
            "pop": dict(cI=ds.illness_cost_single_dollars_r1("cases", v) / MONETARY_UNIT_DOLLARS),
            "age": dict(cIg=ds.illness_cost_by_group_dollars_r1(v) / MONETARY_UNIT_DOLLARS)}
    for f in (0.5, 2.0):
        recost[f"provision cost x{f:g}"] = {acc: dict(cV=C.cV * f) for acc in ACCOUNTINGS}
    recost["calendar-window accounting (Section 4.10)"] = {acc: dict(window=True) for acc in ACCOUNTINGS}
    for name, per_acc in recost.items():
        for acc, kw in per_acc.items():
            a, r = cost(A, C, acc, **kw), cost(R, C, acc, **kw)
            add(name, "re-costed", "all_free", acc, a - r, a.mean(), r.mean())
    for view in ("prov", "payer", "soc"):
        for acc in ACCOUNTINGS:
            a, r = A[(acc, view)], R[(acc, view)]
            add(f"cost view {view}", "re-costed", "all_free", acc, a - r, a.mean(), r.mean(), view)
    w_model = R["inf"].sum(0) / R["inf"].sum()
    for wname, cI in (("population", float(ds.group_shares_r1() @ C.cIg)), ("model_reference", float(w_model @ C.cIg))):
        a, r = cost(A, C, "pop", cI=cI), cost(R, C, "pop", cI=cI)
        add(f"illness-cost weighting {wname}", "re-costed", "all_free", "pop", a - r, a.mean(), r.mean())
    return pd.DataFrame(rows)


def seeds_table(seed_rows, seed_data, data):
    """Section 4.9: behavior of each learned seed (full report only)."""
    rows = []
    af_actions = seed_rows["all_free"]["actions"].tolist()
    for lab, df in seed_rows.items():
        if lab == "all_free":
            continue
        acts = [np.array([[int(c) for c in step] for step in s.split(";")]) for s in df["actions"]]
        epochs = sum(len(x) for x in acts)
        row = {"label": lab, "episodes": len(acts),
               **{f"free_share_{GROUPS[g]}": float(sum(x[:, g].sum() for x in acts) / epochs) for g in range(K)},
               **{f"status_changes_{GROUPS[g]}": float(np.mean([np.abs(np.diff(x[:, g])).sum() for x in acts]))
                  for g in range(K)},
               "paid_doses_per_episode": float(seed_data[lab]["doses_paid"].sum(1).mean()),
               "episodes_equal_to_all_free": int(sum(s == t for s, t in zip(df["actions"], af_actions)))}
        for acc in ACCOUNTINGS:
            row[f"D_vs_all_free_{acc}"] = float((seed_data[lab][(acc, "net")] - data["all_free"][(acc, "net")]).mean())
            row[f"D_vs_reference_{acc}"] = float((seed_data[lab][(acc, "net")] - data[REF][(acc, "net")]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def ranges_table(calib, fit):
    """Table S8.5: observed inputs of the case instance against the training ranges (params.env_params_range)."""
    import params
    prob = ce.make_problem(ce.calibration_for(calib))
    r = params.env_params_range
    vals = {k: getattr(prob, k) for k in ("C_illness", "C_free_vax", "p_paid", "e", "beta_mean", "delta_mean",
                                          "gamma_beta_ratio", "d_mean")}
    vals["avg_deg"] = fit["graph"]["mean_degree"]   # realized on the fixed graph
    rows = [dict(input=k, case=float(v), train_low=float(r[k][0]), train_high=float(r[k][1]),
                 outside=bool(not r[k][0] <= v <= r[k][1])) for k, v in vals.items()]
    lo, hi = r["C_illness"][0] / r["C_free_vax"][1], r["C_illness"][1] / r["C_free_vax"][0]
    ratio = prob.C_illness / prob.C_free_vax
    rows.append(dict(input="C_illness / C_free_vax", case=ratio, train_low=lo, train_high=hi, outside=bool(not lo <= ratio <= hi)))
    rows.append(dict(input="initial state (I, V fractions)", case=None, note=f"I {prob.init_I:.3f}, V {prob.init_V:.3f}; "
                     "training draws the initial fractions from a Dirichlet(1,1,1) distribution"))
    return pd.DataFrame(rows)


def coverage_series(b, eta):
    """Data of the coverage figure: daily mean coverage with the 95% interval of the mean, and the CDC points."""
    rows, cov = [], {bits: load_coverage(b, eta, bits) for bits in ce.CAL_VECTORS}
    for bits, pol in (("11001", REF), ("11111", "all_free")):
        c = cov[bits]
        m, se = c.mean(0), c.std(0, ddof=1) / math.sqrt(len(c))
        half = stats.t.ppf(0.975, len(c) - 1) * se
        for day in range(c.shape[1]):
            for g in range(K):
                rows.append(dict(source="simulated", policy=pol, group=GROUPS[g], day=day, value=m[day, g],
                                 lo=m[day, g] - half[day, g], hi=m[day, g] + half[day, g]))
    roles = {9: "input", 10: "calibration", 11: "validation"}
    for month, arr in ds.coverage_end_of_month_r1().items():
        for g in range(K):
            rows.append(dict(source="CDC", policy=roles[month], group=GROUPS[g], day=ds.COVERAGE_DAY_R1[month],
                             value=arr[0, g], lo=arr[1, g], hi=arr[2, g]))
    return pd.DataFrame(rows), coverage_checks(cov["11001"], cov["11111"])


def cmd_report(a):
    h, full = a.calib, not a.fixed_only
    if full and not GF_FILE.exists():
        raise SystemExit(f"the learned rows are blinded until {GF_FILE} exists (D15); use --fixed-only")
    calib = ce.load_calibration(h)
    C = context(calib)
    fit = json.loads((ce.CASE_DIR / h / "fit_report.json").read_text(encoding="utf-8"))
    out = ce.CASE_DIR / h / "report" / ("full" if full else "fixed")
    thr = calib["threshold_exists"]
    notes = []

    # Labels and where their rows are (an oracle equal to a vector already run uses that vector's rows)
    sources = {lab: lab for lab in [REF] + ce.STATIC + ["network_heuristic_H30"]}
    if ce.deployable_bits():
        sources["deployable_const"] = "deployable_const"
    if (ce.CASE_DIR / h / "oracle.json").exists():
        sources.update(ce.oracle_sources(h))
    if thr:   # a price threshold exists: the threshold rules rejoin the family (Section 4.2)
        sources.update({t: t for t in ce.THRESHOLD_RULES})
    learned = {}
    if full:
        learned = {s: s for arm in ("G", "P", "GH") for s in ARMS[arm]}
        learned["G_published"] = "G_published"
        learned.update({s: s for s in ARMS["TGI30"]})   # last, so the earlier rows keep their order
    family = [lab for lab in FAMILY if lab in sources] + (list(ce.THRESHOLD_RULES) if thr else [])
    M = 2 * (len(FAMILY) + len(DIRECT) + (len(ce.THRESHOLD_RULES) if thr else 0))   # 38 (fixed by the plan)
    need = [REF] + family + ([s for arm in ("G", "P") for s in ARMS[arm]] if full else [])
    n, n_note = test_size(h, need, {**sources, **learned})
    episodes = range(n)

    raw, missing = {}, []
    for lab, src in {**sources, **learned}.items():
        df = read_rows(ce.test_dir(h, src), episodes)
        if df is None:
            missing.append(lab)
            continue
        check_rows(df, C, f"test {lab}")
        raw[lab] = df
    if [lab for lab in need if lab in missing]:
        raise SystemExit(f"incomplete family labels: {[lab for lab in need if lab in missing]}")
    notes += [f"{lab}: rows incomplete for episodes 0-{n - 1}; left out" for lab in missing]
    for lab in [s for s in ARMS["TGI30"] if s in raw]:   # Section 12.6: rows written after the cutoff count as missing
        if any(datetime.fromtimestamp(f.stat().st_mtime) > T13_CUTOFF for f in ce.test_dir(h, lab).glob("ep*.csv")):
            del raw[lab]
            missing.append(lab)
            notes.append(f"{lab}: rows written after {T13_CUTOFF:%Y-%m-%d %H:%M}; left out (late)")
    versions = {v for df in raw.values() for v in df["code_version"]}
    if len(versions) > 1:   # resume skips finished chunks, so a code change mid-run would mix rows
        raise SystemExit(f"test rows from {len(versions)} code versions {sorted(versions)}: delete the stale chunks")
    first = raw[REF]["init_hash"].tolist()
    bad = [lab for lab, df in raw.items() if df["init_hash"].tolist() != first]
    if bad:
        raise SystemExit(f"common random numbers broken: initial states differ for {bad}")
    if not thr:   # identity check on block b0 (Section 4.11): otherwise the report stops
        for t, twin in ce.THRESHOLD_RULES.items():
            b0 = read_rows(ce.test_dir(h, t), range(ce.BLOCK))
            cols = ["total_cost", "actions"] + [c for c in b0.columns if c.rsplit("_", 1)[-1].isdigit()] if b0 is not None else []
            if b0 is None or not b0[cols].equals(raw[twin].iloc[:ce.BLOCK][cols].reset_index(drop=True)):
                raise SystemExit(f"{t} differs from {twin} on block b0 (or is incomplete): common random numbers broken")
        notes.append("threshold rules equal all-paid and all-free on every b0 episode (no price threshold exists)")

    seed_data = {lab: derive(raw[lab], C) for lab in raw if lab in learned}
    data = {lab: derive(df, C) for lab, df in raw.items() if lab not in learned}
    seeds = {}
    for arm in ("G", "P", "GH"):   # an arm's cost in an episode is the mean over its five seeds
        if full and all(s in seed_data for s in ARMS[arm]):
            data[arm] = mean_of([seed_data[s] for s in ARMS[arm]])
            seeds[arm] = {s: seed_data[s] for s in ARMS[arm]}
    if "G_published" in seed_data:
        data["G_published"] = seed_data["G_published"]
    tgi = [s for s in ARMS["TGI30"] if s in seed_data]
    if full and len(tgi) >= T13_MIN_SEEDS:   # Section 12.6: the arm row needs 8 of the 10 seeds
        data["TGI30"] = mean_of([seed_data[s] for s in tgi])
        seeds["TGI30"] = {s: seed_data[s] for s in tgi}
    if full and len(tgi) < len(ARMS["TGI30"]):
        notes.append(f"TGI30: {len(tgi)} of {len(ARMS['TGI30'])} seeds, missing "
                     f"{[s for s in ARMS['TGI30'] if s not in tgi]}; arm row "
                     + ("over the finished seeds" if len(tgi) >= T13_MIN_SEEDS else
                        f"not completed (needs {T13_MIN_SEEDS}); the seed rows are reported"))

    fade = data[REF]["inf"].sum(1) <= FADE_OUT
    stats_df = comparisons(data, fade, M, family + ["G", "P"], full)
    tables = {"case_stats.csv": stats_df, "case_comparison.csv": policy_table(data, stats_df, seeds),
              "case_views.csv": views_table(data, C), "case_by_age.csv": by_age_table(data, C)}

    share_rows, sim_shares = case_shares(data[REF], C)
    pairs = [("all_free - age_tiered", "all_free")]
    if "G" in data:   # behavior rule: G's actions differ from all-free's in at least 1% of epochs
        steps = [st for s in ARMS["G"] for a_ in raw[s]["actions"] for st in a_.split(";")]
        if np.mean([st != "11111" for st in steps]) >= 0.01:
            pairs.append(("G - age_tiered", "G"))
    if (ce.CASE_DIR / h / "oracle.json").exists():
        o = json.loads((ce.CASE_DIR / h / "oracle.json").read_text(encoding="utf-8"))
        done = {"11111", ce.AGE_TIERED_BITS}
        for lab in ("oracle_pop", "oracle_age"):
            if o[lab] not in done and lab in data:
                pairs.append((f"{lab} - age_tiered", lab))
                done.add(o[lab])
    tables["case_mechanism.csv"] = mechanism(data, C, pairs, sim_shares)
    cov_df, cov_rows = coverage_series(calib["base_hash"], calib["eta"])
    tables["case_coverage.csv"] = cov_df
    tables["case_observed.csv"] = pd.DataFrame(cov_rows + share_rows)
    tables["case_sweep.csv"] = sweep_table(h, calib, data, C, notes)
    tables["case_ranges.csv"] = ranges_table(calib, fit)
    if full:
        tables["case_seeds.csv"] = seeds_table({**{s: raw[s] for s in raw if s in learned}, "all_free": raw["all_free"]},
                                               seed_data, data)
    for name, df in tables.items():
        if not atomic_write_text(out / name, df.to_csv(index=False)):
            raise SystemExit(f"could not write {out / name}")
    summary = {"calib_hash": h, "mode": "full" if full else "fixed", "test_episodes": n, "episodes_rule": n_note,
               "bonferroni": M, "family": family + (["G", "P"] if full else []), "labels": sorted(data),
               "missing": missing, "notes": notes, "code_versions": sorted({v for df in raw.values() for v in df["code_version"]}),
               "instance_hash": C.hash, "fade_out_share_reference": float(fade.mean()),
               "written": datetime.now().isoformat(timespec="seconds")}
    atomic_write_text(out / "report.json", json.dumps(summary, indent=2))
    print(f"report ({summary['mode']}): {n} test episodes, {len(data)} labels; files in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("fit").add_argument("--base", help="base hash the job was created for")
    sub.add_parser("choose").add_argument("--calib", required=True, help="<h>")
    p = sub.add_parser("report")
    p.add_argument("--calib", required=True, help="<h>")
    p.add_argument("--fixed-only", action="store_true", help="leave out every learned label (before the GF gate)")
    a = ap.parse_args()
    {"fit": cmd_fit, "choose": cmd_choose, "report": cmd_report}[a.mode](a)


if __name__ == "__main__":
    main()
