"""
Trust-gated PPO in every experiment, family "first": Trust-gated PPO (TGI30_s1-s10, teacher: the network heuristic with H = 30) on
the first test set (U8: Set A' and Sets B-F of the first test set, 704 instances), from the part files of the
parity runs (revision1.run_tg_parity). No simulation: every number comes from part files and stored summaries.

    python -B -m revision1.r2p_first gf          # run from code/; about 3 minutes
    python -B -m revision1.r2p_first overview    # about 3 minutes
    python -B -m revision1.r2p_first all         # the two commands in this order

Each command first runs its code path for stored rows (Guided PPO, pure PPO, the heuristics) and stops (exit
code 3) if a stored number does not reproduce; the checks go to r2p_first_checks_<command>.csv. Outputs are new
files only, RUN/eval/summary/r2p_first_*; the frozen files (eval/guidance/*.json, descriptive_u8.csv,
pattern.csv, srule4_ci.json) are read, never written. No output holds a time stamp, so two runs give identical
files.

gf: the rows of main Table 8 and Table S14.2 for Trust-gated PPO minus pure PPO (ten agents each), the teacher
    comparison of Table S14.6 and the series of Figure S14.2.
    r2p_first_firsttest_tg.json  (the plan's firsttest_tg.json)
        gf[view][row]   rows GF1 (pattern), GF2 (where the H = 10 heuristic beat all-free on the gate episodes,
                        T+), T- (the other instances), GF3 (Set A'), GF4 (all eight sets): n, W/L/T, decided
                        win share with its Wilson interval, mean and median of x = (TGI30 - P10) / all-free per
                        instance, the 95% interval of the mean (two-level bootstrap); GF1 also the within-set
                        Spearman of x and the teacher quality TQ, per set and weighted by instances (raw, and
                        with the tie rule of fig_pattern_r1).
        teacher[view]   TGI30 against its teacher (network_heuristic_H30) on all 704 instances: the numbers of
                        guidance_tests.sign_cmp (as S-teach1) and a two-level 95% interval of the mean of x; also
                        the mean cost difference and its share of the mean all-free cost (point values).
        vs_all_free[view]  TGI30 against all-free on all 704 instances: mean of x = (TGI30 - AF) / AF with the
                        same interval (the "mean gap" of Table S14.10), and the same point values.
    r2p_first_pattern.csv  per instance: set, TQ and x_trust = (TGI30 - P10) / all-free, both views.
overview: Table S14.10 with Trust-gated PPO.
    r2p_first_overview.csv  the rows of descriptive_u8.csv (recomputed) plus TGI30 and three pairs
                        (TGI30-P10, TGI30-network_heuristic_H30, TGI30-G10), same columns.
    r2p_first_overview_rank.json  the rank of every overview row by its pooled mean x in each view
                        (1: lowest), for the eleven rows of Table S14.10 and TGI30.

Implementation choices (one per line):
- Reader of gf: guidance_tests.Data on U8 (run_root_source; no late-seed cutoff before 2026-12-16 23:59),
  the reader of the frozen family GF; provision view = net cost + c_v x paid doses (Data._read).
- Table 8 rows: a mirror of guidance_tests.primary with the trained arm as a parameter. It makes the same
  draws of default_rng(20261202) in the same order (GF1: permutations, bootstrap, permutations of the
  new-seeds pass; GF2, GF3, GF4, GF5, GF6 bootstraps; then T-), so a ten-agent arm in place of G10 gets the
  same resampled agent indices and instances. Run with G10 it reproduces GF.json (checked); run with TGI30 it
  gives the Trust-gated rows. No p-value is computed for TGI30 (its rows are descriptive).
- The two arms resample their agents independently (guidance_tests.two_level), as for G10 and P10.
- Teacher quality TQ and the split T+/T-: guidance_tests.gate_tq (episodes 200-209 of the H = 10 heuristic and
  all-free), so the subsets and their n are those of the Guided PPO rows.
- Teacher comparison: guidance_tests.sign_cmp, checked on S-teach1 (Guided PPO, H = 30 teacher); its interval
  uses the code path of guidance_export.srule4 (two_level over the seeds, then the instances within each set,
  10,000 draws from default_rng(0), mean of x), checked on srule4_ci.json; the same path gives the all-free
  interval.
- Overview: the loop of descriptive.overview (descriptive.table, arm_matrix, tie_counts; pairing of episode
  seeds checked across every label), with TGI30 added; checked on every row of descriptive_u8.csv.
- Rank: ascending pooled mean x (mean over the 704 instances of (arm - all-free) / all-free).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.descriptive import ARMS as D_ARMS, PAIRS as D_PAIRS, TIE_REL, VIEWS as D_VIEWS, arm_matrix, table  # noqa: E402
from revision1.guidance_tests import (AF, CUTOFF, G10, GATE, GH, H, P10, SH150, U8, Data, Refused, gate_tq,  # noqa: E402
                                      gf_boot, groups_of, perm_rho, rho_bar, run_root_source, seeds, sign_cmp,
                                      spearman, take, tie_counts, two_level, wilson)
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
GUIDANCE = EVAL_DIR / "guidance"
PREFIX = "r2p_first_"
TGI30 = seeds("TGI30", 10)
H30 = "network_heuristic_H30"
GF_SEED = 20261202          # guidance_tests.primary
RTOL, ATOL = 1e-12, 1e-9    # reproduction tolerance (same code path, so the numbers are equal)
VIEWS = ("net", "prov")
ROWS = ("GF1", "GF2", "T-", "GF3", "GF4")
OVERVIEW = ["network_heuristic_H30", "G10", "PRIOR150", "GH", "PENT05", "SH150", "network_heuristic", "P10",
            "composite_score", "all_paid", "all_free"]   # the rows of Table S14.10 (tab_S14_guidance_r1.OVERVIEW)
TG_PAIRS = [("TGI30", "P10"), ("TGI30", H30), ("TGI30", "G10")]
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth",
           9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth"}


# ---------------------------------------------------------------- output and checks

def write_text(name, text):
    assert name.startswith(PREFIX), name   # never another summary file
    path = SUMMARY / name
    if not atomic_write_text(path, text):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")


def write_csv(name, df):
    write_text(name, df.to_csv(index=False, lineterminator="\n"))


def plain(x):
    """JSON-ready: numpy scalars and arrays to Python numbers and lists."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


class Checks:
    """Reproduction checks of one command: each compares recomputed numbers with stored ones."""

    def __init__(self, command):
        self.command, self.rows = command, []

    def close(self, what, source, mine, stored):
        mine, stored = np.asarray(mine, float), np.asarray(stored, float)
        ok = bool(mine.shape == stored.shape and np.allclose(mine, stored, rtol=RTOL, atol=ATOL, equal_nan=True))
        diff = float(np.nanmax(np.abs(mine - stored))) if mine.shape == stored.shape and mine.size else float("nan")
        self.rows.append(dict(command=self.command, check=what, stored_in=source, n_values=int(mine.size),
                              max_abs_diff=diff, passed=ok))

    def finish(self):
        write_csv(f"{PREFIX}checks_{self.command}.csv", pd.DataFrame(self.rows))
        bad = [r for r in self.rows if not r["passed"]]
        print(f"{self.command}: {len(self.rows) - len(bad)} of {len(self.rows)} reproduction checks passed")
        if bad:
            for r in bad:
                print(f"  FAILED {r['check']} ({r['stored_in']}): max |diff| {r['max_abs_diff']}")
            sys.exit(3)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tied(v):
    """The tie rule of fig_pattern_r1: a value within 1e-6 (of the all-free cost) is exactly 0."""
    v = np.asarray(v, float).copy()
    v[np.abs(v) <= TIE_REL] = 0.0
    return v


# ---------------------------------------------------------------- gf

def u8_data():
    d = Data(run_root_source(), CUTOFF if datetime.now() >= CUTOFF else None)   # as guidance_export.u8_data
    d.need(U8, G10 + P10 + TGI30 + SH150 + GH + [AF, H, H30])
    d.need(U8, [AF, H], GATE)
    d.check()
    return d


def numbers(A, B, af, sid, tq, rng):
    """One row of gf_numbers (guidance_tests) without its tests: the same statistics and the same draws."""
    groups = groups_of(sid)
    a, b = A.mean(1), B.mean(1)
    w, l, t = tie_counts(a, b, af)
    x = (a - b) / af
    out = dict(n=len(a), wins=w, losses=l, ties=t, s=w / len(a), s_d=w / (w + l) if w + l else None,
               wilson_s_d=wilson(w, w + l), mean_x=float(x.mean()), median_x=float(np.median(x)))
    if tq is None:
        out["statistic"] = out["s_d"]
    else:
        out["statistic"], _ = perm_rho(x, tq, groups, rng)   # the p is not used (descriptive rows)
    bs = two_level(rng, [A, B], groups, gf_boot(af))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    out.update(mean_x_ci=[lo[0], hi[0]], median_x_ci=[lo[1], hi[1]], s_ci=[lo[2], hi[2]])
    if tq is not None:   # GF1's new-seeds pass draws the permutations once more (rng position only)
        perm_rho(x, tq, groups, rng)
    return out, x


def mirror(d, view, arm):
    """guidance_tests.primary for `arm` (ten agents) against P10: GF1-GF4 and T-, with GF5 and GF6 drawn in
    their place so that every bootstrap uses the draws that primary used."""
    rng = np.random.default_rng(GF_SEED)
    sid, af, tq = d.set_ids(U8), d.col(U8, AF, view), gate_tq(d, U8, view)
    tplus, every = tq < 0, np.ones(len(af), bool)
    A, P = d.mat(U8, arm, view), d.mat(U8, P10, view)
    out = {}
    out["GF1"], x = numbers(A, P, af, sid, tq, rng)
    groups = groups_of(sid)
    out["GF1"]["rho_per_set"] = {U8[j]: float(spearman(x[g], tq[g])) for j, g in zip(np.unique(sid), groups)}
    xt, tqt = tied(x), tied(tq)
    out["GF1"]["statistic_tie_rule"] = float(rho_bar([(xt[g], tqt[g]) for g in groups]))
    out["GF1"]["rho_per_set_tie_rule"] = {U8[j]: float(spearman(xt[g], tqt[g])) for j, g in zip(np.unique(sid), groups)}
    out["GF1"]["n_noise_ties"] = int(((np.abs(x) <= TIE_REL) & (x != 0)).sum())
    for tid, pool in (("GF2", tplus), ("GF3", sid == 0), ("GF4", every)):
        out[tid], _ = numbers(A[pool], P[pool], af[pool], sid[pool], None, rng)
    for tid, other in (("GF5", SH150), ("GF6", GH)):   # Potential-guided PPO and Guided PPO (H = 30 teacher)
        out[tid], _ = numbers(d.mat(U8, other, view), P, af, sid, None, rng)
    out["T-"], _ = numbers(A[~tplus], P[~tplus], af[~tplus], sid[~tplus], None, rng)
    return out, x, tq


def srule4_path(d, view, arm, ref, mask):
    """guidance_export.srule4 for arm against a fixed policy on the instances of mask: the mean of
    x = (arm - ref) / all-free, W/L/T and a two-level 95% interval (default_rng(0))."""
    sid = d.set_ids(U8)
    A = d.mat(U8, arm, view)[mask]
    r, af, groups = d.col(U8, ref, view)[mask], d.col(U8, AF, view)[mask], groups_of(sid[mask])
    a = A.mean(1)
    x = (a - r) / af
    w, l, t = tie_counts(a, r, af)
    bs = two_level(np.random.default_rng(0), [A], groups,
                   lambda means, draws: take((means[0] - r[:, None]) / af[:, None], draws).mean(0))
    return dict(n=int(mask.sum()), wins=w, losses=l, ties=t, mean_x=float(x.mean()), median_x=float(np.median(x)),
                ci_mean_x=np.percentile(bs, [2.5, 97.5]).tolist(), mean_diff=float((a - r).mean()),
                rel_diff_of_means=float((a - r).mean() / af.mean()))   # the other percent base, point value only


GF_FIELDS = ["n", "wins", "losses", "ties", "s_d", "statistic", "mean_x", "median_x"]


def check_gf(ck, stored, mine, view):
    for tid in ("GF1", "GF2", "GF3", "GF4", "GF5", "GF6", "T-"):
        t, m = stored[tid], mine[tid]
        ck.close(f"G10 mirror {view} {tid}: {', '.join(GF_FIELDS)}, Wilson interval", "guidance/GF.json",
                 [m[f] for f in GF_FIELDS] + m["wilson_s_d"], [t[f] for f in GF_FIELDS] + t["wilson_s_d"])
        ck.close(f"G10 mirror {view} {tid}: 95% intervals of the mean, median and win share (bootstrap draws)",
                 "guidance/GF.json", m["mean_x_ci"] + m["median_x_ci"] + m["s_ci"],
                 t["mean_x_ci"] + t["median_x_ci"] + t["s_ci"])
    ck.close(f"G10 mirror {view} GF1: within-set Spearman per set", "guidance/GF.json",
             [mine["GF1"]["rho_per_set"][s] for s in U8], [stored["GF1"]["rho_per_set"][s] for s in U8])


def cmd_gf(_):
    ck = Checks("gf")
    gf = read_json(GUIDANCE / "GF.json")
    sprov = read_json(GUIDANCE / "S-prov.json")
    teach = read_json(GUIDANCE / "S-teach.json")
    s4 = read_json(SUMMARY / "srule4_ci.json")
    pat = pd.read_csv(SUMMARY / "pattern.csv")
    assert gf["teacher_horizon"] == 30 and gf["views"]["prov"] == sprov["views"]["prov"]
    d = u8_data()
    sid = d.set_ids(U8)
    every = np.ones(len(sid), bool)
    res = dict(gf={}, teacher={}, vs_all_free={})
    pattern = pd.DataFrame({"set": [U8[j] for j in sid], "instance": [i for s in U8 for i in d.instances(s)]})
    assert pattern["instance"].tolist() == pat["instance"].tolist()
    for v in VIEWS:
        stored = {t["id"]: t for t in gf["views"][v]}
        stored["T-"] = stored["GF2"]["t_minus"]
        g10, x_g, tq = mirror(d, v, G10)
        check_gf(ck, stored, g10, v)
        ck.close(f"pattern.csv {v}: teacher quality and x of Guided PPO", "summary/pattern.csv",
                 np.concatenate([tq, x_g]), np.concatenate([pat[f"tq_{v}"], pat[f"x_guided_{v}"]]))
        tg, x_t, _ = mirror(d, v, TGI30)
        for tid in ROWS:
            assert tg[tid]["n"] == g10[tid]["n"]   # the split comes from the H = 10 gate episodes, as for G10
        res["gf"][v] = {tid: {k: val for k, val in tg[tid].items()} for tid in ROWS}
        pattern[f"tq_{v}"], pattern[f"x_trust_{v}"] = tq, x_t

        st = {t["id"]: t for t in teach["views"][v]}["S-teach1"]
        mine = sign_cmp(d, "S-teach1", GH, [H30], U8, v)
        ck.close(f"sign_cmp {v}: Guided PPO (H = 30 teacher) against its teacher (n, W/L/T, s_d, mean and median x)",
                 "guidance/S-teach.json S-teach1", [mine[k] for k in GF_FIELDS[:5] + ["mean_x", "median_x"]],
                 [st[k] for k in GF_FIELDS[:5] + ["mean_x", "median_x"]])
        tplus = gate_tq(d, U8, v) < 0
        mine4 = srule4_path(d, v, G10, H, tplus)
        c4 = s4["views"][v]
        ck.close(f"srule4 path {v}: Guided PPO against the H = 10 heuristic on T+ (n, W/L/T, mean, median, interval)",
                 "summary/srule4_ci.json", [mine4[k] for k in ("n", "wins", "losses", "ties", "mean_x", "median_x")]
                 + mine4["ci_mean_x"], [c4[k] for k in ("n_t_plus", "wins", "losses", "ties", "mean_x", "median_x")]
                 + c4["ci_mean_x"])
        t = sign_cmp(d, "TGI30 against its teacher", TGI30, [H30], U8, v)
        t.pop("p"), t.pop("sign")   # descriptive: no test is reported for this comparison
        boot = srule4_path(d, v, TGI30, H30, every)
        assert all(boot[k] == t[k] for k in ("n", "wins", "losses", "ties", "mean_x", "median_x"))
        t.update({k: boot[k] for k in ("ci_mean_x", "mean_diff", "rel_diff_of_means")})
        res["teacher"][v] = t
        res["vs_all_free"][v] = srule4_path(d, v, TGI30, AF, every)
    res["conventions"] = dict(
        arms=dict(TGI30=TGI30, P10=P10, teacher=H30),
        x="(arm - comparator) / all-free per instance; mean_x and median_x over the instances of the row",
        split="T+ in view v: gate-block (episodes 200-209) mean of network_heuristic (H = 10) below all_free's",
        gf_interval="two-level bootstrap (agents of each arm independently, then instances within each set), "
                    "10,000 draws, the draws of guidance_tests.primary (default_rng(20261202), same order)",
        teacher_interval="two-level bootstrap over the TGI30 agents, then the instances within each set, 10,000 "
                         "draws from default_rng(0) (guidance_export.srule4)",
        rel_diff_of_means="the other percent base (mean difference over the mean all-free cost of the 704 "
                          "instances), point value only, for comparison with mean_x",
        statistic="GF1: weighted mean of within-set Spearman of x and TQ (raw, as GF.json; statistic_tie_rule as "
                  "fig_pattern_r1); other rows: decided win share",
        tests="none: every Trust-gated number here is descriptive and outside every frozen test family")
    write_text(f"{PREFIX}firsttest_tg.json", json.dumps(plain(res), indent=1))
    write_csv(f"{PREFIX}pattern.csv", pattern)
    ck.finish()
    for v in VIEWS:
        for tid in ROWS:
            r = res["gf"][v][tid]
            print(f"  {v} {tid:3s} n {r['n']:3d} stat {r['statistic']:.4f} mean x {100 * r['mean_x']:7.2f}% "
                  f"[{100 * r['mean_x_ci'][0]:7.2f}, {100 * r['mean_x_ci'][1]:7.2f}]")
        t, a = res["teacher"][v], res["vs_all_free"][v]
        print(f"  {v} vs H30: {100 * t['mean_x']:.2f}% [{100 * t['ci_mean_x'][0]:.2f}, {100 * t['ci_mean_x'][1]:.2f}]; "
              f"vs AF: {100 * a['mean_x']:.2f}% [{100 * a['ci_mean_x'][0]:.2f}, {100 * a['ci_mean_x'][1]:.2f}]")


# ---------------------------------------------------------------- overview

def cmd_overview(_):
    ck = Checks("overview")
    arms = {**D_ARMS, "TGI30": TGI30}
    pairs = D_PAIRS + TG_PAIRS
    rows = []
    labels = [lab for labs in arms.values() for lab in labs]
    for s in U8:   # the loop of descriptive.overview, with TGI30 and its pairs
        tab, ids = table(s, labels)
        n = len(ids)
        val = {arm: {v: arm_matrix(tab, labs, c).mean(1) for v, c in D_VIEWS.items()} for arm, labs in arms.items()}
        free = {arm: arm_matrix(tab, labs, "free_frac").mean(1) for arm, labs in arms.items()}
        for arm in arms:
            for v in D_VIEWS:
                af, x = val[AF][v], val[arm][v]
                rel = (x - af) / af
                rows.append(dict(set=s, arm=arm, view=v, n=n, mean_cost=x.mean(), mean_rel_vs_AF=rel.mean(),
                                 beats_AF=(rel < -TIE_REL).mean(), free_frac=free[arm].mean(), wins=None, losses=None))
        for a, b in pairs:
            for v in D_VIEWS:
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

    stored = pd.read_csv(SUMMARY / "descriptive_u8.csv")
    key = ["set", "arm", "view"]
    cols = ["n", "mean_cost", "mean_rel_vs_AF", "beats_AF", "free_frac", "wins", "losses"]
    mine = out.set_index(key).loc[pd.MultiIndex.from_frame(stored[key])]
    assert (mine["row"].to_numpy() == stored["row"].to_numpy()).all()
    for c in cols:
        ck.close(f"descriptive overview: column {c} ({len(stored)} rows: every set, arm or pair, view)",
                 "summary/descriptive_u8.csv", pd.to_numeric(mine[c]).to_numpy(float),
                 pd.to_numeric(stored[c]).to_numpy(float))
    write_csv(f"{PREFIX}overview.csv", out)

    pol = out[(out["set"] == "all") & (out["row"] == "policy or arm")].set_index(["arm", "view"])
    rank = {}
    for v in D_VIEWS:
        keys = OVERVIEW + ["TGI30"]
        vals = np.array([pol.loc[(k, v), "mean_rel_vs_AF"] for k in keys])
        order = np.argsort(vals, kind="stable")
        r = np.empty(len(keys), int)
        r[order] = np.arange(1, len(keys) + 1)
        assert len(set(np.round(vals, 12))) == len(vals)   # no tied ranks
        rank[v] = {k: dict(rank=int(ri), mean_rel_vs_AF=float(x)) for k, ri, x in zip(keys, r, vals)}
    write_text(f"{PREFIX}overview_rank.json", json.dumps(dict(
        rows=OVERVIEW + ["TGI30"], n_rows=len(OVERVIEW) + 1,
        rule="ascending pooled mean x = mean over the 704 instances of (arm - all-free) / all-free; 1: lowest",
        views=rank), indent=1))
    ck.finish()
    for v in D_VIEWS:
        print(f"  {v}: TGI30 rank {rank[v]['TGI30']['rank']} of {len(OVERVIEW) + 1}, mean x "
              f"{100 * rank[v]['TGI30']['mean_rel_vs_AF']:.2f}%")


COMMANDS = {"gf": cmd_gf, "overview": cmd_overview}


def main():
    ap = argparse.ArgumentParser(description="Family first: Trust-gated PPO on the first test set")
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    a = ap.parse_args()
    try:
        for name in (COMMANDS if a.command == "all" else [a.command]):
            COMMANDS[name](a)
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
