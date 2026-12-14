"""
Trust-gated PPO in every experiment, family "sets": Trust-gated PPO (the ten agents TGI30_s1-s10; its teacher is
the network heuristic with H = 30) on the sets of Section S7 of the supplement: Sets A'-G (Set E at every N), Set A
where the S7 tables need a row, and Set C for the threshold test. No simulation:
every number comes from the part files of the parity runs (code/revision1/run_tg_parity.py) and stored summaries.

    python -B -m revision1.r2p_sets byset       # run from code/; under a minute
    python -B -m revision1.r2p_sets regime      # about a minute (permutation tests)
    python -B -m revision1.r2p_sets threshold   # about a minute
    python -B -m revision1.r2p_sets panels      # a few minutes (part files of the 11 panel sets)
    python -B -m revision1.r2p_sets all         # the four commands, in this order

Each command first reproduces stored numbers of Guided PPO, pure PPO and the heuristics through the code path that
made them, and stops (exit code 3) if one differs; its checks go to RUN/eval/summary/r2p_sets_checks_<command>.csv.
Outputs are new files RUN/eval/summary/r2p_sets_*.csv. No stored summary, stats, trust or guidance file is written. The script holds no
time stamp and uses fixed seeds, so two runs give identical files. Trust-gated PPO stays outside every frozen test
family (panel Bonferroni factor 17, regime Holm m = 18, CT Holm m = 2, the nine threshold-rule comparisons): its
statistics are descriptive and are never adjusted.

byset (the 16 sets of guidance_tests.S_SETS; revision1.by_set and r53_analyses byset)
    r2p_sets_byset.csv   per set and view: the gap of Trust-gated PPO to all-free in both percent bases (base (i): mean
                         over the instances of (X - AF) / AF; base (ii): mean difference over the mean all-free cost)
                         with 95% intervals; its share free; the median and mean of its per-instance gaps to all-free,
                         to the H = 10 heuristic and to its teacher; and Trust-gated PPO minus pure PPO, minus Guided
                         PPO, minus its teacher and minus the H = 10 heuristic, in both bases, with 95% intervals.
regime (the 18 regime tests of revision1.regime_tests, recomputed for Trust-gated PPO; descriptive, no Holm)
    r2p_sets_regime.csv  H-C1 (net, provision), H-C2, H-D1 (net, provision) and the four Set B Kruskal-Wallis tests:
                         statistic, unadjusted p, per-block values, per-stratum medians and means.
threshold (Set C; revision1.threshold_analysis and r53_analyses threshold)
    r2p_sets_threshold.csv   the clustered threshold test (rho-bar, p, per block), the clustered bootstrap interval,
                             the central 95% of the permutation distribution and the within-instance Spearman.
    r2p_sets_setC_bins.csv   rows of setC_threshold.csv for Trust-gated PPO (share free by threshold bin; gap to
                             all-free by paid-uptake bin) for Figure S7.4.
panels (the 11 panel sets of revision1.analysis.PANEL_SETS)
    r2p_sets_panels.csv          per panel set and view: the Trust-gated row of Tables S7.1-S7.11 (mean cost; Trust-
                                 gated PPO minus Guided PPO (first five agents) with the two-level interval of
                                 analysis.two_level_row, the median difference and the share of instances on which
                                 Guided PPO is cheaper; new and breakthrough infections per episode) and its columns of
                                 Table S7.12 (minus its teacher, minus all-free; % of the mean all-free cost).
    r2p_sets_setA.csv            the Trust-gated row of Table S7.1(c): four views, cost components, infections.
    r2p_sets_threshold_subset.csv  the threshold rules minus Trust-gated PPO on Set A (Table S7.14), both views.

Conventions (one per line):
- Trust-gated PPO always has ten agents. Guided PPO and pure PPO have ten (G_s1-5 + GN_s1-5, P_s1-5 + PN_s1-5) on the
  eight sets of the first test set (A', B, C, D, E at N = 1000, F) in byset, as r53_analyses, and five (the first
  five) elsewhere and in every panel table, regime test and threshold test, as the frozen tests.
- byset intervals: the draws of revision1.by_set, default_rng([20261210, 600 + k]) for the k-th set of S_SETS: first
  the instance draws and the agent weights of Guided PPO and pure PPO (by_set.boot_draws with ten agents on the eight
  sets, as r53_analyses byset, and five elsewhere, as by_set.py), then one more weight draw of ten agents for
  Trust-gated PPO from the same generator. The Guided PPO and pure PPO numbers therefore equal the stored ones; the
  instances are paired, and the agents of different arms are resampled independently (paired = False).
- Panel intervals: analysis.two_level_row (two_level_draws, seed 0), Guided PPO as arm A, as the stored panel rows.
- Regime generators: Trust-gated PPO's permutation tests draw from default_rng([20261210, 300 + j]), j the number of
  Guided PPO's test; the frozen tests use j and j + 100.
- Threshold generators: the clustered test of Trust-gated PPO uses j = 27 (the frozen ones use 21-26); its within-
  instance Spearman j = 35 (31-34); the bootstrap interval uses the draws of r53_analyses ([20261210, 51]) and the bins
  the draws of threshold_analysis ([20261210, 41]), the same draws as every other policy.
- Set A: results_tables.load, table and compare (two_level_draws, seed 0), all ten episodes.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402
from revision1.trust_tests import TGI30 as TG  # noqa: E402

SUMMARY, STATS = EVAL_DIR / "summary", EVAL_DIR / "stats"
PREFIX = "r2p_sets_"
RTOL, ATOL = 1e-12, 1e-9          # the code path is the same, so the numbers are equal
AF, H10, H30 = "all_free", "network_heuristic", "network_heuristic_H30"
J_REGIME_TG = 300                 # Trust-gated PPO's permutation tests: default_rng([GEN, 300 + j])
J_CT_TG, J_WITHIN_TG = 27, 35     # threshold test and within-instance Spearman of Trust-gated PPO
assert len(TG) == 10


# ---------------------------------------------------------------- output and checks

class Checks:
    """Reproduction checks of one command: each compares recomputed numbers with stored ones."""

    def __init__(self, command):
        self.command, self.rows = command, []

    def close(self, what, source, mine, stored):
        mine, stored = np.asarray(mine, float), np.asarray(stored, float)
        ok = bool(mine.shape == stored.shape and np.allclose(mine, stored, rtol=RTOL, atol=ATOL, equal_nan=True))
        with np.errstate(invalid="ignore"):   # inf - inf (the open threshold bins) is nan, which nanmax skips
            diff = float(np.nanmax(np.abs(mine - stored))) if mine.shape == stored.shape and mine.size else float("nan")
        self.rows.append(dict(command=self.command, check=what, stored_in=source, n_values=int(mine.size),
                              max_abs_diff=diff, passed=ok))

    def equal(self, what, source, mine, stored):
        ok = bool(mine == stored)
        self.rows.append(dict(command=self.command, check=what, stored_in=source, n_values=1,
                              max_abs_diff=0.0 if ok else float("nan"), passed=ok))

    def finish(self):
        write_csv(f"checks_{self.command}.csv", pd.DataFrame(self.rows))
        bad = [r for r in self.rows if not r["passed"]]
        print(f"{self.command}: {len(self.rows) - len(bad)} of {len(self.rows)} reproduction checks passed "
              f"(largest absolute difference {max(r['max_abs_diff'] for r in self.rows):.1e})")
        if bad:
            for r in bad:
                print(f"  FAILED {r['check']} ({r['stored_in']}): max |diff| {r['max_abs_diff']}")
            sys.exit(3)


def write_csv(name, df):
    path = SUMMARY / f"{PREFIX}{name}"
    if not atomic_write_text(path, df.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path} ({len(df)} rows)")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(x):
    return 100 * x


# ---------------------------------------------------------------- byset

def tg_weights(rng, k=10):
    """One more agent-weight draw [k x N_BOOT], drawn as by_set.boot_draws draws the weights of each arm."""
    from revision1.by_set import N_BOOT
    return (rng.integers(0, k, (k, N_BOOT))[None] == np.arange(k)[:, None, None]).sum(1) / k


def gap_stats(m, w, af, inst):
    """by_set.table for one policy: gap_pct and gap_ratio_pct with their intervals (w = None: a fixed policy)."""
    from revision1 import by_set as bs
    x = m.mean(1)
    rel, ratio = bs.boot_gaps(np.repeat(x[:, None], bs.N_BOOT, 1) if w is None else m @ w, af, inst)
    out = {}
    for col, point, dr in (("gap_pct", pct(((x - af) / af).mean()), rel),
                           ("gap_ratio_pct", pct((x - af).sum() / af.sum()), ratio)):
        out[col], out[f"{col}_lo"], out[f"{col}_hi"] = bs.summarize(point, dr)
    return out


def diff_stats(ma, wa, mb, wb, af, inst):
    """A minus B with the same instance draws (r53_analyses byset): base (i) 'pct' and base (ii) 'ratio_pct'."""
    from revision1 import by_set as bs
    a, b = ma.mean(1), mb.mean(1)
    xb = np.repeat(b[:, None], bs.N_BOOT, 1) if wb is None else mb @ wb
    db = np.take_along_axis(ma @ wa - xb, inst, 0)
    afb = af[inst]
    out = {}
    for col, point, dr in (("pct", pct(((a - b) / af).mean()), pct((db / afb).mean(0))),
                           ("ratio_pct", pct((a - b).sum() / af.sum()), pct(db.sum(0) / afb.sum(0)))):
        out[col], out[f"{col}_lo"], out[f"{col}_hi"] = bs.summarize(point, dr)
    return out


def cmd_byset(_):
    from revision1 import by_set as bs
    from revision1 import regime_tests as rgt
    from revision1.guidance_tests import S_SETS, U8
    chk = Checks("byset")
    stored = pd.read_csv(SUMMARY / "by_set.csv").set_index(["set", "view"])
    r53 = pd.read_csv(SUMMARY / "r53_byset10.csv").set_index(["set", "view"])
    out = []
    for k, s in enumerate(S_SETS, 1):
        f = rgt.features(s)
        ids, n = f.index, len(f)
        first_test = s in U8
        arms = rgt.TEN if first_test else rgt.LEARNERS
        run = [lab for lab in (H10, H30) if (EVAL_DIR / "sets" / s / "test" / lab).is_dir()]
        labels = sorted(set(rgt.LEARNERS["G"] + rgt.LEARNERS["P"] + arms["G"] + arms["P"])) + TG + [AF] + run
        tab = rgt.episode_table(s, labels, ids)     # refuses unless every label has every instance and episode
        af = rgt.all_free(tab, ids)
        rng5 = np.random.default_rng([rgt.GEN, 600 + k])
        inst5, (wg5, wp5) = bs.boot_draws(rng5, n, len(rgt.LEARNERS["G"]))
        if first_test:
            rng = np.random.default_rng([rgt.GEN, 600 + k])
            inst, (wg, wp) = bs.boot_draws(rng, n, len(arms["G"]))
            assert (inst == inst5).all()
        else:
            rng, inst, wg, wp = rng5, inst5, wg5, wp5
        wt = tg_weights(rng)
        for view in rgt.VIEWS:
            # reproduction of by_set.csv (five agents) and, on the eight sets, of r53_byset10.csv (ten agents)
            st = stored.loc[(s, view)]
            for name, labs, w in (("G", rgt.LEARNERS["G"], wg5), ("P", rgt.LEARNERS["P"], wp5), ("H10", [H10], None),
                                  ("H30", [H30], None)):
                if labs[0] not in labels:
                    continue
                g = gap_stats(rgt.mat(tab, labs, view, ids), w, af, inst5)
                cols = [f"{c}{e}" for c in ("gap_pct", "gap_ratio_pct") for e in ("", "_lo", "_hi")]
                chk.close(f"{name} gaps {s} ({view})", "summary/by_set.csv", [g[c] for c in cols],
                          [st[f"{name}_{c}"] for c in cols])
            for name in ("G", "P"):
                chk.close(f"{name} share free {s}", "summary/by_set.csv",
                          rgt.mat(tab, rgt.LEARNERS[name], "free", ids).mean(1).mean(), st[f"{name}_free"])
            mg, mp = rgt.mat(tab, arms["G"], view, ids), rgt.mat(tab, arms["P"], view, ids)
            if first_test:
                r = r53.loc[(s, view)]
                mine = []
                for name, m, w in (("G", mg, wg), ("P", mp, wp)):
                    g = gap_stats(m, w, af, inst)
                    mine += [g[f"{c}{e}"] for c in ("gap_pct", "gap_ratio_pct") for e in ("", "_lo", "_hi")]
                    mine += [pct(float(np.median(rgt.gap(tab, arms[name], ref, view, ids)))) for ref in (AF, H10)]
                d = diff_stats(mg, wg, mp, wp, af, inst)
                mine += [d[f"{c}{e}"] for c in ("pct", "ratio_pct") for e in ("", "_lo", "_hi")]
                want = []
                for name in ("G", "P"):
                    want += [r[f"{name}_{c}{e}"] for c in ("gap_pct", "gap_ratio_pct") for e in ("", "_lo", "_hi")]
                    want += [r[f"{name}_median_gap_AF_pct"], r[f"{name}_median_gap_H10_pct"]]
                want += [r[f"GminusP_{c}{e}"] for c in ("pct", "ratio_pct") for e in ("", "_lo", "_hi")]
                chk.close(f"ten-agent gaps, medians and Guided minus pure {s} ({view})", "summary/r53_byset10.csv",
                          mine, want)

            # Trust-gated PPO
            mt = rgt.mat(tab, TG, view, ids)
            row = dict(set=s, view=view, n=n, first_test_set=first_test, outside_panel=bool(st["outside_panel"]),
                       tg_agents=len(TG), ref_agents=len(arms["G"]), teacher_run=H30 in run)
            row.update({f"TG_{c}": v for c, v in gap_stats(mt, wt, af, inst).items()})
            row["TG_free"] = float(rgt.mat(tab, TG, "free", ids).mean(1).mean())
            for ref, tag in ((AF, "AF"), (H10, "H10"), (H30, "H30")):
                if ref in labels:
                    r = rgt.gap(tab, TG, ref, view, ids)
                    row[f"TG_median_gap_{tag}_pct"], row[f"TG_mean_gap_{tag}_pct"] = \
                        pct(float(np.median(r))), pct(float(np.mean(r)))
            for tag, mb, wb in (("P", mp, wp), ("G", mg, wg), ("H30", rgt.mat(tab, [H30], view, ids) if H30 in run
                                                                 else None, None),
                                ("H10", rgt.mat(tab, [H10], view, ids), None)):
                if mb is None:
                    continue
                row.update({f"TGminus{tag}_{c}": v for c, v in diff_stats(mt, wt, mb, wb, af, inst).items()})
            row["TG_no_epoch_episodes"] = int(tab.loc[TG, "no_epoch"].sum())
            row["bootstrap"] = (f"by_set draws default_rng([{rgt.GEN}, {600 + k}]): instances and the weights of "
                                f"{len(arms['G'])} Guided PPO and {len(arms['P'])} pure PPO agents, then ten "
                                "Trust-gated weights; 10,000 draws, percentile 95%")
            out.append(row)
    out = pd.DataFrame(out)
    out.insert(2, "base", "pct: mean over instances of (X - Y)/AF (base i); ratio_pct and gap_ratio_pct: mean "
                          "difference over mean AF (base ii); in %")
    write_csv("byset.csv", out)
    chk.finish()
    show = out[["set", "view", "TG_gap_pct", "TG_gap_pct_lo", "TG_gap_pct_hi", "TG_median_gap_AF_pct",
                "TGminusP_ratio_pct", "TGminusP_ratio_pct_lo", "TGminusP_ratio_pct_hi"]]
    print(show.round(2).to_string(index=False))


# ---------------------------------------------------------------- regime

def deltas(fd, y):
    """regime_tests.regime_tests, H-D1: gap at mean degree 4 minus gap at mean degree 10 over the 18 pairs."""
    pairs = {}
    for (rep, top, deg), yi in zip(fd[["rep", "topology", "avg_deg"]].itertuples(index=False), y):
        pairs.setdefault((int(rep), top), {})[deg] = yi
    assert len(pairs) == 18 and all(set(v) == {4.0, 7.0, 10.0} for v in pairs.values())
    return np.array([v[4.0] - v[10.0] for _, v in sorted(pairs.items())])


def regime_for(f, tabs, labels, j_net, j_prov, j_free):
    """The nine regime statistics of one learner (labels averaged per instance), with the generators given."""
    from revision1 import regime_tests as rgt
    from revision1.guidance_tests import groups_of, spearman
    fc, fd = f[rgt.SET_C], f[rgt.SET_D]
    ids_c, ids_d = fc.index, fd.index
    grp_c = groups_of(fc["block"].to_numpy(int))
    u, d_bar = fc["u"].to_numpy(float), fc["d_bar"].to_numpy(float)
    out = []
    for view, j in (("net", j_net), ("prov", j_prov)):
        y = rgt.gap(tabs[rgt.SET_C], labels, AF, view, ids_c)
        rho, p = rgt.perm_test(y, u, grp_c, j)
        out.append(dict(hypothesis="H-C1", outcome="r_i(L, AF)", view=view, set=rgt.SET_C, n=len(y),
                        statistic_name="rho_bar", statistic=rho, p=p, generator_j=j,
                        per_block=[float(spearman(y[g], u[g])) for g in grp_c]))
    s = rgt.mat(tabs[rgt.SET_C], labels, "free", ids_c).mean(1)
    rho, p = rgt.perm_test(s, d_bar, grp_c, j_free)
    out.append(dict(hypothesis="H-C2", outcome="s_i(L) (share free)", view=None, set=rgt.SET_C, n=len(s),
                    statistic_name="rho_bar", statistic=rho, p=p, generator_j=j_free,
                    per_block=[float(spearman(s[g], d_bar[g])) for g in grp_c]))
    for view in rgt.VIEWS:
        res = rgt.exact_signed_rank(deltas(fd, rgt.gap(tabs[rgt.SET_D], labels, AF, view, ids_d)))
        out.append(dict(hypothesis="H-D1", outcome="delta = r(L, AF) at mean degree 4 minus r(L, AF) at mean degree 10",
                        view=view, set=rgt.SET_D, n=res["n"], statistic_name="T_plus", statistic=res["t_plus"],
                        rank_biserial=res["rank_biserial"], zeros_dropped=res["zeros_dropped"],
                        median_delta=res["median_delta"], p=res["p"]))
    for ref in (AF, H10):
        for view in rgt.VIEWS:
            ys = [rgt.gap(tabs[s_], labels, ref, view, f[s_].index) for s_ in rgt.SET_B]
            res = rgt.kruskal(ys)
            out.append(dict(hypothesis="Set B", outcome=f"r_i(L, {'AF' if ref == AF else 'H10'})", view=view,
                            set=";".join(rgt.SET_B), n=res["n"], statistic_name="H (Kruskal-Wallis)",
                            statistic=res["H"], epsilon_sq=res["epsilon_sq"], p=res["p"],
                            per_stratum={s_: dict(median=float(np.median(y)), mean=float(np.mean(y)))
                                         for s_, y in zip(rgt.SET_B, ys)}))
    return out


def cmd_regime(_):
    from revision1 import regime_tests as rgt
    chk = Checks("regime")
    stored = read_json(STATS / "regime_tests.json")
    f = {s: rgt.features(s) for s in rgt.SET_B + (rgt.SET_C, rgt.SET_D)}
    labels = rgt.TEN["G"] + rgt.TEN["P"] + [AF] + TG
    tabs = {s: rgt.episode_table(s, labels + [H10], f[s].index) for s in rgt.SET_B}
    tabs[rgt.SET_C] = rgt.episode_table(rgt.SET_C, labels, f[rgt.SET_C].index)
    tabs[rgt.SET_D] = rgt.episode_table(rgt.SET_D, labels, f[rgt.SET_D].index)

    # 1. the frozen 18 tests, recomputed by regime_tests.regime_tests on the same part files
    tests = rgt.regime_tests(f, tabs)
    for mine, theirs in zip(tests, stored["tests"]):
        chk.equal(f"{theirs['id']} identity", "stats/regime_tests.json",
                  (mine["id"], mine["learner"], mine["view"]), (theirs["id"], theirs["learner"], theirs["view"]))
        keys = ["statistic", "p", "p_holm"] + (["rank_biserial"] if "rank_biserial" in theirs else [])
        chk.close(f"{theirs['id']} statistic, p, Holm p", "stats/regime_tests.json", [mine[k] for k in keys],
                  [theirs[k] for k in keys])
        ts = {k: v for k, v in theirs["ten_seeds"].items() if isinstance(v, (int, float)) and v is not None}
        chk.close(f"{theirs['id']} ten-seed descriptive values", "stats/regime_tests.json ten_seeds",
                  [mine["ten_seeds"][k] for k in ts], list(ts.values()))

    # 2. this module's own copy of the tests, run for the first five agents of each learner with their generators,
    #    must give the same statistics and p-values (the proof that the copy used for Trust-gated PPO is right)
    for arm, (j1, j2, j5) in (("G", (1, 2, 5)), ("P", (3, 4, 6))):
        mine = regime_for(f, tabs, rgt.LEARNERS[arm], j1, j2, j5)
        theirs = [t for t in stored["tests"] if t["learner"] == arm]
        for m in mine:
            t = next(t for t in theirs if t["hypothesis"] == m["hypothesis"] and t["view"] == m["view"]
                     and t["outcome"] == m["outcome"])
            keys = ["statistic", "p"] + (["rank_biserial"] if "rank_biserial" in t else [])
            chk.close(f"copy of {t['id']} ({arm})", "stats/regime_tests.json", [m[k] for k in keys], [t[k] for k in keys])
            if "per_block" in t:
                chk.close(f"copy of {t['id']} per block", "stats/regime_tests.json", m["per_block"], t["per_block"])
            if "per_stratum" in t:
                chk.close(f"copy of {t['id']} per stratum", "stats/regime_tests.json",
                          [[m["per_stratum"][s]["median"], m["per_stratum"][s]["mean"]] for s in rgt.SET_B],
                          [[t["per_stratum"][s]["median"], t["per_stratum"][s]["mean"]] for s in rgt.SET_B])

    # 3. Trust-gated PPO (ten agents), outside the family
    rows = []
    for m in regime_for(f, tabs, TG, J_REGIME_TG + 1, J_REGIME_TG + 2, J_REGIME_TG + 5):
        analog = [t["id"] for t in stored["tests"] if t["hypothesis"] == m["hypothesis"] and t["view"] == m["view"]
                  and t["outcome"] == m["outcome"]]
        rows.append(dict(learner="TGI30", agents=len(TG), analog_of=";".join(analog), **{
            k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in m.items()},
            adjustment="none (descriptive; outside the Holm family of the 18 regime tests)"))
    out = pd.DataFrame(rows)
    write_csv("regime.csv", out)
    chk.finish()
    print(out[["analog_of", "hypothesis", "view", "statistic", "rank_biserial", "p"]].to_string(index=False))


# ---------------------------------------------------------------- threshold

def binned_share(F, names, blocks, thr, z):
    """threshold_analysis.binned_share with the policies as an argument (the draws do not depend on them)."""
    from revision1 import threshold_analysis as ta
    n = len(blocks)
    cat = np.full((n, ta.K), len(ta.Z_EDGES) + 1)
    cat[thr] = np.searchsorted(ta.Z_EDGES, z[thr], side="right")
    rng = np.random.default_rng([ta.GEN, ta.J_BOOT])
    M = np.zeros((n, ta.N_BOOT))
    for b in sorted(set(blocks)):
        inst = np.flatnonzero(blocks == b)
        idx = rng.integers(0, len(inst), (len(inst), ta.N_BOOT))
        M[inst] = (idx[None] == np.arange(len(inst))[:, None, None]).sum(1)
    edges = [-np.inf] + ta.Z_EDGES + [np.inf]
    rows = []
    for name in names:
        f = F[name]
        for c in range(len(ta.Z_EDGES) + 2):
            inbin = cat == c
            cnt, s = inbin.sum(1), np.where(inbin, f, 0).sum(1)
            n_pairs = int(cnt.sum())
            row = dict(panel="a", policy=name, view=None, bin=c,
                       bin_lo=edges[c] if c <= len(ta.Z_EDGES) else None,
                       bin_hi=edges[c + 1] if c <= len(ta.Z_EDGES) else None,
                       category="no threshold" if c == len(ta.Z_EDGES) + 1 else "z bin",
                       n_pairs=n_pairs, n_instances=int((cnt > 0).sum()), n_blocks=None,
                       value=float(s.sum() / n_pairs) if n_pairs else None, lo=None, hi=None, unit="share free")
            if n_pairs >= ta.MIN_PAIRS_CI:
                with np.errstate(invalid="ignore", divide="ignore"):
                    draws = (s @ M) / (cnt @ M)
                row["lo"], row["hi"] = (float(v) for v in np.nanpercentile(draws, [2.5, 97.5]))
                row["draws_without_pairs"] = int(np.isnan(draws).sum())
            rows.append(row)
    return rows


def gap_by_uptake(tab, fc, blocks, policies, names):
    """threshold_analysis.gap_by_uptake with the policies as an argument."""
    from revision1 import threshold_analysis as ta
    from revision1.regime_tests import gap
    from scipy import stats
    u = fc["u"].to_numpy(float)
    cat = np.searchsorted(ta.U_EDGES[1:-1], u, side="right")
    rows = []
    for name in names:
        for view in ("net", "prov"):
            r = 100 * gap(tab, policies[name], AF, view, fc.index)
            for c in range(len(ta.U_EDGES) - 1):
                means = [r[(cat == c) & (blocks == b)].mean() for b in sorted(set(blocks))
                         if ((cat == c) & (blocks == b)).any()]
                bcount = len(means)
                row = dict(panel="b", policy=name, view=view, bin=c, bin_lo=ta.U_EDGES[c], bin_hi=ta.U_EDGES[c + 1],
                           category="u bin", n_pairs=None, n_instances=int((cat == c).sum()), n_blocks=bcount,
                           value=float(np.mean(means)) if bcount else None, lo=None, hi=None,
                           unit="% of all-free cost")
                if bcount >= ta.MIN_BLOCKS_CI:
                    half = stats.t.ppf(0.975, bcount - 1) * np.std(means, ddof=1) / np.sqrt(bcount)
                    row["lo"], row["hi"] = row["value"] - half, row["value"] + half
                rows.append(row)
    return rows


def boot_rho(F, names, blocks, thr, logd, w):
    """r53_analyses cmd_threshold: rho-bar and its clustered bootstrap draws (the same draws for every policy)."""
    from revision1 import regime_tests as rgt
    from revision1 import threshold_analysis as ta
    from revision1.r53_analyses import J_BOOT_RHO, partial_cols
    parts = [np.flatnonzero((blocks == b) & thr) for b in sorted(set(blocks))]
    parts = [p for p in parts if len(p)]
    rng = np.random.default_rng([rgt.GEN, J_BOOT_RHO])
    draws = [rng.integers(0, len(p), (len(p), ta.N_BOOT)) for p in parts]
    K = ta.K
    out = {}
    for name in names:
        pairs = np.array([len(p) * K for p in parts])
        point, boot = 0.0, np.zeros(ta.N_BOOT)
        for inst, dr in zip(parts, draws):
            f, ld = F[name][inst], logd[inst]
            zz = ld + w[inst][:, None]
            point += len(inst) * K * float(partial_cols(f.ravel(), zz.ravel(), ld.ravel()))
            pick = inst[dr]
            stack = lambda X: X[pick].transpose(0, 2, 1).reshape(len(inst) * K, ta.N_BOOT)  # noqa: E731
            boot += len(inst) * K * partial_cols(stack(F[name]), stack(logd + w[:, None]), stack(logd))
        point, boot = point / pairs.sum(), boot / pairs.sum()
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[name] = (point, float(lo), float(hi))
    return out


def cmd_threshold(_):
    from revision1 import regime_tests as rgt
    from revision1 import threshold_analysis as ta
    from revision1.guidance_tests import groups_of
    from revision1.r53_analyses import perm_null
    chk = Checks("threshold")
    fc = rgt.features(rgt.SET_C)
    labels = rgt.TEN["G"] + rgt.TEN["P"] + [AF, H10, H30] + TG
    tab = rgt.episode_table(rgt.SET_C, labels, fc.index, k=ta.K)
    blocks = fc["block"].to_numpy(int)
    thr, z, logd, w, _, _, _ = ta.geometry(fc, blocks)
    pols = dict(ta.POLICIES, TGI30=TG)
    F = {name: ta.share_matrix(tab, labs, fc.index) for name, labs in pols.items()}
    stored = read_json(SUMMARY / "setC_threshold.json")
    ci = pd.read_csv(SUMMARY / "r53_threshold_ci.csv").set_index("policy")
    old = {t["policy"]: t for t in stored["tests"]}
    old.update(stored["descriptive"]["same_test_other_policies"])

    # clustered test: the stored statistics, p and per-block values of all six policies
    for name, t in old.items():
        res = ta.clustered_test(F[name], blocks, thr, logd, w, t["j"])
        chk.close(f"clustered test {name}", "summary/setC_threshold.json",
                  [res["statistic"], res["p"]] + res["per_block"], [t["statistic"], t["p"]] + t["per_block"])
    tg = ta.clustered_test(F["TGI30"], blocks, thr, logd, w, J_CT_TG)
    # bootstrap interval (r53 draws) and permutation null (r53_analyses.perm_null)
    rho = boot_rho(F, list(pols), blocks, thr, logd, w)
    for name in ci.index:
        chk.close(f"rho-bar and bootstrap interval {name}", "summary/r53_threshold_ci.csv", rho[name],
                  ci.loc[name, ["rho_bar", "ci_lo", "ci_hi"]])
    perm, p_tg = perm_null(F["TGI30"], blocks, thr, logd, w, J_CT_TG)
    chk.close("Trust-gated rho-bar: bootstrap point = clustered test statistic", "this run", rho["TGI30"][0],
              tg["statistic"])
    chk.close("Trust-gated p: perm_null = clustered test", "this run", p_tg, tg["p"])
    for name in ("G", "P10"):
        pm, p = perm_null(F[name], blocks, thr, logd, w, ta.J_CT[name])
        chk.close(f"permutation null {name}", "summary/r53_threshold_ci.csv",
                  [p, pm.mean(), *np.percentile(pm, [2.5, 97.5])],
                  ci.loc[name, ["perm_p", "perm_null_mean", "perm_null_lo", "perm_null_hi"]])
    # within instances
    within = stored["descriptive"]["within_instances"]
    grp_inst = groups_of(np.repeat(np.arange(len(fc)), ta.K))
    d_flat = np.stack(fc["d_g"].to_numpy()).ravel()
    for name in ("G", "P"):
        r, p = rgt.perm_test(F[name].ravel(), d_flat, grp_inst, ta.J_WITHIN[name])
        chk.close(f"within-instance Spearman {name}", "summary/setC_threshold.json",
                  [r, p, int((np.ptp(F[name], axis=1) > 0).sum())],
                  [within[name]["mean_spearman_f_d"], within[name]["p"], within[name]["instances_f_not_constant"]])
    r_w, p_w = rgt.perm_test(F["TGI30"].ravel(), d_flat, grp_inst, J_WITHIN_TG)
    # bins of Figure S7.4: reproduce the stored rows of the four plotted policies, then add Trust-gated PPO
    stored_bins = pd.read_csv(SUMMARY / "setC_threshold.csv")
    mine = pd.DataFrame(binned_share(F, ta.DISPLAY, blocks, thr, z) + gap_by_uptake(tab, fc, blocks, pols, ta.DISPLAY))
    num_cols = ["bin", "bin_lo", "bin_hi", "n_pairs", "n_instances", "n_blocks", "value", "lo", "hi"]
    chk.equal("bin rows: policies, panels, views", "summary/setC_threshold.csv",
              list(zip(mine.panel, mine.policy, mine.view.fillna(""))),
              list(zip(stored_bins.panel, stored_bins.policy, stored_bins.view.fillna(""))))
    chk.close("bin values and intervals", "summary/setC_threshold.csv", mine[num_cols].astype(float).to_numpy(),
              stored_bins[num_cols].astype(float).to_numpy())
    bins = pd.DataFrame(binned_share(F, ["TGI30"], blocks, thr, z) + gap_by_uptake(tab, fc, blocks, pols, ["TGI30"]))
    bins.insert(2, "agents", len(TG))
    out = pd.DataFrame([dict(
        policy="TGI30", labels=";".join(TG), agents=len(TG), rho_bar=tg["statistic"], ci_lo=rho["TGI30"][1],
        ci_hi=rho["TGI30"][2], p=tg["p"], j=J_CT_TG, perm_null_mean=float(perm.mean()),
        perm_null_lo=float(np.percentile(perm, 2.5)), perm_null_hi=float(np.percentile(perm, 97.5)),
        **{f"block_{b + 1}": v for b, v in enumerate(tg["per_block"])}, pairs=int(sum(tg["pairs_per_block"])),
        within_spearman=r_w, within_p=p_w, within_j=J_WITHIN_TG,
        within_instances_f_not_constant=int((np.ptp(F["TGI30"], axis=1) > 0).sum()), within_instances=len(fc),
        adjustment="none (descriptive; outside the Holm correction over CT1 and CT2)",
        bootstrap=f"instances resampled within each block; default_rng([{rgt.GEN}, 51]), the draws of every policy")])
    write_csv("threshold.csv", out)
    write_csv("setC_bins.csv", bins)
    chk.finish()
    print(out.drop(columns=["labels", "bootstrap", "adjustment"]).T.to_string())


# ---------------------------------------------------------------- panels

def cmd_panels(_):
    from revision1 import analysis as an
    from revision1 import results_tables as rt
    chk = Checks("panels")
    g5, p5 = [f"G_s{i}" for i in range(1, 6)], [f"P_s{i}" for i in range(1, 6)]
    bt = pd.read_csv(SUMMARY / "breakthroughs_by_set.csv")
    bt = bt[(bt.block == "test") & (bt.kind == "arm")].set_index(["set", "row"])
    lt = pd.read_csv(SUMMARY / "learner_tests_by_set.csv").set_index(["set", "view", "arm", "other"])
    rows = []
    for s in an.PANEL_SETS:
        extra = ["threshold_rule_paid", "threshold_rule_free"] if s == rt.SET_A else []
        labels = g5 + p5 + TG + [AF, H10, H30] + extra
        df, _ = rt.load(s, labels=labels)          # complete part files of every label, or it raises
        eps = sorted(df["episode"].unique())
        for lab in labels:
            assert sorted(df.loc[df.label == lab, "episode"].unique()) == eps, (s, lab)
        tables = an.view_tables(df, s)
        ext = pd.read_csv(STATS / f"{s}_panelext.csv")
        gnet = pd.read_csv(STATS / f"{s}_test_vs_G.csv").set_index("other")
        inst = df.groupby(["label", "instance"])[["total_infections", "breakthroughs", "infection_events"]].mean()
        per = inst.groupby("label").mean()
        for arm, labs in (("G", g5), ("P", p5)):
            m = per.loc[labs].mean()
            chk.close(f"infections {arm} {s}", "summary/breakthroughs_by_set.csv",
                      [m["total_infections"], m["breakthroughs"]], bt.loc[(s, arm), ["new_infections", "breakthroughs"]])
        tg_inf = per.loc[TG].mean()
        for view in ("net", "provision"):
            t = tables[view]
            gcols, pcols, tcols = an.seed_cols(t, "G"), an.seed_cols(t, "P"), an.seed_cols(t, "TGI30")
            assert (gcols, pcols, tcols) == (g5, p5, TG)
            # reproduction: two-level rows of Guided PPO against pure PPO, the H = 10 heuristic and all-free
            cols = ["mean_arm", "mean_other", "mean_diff", "ci_low", "ci_high", "share_af", "share_af_low",
                    "share_af_high"]
            for other, bcols in (("P", pcols), (H10, [H10]), (AF, [AF])):
                r = an.two_level_row(t, gcols, bcols, view, "G", other)
                st = ext[(ext.part == "two_level") & (ext.view == view) & (ext.arm == "G") & (ext.other == other)]
                chk.close(f"two-level G minus {other} {s} ({view})", f"stats/{s}_panelext.csv",
                          [r[c] for c in cols], st[cols].iloc[0])
                l_ = lt.loc[(s, view, "G", other)]
                chk.close(f"learner-test interval G minus {other} {s} ({view})", "summary/learner_tests_by_set.csv",
                          [r["share_af"], r["share_af_low"], r["share_af_high"]],
                          l_[["share_af", "share_af_low", "share_af_high"]])
            # reproduction: the median difference and the Guided-cheaper share of the panel table (against pure PPO)
            d = (t["G"] - t["P"]).to_numpy()
            src = (gnet.loc["P"] if view == "net" else
                   ext[(ext.part == "panel_provision") & (ext.arm == "G") & (ext.other == "P")].iloc[0])
            chk.close(f"median and win rate G vs P {s} ({view})", f"stats/{s}_test_vs_G.csv or _panelext.csv",
                      [np.median(d), np.mean(d < 0), t["P"].mean()], [src["median_diff"], src["win_rate"],
                                                                      src["mean_other"]])
            # Trust-gated PPO
            r = an.two_level_row(t, gcols, tcols, view, "G", "TGI30")
            dt = (t["G"] - t["TGI30"]).to_numpy()
            teacher = an.two_level_row(t, tcols, [H30], view, "TGI30", H30)
            vs_af = an.two_level_row(t, tcols, [AF], view, "TGI30", AF)
            rows.append(dict(
                set=s, view=view, n=len(t), n_episodes=len(eps), tg_agents=len(tcols), g_agents=len(gcols),
                TG_mean=float(t["TGI30"].mean()), G_mean=float(t["G"].mean()),
                TG_minus_G=-r["mean_diff"], TG_minus_G_lo=-r["ci_high"], TG_minus_G_hi=-r["ci_low"],
                TG_minus_G_median=float(np.median(-dt)), G_cheaper_pct=100 * float(np.mean(dt < 0)),
                new_infections=float(tg_inf["total_infections"]), breakthroughs=float(tg_inf["breakthroughs"]),
                TG_minus_H30_share_af=teacher["share_af"], TG_minus_H30_share_af_low=teacher["share_af_low"],
                TG_minus_H30_share_af_high=teacher["share_af_high"], TG_minus_H30_diff=teacher["mean_diff"],
                TG_minus_AF_share_af=vs_af["share_af"], TG_minus_AF_share_af_low=vs_af["share_af_low"],
                TG_minus_AF_share_af_high=vs_af["share_af_high"],
                interval="analysis.two_level_row (two_level_draws, seed 0, 10,000 draws): agents of each arm, then "
                         "instances; arms resampled independently"))

        if s == rt.SET_A:
            set_a_rows(df, chk)
    out = pd.DataFrame(rows)
    write_csv("panels.csv", out)
    chk.finish()
    print(out[["set", "view", "TG_mean", "TG_minus_G", "TG_minus_G_lo", "TG_minus_G_hi", "G_cheaper_pct",
               "TG_minus_H30_share_af", "new_infections", "breakthroughs"]].round(3).to_string(index=False))


def set_a_rows(df, chk):
    """Set A: the Trust-gated row of Table S7.1(c) and the threshold rules minus Trust-gated PPO (Table S7.14)."""
    from revision1 import results_tables as rt
    eps = sorted(df["episode"].unique())
    pol = pd.read_csv(SUMMARY / "setA_policies.csv").set_index("row")
    g5 = [f"G_s{i}" for i in range(1, 6)]
    cols = ["mean_net", "mean_provision", "mean_payer", "mean_societal"] + rt.COMPONENTS

    def record(labs):
        rec = {f"mean_{v}": float(rt.table(df, rt.VIEW_COL[v], eps)[labs].mean(1).mean()) for v in rt.VIEWS}
        rec.update({c: float(rt.table(df, c, eps)[labs].mean(1).mean()) for c in rt.COMPONENTS})
        return rec

    for name, labs in (("G", g5), ("all_free", [AF]), ("network_heuristic_H30", [H30])):
        rec = record(labs)
        chk.close(f"Set A row {name}", "summary/setA_policies.csv", [rec[c] for c in cols], pol.loc[name, cols])
    rec = record(TG)
    rec.update(row="TGI30", kind="arm", n_seeds=len(TG), labels=";".join(TG), n_instances=int(df["instance"].nunique()),
               n_episodes=len(eps), breakthrough_share=rec["breakthroughs"] / rec["infection_events"])
    write_csv("setA.csv", pd.DataFrame([rec]))

    # threshold rules (results_tables.cmd_threshold_subset), rule minus Guided PPO reproduced first
    same, meta = rt.threshold_exists(df, rt.problems(rt.SET_A))
    ts = read_json(SUMMARY / "threshold_subset.json")
    keys = ["mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "wins", "losses", "ties", "p_wilcoxon"]
    out = []
    for view in ("net", "provision"):
        t = rt.table(df, rt.VIEW_COL[view])
        for r in ts["results"][view]:
            if r["comparator"] != "G":
                continue
            rule = "threshold_rule_paid" if r["subset"] == "threshold_exists" else r["rule"]
            tt = t if r["subset"] == "all" else t.loc[same[same].index]
            m = rt.compare(tt, [rule], g5)
            chk.close(f"threshold rule {r['rule']} minus G, {r['subset']} ({view})", "summary/threshold_subset.json",
                      [m[k] for k in keys], [r[k] for k in keys])
        for subset, rule in (("all", "threshold_rule_paid"), ("all", "threshold_rule_free"),
                             ("threshold_exists", "threshold_rule_paid")):
            tt = t if subset == "all" else t.loc[same[same].index]
            m = rt.compare(tt, [rule], TG)
            out.append(dict(view=view, subset=subset, n_instances=m["n_instances"],
                            rule=rule if subset == "all" else "threshold_rule (either fallback)", comparator="TGI30",
                            **{k: m[k] for k in keys if k != "p_wilcoxon"}, n_seeds_b=m["n_seeds_b"],
                            adjustment="none (outside the nine comparisons of each view; no p printed)"))
    write_csv("threshold_subset.csv", pd.DataFrame(out))


# ---------------------------------------------------------------- main

COMMANDS = {"byset": cmd_byset, "regime": cmd_regime, "threshold": cmd_threshold, "panels": cmd_panels}


def main():
    ap = argparse.ArgumentParser(description="Family sets: Trust-gated PPO on Sets A-G (no simulation)")
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    a = ap.parse_args()
    from revision1.regime_tests import Refused
    try:
        for name in (COMMANDS if a.command == "all" else [a.command]):
            COMMANDS[name](a)
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
