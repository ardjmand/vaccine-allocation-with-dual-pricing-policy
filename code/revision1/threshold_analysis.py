"""
Clustered threshold test on Set C: the analysis plan, Section 12.4
(fixed 2026-12-10 16:33, after Sets B-D were opened on 2026-12-07). Not a family of
the plan.

    python -B -m revision1.threshold_analysis   # run from code/, after revision1.regime_tests
    # writes RUN/eval/summary/setC_threshold.json and setC_threshold.csv

In instance i the threshold position of group g is z_ig = log(p_bar_i / p*_ig) = log d_ig + w_i, where
p*_ig is the price threshold of Theorem 2 (metadata p_threshold_g) and the offset w_i is the same for the
five groups. Within an instance z varies only through d, so the test permutes the offsets between the
instances of a block (the five groups of an instance move together). One deviation from Section 12.4:
w_i is computed in float64 from its definition, because the stored thresholds carry float32 rounding
(see geometry); the ranks of z within the blocks and the z bins are checked to be the same.
- CT1 (G_s1-s5, j = 21) and CT2 (P_s1-s5, j = 22): rho-bar, the mean over the 5 blocks (weighted by the
  number of pairs with a threshold) of the partial Spearman of the group share free f_ig and z_ig given
  log d_ig; 10,000 permutations of the offsets within the blocks; two-sided p; Holm over m = 2;
  stated direction rho-bar > 0. Only instances with a threshold (mu > 0 and eta > mu) enter; the test
  runs only with at least 20 such instances.
- Reading rule: "tracks the threshold beyond the price sensitivity" for a learner with Holm p < 0.05 and
  rho-bar > 0; otherwise "tracks price sensitivity" only if its H-C2 is confirmed (read from
  RUN/eval/stats/regime_tests.json); otherwise neither phrase.
Descriptive: the same test for H10 (j = 23), H30 (24), G10 (25) and P10 (26); the within-instance
Spearman of f and d (j = 31-34 for G, P, H10, H30); the partial Spearman of f with log p_bar and with
-log ln(eta/mu) (from the inverse Spearman matrix); the counts of pairs; the binned display of
Figure 5(a) (share free by bins of z, instance bootstrap within blocks, j = 41); the gap to all-free by
paid-uptake bins of Figure 5(b) (t intervals over the block means).

Draw order: each permutation of a test draws one rng.permutation of the offsets of each
block, in block order; the bootstrap draws rng.integers(0, n_b, (n_b, 10,000)) for each block, in block
order, and the same draws serve every policy and bin. Bins are closed on the left.

A part file that is missing or holds other episodes than expected stops the script with exit code 2
before anything is computed.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.guidance_tests import groups_of, holm, spearman  # noqa: E402
from revision1.regime_tests import (  # noqa: E402
    AF, ALPHA, DATA_LABELS, GEN, H10, H30, LEARNERS, N_PERM, SET_C, STATS_DIR, SUMMARY_DIR, TEN, VIEWS, Refused,
    episode_table, features, gap, mat, metadata, perm_test, refuse_on_error, write_json)
from revision1.settings import atomic_write_text  # noqa: E402

N_BOOT = 10_000
K = 5
MIN_INSTANCES = 20                                     # the test runs only with >= 20 instances with a threshold
Z_EDGES = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]       # interior edges; outer edges -inf and +inf
U_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
MIN_PAIRS_CI, MIN_BLOCKS_CI = 10, 3
TOL_OFFSET = 1e-9
TOL_STORED = 1e-6                                      # float32 rounding of the stored thresholds (see geometry)
POLICIES = {"G": LEARNERS["G"], "P": LEARNERS["P"], "H10": [H10], "H30": [H30], "G10": TEN["G"], "P10": TEN["P"]}
J_CT = {"G": 21, "P": 22, "H10": 23, "H30": 24, "G10": 25, "P10": 26}
J_WITHIN = {"G": 31, "P": 32, "H10": 33, "H30": 34}
J_BOOT = 41
DISPLAY = ("G", "P", "H10", "H30")


def load():
    if not (STATS_DIR / "regime_tests.json").exists():
        raise Refused("Refused: run revision1.regime_tests first (the reading rule needs H-C2).")
    fc = features(SET_C)
    labels = TEN["G"] + TEN["P"] + [AF, H10, H30]
    return fc, episode_table(SET_C, labels, fc.index, k=K)


def geometry(fc, blocks):
    """Threshold flags, z [n x K], log d [n x K], the offsets w [n] (NaN without a threshold), the
    instance-level ingredients log p_bar and -log ln(eta / mu), and the record of the offset check.

    Deviation (recorded in the output): the stored thresholds p_threshold_g carry float32 rounding, so
    z - log d computed from them spreads by about 1e-7 between the groups of an instance, above the
    tolerance 1e-9 of Section 12.4. The offset is therefore taken from its definition in float64,
    w_i = log p_bar_i - log ln(eta_i / mu_i), and z = log d + w; its spread is checked at 1e-9. The z of
    the stored thresholds must agree within TOL_STORED and give the same ranks within every block, so
    the statistic is the same as with the stored thresholds."""
    mu, eta = fc["mu"].to_numpy(float), fc["eta"].to_numpy(float)
    thr = fc["threshold_exists"].to_numpy(bool)
    assert (thr == ((mu > 0) & (eta > mu))).all(), "threshold_exists differs from mu > 0 and eta > mu"
    logd = np.log(np.stack(fc["d_g"].to_numpy()))
    logp = np.log(fc["p_bar"].to_numpy(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        neg_loglog = np.where(thr, -np.log(np.log(eta / mu)), np.nan)
    w = np.where(thr, logp + neg_loglog, np.nan)
    z = logd + w[:, None]
    spread = np.ptp((z - logd)[thr], axis=1).max()
    assert spread <= TOL_OFFSET, f"z - log d differs between the groups of an instance ({spread:.3g})"
    z_stored = np.full(logd.shape, np.nan)
    z_stored[thr] = logp[thr, None] - np.log(np.stack(fc["p_threshold_g"].to_numpy())[thr])
    diff = float(np.abs(z_stored - z)[thr].max())
    same_ranks = all((stats.rankdata(z_stored[thr & (blocks == b)].ravel())
                      == stats.rankdata(z[thr & (blocks == b)].ravel())).all() for b in sorted(set(blocks)))
    same_bins = bool((np.searchsorted(Z_EDGES, z_stored[thr], side="right")
                      == np.searchsorted(Z_EDGES, z[thr], side="right")).all())
    assert diff <= TOL_STORED and same_ranks and same_bins, (diff, same_ranks, same_bins)
    check = dict(tolerance=TOL_OFFSET, spread_float64_offset=float(spread),
                 spread_stored_thresholds=float(np.ptp((z_stored - logd)[thr], axis=1).max()),
                 max_abs_diff_z_stored_vs_float64=diff, ranks_within_blocks_identical=same_ranks,
                 z_bins_identical=same_bins,
                 deviation="offset taken as log p_bar - log ln(eta/mu) in float64; the stored thresholds "
                           "(float32 rounding) give the same within-block ranks of z and the same z bins")
    return thr, z, logd, w, logp, neg_loglog, check


def share_matrix(tab, labels, ids):
    """f_ig [n x K]: per group, the mean over the episodes, then over the seeds."""
    return np.stack([mat(tab, labels, f"f{g}", ids).mean(1) for g in range(K)], 1)


def partial(f, Z, logd):
    """Partial Spearman of f and each column of Z given log d; 0 where the denominator is 0."""
    rfz, rzd = spearman(f, Z), spearman(logd, Z)
    rfd = float(spearman(f, logd))
    den = np.sqrt((1 - rfd ** 2) * (1 - rzd ** 2))
    return np.divide(rfz - rfd * rzd, den, out=np.zeros(np.shape(rfz)), where=den > 0)


def clustered_test(F, blocks, thr, logd, w, j):
    """rho-bar of Section 12.4 and its two-sided permutation p (offsets permuted within the blocks)."""
    parts = []
    for b in sorted(set(blocks)):
        inst = np.flatnonzero((blocks == b) & thr)           # instances with a threshold, problem-set order
        if len(inst):
            parts.append((inst, F[inst].ravel(), logd[inst].ravel(), np.repeat(np.arange(len(inst)), K)))
    n_pairs = np.array([len(f) for _, f, _, _ in parts])
    rng = np.random.default_rng([GEN, j])
    perms = [np.empty((N_PERM, len(inst))) for inst, _, _, _ in parts]
    for k in range(N_PERM):
        for (inst, _, _, _), pm in zip(parts, perms):
            pm[k] = rng.permutation(w[inst])
    obs = sum(n * float(partial(f, ld + w[inst][pos], ld)) for n, (inst, f, ld, pos) in zip(n_pairs, parts))
    obs /= n_pairs.sum()
    perm = sum(n * partial(f, ld[:, None] + pm[:, pos].T, ld) for n, (inst, f, ld, pos), pm
               in zip(n_pairs, parts, perms)) / n_pairs.sum()
    p = (1 + int((np.abs(perm) >= abs(obs) - 1e-12).sum())) / (1 + N_PERM)
    per_block = [float(partial(f, ld + w[inst][pos], ld)) for inst, f, ld, pos in parts]
    return dict(statistic=float(obs), p=float(p), per_block=per_block, pairs_per_block=n_pairs.tolist())


def ingredients(F, blocks, thr, logd, logp, negll):
    """Partial Spearman of f with log p_bar and with -log ln(eta/mu), each given the other two variables,
    from the inverse Spearman matrix of (f, log d, log p_bar, -log ln(eta/mu)) in each block; weighted
    by the pairs with a threshold; 0 for a block whose matrix is singular."""
    tot, n_tot, singular = np.zeros(2), 0, []
    for b in sorted(set(blocks)):
        inst = np.flatnonzero((blocks == b) & thr)
        if not len(inst):
            continue
        cols = [F[inst].ravel(), logd[inst].ravel(), np.repeat(logp[inst], K), np.repeat(negll[inst], K)]
        R = np.corrcoef(np.array([stats.rankdata(c) for c in cols]))
        n = len(cols[0])
        n_tot += n
        if not np.isfinite(R).all() or np.linalg.matrix_rank(R) < 4:
            singular.append(int(b))
            continue
        Pm = np.linalg.inv(R)
        tot += n * np.array([-Pm[0, k] / np.sqrt(Pm[0, 0] * Pm[k, k]) for k in (2, 3)])
    tot /= n_tot
    return dict(f_log_p_bar=float(tot[0]), f_neg_log_ln_eta_mu=float(tot[1]), singular_blocks=singular)


def binned_share(F, blocks, thr, z):
    """Figure 5(a): share free by bins of z (plus 'no threshold'), with the instance bootstrap."""
    n = len(blocks)
    cat = np.full((n, K), len(Z_EDGES) + 1)                   # last category: no threshold
    cat[thr] = np.searchsorted(Z_EDGES, z[thr], side="right")
    rng = np.random.default_rng([GEN, J_BOOT])
    M = np.zeros((n, N_BOOT))
    for b in sorted(set(blocks)):
        inst = np.flatnonzero(blocks == b)
        idx = rng.integers(0, len(inst), (len(inst), N_BOOT))
        M[inst] = (idx[None] == np.arange(len(inst))[:, None, None]).sum(1)
    edges = [-np.inf] + Z_EDGES + [np.inf]
    rows = []
    for name in DISPLAY:
        f = F[name]
        for c in range(len(Z_EDGES) + 2):
            inbin = cat == c
            cnt, s = inbin.sum(1), np.where(inbin, f, 0).sum(1)
            n_pairs = int(cnt.sum())
            row = dict(panel="a", policy=name, view=None, bin=c,
                       bin_lo=edges[c] if c <= len(Z_EDGES) else None,
                       bin_hi=edges[c + 1] if c <= len(Z_EDGES) else None,
                       category="no threshold" if c == len(Z_EDGES) + 1 else "z bin",
                       n_pairs=n_pairs, n_instances=int((cnt > 0).sum()), n_blocks=None,
                       value=float(s.sum() / n_pairs) if n_pairs else None, lo=None, hi=None, unit="share free")
            if n_pairs >= MIN_PAIRS_CI:
                with np.errstate(invalid="ignore", divide="ignore"):
                    draws = (s @ M) / (cnt @ M)
                row["lo"], row["hi"] = (float(v) for v in np.nanpercentile(draws, [2.5, 97.5]))
                row["draws_without_pairs"] = int(np.isnan(draws).sum())
            rows.append(row)
    return rows


def gap_by_uptake(tab, fc, blocks):
    """Figure 5(b): gap to all-free (% of all-free cost) by bins of u; block means and t intervals."""
    u = fc["u"].to_numpy(float)
    cat = np.searchsorted(U_EDGES[1:-1], u, side="right")
    rows = []
    for name in DISPLAY:
        for view in VIEWS:
            r = 100 * gap(tab, POLICIES[name], AF, view, fc.index)
            for c in range(len(U_EDGES) - 1):
                means = [r[(cat == c) & (blocks == b)].mean() for b in sorted(set(blocks))
                         if ((cat == c) & (blocks == b)).any()]
                bcount = len(means)
                row = dict(panel="b", policy=name, view=view, bin=c, bin_lo=U_EDGES[c], bin_hi=U_EDGES[c + 1],
                           category="u bin", n_pairs=None, n_instances=int((cat == c).sum()), n_blocks=bcount,
                           value=float(np.mean(means)) if bcount else None, lo=None, hi=None,
                           unit="% of all-free cost")
                if bcount >= MIN_BLOCKS_CI:
                    half = stats.t.ppf(0.975, bcount - 1) * np.std(means, ddof=1) / np.sqrt(bcount)
                    row["lo"], row["hi"] = row["value"] - half, row["value"] + half
                rows.append(row)
    return rows


def run(fc, tab):
    blocks = fc["block"].to_numpy(int)
    thr, z, logd, w, logp, negll, offset_check = geometry(fc, blocks)
    ids = fc.index
    F = {name: share_matrix(tab, labels, ids) for name, labels in POLICIES.items()}
    n_thr = int(thr.sum())
    counts = dict(pairs=len(thr) * K, instances=len(thr), instances_with_threshold=n_thr,
                  pairs_with_threshold=n_thr * K, pairs_above_threshold=int((z[thr] > 0).sum()))
    hc2 = {d["learner"]: d["result"] for d in
           json.loads((STATS_DIR / "regime_tests.json").read_text(encoding="utf-8"))["decisions"]
           if d["hypothesis"] == "H-C2"}
    tests, descriptive = [], {}
    if n_thr < MIN_INSTANCES:
        for tid, name in (("CT1", "G"), ("CT2", "P")):
            tests.append(dict(id=tid, policy=name, completed=False, p=1.0,
                              reason=f"only {n_thr} instances have a threshold (fewer than {MIN_INSTANCES})"))
    else:
        for tid, name in (("CT1", "G"), ("CT2", "P")):
            tests.append(dict(id=tid, policy=name, seeds=POLICIES[name], j=J_CT[name], completed=True,
                              direction="rho_bar > 0", **clustered_test(F[name], blocks, thr, logd, w, J_CT[name])))
        for name in ("H10", "H30", "G10", "P10"):
            descriptive[name] = dict(j=J_CT[name], label="descriptive",
                                     **clustered_test(F[name], blocks, thr, logd, w, J_CT[name]))
    for t, ph in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = float(ph)
        beyond = t["completed"] and ph < ALPHA and t["statistic"] > 0
        t["reading"] = ("tracks the threshold beyond the price sensitivity" if beyond else
                        "tracks price sensitivity" if hc2[t["policy"]] == "confirmed" else
                        "neither phrase: describe the binned display")
        t["h_c2_result"] = hc2[t["policy"]]
    grp_inst = groups_of(np.repeat(np.arange(len(ids)), K))   # one group per instance, problem-set order
    d_flat = np.stack(fc["d_g"].to_numpy()).ravel()
    within = {}
    for name, j in J_WITHIN.items():
        rho, p = perm_test(F[name].ravel(), d_flat, grp_inst, j)
        within[name] = dict(j=j, mean_spearman_f_d=rho, p=p, instances=len(ids),
                            instances_f_not_constant=int((np.ptp(F[name], axis=1) > 0).sum()))
    ingr = {name: ingredients(F[name], blocks, thr, logd, logp, negll) for name in POLICIES}
    rows = binned_share(F, blocks, thr, z) + gap_by_uptake(tab, fc, blocks)
    return dict(counts, offset_check=offset_check), tests, descriptive, within, ingr, rows


def main():
    argparse.ArgumentParser(description="Clustered threshold test on Set C (Section 12.4, C7)").parse_args()
    fc, tab = refuse_on_error(load)
    counts, tests, descriptive, within, ingr, rows = run(fc, tab)
    csv_text = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
    out_csv = SUMMARY_DIR / "setC_threshold.csv"
    if not atomic_write_text(out_csv, csv_text):
        raise SystemExit(f"could not write {out_csv}")
    print(f"wrote {out_csv}")
    res = dict(
        analysis="clustered threshold test on Set C; not a family of the plan; Holm m = 2 "
                 "over CT1 and CT2",
        **metadata(__file__, [DATA_LABELS["sets_B_D"]]),
        counts=counts, episodes_without_epoch=int(tab["no_epoch"].sum()), tests=tests,
        descriptive=dict(same_test_other_policies=descriptive, within_instances=within,
                         threshold_ingredients=ingr),
        csv=dict(file=out_csv.name, sha256=hashlib.sha256(out_csv.read_bytes()).hexdigest(),
                 panels="a: share free by bins of z (Figure 5(a)); b: gap to all-free by bins of u (Figure 5(b))"))
    write_json(SUMMARY_DIR / "setC_threshold.json", res)
    print(json.dumps(counts))
    for t in tests:
        print(f"{t['id']} {t['policy']}: rho-bar {t.get('statistic', float('nan')):.4f}, p {t['p']:.4g}, "
              f"Holm p {t['p_holm']:.4g}; {t['reading']}")
    for name, d in descriptive.items():
        print(f"  {name} (descriptive): rho-bar {d['statistic']:.4f}, p {d['p']:.4g}")
    for name, d in within.items():
        print(f"  within instances {name}: {d['mean_spearman_f_d']:.4f} (p {d['p']:.4g}); "
              f"f not constant in {d['instances_f_not_constant']} of {d['instances']}")


if __name__ == "__main__":
    main()
