"""
By-set table of the 16 benchmark sets other than Set A: the source of
main Table 7 and of the per-set rows of the S7 tables.

    python -B -m revision1.by_set          # run from code/; writes RUN/eval/summary/by_set.csv

Sets, in the order of the per-set sign tests S-set1-16: A-prime, B-stable, B-borderline, B-unstable,
C, D, E at N = 300, 500, 1,000, 2,000, 5,000 and 10,000, F, and G at 10, 15 and 20 groups. E at
5,000 and 10,000 and the G sets are scale checks outside the panel (column outside_panel).

One row per set and cost view (net cost; provision view = net cost plus c_V per paid dose):
- the paired gap to all-free of Guided PPO and Pure PPO (the five panel seeds G_s1-s5 and P_s1-s5;
  an arm's cost on an instance is the mean over its seeds) and of the H = 10 and H = 30 heuristics
  (empty where the policy was not run). gap_pct is the mean over the instances of
  (X_i - AF_i) / AF_i, the relative gap; gap_ratio_pct is
  the mean difference over the mean all-free cost. Both in % of the all-free cost;
- 95% percentile intervals from 10,000 bootstrap draws: for an arm, the seeds and then the instances
  are resampled (two-level); for a heuristic, the instances. Generator numpy.random.default_rng(
  [20261210, 600 + k]) for the k-th set; in each draw the instances, the G seeds and the P seeds are
  drawn in that order, and the same draws serve both views and both gap forms;
- the share of group-epochs designated free (mean over the instances; an arm's value on an instance is
  the mean over its seeds);
- the per-set sign test of the guided arm against the pure-PPO arm (ten seeds, with GN and PN, on the
  eight sets of the unused pool; five elsewhere), as eval/guidance/S-set.json holds it (read only).
  This script first recomputes the counts and p-values of S-set1-17 from the part files and stops if
  any differs from the file.
The intervals are descriptive (no plan family). The sets were opened on 2026-12-07 (families S-set,
S-pat and GF); no row of Set A is used.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.guidance_tests import S_SETS, U8, holm, sign_p, tie_counts  # noqa: E402
from revision1.regime_tests import (  # noqa: E402
    AF, GEN, H10, H30, LEARNERS, SUMMARY_DIR, TEN, VIEWS, episode_table, features, mat, refuse_on_error)
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

N_BOOT = 10_000
OUTSIDE_PANEL = {"set_E_scale_N5000", "set_E_scale_N10000", "set_G_K10", "set_G_K15", "set_G_K20"}
S_SET_FILE = EVAL_DIR / "guidance" / "S-set.json"


def sign_arms(s):
    """The arms of the per-set sign test: ten seeds on the unused pool, five elsewhere (S-set)."""
    return (TEN["G"], TEN["P"]) if s in U8 else (LEARNERS["G"], LEARNERS["P"])


def load():
    data = {}
    for s in S_SETS:
        f = features(s)
        run = [lab for lab in (H10, H30) if (EVAL_DIR / "sets" / s / "test" / lab).is_dir()]
        labels = sorted(set(sum(sign_arms(s), [])) | set(LEARNERS["G"] + LEARNERS["P"])) + [AF] + run
        data[s] = (f, episode_table(s, labels, f.index), run)
    return data


def check_s_set(data):
    """Recompute S-set1-17 (both views) from the part files; stop unless they equal S-set.json."""
    frozen = json.loads(S_SET_FILE.read_text(encoding="utf-8"))
    rows = {}
    for view in VIEWS:
        tests, pooled = [], []
        for s in S_SETS:
            f, tab, _ = data[s]
            la, lb = sign_arms(s)
            a, b = mat(tab, la, view, f.index).mean(1), mat(tab, lb, view, f.index).mean(1)
            af = mat(tab, [AF], view, f.index)[:, 0]
            pooled.append((a, b, af))
            w, l, t = tie_counts(a, b, af)
            tests.append(dict(set=s, n=len(a), wins=w, losses=l, ties=t, p=sign_p(w, l),
                              mean_x=float(((a - b) / af).mean())))
        a, b, af = (np.concatenate(z) for z in zip(*pooled))
        w, l, t = tie_counts(a, b, af)
        tests.append(dict(set="all 16 sets", n=len(a), wins=w, losses=l, ties=t, p=sign_p(w, l),
                          mean_x=float(((a - b) / af).mean())))
        for t, ph in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = float(ph)
        stored = frozen["views"][view]
        assert len(stored) == len(tests) == 17
        for mine, theirs in zip(tests, stored):
            for k in ("set", "n", "wins", "losses", "ties"):
                if mine[k] != theirs[k]:
                    raise SystemExit(f"S-set check failed: {view} {theirs['id']} {k}: {mine[k]} != {theirs[k]}")
            for k in ("p", "p_holm", "mean_x"):
                if not np.isclose(mine[k], theirs[k], rtol=1e-9, atol=1e-15):
                    raise SystemExit(f"S-set check failed: {view} {theirs['id']} {k}: {mine[k]} != {theirs[k]}")
        rows[view] = {t["set"]: dict(t, seeds=len(t["arms"][0])) for t in stored if t["set"] in S_SETS}
    print("S-set1-17 reproduce from the part files (counts exact; p, Holm p and mean x within 1e-9), both views")
    return rows


def boot_draws(rng, n, k):
    """Instance draws [n x N_BOOT], then the seed weights of the G and the P arm [k x N_BOOT] each."""
    inst = rng.integers(0, n, (n, N_BOOT))
    weights = [(rng.integers(0, k, (k, N_BOOT))[None] == np.arange(k)[:, None, None]).sum(1) / k for _ in range(2)]
    return inst, weights


def boot_gaps(xb, af, inst):
    """Bootstrap draws of gap_pct and gap_ratio_pct. xb [n x N_BOOT]: an arm's seed-resampled means, or a
    heuristic's cost repeated; the instance draws are then applied to xb and to all-free alike."""
    xb, afb = np.take_along_axis(xb, inst, 0), af[inst]
    return 100 * ((xb - afb) / afb).mean(0), 100 * (xb - afb).sum(0) / afb.sum(0)


def summarize(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def table(data, sign):
    rows = []
    for k, s in enumerate(S_SETS, 1):
        f, tab, run = data[s]
        ids, n = f.index, len(f)
        inst, (wg, wp) = boot_draws(np.random.default_rng([GEN, 600 + k]), n, len(LEARNERS["G"]))
        af = mat(tab, [AF], "net", ids)[:, 0]
        assert tab.loc[AF, "vax_paid"].sum() == 0
        for view in VIEWS:
            row = dict(set=s, view=view, n=n, outside_panel=s in OUTSIDE_PANEL,
                       data_label="opened 2026-12-07 (S-set, S-pat, GF); not seen before the analysis plan")
            for name, labels, w in (("G", LEARNERS["G"], wg), ("P", LEARNERS["P"], wp),
                                    ("H10", [H10], None), ("H30", [H30], None)):
                if name == "H30" and H30 not in run:
                    continue
                m = mat(tab, labels, view, ids)
                x = m.mean(1)
                rel, ratio = boot_gaps(np.repeat(x[:, None], N_BOOT, 1) if w is None else m @ w, af, inst)
                for col, point, dr in (("gap_pct", 100 * ((x - af) / af).mean(), rel),
                                       ("gap_ratio_pct", 100 * (x - af).sum() / af.sum(), ratio)):
                    row[f"{name}_{col}"], row[f"{name}_{col}_lo"], row[f"{name}_{col}_hi"] = summarize(point, dr)
                row[f"{name}_free"] = float(mat(tab, labels, "free", ids).mean(1).mean())
            t = sign[view][s]
            row.update(sign_seeds=t["seeds"], sign_wins=t["wins"], sign_losses=t["losses"], sign_ties=t["ties"],
                       sign_p=t["p"], sign_p_holm=t["p_holm"], sign_mean_x_pct=100 * t["mean_x"],
                       no_epoch_episodes=int(tab["no_epoch"].sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    argparse.ArgumentParser(description="By-set table of the sets other than Set A (C6)").parse_args()
    data = refuse_on_error(load)
    sign = check_s_set(data)
    df = table(data, sign)
    out = SUMMARY_DIR / "by_set.csv"
    if not atomic_write_text(out, df.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {out}")
    print(f"wrote {out}")
    show = df[df.view == "net"][["set", "n", "G_gap_pct", "G_gap_pct_lo", "G_gap_pct_hi", "P_gap_pct",
                                 "H10_gap_pct", "H30_gap_pct", "G_free", "P_free", "sign_wins", "sign_losses",
                                 "sign_ties", "sign_p_holm"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
