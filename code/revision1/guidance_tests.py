"""
Tests of the guidance analysis plan.

    python -m revision1.guidance_tests --family GF        # run from code/, once every job of the family is done
    python -m revision1.guidance_tests --family S-chk
    python -m revision1.guidance_tests --dry-run          # six synthetic cases in a temporary folder

Families: GF (primary) and the secondary families S-prov, S-teach, S-chk, S-pat, S-rule, S-set,
S-des, S-tune, S-rel and S-speed. A family runs only when every part file it needs exists and holds
exactly its expected episodes. Otherwise the script lists what is missing and exits with code 2,
and it computes nothing. A secondary family that reads the new sets also waits until family GF has
run (eval/guidance/GF.json exists): the plan reads no new-set result before all GF jobs are done.
S-prov reads the same files as GF. S-speed reads only the V curves of the new runs.

After the cutoff (2026-12-16 23:59) the late-seed rule of Section 4 applies by itself, and every run
sees the files as they were at the cutoff: a file written later counts as missing. A test uses the
seeds whose part files for that test are complete; a test whose arm has too few seeds is "not
completed" (p = 1). In GF and S-prov a late fixed-policy file still refuses (primary jobs are never
cut). In a secondary family it makes only the tests that need it "not completed".

Every instance is keyed by (set, instance ID). Each family writes eval/guidance/<family>.json
atomically and prints a short table. Net cost decides. The provision view (net cost plus c_V per
paid dose, c_V = Problem.C_free_vax) decides in S-prov, and together with net cost in S-pat; in the
other families its numbers are descriptive.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

# ---------------------------------------------------------------- numbers fixed by the plan

TIE_REL = 1e-6              # tie: |A_i - B_i| <= 1e-6 x AF_i (Section 3)
N_PERM = 10_000             # permutations of TQ in GF1 (and of the features in S-pat1, S-pat4)
N_BOOT = 10_000             # draws of every bootstrap
GATE_OFFSET, GATE_EPISODES = 200, 10   # gate episodes 200-209 (Sections 3 and 8)
MIN_T_PLUS = 30             # GF2 and S-prov2 need |T+| >= 30
TQ_STRICT = -0.01           # descriptive GF2 variant: T+ = {TQ < -1%}
BAND = 0.01                 # R1/R2: more than 1% below / above all-free
CVAR_SHARE = 0.10           # R5: worst 10% of instances
COLLAPSE_FREE, COLLAPSE_COST = 0.99, 0.005   # a seed collapses: >= 99% free and within 0.5% of AF
CUTOFF = datetime(2026, 12, 16, 23, 59)
MIN_SEEDS = {10: 8, 5: 4, 3: 2}   # late-seed rule (Section 4): seeds an arm of this size needs at the cutoff
HOLM_M = {"GF": 6, "S-prov": 6, "S-teach": 3, "S-chk": 4, "S-pat": 4, "S-rule": 4, "S-set": 17,
          "S-des": 7, "S-tune": 2, "S-rel": 5, "S-speed": 4}
# Tests of a family that the article does not report and this repository does not hold. Each keeps its place in the
# Holm correction of its family with p = 1; S-rule4 has the smallest p of family S-rule, so its Holm p is the same.
UNLISTED = {"S-rule": 3}

APRIME, SET_A, VAL = "set_A_prime", "set_A_main", "val_V"
U8_SIZES = {APRIME: 300, "set_B_stable": 30, "set_B_borderline": 30, "set_B_unstable": 30,
            "set_C_threshold_grid": 180, "set_D_topology_grid": 54, "set_E_scale_N1000": 20, "set_F_lowprev": 60}
U8 = list(U8_SIZES)
B_SETS = U8[1:4]
SET_C, SET_D = "set_C_threshold_grid", "set_D_topology_grid"
S_SETS = [APRIME] + B_SETS + [SET_C, SET_D] + [f"set_E_scale_N{n}" for n in (300, 500, 1000, 2000, 5000, 10000)] \
    + ["set_F_lowprev"] + [f"set_G_K{k}" for k in (10, 15, 20)]   # S-set1-16, in the order of the plan
REAL_SIZES = {**U8_SIZES, SET_A: 100, VAL: 30}
DESIGNS = ["PRIOR", "NOISY", "KLc", "KICK", "BCT", "DAG", "SHAPE"]   # S-des1-7
CURVE_STEPS = [10240, 20480, 30720, 40960, 51200, 61440, 71680, 81920, 90112, 100352,
               110592, 120832, 131072, 141312, 151552]   # the 15 checkpoints of every 150k run on V
AF_V_MEAN = 10175.459       # AF's exact mean net cost on V (L1 threshold)
PT_SETTINGS = ["PENT05", "PLR3", "PEP4"]   # wave-4 pure-PPO settings, in the order of the PT rule

assert sum(U8_SIZES.values()) == 704 and len(U8) == 8
assert len(S_SETS) == 16 and set(U8) <= set(S_SETS) and HOLM_M["S-set"] == len(S_SETS) + 1
assert len(DESIGNS) == HOLM_M["S-des"]
assert len(CURVE_STEPS) == 15 and sum(s >= 20480 for s in CURVE_STEPS) == 14
assert math.comb(10, 5) ** 2 == 63_504 and math.comb(15, 5) == 3_003       # relabelings (Section 3)
assert round(2 / math.comb(10, 5), 4) == 0.0079 and round(2 / math.comb(8, 3), 3) == 0.036   # smallest exact p

AF, H = "all_free", "network_heuristic"
TEST, GATE, VALB = "test", f"ep{GATE_OFFSET}", "val"
VIEWS = ("net", "prov", "free")
SEEDED = re.compile(r"_s\d+$")


def seeds(arm, n=5):
    return [f"{arm}_s{i}" for i in range(1, n + 1)]


G_OLD, P_OLD, GN, PN = seeds("G"), seeds("P"), seeds("GN"), seeds("PN")
G10, P10 = G_OLD + GN, P_OLD + PN
SH150, GH, PRIOR150 = seeds("SH150"), seeds("GH"), seeds("PRIOR150")
G100 = seeds("G100")


def old_code(label):
    """G_s1-5 and P_s1-5 ran the code of 2026-11-30 14:03; every other run the newer code."""
    return label.rsplit("_s", 1)[0] in ("G", "P")


# ---------------------------------------------------------------- inputs

class Refused(Exception):
    """A family cannot run: a part file it needs is missing or incomplete."""


class Source:
    """Where the tests read: an evaluation folder, instance features per set, test episodes per set."""

    def __init__(self, eval_dir, problems, episodes):
        self.eval_dir = Path(eval_dir)
        self.problems = problems    # set name -> {instance ID: features}, in problem-set order
        self.episodes = episodes    # set name -> number of test episodes


def problem_table(problems):
    """The instance features the tests use, in problem-set order."""
    feats = {}
    for p in problems:
        md = p.metadata
        feats[p.problem_id] = dict(
            c_v=float(p.C_free_vax), avg_deg=float(p.avg_deg), topology=str(p.network_type),
            block=md.get("grid_block"), rep=md.get("grid_rep"),
            u=float(np.mean(np.exp(-np.asarray(md["d_g"]) * p.p_paid))) if "d_g" in md else None)
    assert len(feats) == len(problems), "instance IDs repeat within a set"
    return feats


def run_root_source():
    """The real run root. Loads the problem sets with revision1.evaluate_sets (imports torch)."""
    from revision1.evaluate_sets import EPISODES, load_set
    assert EPISODES[APRIME] == 10   # A-prime: 300 instances x 10 episodes (Section 3)

    def problems(name):
        feats = problem_table(load_set(name).problems)
        assert name not in REAL_SIZES or len(feats) == REAL_SIZES[name], (name, len(feats))
        assert name != APRIME or list(feats) == [f"Ap_{i:04d}" for i in range(300)]
        return feats
    return Source(EVAL_DIR, problems, EPISODES)


class Data:
    """The part files of one family: declared first, then checked all at once, then read."""

    def __init__(self, src, cutoff=None, strict=False):
        self.src, self.cutoff = src, cutoff   # cutoff: None, or the time whose files the late-seed rule uses
        self.strict = strict  # GF and S-prov: at the cutoff only seeds may be late (primary jobs are never cut)
        self.units = {}     # (set, block, label) -> [(unit, path, expected {(instance, episode)})]
        self.files = []     # other files that must exist (mean-field trajectories)
        self.feats = {}
        self.v = {}         # (set, block, label, unit, instance) -> episode means (net, prov, free)
        self.bad = set()    # (set, block, label) incomplete at the cutoff
        self.absent = set() # other files missing at the cutoff (secondary families only)

    def features(self, s):
        if s not in self.feats:
            self.feats[s] = self.src.problems(s)
        return self.feats[s]

    def instances(self, s):
        return list(self.features(s))

    def need(self, sets, labels, block=TEST, episodes=None):
        for s in sets:
            eps = range(GATE_OFFSET, GATE_OFFSET + GATE_EPISODES) if block == GATE \
                else range(episodes or self.src.episodes[s])
            for label in labels:
                folder = self.src.eval_dir / "sets" / s / block / label
                self.units[(s, block, label)] = [(i, folder / f"{i}.csv", {(i, e) for e in eps})
                                                 for i in self.instances(s)]

    def need_val(self, labels):
        """V curves of runs (every checkpoint step), or the all-free reference on V."""
        pairs = {(i, e) for i in self.instances(VAL) for e in (0, 1)}   # V: 30 instances x 2 episodes
        for label in labels:
            if label == AF:
                path = self.src.eval_dir / "val" / "_reference" / f"{AF}.csv"
                self.units[(VAL, VALB, AF)] = [("ref", path, pairs)]
            else:
                folder = self.src.eval_dir / "val" / f"ppo_{label}"
                self.units[(VAL, VALB, label)] = [(st, folder / f"step_{st:07d}.csv", pairs) for st in CURVE_STEPS]

    def need_file(self, path):
        self.files.append(Path(path))

    def ok(self, path):
        """The file exists and, under the late-seed rule, was written by the cutoff."""
        return path.exists() and (self.cutoff is None or path.stat().st_mtime <= self.cutoff.timestamp())

    def may_set_aside(self, lost):
        """Late-seed rule (Section 4), only at the cutoff. GF and S-prov may set aside only seeds."""
        return self.cutoff is not None and (not self.strict or not self.absent
                                            and all(SEEDED.search(k[2]) for k in lost))

    def check(self):
        """Refuse unless every unit exists with exactly its expected (instance, episode) rows, then keep
        the episode means. Under the late-seed rule an incomplete unit is set aside instead."""
        lost = {}
        for key, units in self.units.items():
            for unit, path, pairs in units:
                if not self.ok(path):
                    lost.setdefault(key, []).extend(sorted(pairs))
        self.absent = {p for p in self.files if not self.ok(p)}
        if (lost or self.absent) and not self.may_set_aside(lost):
            raise Refused(self._report(lost, sorted(self.absent)))
        for key, units in self.units.items():
            for unit, path, pairs in units:
                if self.ok(path):
                    lost.setdefault(key, []).extend(self._read(key, unit, path, pairs))
        lost = {k: v for k, v in lost.items() if v}
        if lost and not self.may_set_aside(lost):
            raise Refused(self._report(lost, []))
        self.bad = set(lost)

    def _read(self, key, unit, path, pairs):
        """Episode means of one part file; returns the expected keys it lacks (or a note on extra rows)."""
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        got = [(r["instance"], int(r["episode"])) for r in rows]
        if len(got) != len(pairs) or set(got) != pairs:
            return sorted(pairs - set(got)) or [("unexpected rows in", path.name)]
        feats = self.features(key[0])
        acc = {}
        for r in rows:
            cost = float(r["total_cost"])
            acc.setdefault(r["instance"], []).append(
                (cost, cost + feats[r["instance"]]["c_v"] * float(r["vax_paid"]), float(r["free_frac"])))
        for i, vals in acc.items():
            self.v[key + (unit, i)] = tuple(np.mean(vals, axis=0))
        return []

    @staticmethod
    def _report(lost, absent):
        lines = ["Refused: part files or episodes are missing; nothing was computed."]
        for n, ((s, block, label), keys) in enumerate(sorted(lost.items())):
            if n == 40:
                lines.append(f"  ... and {len(lost) - 40} more (set, label) pairs")
                break
            lines.append(f"  {s} [{block}] {label}: {len(keys)} missing (instance, episode) keys")
        first = [(s, label) + tuple(k) for (s, block, label), keys in sorted(lost.items()) for k in keys[:5]][:5]
        if first:
            lines.append("  first missing keys (set, label, instance, episode): " + "; ".join(map(str, first)))
        lines += [f"  missing file: {p}" for p in absent]
        return "\n".join(lines)

    def done(self, label, sets, block=TEST):
        """No part file of `label` on `sets` was set aside under the late-seed rule."""
        return not any((s, block, label) in self.bad for s in sets)

    def use(self, labels, sets, block=TEST):
        """The labels of one arm that a test may use: all of them; at the cutoff, the seeds complete in
        `sets`, if the arm keeps its minimum number of seeds (Section 4). None if it does not."""
        ok = [lab for lab in labels if self.done(lab, sets, block)]
        return ok if len(ok) >= MIN_SEEDS.get(len(labels), len(labels)) else None

    def col(self, sets, label, view="net", block=TEST):
        k = VIEWS.index(view)
        return np.array([self.v[(s, block, label, i, i)][k] for s in sets for i in self.instances(s)])

    def mat(self, sets, labels, view="net", block=TEST):
        return np.column_stack([self.col(sets, lab, view, block) for lab in labels])

    def set_ids(self, sets):
        return np.repeat(np.arange(len(sets)), [len(self.instances(s)) for s in sets])

    def curve(self, label, view="net"):
        """Mean V cost of one run at each checkpoint (mean over V instances of the episode means)."""
        k = VIEWS.index(view)
        return np.array([np.mean([self.v[(VAL, VALB, label, st, i)][k] for i in self.instances(VAL)])
                         for st in CURVE_STEPS])

    def val_ref(self, view="net"):
        k = VIEWS.index(view)
        return float(np.mean([self.v[(VAL, VALB, AF, "ref", i)][k] for i in self.instances(VAL)]))


def teacher_horizon(src):
    """Horizon of the better teacher HT, chosen on V by revision1.choose_teacher."""
    return json.loads((src.eval_dir / "teacher_choice.json").read_text(encoding="utf-8"))["horizon"]


def pt_labels(src):
    """Seeds of PT: the wave-4 setting with the lowest selected V cost (ties: first in the order)."""
    files = [src.eval_dir / "selection" / f"ppo_{n}_s1.json" for n in PT_SETTINGS]
    absent = [str(f) for f in files if not f.exists()]
    if absent:
        raise Refused("Refused: PT is not chosen yet; missing selection files: " + ", ".join(absent))
    costs = [json.loads(f.read_text(encoding="utf-8"))["selected_cost"] for f in files]
    return seeds(PT_SETTINGS[costs.index(min(costs))], 3)


# ---------------------------------------------------------------- statistics

def tie_counts(a, b, af):
    """Wins (a < b), losses and ties of arm a against arm b; a tie is |a - b| <= 1e-6 x AF."""
    d, tol = a - b, TIE_REL * af
    return int((d < -tol).sum()), int((d > tol).sum()), int((np.abs(d) <= tol).sum())


def sign_p(w, l):
    """Exact two-sided binomial test of wins against losses; ties are excluded."""
    return float(stats.binomtest(w, w + l).pvalue) if w + l else 1.0


def wilson(w, n):
    if n == 0:
        return None
    ci = stats.binomtest(w, n).proportion_ci(method="wilson")
    return [float(ci.low), float(ci.high)]


def holm(p):
    """Holm step-down adjusted p-values, in input order."""
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for j, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, (len(p) - j) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_p(b):
    """Bootstrap p: twice the smaller tail share at 0, at least 1/N_BOOT and at most 1."""
    return float(min(1.0, max(1 / N_BOOT, 2 * min((b <= 0).mean(), (b >= 0).mean()))))


def spearman(x, y):
    """Spearman correlation with mid-ranks, column by column; 0 where x or y is constant."""
    rx, ry = stats.rankdata(x, axis=0), stats.rankdata(y, axis=0)
    rx, ry = rx - rx.mean(axis=0), ry - ry.mean(axis=0)
    if rx.ndim > ry.ndim:
        ry = ry[:, None]
    if ry.ndim > rx.ndim:
        rx = rx[:, None]
    num, den = (rx * ry).sum(0), np.sqrt((rx ** 2).sum(0) * (ry ** 2).sum(0))
    return np.divide(num, den, out=np.zeros(np.shape(num)), where=den > 0)


def rho_bar(parts):
    """Within-set Spearman averaged with weights n_s; parts = [(x_s, y_s)] per set."""
    return sum(len(x) * spearman(x, y) for x, y in parts) / sum(len(x) for x, _ in parts)


def groups_of(ids):
    return [np.flatnonzero(ids == j) for j in np.unique(ids)]


def perm_rho(x, y, groups, rng):
    """rho-bar of x and y, and its two-sided p from N_PERM permutations of y within the groups."""
    obs = float(rho_bar([(x[g], y[g]) for g in groups]))
    perm = rho_bar([(x[g], rng.permuted(np.tile(y[g], (N_PERM, 1)), axis=1).T) for g in groups])
    return obs, (1 + int((np.abs(perm) >= abs(obs) - 1e-12).sum())) / (1 + N_PERM)


def partial_rho(x, y, z, groups):
    """Partial Spearman of x and y given z within each set, averaged with weights n_s."""
    tot = 0.0
    for g in groups:
        rxy, rxz, ryz = (float(spearman(a[g], b[g])) for a, b in ((x, y), (x, z), (y, z)))
        den = math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
        tot += len(g) * ((rxy - rxz * ryz) / den if den > 0 else 0.0)
    return tot / sum(len(g) for g in groups)


def relabelings(la, lb, stratify):
    """Every split of the seeds la + lb into arms of the observed sizes; within each code version when
    `stratify`, else from the pool. Rows are masks of arm A; row `obs` is the observed split."""
    labels = la + lb
    strata = [[j for j, lab in enumerate(labels) if old_code(lab) == v] for v in (True, False)] \
        if stratify else [list(range(len(labels)))]
    choices = [list(itertools.combinations(st, sum(labels[j] in la for j in st))) for st in strata if st]
    rows = [sum(c, ()) for c in itertools.product(*choices)]
    M = np.zeros((len(rows), len(labels)), bool)
    for r, cols in enumerate(rows):
        M[r, list(cols)] = True
    obs = np.flatnonzero((M == (np.arange(len(labels)) < len(la))).all(1))
    assert len(obs) == 1
    return M, int(obs[0])


def seed_p(A, B, M, obs, stat, chunk=4096):
    """Seed-label permutation p (Section 3): stat(arm-A means, arm-B means) over every relabeling;
    p = min(1, 2 x min(#{T >= T_obs}, #{T <= T_obs}) / number of relabelings)."""
    C, ka = np.hstack([A, B]), int(M[0].sum())
    kb = M.shape[1] - ka
    T = np.concatenate([stat(C @ M[c:c + chunk].T.astype(float) / ka, C @ (~M[c:c + chunk]).T.astype(float) / kb)
                        for c in range(0, len(M), chunk)])
    t = T[obs]
    return float(min(1.0, 2 * min((T >= t).sum(), (T <= t).sum()) / len(T)))


def sd_stat(af):
    """Decided share s_d of arm A over arm B, for many relabelings at once (columns)."""
    tol = (TIE_REL * af)[:, None]

    def f(a, b):
        w, l = (a - b < -tol).sum(0), (a - b > tol).sum(0)
        return np.divide(w, w + l, out=np.full(w.shape, 0.5), where=(w + l) > 0)
    return f


def rho_stat(af, tq, groups):
    """rho-bar of x = (A - B) / AF and TQ, for many relabelings at once."""
    def f(a, b):
        x = (a - b) / af[:, None]
        return rho_bar([(x[g], tq[g]) for g in groups])
    return f


def two_level(rng, mats, groups, stat, chunk=500):
    """Two-level bootstrap (Section 3): in each draw the seeds of each arm (the columns of each matrix)
    and then the instances within each set are resampled. stat(arm means [n x c], instance draws
    [per set, n_s x c]) returns c values (or c rows) per chunk of c draws."""
    out = []
    for c0 in range(0, N_BOOT, chunk):
        c = min(chunk, N_BOOT - c0)
        means = []
        for m in mats:
            k = m.shape[1]
            pick = rng.integers(0, k, (k, c))
            means.append(m @ ((pick[None] == np.arange(k)[:, None, None]).sum(1) / k))
        out.append(stat(means, [g[rng.integers(0, len(g), (len(g), c))] for g in groups]))
    return np.concatenate(out)


def take(x, draws):
    """Rows of x (n x c) picked by per-set draws (n_s x c each), stacked."""
    return np.concatenate([np.take_along_axis(x, dr, axis=0) for dr in draws])


def strat_wilcoxon(d, af, groups):
    """Stratified Wilcoxon signed-rank test (Section 5), normal approximation with the tie correction;
    differences that are ties (Section 3) are dropped."""
    T = V = 0.0
    for g in groups:
        dd = d[g][np.abs(d[g]) > TIE_REL * af[g]]
        n = len(dd)
        if n == 0:
            continue
        t = np.unique(np.abs(dd), return_counts=True)[1]
        T += (stats.rankdata(np.abs(dd))[dd > 0].sum() - n * (n + 1) / 4) / (n + 1)
        V += (n * (n + 1) * (2 * n + 1) / 24 - (t ** 3 - t).sum() / 48) / (n + 1) ** 2
    return float(2 * stats.norm.sf(abs(T) / math.sqrt(V))) if V > 0 else 1.0


def exact_mw(a, b):
    """Exact two-sided Mann-Whitney test with mid-ranks: every split of the pooled values is enumerated,
    p = min(1, 2 x the smaller tail). Returns p, the sign (+1: a ranks lower) and the mid-ranks."""
    x = np.concatenate([a, b])
    r = stats.rankdata(x)
    T = r[np.array(list(itertools.combinations(range(len(x)), len(a))))].sum(1)
    t = r[:len(a)].sum()
    p = float(min(1.0, 2 * min((T >= t).mean(), (T <= t).mean())))
    return p, int(np.sign(len(a) * (len(x) + 1) / 2 - t)), r


def not_completed(tid, reason, two_sided=False):
    return dict(id=tid, completed=False, reason=reason, p=1.0, p_inst=1.0, p_meth=1.0, sign=0, two_sided=two_sided)


def decide(tests, fam):
    """Holm within a secondary family (m fixed by the plan); confirmed = Holm p < 0.05 in the stated
    direction (or either direction for a two-sided claim)."""
    m = HOLM_M[fam]
    ps = [t["p"] for t in tests] + [1.0] * UNLISTED.get(fam, 0)
    assert len(ps) == m, (fam, len(tests))
    for t, ph in zip(tests, holm(ps)):
        t.update(p_holm=float(ph), p_bonferroni=min(1.0, m * t["p"]),
                 confirmed=bool(t["completed"] and ph < 0.05 and (t["two_sided"] or t["sign"] > 0)))
    return tests


def narrow(d, sets, mask):
    """The sets that hold instances of `mask`, and the mask on the rows of those sets. The late-seed rule
    asks only for the jobs of the test (Section 4)."""
    sid = d.set_ids(sets)
    js = np.unique(sid[mask])
    return [sets[j] for j in js], mask[np.isin(sid, js)]


def sign_cmp(d, tid, la, lb, sets, view, two_sided=False, mask=None):
    """Sign test of arm la against arm lb on the instances of `sets` (optionally a mask of them)."""
    if mask is not None:
        sets, mask = narrow(d, sets, mask)
    ua, ub = d.use(la, sets), d.use(lb, sets)
    if ua is None or ub is None or not d.done(AF, sets):
        return not_completed(tid, "a job of this test is not complete at the cutoff (Section 4)", two_sided)
    a, b, af = d.mat(sets, ua, view).mean(1), d.mat(sets, ub, view).mean(1), d.col(sets, AF, view)
    if mask is not None:
        a, b, af = a[mask], b[mask], af[mask]
    w, l, t = tie_counts(a, b, af)
    x = (a - b) / af
    return dict(id=tid, completed=True, two_sided=two_sided, arms=[ua, ub], n=len(a), wins=w, losses=l, ties=t,
                s=w / len(a), s_d=w / (w + l) if w + l else None, wilson_s_d=wilson(w, w + l),
                mean_x=float(x.mean()), median_x=float(np.median(x)), statistic=w / (w + l) if w + l else None,
                p=sign_p(w, l), sign=int(np.sign(w - l)))


# ---------------------------------------------------------------- primary family GF (and S-prov)

def gf_boot(af):
    """Mean and median of x = (A - B) / AF and the win share s, per bootstrap draw."""
    def f(means, draws):
        d, afd = take(means[0] - means[1], draws), np.concatenate([af[dr] for dr in draws])
        x = d / afd
        return np.column_stack([x.mean(0), np.median(x, axis=0), (d < -TIE_REL * afd).mean(0)])
    return f


def gf_numbers(A, B, la, lb, af, sid, tq, stratify, rng, full=True):
    """One GF test on one pool. A, B: instances x seeds. With tq the statistic is rho-bar(x, TQ) with its
    permutation p (GF1); else s_d with the sign test. p_seed relabels the seeds (Section 3)."""
    groups = groups_of(sid)
    a, b = A.mean(1), B.mean(1)
    w, l, t = tie_counts(a, b, af)
    x = (a - b) / af
    M, obs = relabelings(la, lb, stratify)
    assert len(M) == {20: 63_504, 15: 3_003, 10: 252}.get(len(la) + len(lb), len(M))
    if tq is None:
        stat, p_inst, sign, f = (w / (w + l) if w + l else 0.5), sign_p(w, l), int(np.sign(w - l)), sd_stat(af)
    else:
        stat, p_inst = perm_rho(x, tq, groups, rng)
        sign, f = int(np.sign(stat)), rho_stat(af, tq, groups)
    p_seed = seed_p(A, B, M, obs, f)
    out = dict(n=len(a), wins=w, losses=l, ties=t, s=w / len(a), s_d=w / (w + l) if w + l else None,
               wilson_s_d=wilson(w, w + l), statistic=float(stat), sign=sign, p_inst=float(p_inst), p_seed=p_seed,
               p_meth=max(float(p_inst), p_seed), n_relabelings=len(M),
               mean_x=float(x.mean()), median_x=float(np.median(x)))
    if full:
        bs = two_level(rng, [A, B], groups, gf_boot(af))
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out.update(p_wilcoxon_strat=strat_wilcoxon(a - b, af, groups), mean_x_ci=[lo[0], hi[0]],
                   median_x_ci=[lo[1], hi[1]], s_ci=[lo[2], hi[2]])
    return out


def gate_tq(d, sets, view):
    """TQ_i = (H_gate - AF_gate) / AF_gate on the gate episodes (H = 10, Section 2)."""
    gaf = d.col(sets, AF, view, GATE)
    return (d.col(sets, H, view, GATE) - gaf) / gaf


def primary(d, view, ht):
    """GF1-GF6 in one view, with the numbers Section 3 reports next to them (S-prov1-6 in the provision view)."""
    assert U8[0] == APRIME
    rng = np.random.default_rng(20261202)
    sid, af, tq = d.set_ids(U8), d.col(U8, AF, view), gate_tq(d, U8, view)
    tplus, every = tq < 0, np.ones(len(af), bool)

    def one(tid, la, lb, na, nb, pool, stratify, rho=False):
        scope, rows = narrow(d, U8, pool)   # the seeds complete on the sets of this pool (Section 4)
        ua, ub = d.use(la, scope), d.use(lb, scope)
        if ua is None or ub is None:
            return not_completed(tid, "too few seeds (Section 4)")
        q = tq[pool] if rho else None
        r = gf_numbers(d.mat(scope, ua, view)[rows], d.mat(scope, ub, view)[rows], ua, ub, af[pool], sid[pool], q,
                       stratify, rng)
        na, nb = [x for x in ua if x in na], [x for x in ub if x in nb]
        new = gf_numbers(d.mat(scope, na, view)[rows], d.mat(scope, nb, view)[rows], na, nb, af[pool], sid[pool], q,
                         True, rng, full=False)
        r.update(id=tid, completed=True, two_sided=False, arms=[ua, ub], new_seeds_alone=dict(
            arms=[na, nb], **{k: new[k] for k in ("statistic", "sign", "p_inst", "p_seed", "n_relabelings",
                                                  "wins", "losses", "ties")}))
        return r

    n_plus = int(tplus.sum())
    tests = [one("GF1", G10, P10, GN, PN, every, True, rho=True),
             one("GF2", G10, P10, GN, PN, tplus, True) if n_plus >= MIN_T_PLUS
             else not_completed("GF2", f"|T+| = {n_plus} < {MIN_T_PLUS}"),
             one("GF3", G10, P10, GN, PN, sid == 0, True),
             one("GF4", G10, P10, GN, PN, every, True),
             one("GF5", SH150, P10, SH150, PN, every, False),
             one("GF6", GH, P10, GH, PN, every, False) if ht != 10 else not_completed("GF6", "HT is H = 10")]
    for t in tests:
        t["n_t_plus"] = n_plus

    def arm_means(t, pool):
        """The two arms' means on the instances of the pool (NaN elsewhere)."""
        scope, rows = narrow(d, U8, pool)
        a, b = np.full(len(af), np.nan), np.full(len(af), np.nan)
        a[pool], b[pool] = (d.mat(scope, arm, view).mean(1)[rows] for arm in t["arms"])
        return a, b

    groups = groups_of(sid)
    if tests[0]["completed"]:
        a, b = arm_means(tests[0], every)
        x = (a - b) / af
        tests[0]["partial_rho_given_log_af"] = partial_rho(x, tq, np.log(af), groups)
        tests[0]["rho_per_set"] = {U8[j]: float(spearman(x[g], tq[g])) for j, g in zip(np.unique(sid), groups)}
    if tests[1]["completed"]:
        a, b = arm_means(tests[1], tplus)
        tests[1]["prior150_vs_p10_on_t_plus"] = "in S-chk.json, S-chk1 (descriptive; GF does not wait for PRIOR150)"
        tests[1]["t_minus"] = one("GF2 on T-", G10, P10, GN, PN, ~tplus, True)
        per = {}
        for j, s in enumerate(U8):
            m = tplus & (sid == j)
            w, l, t = tie_counts(a[m], b[m], af[m])
            per[s] = dict(n_t_plus=int(m.sum()), wins=w, losses=l, ties=t, s=w / m.sum() if m.any() else None)
        tests[1]["t_plus_per_set"] = per
        m = tq < TQ_STRICT
        w, l, t = tie_counts(a[m], b[m], af[m])
        tests[1]["t_plus_strict"] = dict(threshold=TQ_STRICT, n=int(m.sum()), wins=w, losses=l, ties=t,
                                         s=w / m.sum() if m.any() else None, p=sign_p(w, l))
    if tests[3]["completed"]:
        a, b = arm_means(tests[3], every)
        per = {}
        for j, s in enumerate(U8):
            m = sid == j
            w, l, t = tie_counts(a[m], b[m], af[m])
            per[s] = dict(n=int(m.sum()), wins=w, losses=l, ties=t, s=w / m.sum(),
                          s_d=w / (w + l) if w + l else None, wilson_s_d=wilson(w, w + l))
        tests[3]["per_set"] = per
        tests[3]["s_equal_set_weights"] = float(np.mean([v["s"] for v in per.values()]))
    return tests


def decide_primary(tests, twins=None):
    """Holm with m = 6 on p_inst and on p_meth (Bonferroni x6 alongside). Confirmed: Holm p_inst < 0.05 in
    the stated direction, the extra condition holds (else the test is not completed), and the provision
    twin is not significant the other way. For the method also: Holm p_meth < 0.05 and the new seeds
    alone point the same way."""
    m = HOLM_M["GF"]
    assert len(tests) == m
    for key in ("p_inst", "p_meth"):
        for t, ph in zip(tests, holm([t[key] for t in tests])):
            t[key + "_holm"], t[key + "_bonferroni"] = float(ph), min(1.0, m * t[key])
    for k, t in enumerate(tests):
        t["confirmed"] = bool(t["completed"] and t["p_inst_holm"] < 0.05 and t["sign"] > 0)
        if twins is not None:
            tw = twins[k]
            t["twin_reversed"] = bool(tw["completed"] and tw["p_inst_holm"] < 0.05 and tw["sign"] < 0)
            t["confirmed"] = t["confirmed"] and not t["twin_reversed"]
            t["confirmed_method"] = bool(t["confirmed"] and t["p_meth_holm"] < 0.05
                                         and t["new_seeds_alone"]["sign"] > 0)
    return tests


def need_primary(d, ht):
    d.need(U8, G10 + P10 + SH150 + (GH if ht != 10 else []) + [AF])
    d.need(U8, [AF, H], GATE)


def fam_gf(d):
    ht = teacher_horizon(d.src)
    need_primary(d, ht)
    d.check()
    net, prov = primary(d, "net", ht), primary(d, "prov", ht)
    decide_primary(prov)
    decide_primary(net, twins=prov)
    return dict(decides="net cost; the provision view gives the S-prov twins", teacher_horizon=ht,
                views=dict(net=net, prov=prov))


def fam_prov(d):
    ht = teacher_horizon(d.src)
    need_primary(d, ht)
    d.check()
    return dict(decides="provision view", teacher_horizon=ht, views=dict(prov=decide_primary(primary(d, "prov", ht))))


# ---------------------------------------------------------------- secondary families

def secondary(name, tests, decides="net cost; provision-view numbers are descriptive"):
    return dict(decides=decides, views={v: decide(tests(v), name) for v in ("net", "prov")})


def fam_teach(d):
    ht = teacher_horizon(d.src)
    ids = [("S-teach1", False), ("S-teach2", True), ("S-teach3", True)]
    if ht == 10:   # GH is not trained (Section 2)
        return secondary("S-teach", lambda v: [not_completed(t, "HT is H = 10", ts) for t, ts in ids])
    ht_label = f"{H}_H{ht}"
    d.need(U8, GH + G10 + [ht_label, AF])
    d.check()
    return secondary("S-teach", lambda v: [sign_cmp(d, "S-teach1", GH, [ht_label], U8, v),
                                           sign_cmp(d, "S-teach2", GH, G10, U8, v, two_sided=True),
                                           sign_cmp(d, "S-teach3", [ht_label], [AF], U8, v, two_sided=True)])


def delta_boot(af, tq):
    """rho-bar(G10 - P10 vs TQ) minus rho-bar(other - P10 vs TQ), per bootstrap draw."""
    def f(means, draws):
        g, p, o = means

        def rb(arm):
            x = (arm - p) / af[:, None]
            return rho_bar([(np.take_along_axis(x, dr, axis=0), tq[dr]) for dr in draws])
        return rb(g) - rb(o)
    return f


def fam_chk(d):
    d.need(U8, G10 + P10 + PRIOR150 + SH150 + [AF])
    d.need(U8, [AF, H], GATE)
    d.check()

    def tests(view):
        rng = np.random.default_rng(20261203)
        sid, af, tq = d.set_ids(U8), d.col(U8, AF, view), gate_tq(d, U8, view)
        groups, tplus = groups_of(sid), tq < 0
        ug, up = d.use(G10, U8), d.use(P10, U8)
        out = []
        for tid, arm in (("S-chk1", PRIOR150), ("S-chk2", SH150)):
            uo = d.use(arm, U8)
            if ug is None or up is None or uo is None:
                out.append(not_completed(tid, "too few seeds (Section 4)"))
                continue
            Gm, Pm, Om = d.mat(U8, ug, view), d.mat(U8, up, view), d.mat(U8, uo, view)

            def rb(m):
                return float(rho_bar([(((m.mean(1) - Pm.mean(1)) / af)[g], tq[g]) for g in groups]))
            delta = rb(Gm) - rb(Om)
            bs = two_level(rng, [Gm, Pm, Om], groups, delta_boot(af, tq))
            out.append(dict(id=tid, completed=True, two_sided=False, arms=[ug, up, uo], statistic=delta,
                            rho_bar_guided=rb(Gm), rho_bar_other=rb(Om),
                            delta_ci=np.percentile(bs, [2.5, 97.5]).tolist(), p=boot_p(bs), sign=int(np.sign(delta))))
        if out[0]["completed"]:   # reported with GF2 (descriptive)
            out[0]["prior150_vs_p10_on_t_plus"] = sign_cmp(d, "PRIOR150 vs P10 on T+", PRIOR150, P10, U8, view,
                                                           mask=tplus)
        out.append(sign_cmp(d, "S-chk3", GN, PN, [APRIME], view))
        scope, rows = narrow(d, U8, tplus)   # S-chk4 needs only the sets that hold T+ instances (Section 4)
        u4g, u4p = d.use(G10, scope), d.use(P10, scope)
        if u4g is None or u4p is None:
            out.append(not_completed("S-chk4", "too few seeds (Section 4)"))
        else:
            a0 = af[tplus][:, None]

            def seed_rel(labels):
                return ((d.mat(scope, labels, view)[rows] - a0) / a0).mean(0)
            vg, vp = seed_rel(u4g), seed_rel(u4p)
            p, sign, _ = exact_mw(vg, vp)
            out.append(dict(id="S-chk4", completed=True, two_sided=False, arms=[u4g, u4p], n=int(tplus.sum()),
                            statistic=float(np.median(vg) - np.median(vp)), seed_values=[vg.tolist(), vp.tolist()],
                            p=p, sign=sign))
        return out
    return secondary("S-chk", tests)


def mf_dir(src, s):
    return src.eval_dir / "meanfield" / "bench" / s


def mf_errors(d, s):
    """S-pat4: e_i = (simulated - coarse group-level prediction) / simulated cumulative infections at
    epoch 10, all-paid vector. Returns e and the mask of instances with simulated infections > 0."""
    found = {}
    with open(mf_dir(d.src, s) / "traj.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["epoch"] == "10" and r["scope"] == "all" and r["action"] == "00000":
                found[r["instance"]] = (float(r["cuminf_mean"]), float(r["cuminf_coarse"]))
    ids = d.instances(s)
    lack = [i for i in ids if i not in found]
    if lack:
        raise Refused(f"Refused: the mean-field trajectories of {s} lack {len(lack)} instances, e.g. {lack[:3]}")
    sim, coarse = np.array([found[i] for i in ids]).T
    keep = sim > 0
    return np.divide(sim - coarse, sim, out=np.zeros(len(sim)), where=keep), keep


def fam_pat(d):
    sets = B_SETS + [SET_C, SET_D]
    d.need(sets, G10 + P10 + [AF])
    for s in B_SETS:
        d.need_file(mf_dir(d.src, s) / "metrics.csv")   # written last: marks a finished mf_bench job
        d.need_file(mf_dir(d.src, s) / "traj.csv")
    d.check()
    err = None if d.absent else {s: mf_errors(d, s) for s in B_SETS}   # absent only after the cutoff

    def tests(view):
        rng = np.random.default_rng(20261204)

        def pat1(x):
            fc = [d.features(SET_C)[i] for i in d.instances(SET_C)]
            rho, p = perm_rho(x[SET_C], np.array([f["u"] for f in fc]),
                              groups_of(np.array([f["block"] for f in fc])), rng)
            return dict(n=len(fc), statistic=rho, p=p, sign=int(np.sign(-rho)))

        def pat2(x):
            pairs = {}
            for i, xi in zip(d.instances(SET_D), x[SET_D]):
                f = d.features(SET_D)[i]
                pairs.setdefault((f["rep"], f["topology"]), {})[f["avg_deg"]] = xi
            diff = np.array([v[4.0] - v[10.0] for _, v in sorted(pairs.items())])
            assert len(diff) == 18   # 6 replicates x 3 topologies
            nz = diff[diff != 0]
            r = stats.rankdata(np.abs(nz))
            rb = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
            return dict(n=len(diff), statistic=float(np.median(diff)), rank_biserial=rb,
                        p=float(stats.wilcoxon(diff).pvalue), sign=int(np.sign(-rb)))

        def pat3(x):
            xs, xu = x["set_B_stable"], x["set_B_unstable"]
            mw = stats.mannwhitneyu(xs, xu, alternative="two-sided")
            return dict(n=[len(xs), len(xu)], statistic=float(np.median(xs) - np.median(xu)), p=float(mw.pvalue),
                        sign=int(np.sign(len(xs) * len(xu) / 2 - mw.statistic)))

        def pat4(x):
            xb = np.concatenate([x[s][err[s][1]] for s in B_SETS])
            eb = np.concatenate([err[s][0][err[s][1]] for s in B_SETS])
            strata = np.concatenate([np.full(err[s][1].sum(), j) for j, s in enumerate(B_SETS)])
            rho, p = perm_rho(xb, eb, groups_of(strata), rng)
            return dict(n=len(xb), statistic=rho, p=p, sign=int(np.sign(rho)),
                        dropped_zero_infections=int(sum((~err[s][1]).sum() for s in B_SETS)))

        out = []
        for k, (scope, f) in enumerate((([SET_C], pat1), ([SET_D], pat2),
                                         (["set_B_stable", "set_B_unstable"], pat3), (B_SETS, pat4)), 1):
            ug, up = d.use(G10, scope), d.use(P10, scope)   # the seeds complete on this test's sets (Section 4)
            if ug is None or up is None or (f is pat4 and err is None):
                out.append(not_completed(f"S-pat{k}", "a job of this test is not complete at the cutoff (Section 4)"))
                continue
            x = {s: (d.mat([s], ug, view).mean(1) - d.mat([s], up, view).mean(1)) / d.col([s], AF, view)
                 for s in scope}
            out.append(dict(id=f"S-pat{k}", completed=True, two_sided=False, arms=[ug, up], **f(x)))
        return out
    res = secondary("S-pat", tests, decides="both views must pass (the approved regime rule)")
    for tn, tp in zip(res["views"]["net"], res["views"]["prov"]):
        tn["confirmed_both_views"] = bool(tn["confirmed"] and tp["confirmed"])
    return res


def fam_rule(d):
    d.need(U8, G10 + [AF, H])
    d.need(U8, [AF, H], GATE)
    d.check()

    def tests(view):   # S-rule4: G10 against H on T+, the instances where H beat all free on the gate episodes
        tplus = gate_tq(d, U8, view) < 0
        return [sign_cmp(d, "S-rule4", G10, [H], U8, view, mask=tplus)]
    return secondary("S-rule", tests)


def fam_set(d):
    def arms(s):
        return (G10, P10) if s in U8 else (G_OLD, P_OLD)   # U8 sets: 10 seeds; the other sets: s1-s5
    for s in S_SETS:
        d.need([s], sum(arms(s), []) + [AF])
    d.check()

    def tests(view):
        out = [dict(sign_cmp(d, f"S-set{k}", *arms(s), [s], view, two_sided=True), set=s)
               for k, s in enumerate(S_SETS, 1)]
        if not all(t["completed"] for t in out):
            return out + [not_completed("S-set17", "a set has too few seeds (Section 4)", True)]
        a, b, af = (np.concatenate(z) for z in zip(*[(d.mat([t["set"]], t["arms"][0], view).mean(1),
                                                       d.mat([t["set"]], t["arms"][1], view).mean(1),
                                                       d.col([t["set"]], AF, view)) for t in out]))
        w, l, t = tie_counts(a, b, af)
        return out + [dict(id="S-set17", completed=True, two_sided=True, set="all 16 sets", n=len(a), wins=w,
                           losses=l, ties=t, s=w / len(a), s_d=w / (w + l) if w + l else None,
                           wilson_s_d=wilson(w, w + l), mean_x=float(((a - b) / af).mean()),
                           statistic=w / (w + l) if w + l else None, p=sign_p(w, l), sign=int(np.sign(w - l)))]
    return secondary("S-set", tests)


def fam_des(d):
    d.need([SET_A], G100 + [lab for x in DESIGNS for lab in seeds(x, 3)], episodes=5)   # Set A, episodes 0-4
    d.check()

    def tests(view):
        out, ug = [], d.use(G100, [SET_A])
        for k, x in enumerate(DESIGNS, 1):
            uo = d.use(seeds(x, 3), [SET_A])
            if ug is None or uo is None:
                out.append(not_completed(f"S-des{k}", "too few seeds (Section 4)"))
                continue
            Gm, Om = d.mat([SET_A], ug, view), d.mat([SET_A], uo, view)
            diff = Gm.mean(1) - Om.mean(1)
            nz = diff[diff != 0]
            r = stats.rankdata(np.abs(nz))
            rb = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
            out.append(dict(id=f"S-des{k}", design=x, completed=True, two_sided=False, arms=[ug, uo], n=len(diff),
                            mean_diff=float(diff.mean()), statistic=rb,
                            p=float(stats.wilcoxon(diff, zero_method="wilcox").pvalue), sign=int(np.sign(-rb)),
                            p_seed_level_mw=exact_mw(Gm.mean(0), Om.mean(0))[0]))
        return out
    return secondary("S-des", tests, decides="net cost (agent level); provision-view numbers are descriptive")


def fam_tune(d):
    pt = pt_labels(d.src)
    d.need([APRIME], G10 + pt + [AF])
    d.need(U8, SH150 + pt + [AF])
    d.check()
    return secondary("S-tune", lambda v: [sign_cmp(d, "S-tune1", G10, pt, [APRIME], v, two_sided=True),
                                          sign_cmp(d, "S-tune2", SH150, pt, U8, v, two_sided=True)])


def rel_tests(d, la, lb, view):
    """R1-R5 on A-prime, arm la against arm lb (Section 6). sign = +1 when the estimate favours la."""
    ua, ub = d.use(la, [APRIME]), d.use(lb, [APRIME])
    if ua is None or ub is None:
        return [not_completed(f"R{k}", "too few seeds (Section 4)", True) for k in range(1, 6)]
    rng = np.random.default_rng(20261206)
    af, A, B = d.col([APRIME], AF, view), d.mat([APRIME], ua, view), d.mat([APRIME], ub, view)
    afm, k_worst = af.mean(), math.ceil(CVAR_SHARE * len(af))

    def rel(M):
        return (M - af[:, None]) / af[:, None]

    def base(tid, est, p, favour_low=True, **extra):
        return dict(id=tid, completed=True, two_sided=True, arms=[ua, ub], statistic=float(est), p=float(p),
                    sign=int(np.sign(-est if favour_low else est)), **extra)
    out = []
    for tid, f, low in (("R1", lambda M: (rel(M) < -BAND).mean(0), False), ("R2", lambda M: (rel(M) > BAND).mean(0), True)):
        va, vb = f(A), f(B)
        out.append(base(tid, va.mean() - vb.mean(), exact_mw(va, vb)[0], low, seed_values=[va.tolist(), vb.tolist()]))
    nb = [int((~(M.mean(0) < afm - TIE_REL * afm)).sum()) for M in (A, B)]   # seeds not below AF's mean
    out.append(base("R3", nb[0] / len(ua) - nb[1] / len(ub),
                    stats.fisher_exact([[nb[0], len(ua) - nb[0]], [nb[1], len(ub) - nb[1]]])[1], not_below=nb))
    va, vb = (A.mean(0) - afm) / afm, (B.mean(0) - afm) / afm

    def spread(v):
        return np.abs(v - np.median(v)).mean()
    out.append(base("R4", spread(va) - spread(vb), stats.levene(va, vb, center="median").pvalue,
                    seed_values=[va.tolist(), vb.tolist()]))

    def cvar(x):   # mean of the worst 10% (highest) instance-level relative costs, per column
        return np.sort(x, axis=0)[-k_worst:].mean(0)
    est = cvar(rel(A.mean(1, keepdims=True)))[0] - cvar(rel(B.mean(1, keepdims=True)))[0]
    bs = two_level(rng, [A, B], [np.arange(len(af))],
                   lambda means, draws: cvar(take(rel(means[0]), draws)) - cvar(take(rel(means[1]), draws)))
    out.append(base("R5", est, boot_p(bs), ci=np.percentile(bs, [2.5, 97.5]).tolist()))
    return out


def fam_rel(d):
    d.need([APRIME], G10 + P10 + SH150 + [AF])
    d.need_val(GN + PN + SH150)
    d.check()
    res = secondary("S-rel", lambda v: rel_tests(d, G10, P10, v))
    r = {t["id"]: t for t in res["views"]["net"]}
    keys = ("R2", "R3", "R4", "R5")
    res["more_reliable"] = bool(any(r[k]["confirmed"] and r[k]["sign"] > 0 for k in keys)          # (i)
                                and not any(r[k]["p"] < 0.05 and r[k]["sign"] < 0 for k in keys)   # (ii)
                                and all(r[k]["completed"] and r[k]["sign"] >= 0 for k in ("R2", "R4", "R5")))  # (iii)
    res["sh150_vs_p10"] = decide(rel_tests(d, SH150, P10, "net"), "S-rel")   # descriptive
    af = d.col([APRIME], AF)
    desc = {}
    for name, labels in (("G10", G10), ("P10", P10), ("SH150", SH150)):
        u = d.use(labels, [APRIME])
        if u is None:
            continue
        M, free = d.mat([APRIME], u), d.mat([APRIME], u, "free").mean(0)
        means = M.mean(0)
        desc[name] = dict(
            share_of_seeds_below_af=float((M < (af - TIE_REL * af)[:, None]).mean(1).mean()),
            collapses=[lab for lab, fr, m in zip(u, free, means)
                       if fr >= COLLAPSE_FREE and abs(m - af.mean()) <= COLLAPSE_COST * af.mean()],
            worst_seed=[u[int(means.argmax())], float(means.max())], seed_means=means.tolist())
    if "G10" in desc and "P10" in desc:
        g, p = np.array(desc["G10"]["seed_means"]), np.array(desc["P10"]["seed_means"])
        desc["probability_of_improvement"] = float(((g[:, None] < p) + 0.5 * (g[:, None] == p)).mean())
    late = np.array(CURVE_STEPS) > 60_000
    desc["v_cost_sd_after_60k"] = {arm: float(np.std([d.curve(lab)[late].mean() for lab in u], ddof=1))
                                   for arm, labels in (("GN", GN), ("PN", PN), ("SH150", SH150))
                                   if (u := d.use(labels, [VAL], VALB))}
    res["descriptive"] = desc
    return res


def fam_speed(d):
    d.need_val(GN + PN + SH150 + [AF])
    d.check()

    def tests(view):
        afv = d.val_ref(view)
        if view == "net":
            assert abs(afv - AF_V_MEAN) < 5e-4, afv

        def steps_to_af(lab):   # first checkpoint strictly below AF's V mean; never: last (inf)
            below = np.flatnonzero(d.curve(lab, view) < afv)
            return float(CURVE_STEPS[below[0]]) if len(below) else np.inf

        def mean_cost(lab):     # the 14 checkpoints from 20,480 to 151,552 steps
            return float(d.curve(lab, view)[1:].mean())
        out = []
        for tid, la, lb, f in (("L1", GN, PN, steps_to_af), ("L2", GN, PN, mean_cost),
                               ("L3", SH150, PN, steps_to_af), ("L4", SH150, PN, mean_cost)):
            ua, ub = d.use(la, [VAL], VALB), d.use(lb, [VAL], VALB)
            if ua is None or ub is None:
                out.append(not_completed(tid, "too few seeds (Section 4)", True))
                continue
            va, vb = np.array([f(x) for x in ua]), np.array([f(x) for x in ub])
            p, sign, ranks = exact_mw(va, vb)
            out.append(dict(id=tid, completed=True, two_sided=True, arms=[ua, ub], metric=f.__name__,
                            values=dict(zip(ua + ub, np.concatenate([va, vb]))), ranks=dict(zip(ua + ub, ranks)),
                            statistic=float(np.median(va) - np.median(vb)) if f is mean_cost else None,
                            p=p, sign=sign))
        return out
    return secondary("S-speed", tests)


FAMILIES = {"GF": fam_gf, "S-prov": fam_prov, "S-teach": fam_teach, "S-chk": fam_chk, "S-pat": fam_pat,
            "S-rule": fam_rule, "S-set": fam_set, "S-des": fam_des, "S-tune": fam_tune, "S-rel": fam_rel,
            "S-speed": fam_speed}
assert set(FAMILIES) == set(HOLM_M)


# ---------------------------------------------------------------- running a family

def plain(o):
    """JSON-ready copy: numpy scalars to Python numbers, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def run_family(name, src, cutoff=None, quiet=False):
    """Check the part files, compute the family, write eval/guidance/<name>.json atomically. cutoff: None,
    or the time of the late-seed rule (files written later count as missing)."""
    if name not in ("GF", "S-prov", "S-speed") and not (src.eval_dir / "guidance" / "GF.json").exists():
        raise Refused("Refused: family GF has not run yet. The plan reads no result of the new sets "
                      "before all GF jobs are done (Sections 1 and 8).")
    d = Data(src, cutoff, strict=name in ("GF", "S-prov"))
    res = plain(dict(family=name, plan="tests of the guidance analysis, fixed before the runs", holm_m=HOLM_M[name],
                     late_seed_rule=cutoff.isoformat(timespec="minutes") if cutoff else None, **FAMILIES[name](d),
                     created=datetime.now().isoformat(timespec="seconds")))
    res["set_aside"] = sorted(map(list, d.bad))   # (set, block, label) left out under the late-seed rule
    res["files_set_aside"] = sorted(map(str, d.absent))
    text = json.dumps(res, indent=1)
    out = src.eval_dir / "guidance" / f"{name}.json"
    if not atomic_write_text(out, text):
        raise SystemExit(f"could not write {out}")
    if not quiet:
        print_table(res)
        print(f"wrote {out} (sha256 of the file {hashlib.sha256(out.read_bytes()).hexdigest()})")
    return res


def _f(v):
    return f"{v:10.4g}" if isinstance(v, (int, float)) else " " * 10


def print_table(res):
    print(f"\n{res['family']}: Holm m = {res['holm_m']}; decides: {res['decides']}")
    for view, tests in res["views"].items():
        print(f"  view: {view}")
        print(f"  {'test':9s} {'n':>5s} {'W/L/T':>12s} {'statistic':>10s} {'p':>10s} {'Holm p':>10s} {'p_seed':>10s}  result")
        for t in tests:
            if not t["completed"]:
                print(f"  {t['id']:9s} not completed: {t['reason']} (p = 1)")
                continue
            wlt = f"{t['wins']}/{t['losses']}/{t['ties']}" if "wins" in t else ""
            n = t.get("n", "")
            result = "confirmed for the method" if t.get("confirmed_method") else \
                ("confirmed" if t["confirmed"] else "not confirmed")
            if "confirmed_both_views" in t:
                result += "; both views" if t["confirmed_both_views"] else "; not in both views"
            print(f"  {t['id']:9s} {str(n):>5s} {wlt:>12s} {_f(t.get('statistic'))} {_f(t.get('p', t.get('p_inst')))} "
                  f"{_f(t.get('p_holm', t.get('p_inst_holm')))} {_f(t.get('p_seed'))}  {result}")
    if "more_reliable" in res:
        print(f"  word rule 'more reliable' (Section 6): {res['more_reliable']}")


def main():
    ap = argparse.ArgumentParser(description="Tests of the guidance analysis plan (Sections 3-6)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--family", choices=list(FAMILIES), help="the family to compute")
    g.add_argument("--dry-run", action="store_true", help="six synthetic cases in a temporary folder")
    args = ap.parse_args()
    if args.dry_run:
        sys.exit(dry_run())
    cutoff = CUTOFF if datetime.now() >= CUTOFF else None   # after the cutoff: late-seed rule, files as at the cutoff
    try:
        run_family(args.family, run_root_source(), cutoff)
    except Refused as e:
        print(e)
        sys.exit(2)


# ---------------------------------------------------------------- dry run on synthetic data

# Smaller sets than the real ones: every new file costs about 3 ms on its first read here, so the
# dry run keeps about 7,000 part files. The plan's sizes are asserted on the real sets.
SYN_SIZES = {APRIME: 32,"set_B_stable": 8, "set_B_borderline": 8, "set_B_unstable": 8, SET_C: 20, SET_D: 54,
             "set_E_scale_N1000": 8, "set_F_lowprev": 12, **{s: 4 for s in S_SETS if s not in U8_SIZES},
             SET_A: 16, VAL: 30}
SYN_EPISODES = {**{s: 5 for s in S_SETS}, APRIME: 10, **dict.fromkeys(B_SETS, 10), "set_F_lowprev": 10,
                "set_E_scale_N5000": 3, "set_E_scale_N10000": 3, SET_A: 10}
HT_LABEL = f"{H}_H30"
SYN_LABELS = G10 + P10 + SH150 + GH + PRIOR150 + seeds("PEP4", 3) + [AF, H, HT_LABEL] + G100 \
    + [lab for x in DESIGNS for lab in seeds(x, 3)]


def _write(path, text):
    """Write a synthetic file unless it already holds this text (unchanged files stay cached)."""
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class Synthetic:
    """A synthetic run root in the layout of the real one. Modes: 'planted' (a guidance effect plus the
    patterns the secondary families test) and 'ties' (planted, plus exact ties, differences within
    1e-6 x AF and differences just above it). permute() then shuffles the arm labels. E_N1000 and F
    share the IDs random_0000-0007, as Set A, E and V do in reality."""

    def __init__(self, root):
        self.eval_dir = Path(root) / "eval"
        self.ids, self.feats, self.inst, self.true = {}, {}, {}, {}
        for k, s in enumerate(SYN_SIZES):
            probs, inst = [], []
            for j in range(SYN_SIZES[s]):
                rng = np.random.default_rng([7, k, j])
                md, deg, net, p_paid, pid = {}, 7.0, "renyi", 2.0, f"random_{j:04d}"
                if s == APRIME:
                    pid = f"Ap_{j:04d}"
                elif s in B_SETS:
                    pid = f"{s.rsplit('_', 1)[1]}_{j:04d}"
                elif s == SET_C:   # 5 blocks of 4 grid cells
                    b, cell = divmod(j, 4)
                    d_mean = (0.2, 0.6, 1.0, 1.4, 1.8, 2.0)[(cell + b) % 6]
                    p_paid = (1.0, 1.6, 2.2, 2.8, 3.4, 4.0)[(2 * cell + b) % 6]
                    md = dict(grid_block=b, d_g=list(np.maximum(d_mean + 0.1 * rng.standard_normal(5), 0.01)))
                    pid = f"C_d{d_mean:.2f}_p{p_paid:.2f}_{cell:03d}_b{b}"
                elif s == SET_D:
                    rep, rest = divmod(j, 9)
                    net, deg = ("renyi", "barabasi", "expo")[rest // 3], (4.0, 7.0, 10.0)[rest % 3]
                    md, pid = dict(grid_rep=rep), f"D_{net}_deg{int(deg)}_rep{rep}"
                probs.append(SimpleNamespace(problem_id=pid, C_free_vax=0.5 + rng.random(), avg_deg=deg,
                                             network_type=net, p_paid=p_paid, metadata=md))
                inst.append(dict(j=j, af=10_000 * math.exp(0.3 * rng.standard_normal()),
                                 tq=0.05 * rng.standard_normal(), e=0.1 * rng.standard_normal(),
                                 collapse=bool(rng.random() < 0.45), cls=min(j, 3)))   # ties mode: classes 0-2
            self.feats[s] = problem_table(probs)
            self.ids[s] = list(self.feats[s])
            for q, pid in zip(inst, self.ids[s]):
                f = self.feats[s][pid]
                q["pat"] = (-0.15 * (f["u"] - 0.3) if s == SET_C else
                            {4.0: -0.04, 7.0: 0.0, 10.0: 0.04}[f["avg_deg"]] if s == SET_D else
                            {"set_B_stable": -0.08, "set_B_borderline": 0.0, "set_B_unstable": 0.08}[s] + 0.6 * q["e"]
                            if s in B_SETS else 0.0)
            self.inst[s] = inst
        self.src = Source(self.eval_dir, lambda s: self.feats[s], SYN_EPISODES)

    @staticmethod
    def mu(mode, q, arm):
        """Planted mean cost of an arm relative to AF on one instance."""
        base =0.0 if q["collapse"] else -0.02
        delta = -0.04 + 0.3 * q["tq"] + q["pat"]   # G - P: a larger gain where the teacher beats AF (TQ < 0)
        return {"G": base + delta, "GN": base + delta, "P": base, "PN": base, "PRIOR150": base, "SH150": base - 0.03,
                "GH": base - 0.02, "PEP4": base + 0.01, H: 0.5 * q["tq"], HT_LABEL: -0.01,
                "G100": -0.05}.get(arm, -0.02)

    def costs(self, s, j, label, mode, block=TEST):
        """Episode costs, paid doses and free share of one label on one instance."""
        q, arm = self.inst[s][j], label.rsplit("_s", 1)[0]
        n = GATE_EPISODES if block == GATE else (5 if s == SET_A else SYN_EPISODES[s])
        rng = np.random.default_rng([11, list(SYN_SIZES).index(s), j, SYN_LABELS.index(label), int(block == GATE)])
        noise = 0.01 * q["af"] * rng.standard_normal(n)
        noise -= noise.mean()
        if label == AF:
            return q["af"] + noise, 0, 1.0
        if block == GATE:   # the network heuristic on the gate episodes
            return q["af"] * (1 + q["tq"]) + noise, 200, 0.2
        if mode == "ties" and q["cls"] == 0:   # exact tie: every policy takes the all-free actions
            return self.costs(s, j, AF, mode)[0], 0, 1.0
        if mode == "ties" and q["cls"] in (1, 2) and arm in ("P", "PN"):   # within 1e-6 x AF, or just above
            c, paid, free = self.costs(s, j, label.replace("P", "G", 1), mode)
            return c * (1 + (1e-8 if q["cls"] == 1 else 1e-5)), paid, free
        if arm in ("P", "PN", "PRIOR150") and (q["collapse"] or label == "P_s4"):
            return self.costs(s, j, AF, mode)[0], 0, 1.0   # pure PPO collapses to all-free
        seed_effect = 0.003 * np.random.default_rng([13, SYN_LABELS.index(label)]).normal()
        spread = 0.08 if arm in ("G", "GN", "SH150", "GH", "G100") else 0.01   # instance noise of one seed
        m = q["af"] * (1 + self.mu(mode, q, arm) + seed_effect + spread * rng.standard_normal())
        return m + noise, {H: 200, HT_LABEL: 150}.get(label, 100), 0.2 if label in (H, HT_LABEL) else 0.5

    def labels(self, s):
        if s in U8_SIZES:
            return G10 + P10 + SH150 + GH + PRIOR150 + seeds("PEP4", 3) + [AF, H, HT_LABEL]
        if s == SET_A:
            return G100 + [lab for x in DESIGNS for lab in seeds(x, 3)]
        return G_OLD + P_OLD + [AF]

    @staticmethod
    def level(mode, label, k):
        """V cost of a run at checkpoint k, relative to AF's V mean."""
        arm, j = label.rsplit("_s", 1)
        j = int(j)
        if mode == "ties":   # checkpoint where the run first gets below AF; None: never
            reach = {"GN": [1, 2, 3, 4, None], "PN": [5, 6, 7, None, None], "SH150": [1, 2, 3, 4, 5]}[arm][j - 1]
            return 0.01 if reach is None or k < reach else -0.01
        return {"GN": 0.02 - 0.015 * k + 0.001 * j, "SH150": 0.02 - 0.012 * k + 0.001 * j,
                "PN": 0.06 - (0.008 if j <= 3 else 0.002) * k + 0.001 * j}[arm]

    def write(self, mode):
        self.true = {}
        for s in SYN_SIZES:
            if s == VAL:
                continue
            blocks = [(TEST, self.labels(s))] + ([(GATE, [AF, H])] if s in U8_SIZES else [])
            for block, labels in blocks:
                for label in labels:
                    for j, pid in enumerate(self.ids[s]):
                        c, paid, free = self.costs(s, j, label, mode, block)
                        eps = range(GATE_OFFSET, GATE_OFFSET + len(c)) if block == GATE else range(len(c))
                        rows = [f"{label},{pid},{e},{e},{float(v)!r},{paid},{free}" for e, v in zip(eps, c)]
                        _write(self.eval_dir / "sets" / s / block / label / f"{pid}.csv",
                               "\n".join(["label,instance,episode,episode_seed,total_cost,vax_paid,free_frac"] + rows)
                               + "\n")
                        self.true[(s, block, label, pid)] = float(np.mean([float(v) for v in c]))
        for s in B_SETS:   # mean-field trajectories: e_i at epoch 10, scope all, action 00000; one zero
            rows = ["instance,epoch,scope,action,cuminf_mean,cuminf_coarse"]
            for q, pid in zip(self.inst[s], self.ids[s]):
                sim = 0.0 if (s == B_SETS[0] and q["j"] == 0) else 100.0 * (1 + q["j"] % 3)
                rows += [f"{pid},10,all,00000,{sim!r},{sim * (1 - q['e'])!r}", f"{pid},9,all,00000,1.0,2.0",
                         f"{pid},10,all,11000,1.0,2.0", f"{pid},10,g0,00000,,"]
            _write(mf_dir(self.src, s) / "traj.csv", "\n".join(rows) + "\n")
            _write(mf_dir(self.src, s) / "metrics.csv", "instance\n")
        afv = AF_V_MEAN * np.exp(0.2 * np.random.default_rng(17).standard_normal(SYN_SIZES[VAL]))
        afv *= AF_V_MEAN / afv.mean()
        runs = [(AF, None, None)] + [(lab, st, k) for lab in GN + PN + SH150 for k, st in enumerate(CURVE_STEPS)]
        for label, step, k in runs:
            rows = ["label,step,instance,episode,total_cost,vax_paid,free_frac"]
            for j, pid in enumerate(self.ids[VAL]):
                m = afv[j] * (1 + (0.0 if label == AF else self.level(mode, label, k)))
                x = 0.01 * afv[j] * (j % 5 - 2) / 2
                rows += [f"{label},{step or -1},{pid},{e},{float(v)!r},0,1.0" for e, v in enumerate((m + x, m - x))]
            path = (self.eval_dir / "val" / "_reference" / f"{AF}.csv" if label == AF
                    else self.eval_dir / "val" / f"ppo_{label}" / f"step_{step:07d}.csv")
            _write(path, "\n".join(rows) + "\n")
        _write(self.eval_dir / "teacher_choice.json", json.dumps({"horizon": 30}))
        for name, cost in zip(PT_SETTINGS, (10_000.0, 9_990.0, 9_980.0)):   # PT = PEP4
            _write(self.eval_dir / "selection" / f"ppo_{name}_s1.json", json.dumps({"selected_cost": cost}))

    def permute(self, seed=23):
        """Permuted arm labels: within every instance the test part files of all labels change places at
        random (the gate episodes stay); on V the checkpoint files change places between the runs."""
        rng = np.random.default_rng(seed)
        groups = [[self.eval_dir / "sets" / s / TEST / lab / f"{pid}.csv" for lab in self.labels(s)]
                  for s in SYN_SIZES if s != VAL for pid in self.ids[s]]
        groups += [[self.eval_dir / "val" / f"ppo_{run}" / f"step_{st:07d}.csv" for run in GN + PN + SH150]
                   for st in CURVE_STEPS]
        for paths in groups:   # renames: no new file, so no slow first read
            tmp = [p.replace(p.with_suffix(".perm")) for p in paths]
            for t, k in zip(tmp, rng.permutation(len(paths))):
                t.replace(paths[k])

    def arm_means(self, s, labels):
        return np.array([np.mean([self.true[(s, TEST, lab, pid)] for lab in labels]) for pid in self.ids[s]])


def _truth(syn, sets, arms):
    """Wins, losses and ties of arm A against arm B computed from the written episodes, keyed by
    (set, ID); and the same counts with instances merged by ID alone (the error the keying prevents)."""
    a, b, af, ids = [], [], [], []
    for s in sets:
        la, lb = arms(s)
        a += list(syn.arm_means(s, la))
        b += list(syn.arm_means(s, lb))
        af += list(syn.arm_means(s, [AF]))
        ids += syn.ids[s]
    abf = np.array([a, b, af])
    merged = {}
    for k, i in enumerate(ids):
        merged.setdefault(i, []).append(k)
    m = np.array([abf[:, ks].mean(axis=1) for ks in merged.values()])
    return dict(keyed=tie_counts(*abf), n=len(ids), merged=tie_counts(*m.T), n_merged=len(merged), abf=abf)


def _stash(syn, paths, tag):
    """Move files or folders out of the synthetic run root; returns the moves to undo."""
    moves = [(p, Path(syn.eval_dir).parent / "stash" / tag / str(k)) for k, p in enumerate(paths) if p.exists()]
    for a, b in moves:
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(a), str(b))
    return moves


def _unstash(moves):
    for a, b in moves:
        shutil.move(str(b), str(a))


def _refuses(name, src, cutoff=None):
    try:
        run_family(name, src, cutoff, quiet=True)
    except Refused as e:
        return True, str(e)
    return False, ""


def _wlt(t):
    return t["wins"], t["losses"], t["ties"]


def _decision_tests(res):
    """The tests that decide in a family: net cost; S-prov: provision view; S-pat: both views."""
    views = {"S-prov": ["prov"], "S-pat": ["net", "prov"]}.get(res["family"], ["net"])
    return [t for v in views for t in res["views"][v]]


def dry_run():
    """Six synthetic cases (Section 1 of the plan); PASS/FAIL per case; 0 if every case passes."""
    t0, verdicts = time.time(), {}

    def report(case, checks):
        verdicts[case] = all(ok for _, ok in checks)
        print(f"{'PASS' if verdicts[case] else 'FAIL'} {case}  ({time.time() - t0:.0f} s)", flush=True)
        for text, ok in checks:
            print(f"    {'ok  ' if ok else 'FAIL'} {text}")

    with tempfile.TemporaryDirectory(prefix="guidance_dry_run_") as tmp:
        syn = Synthetic(tmp)
        syn.write("planted")
        res = {f: run_family(f, syn.src, quiet=True) for f in FAMILIES}

        def net(f):
            return res[f]["views"]["net"]

        def conf(f, view="net"):
            return all(t["confirmed"] for t in res[f]["views"][view])
        r = {t["id"]: t for t in net("S-rel")}
        report("(i) planted effect is detected", [
            ("GF1-GF6 confirmed for the method", all(t["confirmed_method"] for t in net("GF"))),
            ("relabelings 63,504 (G10 vs P10), 3,003 (SH150 and GH vs P10), 252 (new seeds alone)",
             [t["n_relabelings"] for t in net("GF")] == [63_504] * 4 + [3_003] * 2
             and all(t["new_seeds_alone"]["n_relabelings"] == 252 for t in net("GF"))),
            ("S-prov1-6 confirmed", conf("S-prov", "prov")),
            ("S-teach1-3 confirmed", conf("S-teach")),
            ("S-chk3, S-chk4 confirmed; S-chk1, S-chk2 estimate Delta > 0",
             all(t["confirmed"] for t in net("S-chk")[2:]) and all(t["sign"] > 0 for t in net("S-chk")[:2])),
            ("S-pat1-4 confirmed under both views", all(t["confirmed_both_views"] for t in net("S-pat"))),
            ("S-pat4 dropped the one instance with zero simulated infections",
             net("S-pat")[3]["dropped_zero_infections"] == 1),
            ("S-rule4 confirmed", net("S-rule")[0]["confirmed"]),
            ("S-set17 (pooled over 16 sets) confirmed", net("S-set")[16]["confirmed"]),
            ("S-des1-7 confirmed", conf("S-des")),
            ("S-tune1-2 confirmed", conf("S-tune")),
            ("R1 confirmed for G; R2 significant against G, so 'more reliable' is false",
             r["R1"]["confirmed"] and r["R1"]["sign"] > 0 and r["R2"]["p"] < 0.05 and r["R2"]["sign"] < 0
             and not res["S-rel"]["more_reliable"]),
            ("L1-L4 confirmed, each with the smallest exact p 2/252",
             conf("S-speed") and all(abs(t["p"] - 2 / 252) < 1e-12 for t in net("S-speed"))),
            ("each family wrote its JSON file", all((syn.eval_dir / "guidance" / f"{f}.json").exists() for f in FAMILIES)),
        ])

        u8 = _truth(syn, U8, lambda s: (G10, P10))
        s16 = _truth(syn, S_SETS, lambda s: (G10, P10) if s in U8_SIZES else (G_OLD, P_OLD))
        gf4, s17 = net("GF")[3], net("S-set")[16]
        shared = set(syn.ids["set_E_scale_N1000"]) & set(syn.ids["set_F_lowprev"])
        report("(vi) two sets that share instance IDs are kept apart", [
            (f"E_N1000 and F share {len(shared)} IDs; the 16 sets of S-set share more", len(shared) == 8),
            (f"GF4: n = {gf4['n']}, W/L/T = {_wlt(gf4)}, equal to the truth keyed by (set, ID)",
             (gf4["n"], _wlt(gf4)) == (u8["n"], u8["keyed"])),
            (f"merged by ID alone: n = {u8['n_merged']}, W/L/T = {u8['merged']} (differs)",
             (u8["n_merged"], u8["merged"]) != (gf4["n"], _wlt(gf4))),
            (f"S-set17: n = {s17['n']}, W/L/T = {_wlt(s17)}, equal to the truth keyed by (set, ID)",
             (s17["n"], _wlt(s17)) == (s16["n"], s16["keyed"])),
            (f"merged by ID alone: n = {s16['n_merged']}, W/L/T = {s16['merged']} (differs)",
             (s16["n_merged"], s16["merged"]) != (s17["n"], _wlt(s17))),
        ])

        drop = {"GF": "GN_s3", "S-prov": "PN_s1", "S-teach": "GH_s2", "S-chk": "PRIOR150_s1", "S-pat": "P_s2",
                "S-rule": "G_s1", "S-set": "P_s5", "S-des": "KICK_s2", "S-tune": "PEP4_s2", "S-rel": "SH150_s3",
                "S-speed": "PN_s4"}
        checks, shown = [], ""
        for f, label in drop.items():
            moves = _stash(syn, list(syn.eval_dir.glob(f"sets/*/*/{label}")) + [syn.eval_dir / "val" / f"ppo_{label}"],
                           f"iv_{f}")
            refused, msg = _refuses(f, syn.src)
            checks.append((f"{f} refuses without seed {label}", refused))
            if f == "GF":
                shown = "\n".join("      " + line for line in msg.splitlines()[:4])
                t = run_family("GF", syn.src, cutoff=datetime.now(), quiet=True)["views"]["net"][0]
                checks.append(("GF under the late-seed rule: 9 of 10 G seeds, 252 x 126 = 31,752 relabelings",
                               t["completed"] and len(t["arms"][0]) == 9 and t["n_relabelings"] == 252 * 126))
            _unstash(moves)
        moves = _stash(syn, [syn.eval_dir / "sets" / SET_C / TEST / "GN_s3"], "iv_scope_gf")
        gf = run_family("GF", syn.src, cutoff=datetime.now(), quiet=True)["views"]["net"]
        checks.append(("late-seed rule per test: GN_s3 late only on set C stays in GF3 (10 G seeds), not in GF4 (9)",
                       len(gf[2]["arms"][0]) == 10 and len(gf[3]["arms"][0]) == 9))
        _unstash(moves)
        moves = _stash(syn, [syn.eval_dir / "sets" / SET_D / TEST / "P_s2"], "iv_scope_pat")
        pat = run_family("S-pat", syn.src, cutoff=datetime.now(), quiet=True)["views"]["net"]
        checks.append(("P_s2 late only on set D: S-pat2 uses 9 P seeds; S-pat1, 3 and 4 keep 10",
                       [len(t["arms"][1]) for t in pat] == [10, 9, 10, 10]))
        _unstash(moves)
        report("(iv) a missing seed makes the family refuse", checks)
        print("    refusal message (first lines):\n" + shown)

        late = {"GF": (APRIME, TEST, "PN_s2"), "S-prov": ("set_F_lowprev", GATE, H), "S-teach": (SET_D, TEST, HT_LABEL),
                "S-chk": ("set_B_unstable", TEST, "PRIOR150_s4"), "S-pat": (SET_C, TEST, AF),
                "S-rule": ("set_E_scale_N1000", TEST, H), "S-set": ("set_G_K15", TEST, "G_s3"),
                "S-des": (SET_A, TEST, "DAG_s1"), "S-tune": (APRIME, TEST, "PEP4_s1"), "S-rel": (APRIME, TEST, AF),
                "S-speed": None}
        checks = []
        for f, key in late.items():
            path = (syn.eval_dir / "val" / "ppo_SH150_s2" / f"step_{CURVE_STEPS[-1]:07d}.csv" if key is None
                    else syn.eval_dir / "sets" / key[0] / key[1] / key[2] / f"{syn.ids[key[0]][-1]}.csv")
            moves = _stash(syn, [path], f"v_{f}")
            checks.append((f"{f} refuses while {path.relative_to(syn.eval_dir)} is missing", _refuses(f, syn.src)[0]))
            _unstash(moves)
        path = syn.eval_dir / "sets" / APRIME / TEST / "G_s2" / f"{syn.ids[APRIME][0]}.csv"
        text = path.read_text()
        path.write_text("\n".join(text.splitlines()[:-1]) + "\n")
        checks.append(("GF refuses when a part file lacks its last episode", _refuses("GF", syn.src)[0]))
        path.write_text(text)
        moves = _stash(syn, [syn.eval_dir / "sets" / APRIME / TEST / AF / f"{syn.ids[APRIME][3]}.csv"], "v_static")
        checks.append(("the late-seed rule does not cover a fixed policy: GF still refuses without an AF file",
                       _refuses("GF", syn.src, cutoff=datetime.now())[0]))
        _unstash(moves)
        moves = _stash(syn, [syn.eval_dir / "guidance" / "GF.json"], "v_gf")
        refused, msg = _refuses("S-des", syn.src)
        checks.append(("S-des refuses while family GF has not run", refused and "family GF" in msg))
        _unstash(moves)
        cut = datetime.now()
        path = syn.eval_dir / "sets" / APRIME / TEST / "GN_s2" / f"{syn.ids[APRIME][0]}.csv"
        old = path.stat().st_mtime
        os.utime(path, (cut.timestamp() + 3600, cut.timestamp() + 3600))
        gf = run_family("GF", syn.src, cutoff=cut, quiet=True)["views"]["net"]
        checks.append(("a part file written after the cutoff counts as missing: GF3 sets GN_s2 aside",
                       len(gf[2]["arms"][0]) == 9 and "GN_s2" not in gf[2]["arms"][0]))
        os.utime(path, (old, old))
        moves = _stash(syn, [syn.eval_dir / "sets" / "set_G_K15" / TEST / AF / f"{syn.ids['set_G_K15'][0]}.csv"],
                       "v_fixed")
        st = run_family("S-set", syn.src, cutoff=datetime.now(), quiet=True)["views"]["net"]
        checks.append(("at the cutoff, AF late on G_K15: only S-set15 and S-set17 are not completed",
                       [t["id"] for t in st if not t["completed"]] == ["S-set15", "S-set17"]))
        _unstash(moves)
        moves = _stash(syn, [mf_dir(syn.src, "set_B_stable") / "metrics.csv"], "v_mf")
        pat = run_family("S-pat", syn.src, cutoff=datetime.now(), quiet=True)["views"]["net"]
        checks.append(("at the cutoff, a late mean-field file: only S-pat4 is not completed",
                       [t["completed"] for t in pat] == [True, True, True, False]))
        _unstash(moves)
        report("(v) a late job makes the family refuse", checks)

        syn.write("ties")
        res = {f: run_family(f, syn.src, quiet=True) for f in FAMILIES}
        u8 = _truth(syn, U8, lambda s: (G10, P10))
        gf4 = net("GF")[3]
        w, l, t = _wlt(gf4)
        n_tie = sum(q["cls"] in (0, 1) for s in U8 for q in syn.inst[s])
        a, b, af = u8["abf"]
        cls2 = np.array([q["cls"] == 2 for s in U8 for q in syn.inst[s]])
        sid = np.repeat(np.arange(len(U8)), [SYN_SIZES[s] for s in U8])
        keep = np.abs(a - b) > TIE_REL * af
        p_all = strat_wilcoxon(a - b, af, groups_of(sid))
        p_keep = strat_wilcoxon((a - b)[keep], af[keep], groups_of(sid[keep]))
        l1 = net("S-speed")[0]
        report("(iii) exact ties are handled as the plan says", [
            (f"GF4 W/L/T = {(w, l, t)}, equal to the truth with the tie rule", (w, l, t) == u8["keyed"]),
            (f"ties = exact ties + differences within 1e-6 x AF = {n_tie}", t == n_tie),
            ("differences of 1e-5 x AF count as wins", tie_counts(a[cls2], b[cls2], af[cls2])[0] == cls2.sum()),
            ("sign test excludes ties: p = binomial(wins, wins + losses)",
             abs(gf4["p_inst"] - stats.binomtest(w, w + l).pvalue) < 1e-12),
            ("s = wins / all instances, s_d = wins / (wins + losses)",
             abs(gf4["s"] - w / u8["n"]) < 1e-12 and abs(gf4["s_d"] - w / (w + l)) < 1e-12),
            ("stratified Wilcoxon drops ties: the same p without the tied instances",
             abs(p_all - p_keep) < 1e-12 and abs(p_all - gf4["p_wilcoxon_strat"]) < 1e-9),
            ("S-set1-16: ties per set = exact ties + differences within 1e-6 x AF",
             all(x["ties"] == sum(q["cls"] in (0, 1) for q in syn.inst[x["set"]]) for x in net("S-set")[:16])),
            ("L1: runs that never get below AF rank last and share the mid-rank 9",
             all(l1["ranks"][k] == 9.0 and l1["values"][k] is None for k in ("GN_s5", "PN_s4", "PN_s5"))),
            ("every test of every family ran", all(x["completed"] for f in FAMILIES for v in res[f]["views"].values()
                                                   for x in v)),
        ])

        syn.permute()
        res = {f: run_family(f, syn.src, quiet=True) for f in FAMILIES}
        dec = [x for f in FAMILIES for x in _decision_tests(res[f])]
        ps = np.array([x.get("p", x.get("p_inst")) for x in dec])
        n_conf = sum(x["confirmed"] for x in dec)
        report("(ii) permuted arm labels give no detection", [
            ("no GF hypothesis confirmed (for the agents or the method)",
             not any(x["confirmed"] or x["confirmed_method"] for x in net("GF"))),
            (f"mean deciding p over {len(ps)} tests = {ps.mean():.2f} (about 0.5 expected; need >= 0.3)", ps.mean() >= 0.3),
            (f"share of raw p < 0.05 = {(ps < 0.05).mean():.2f} (need <= 0.2)", (ps < 0.05).mean() <= 0.2),
            (f"confirmed tests over all families: {n_conf} (need <= 2)", n_conf <= 2),
            ("the word 'more reliable' is not earned", not res["S-rel"]["more_reliable"]),
        ])
    order = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)"]
    print("\nsummary: " + ", ".join(f"{c} {'PASS' if ok else 'FAIL'}" for c in order
                                     for k, ok in verdicts.items() if k.startswith(c + " ")))
    print(f"dry run finished in {time.time() - t0:.0f} s; the temporary folder is deleted")
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    main()
