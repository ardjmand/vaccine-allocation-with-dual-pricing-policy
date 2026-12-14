"""
Tests of trust-gated guidance on the second test set (U9, 704 instances), fixed before the runs.

    python -m revision1.trust_tests --family S-TG          # run from code/, once every U9 job is done
    python -m revision1.trust_tests --family descriptive

Data: the result files of U9, eval/sets/X_*/test/<label>/<instance>.csv (and the gate block, episodes 200-209,
for the split by teacher quality). Net cost = total_cost; provision view = total_cost + c_V x vax_paid
(c_V = Problem.C_free_vax of the instance). A label's instance value is its mean over the test episodes; the
value of a seed (or of a fixed policy) is the equal-weight mean over the 704 U9 instances. Each family writes
eval/trust/<family>.json atomically and prints a short table; a refusal writes nothing and exits with code 2.

Implementation choices (one per line):
- Completeness is decided from file listings (names and dates) alone, before any U9 row is read.
- Before the cutoff every family refuses unless all its files exist.
- Cutoff reading: a file is late (missing) if its mtime is after 2026-12-20 23:59:00 local time (guidance_tests.CUTOFF).
- From the cutoff the late-seed rule applies: 8 of 10, 4 of 5, 2 of 3 seeds per arm.
- A fixed policy needs all its files; an arm short of the rule makes its tests 'not completed' (p = 1).
- all_free sets the tie scale and the relative numbers of every test: a test is 'not completed' if all_free is short.
- A test with an arm that was not trained in the planned form (ARMS_RUN) is 'not completed' (p = 1).
- Zero rule: a seed difference with |d| <= 1e-6 x the all-free value (same view) is 0 and leaves the Wilcoxon test.
- Wilcoxon: exact two-sided p over all 2^n sign vectors of the n <= 10 non-zero d, mid-ranks of |d|.
- Without tied |d| that p equals scipy's exact p; the direction is the sign of the median seed difference.
- Permutation test: every split of the pooled seed values into the observed group sizes; p = share with |t| >= |t_obs|.
- Bootstrap: two levels (guidance_tests.two_level): seeds within each arm (paired: seed pairs), then instances per set.
- Bootstrap draws: 10,000 from default_rng(0) per interval; 2.5 and 97.5 percentiles; relative = ratio of means to AF.
- Twin rule: a claim is blocked if its twin in the other view is significant (Holm p < 0.05) in the opposite direction.
- Twins: S-TG1/S-TG2 and S-TG3/S-TG4.
- T+ in view v: gate-block mean of network_heuristic < that of all_free in view v (per view).
- Agreement with the teacher: sum(trusted_agree) / sum(trusted_groups) of each TGI run's trust_log.csv.
- Agreement windows: the whole run and the rows with step > the run's last step - 10,240; per run and pooled per arm.
- Agreement is training data (eval-mode greedy policy before each update); there are no U9 shadow runs.
"""

import argparse
import csv
import itertools
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.evaluation import ProblemSet  # noqa: E402
from revision1.guidance_tests import (G10, GATE, GATE_EPISODES, GATE_OFFSET, MIN_SEEDS, P10,  # noqa: E402
                                      TEST, TIE_REL, Refused, groups_of, holm, plain, seeds, sign_p, take,
                                      tie_counts, two_level)
from revision1.make_sets import U9_SIZES  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, TRAIN_DIR, atomic_write_text  # noqa: E402

LAST_STEPS = 10_240   # agreement window: the log rows with step > the run's last step - 10,240
PLAN = "tests of trust-gated guidance, fixed before the runs"
U9 = {"X_A": 10, "X_B_stable": 10, "X_B_borderline": 10, "X_B_unstable": 10,
      "X_C": 5, "X_D": 5, "X_E1000": 5, "X_F": 10}          # test episodes per set
CUTOFF = datetime(2026, 12, 20, 23, 59)
HOLM_M = {"S-TG": 9}
PERM_TOL = 1e-9             # permutation p: splits with |stat| >= |observed| up to this relative tolerance
BOOT_SEED = 0               # every bootstrap starts from default_rng(0)
assert list(U9) == list(U9_SIZES) and sum(U9_SIZES.values()) == 704

H10, H30, AF, AP = "network_heuristic", "network_heuristic_H30", "all_free", "all_paid"
TGI10, TGI30, TGP, TRG = seeds("TGI10", 10), seeds("TGI30", 10), seeds("TGP", 5), seeds("TRG", 3)
GH, PENT05 = seeds("GH"), seeds("PENT05", 3)
ARMS = {"TGI10": TGI10, "TGI30": TGI30, "TGP": TGP, "TRG": TRG, "P10": P10, "G10": G10, "GH": GH,
        "PENT05": PENT05, H10: [H10], H30: [H30], AF: [AF], AP: [AP]}
NEW = ("TGI10", "TGI30", "TGP", "TRG")   # the arms of the trust-gated test plan
VIEWS = ("net", "prov")
WILCOXON, PERM = "wilcoxon", "permutation"
TOO_FEW = "too few seeds at the cutoff (late-seed rule: 8 of 10, 4 of 5, 2 of 3; a fixed policy needs all its files)"


def min_seeds(n):
    """Late-seed rule: the seeds an arm of n labels needs at the cutoff, guidance_tests.MIN_SEEDS
    (10: 8, 5: 4, 3: 2); a fixed policy (n = 1) needs its label."""
    return {**MIN_SEEDS, 1: 1}[n]


ARMS_RUN = {"TGI10": False, "TGI30": True, "TGP": False, "TRG": False}   # the arms trained in the planned form
NOT_RUN = {arm: f"{arm} was not run in the planned form" for arm in ARMS_RUN}


# ---------------------------------------------------------------- inputs

class U9Data:
    """The U9 result files of one family: listed first (names and dates only), then read."""

    def __init__(self, root, cutoff, late):
        self.root, self.cutoff, self.late = root, cutoff, late
        self.ids, self.c_v = {}, {}
        for s in U9:
            probs = ProblemSet.load(root.sets / f"{s}.pkl").problems
            self.ids[s] = [p.problem_id for p in probs]
            self.c_v[s] = [float(p.C_free_vax) for p in probs]
            assert len(set(self.ids[s])) == len(probs), f"instance IDs repeat within {s}"
        assert root.sizes is None or {s: len(v) for s, v in self.ids.items()} == root.sizes
        self.sid = np.repeat(np.arange(len(U9)), [len(self.ids[s]) for s in U9])
        self.v = {}       # (block, label) -> instance values per view, episode values per view, free share
        self.seeds = {}   # (set, block, instance) -> episode seeds, the same for every label

    def missing(self, label, block=TEST):
        """Files of `label` that are absent or dated after the cutoff (file listings only)."""
        n, limit = 0, self.cutoff.timestamp()
        for s in U9:
            folder = self.root.eval / "sets" / s / block / label
            have = {e.name: e.stat().st_mtime for e in os.scandir(folder)} if folder.is_dir() else {}
            n += sum(have.get(f"{i}.csv", math.inf) > limit for i in self.ids[s])
        return n

    def arms(self, needs, block=TEST):
        """The labels each arm may use, decided from file listings before any row is read. Before the cutoff
        every file must exist; at the cutoff an arm keeps its present labels if it has at least min_seeds(n) of them
        (8 of 10, 4 of 5, 2 of 3; a fixed policy needs all its files), else None. Also returns the number of missing files per label."""
        miss = {lab: self.missing(lab, block) for labs in needs.values() for lab in labs}
        if not self.late and any(miss.values()):
            lines = [f"  [{block}] {lab}: {k} files missing" for lab, k in miss.items() if k]
            raise Refused("Refused: result files are missing before the cutoff; nothing was computed.\n"
                          + "\n".join(lines))
        use = {}
        for arm, labs in needs.items():
            ok = [lab for lab in labs if not miss[lab]]
            use[arm] = ok if len(ok) >= min_seeds(len(labs)) else None
        return use, miss

    def read(self, labels, block=TEST):
        for label in labels:
            if (block, label) in self.v:
                continue
            net, prov, free = [], [], []
            for s in U9:
                eps = list(range(GATE_OFFSET, GATE_OFFSET + GATE_EPISODES)) if block == GATE else list(range(U9[s]))
                for i, cv in zip(self.ids[s], self.c_v[s]):
                    with open(self.root.eval / "sets" / s / block / label / f"{i}.csv", newline="") as f:
                        rows = sorted(csv.DictReader(f), key=lambda r: int(r["episode"]))
                    if [int(r["episode"]) for r in rows] != eps or any(r["instance"] != i for r in rows):
                        raise Refused(f"Refused: {s}/{block}/{label}/{i}.csv does not hold exactly the episodes "
                                      f"{eps[0]}-{eps[-1]} of {i}; nothing was written.")
                    ep_seeds = [int(r["episode_seed"]) for r in rows]
                    assert self.seeds.setdefault((s, block, i), ep_seeds) == ep_seeds, f"not paired: {s} {label} {i}"
                    c = np.array([float(r["total_cost"]) for r in rows])
                    net.append(c)
                    prov.append(c + cv * np.array([float(r["vax_paid"]) for r in rows]))
                    acts = [r["actions"].replace(";", "") for r in rows]
                    free.append(np.mean([a.count("1") / len(a) for a in acts]))
            self.v[(block, label)] = dict(net=np.array([x.mean() for x in net]), prov=np.array([x.mean() for x in prov]),
                                          eps_net=net, eps_prov=prov, free=np.array(free))

    def mat(self, labels, view, block=TEST):
        return np.column_stack([self.v[(block, lab)][view] for lab in labels])


# ---------------------------------------------------------------- statistics

def wilcoxon_exact(dz):
    """Exact two-sided Wilcoxon signed-rank test of the seed differences after the zero rule: zeros dropped,
    mid-ranks of the non-zero |d|, all 2^n sign vectors enumerated (n <= 10); p = min(1, 2 x the smaller tail
    at the observed W+). Without tied |d| this is scipy's exact p. Returns min(W+, W-) and p."""
    x = dz[dz != 0]
    n = len(x)
    assert n <= 10, n
    r = stats.rankdata(np.abs(x))
    w = float(r[x > 0].sum())
    T = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) @ r   # W+ of every sign vector (sums of halves: exact)
    return min(w, n * (n + 1) / 2 - w), float(min(1.0, 2 * min((T <= w).sum(), (T >= w).sum()) / 2 ** n))


def perm_p(a, b):
    """Exact two-sided permutation test of mean(a) - mean(b) over every split of the pooled seed values into
    groups of the observed sizes: the share of splits with |statistic| >= |observed| (relative tolerance
    1e-9; the observed split, row 0, counts). Returns the statistic, p and the number of splits."""
    x = np.concatenate([a, b])
    n, k = len(x), len(a)
    ia = np.array(list(itertools.combinations(range(n), k)))
    rest = np.ones((len(ia), n), bool)
    rest[np.arange(len(ia))[:, None], ia] = False
    ib = np.nonzero(rest)[1].reshape(len(ia), n - k)
    t = x[ia].sum(1) / k - x[ib].sum(1) / (n - k)   # complements summed directly: a mirror split gives exactly -t
    return float(t[0]), float((np.abs(t) >= abs(t[0]) * (1 - PERM_TOL)).mean()), len(t)


def boot_stat(af, paired):
    """Absolute difference (mean over the drawn instances) and the same divided by the drawn mean of all-free."""
    def f(means, draws):
        dd = take(means[0] if paired else means[0] - means[1], draws)
        return np.column_stack([dd.mean(0), dd.mean(0) / np.concatenate([af[dr] for dr in draws]).mean(0)])
    return f


def instance_numbers(A, B, af, groups, paired):
    """Reported with each test (not deciding): wins, losses and ties of A's mean over seeds against B's per
    instance (a tie is |diff| <= 1e-6 x all-free), the exact sign test, and the two-level bootstrap 95%
    intervals (seeds within each arm, or seed pairs; then instances within each set of `groups`)."""
    rows = np.concatenate(groups)
    a, b, f = A[rows].mean(1), B[rows].mean(1), af[rows]
    w, l, t = tie_counts(a, b, f)
    bs = two_level(np.random.default_rng(BOOT_SEED), [A - B] if paired else [A, B], groups, boot_stat(af, paired))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return dict(n=len(rows), wins=w, losses=l, ties=t, p_sign=sign_p(w, l), mean_A=a.mean(), mean_B=b.mean(),
                mean_diff=(a - b).mean(), rel_diff=(a - b).mean() / f.mean(), ci_abs=[lo[0], hi[0]], ci_rel=[lo[1], hi[1]])


def compare(tid, view, an, bn, la, lb, A, B, af, sid, kind, paired=False):
    """Arm A against B in one view. A, B: instances x seeds (a fixed policy: one column; paired: the same
    seeds, column by column). kind: exact Wilcoxon signed-rank test on the seed differences (zeroed when
    |d| <= 1e-6 x the all-free value; mid-ranks, wilcoxon_exact), or the exact permutation test of the two arms'
    seed values."""
    sa, sb = A.mean(0), B.mean(0)
    if kind == WILCOXON:
        d = sa - sb
        dz = np.where(np.abs(d) <= TIE_REL * af.mean(), 0.0, d)
        w, p = wilcoxon_exact(dz)
        med = float(np.median(d))
        res = dict(statistic=med, statistic_is="median of the seed differences", seed_differences=d,
                   n_nonzero=int((dz != 0).sum()), wilcoxon_W=w, p=p, direction=int(np.sign(med)))
    else:
        stat, p, n_splits = perm_p(sa, sb)
        res = dict(statistic=stat, statistic_is="mean of A's seed values minus mean of B's", n_splits=n_splits,
                   p=p, direction=int(np.sign(stat)))
    return dict(id=tid, view=view, completed=True, A=an, B=bn, seeds_A=la, seeds_B=lb, test=kind, paired=paired,
                seed_values_A=sa, seed_values_B=sb, mean_AF=af.mean(), **res,
                **instance_numbers(A, B, af, groups_of(sid), paired),
                per_set={s: instance_numbers(A, B, af, [np.flatnonzero(sid == j)], paired) for j, s in enumerate(U9)})


def not_completed(tid, view, an, bn, reason):
    return dict(id=tid, view=view, completed=False, A=an, B=bn, reason=reason, p=1.0, direction=0)


def arm_test(d, use, tid, view, a, b, kind):
    """A test between two file-based arms (or fixed policies)."""
    for x in (a, b):
        if x not in use:
            return not_completed(tid, view, a, b, NOT_RUN[x])
    short = [x for x in dict.fromkeys((a, b, AF)) if use[x] is None]
    if short:
        return not_completed(tid, view, a, b, f"{', '.join(short)}: {TOO_FEW}")
    return compare(tid, view, a, b, use[a], use[b], d.mat(use[a], view), d.mat(use[b], view),
                   d.v[(TEST, AF)][view], d.sid, kind)


def decide(tests, fam, twins=()):
    """Holm within the family (m fixed by the plan). Claim: Holm p < 0.05 and a negative difference; a claim
    is blocked if its twin in the other view is significant (Holm p < 0.05) in the opposite direction."""
    assert len(tests) == HOLM_M[fam], (fam, len(tests))
    for t, ph in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = float(ph)
        t["claim"] = bool(t["completed"] and ph < 0.05 and t["direction"] < 0)
    for i, j in twins:
        for a, b in ((i, j), (j, i)):
            tw = tests[b]
            tests[a].update(twin=tw["id"], twin_reversed=bool(tw["completed"] and tw["p_holm"] < 0.05
                                                              and tw["direction"] > 0))
            tests[a]["claim"] = tests[a]["claim"] and not tests[a]["twin_reversed"]
    return tests


def labels_of(use):
    return [lab for labs in use.values() if labs for lab in labs]


# ---------------------------------------------------------------- families

def fam_stg(ctx):
    """S-TG (Holm m = 9): TGI30 against H30 and P10 in both views, TGI10 against G10, TGP, TRG, all-free and
    all-paid on net cost."""
    d = ctx.data()
    needs = {"P10": P10, H30: [H30], AF: [AF], AP: [AP]}
    needs.update({arm: ARMS[arm] for arm in NEW if ctx.run[arm]})
    if ctx.run["TGI10"]:
        needs["G10"] = G10
    use, _ = d.arms(needs)
    d.read(labels_of(use))
    spec = [("S-TG1", "net", "TGI30", H30, WILCOXON), ("S-TG2", "prov", "TGI30", H30, WILCOXON),
            ("S-TG3", "net", "TGI30", "P10", PERM), ("S-TG4", "prov", "TGI30", "P10", PERM),
            ("S-TG5", "net", "TGI10", "G10", PERM), ("S-TG6", "net", "TGI10", "TGP", PERM),
            ("S-TG7", "net", "TGI10", "TRG", PERM), ("S-TG8", "net", "TGI10", AF, WILCOXON),
            ("S-TG9", "net", "TGI10", AP, WILCOXON)]
    tests = [arm_test(d, use, *x) for x in spec]
    return dict(arms_used=use, n_instances=len(d.sid), tests=decide(tests, "S-TG", ((0, 1), (2, 3))))


def fam_desc(ctx):
    """Descriptive only: TGI against H30, GH, PENT05 and all-free; the learners on the instances where the H = 10
    heuristic beat all-free on the gate episodes (T+) and on the others; free share; agreement with the teacher
    on the training data; best-of-k on V."""
    d = ctx.data()
    needs = {arm: ARMS[arm] for arm in NEW if ctx.run[arm]}
    needs.update({arm: ARMS[arm] for arm in ("P10", "G10", "GH", "PENT05", H10, H30, AF, AP)})
    use, _ = d.arms(needs)
    guse, _ = d.arms({H10: [H10], AF: [AF]}, GATE)
    logs = {lab: ctx.root.train / "checkpoints" / f"ppo_{lab}" / "trust_log.csv"
            for arm in ("TGI10", "TGI30") if use.get(arm) for lab in use[arm]}
    absent = [str(f) for f in logs.values() if not f.exists()]
    if absent:
        raise Refused(f"Refused: {len(absent)} training logs of TGI runs are missing, e.g. {absent[:2]}")
    d.read(labels_of(use))
    d.read(labels_of(guse), GATE)
    out = dict(arms_used=use, gate_block_used=guse, n_instances=len(d.sid))

    tplus = None   # per view: the instances where the H = 10 heuristic's gate-block mean is below all_free's
    if guse[H10] is not None and guse[AF] is not None:
        tplus = {v: d.v[(GATE, H10)][v] < d.v[(GATE, AF)][v] for v in VIEWS}

    comps = []
    for arm in ("TGI10", "TGI30"):
        if arm not in use:
            continue
        for view in VIEWS:
            for b, kind in ((H30, WILCOXON), ("GH", PERM), ("PENT05", PERM), (AF, WILCOXON)):
                comps.append(arm_test(d, use, f"{arm} vs {b} ({view})", view, arm, b, kind))
    out["comparisons"] = comps

    if tplus is not None:
        split = {}
        for arm in ("TGI10", "P10", "G10"):
            if use.get(arm):
                x = {v: d.mat(use[arm], v).mean(1) for v in VIEWS}
                split[arm] = {v: dict(t_plus=x[v][tplus[v]].mean(), t_minus=x[v][~tplus[v]].mean()) for v in VIEWS}
        out["t_split"] = dict(rule="T+ in view v: gate-block mean of network_heuristic < that of all_free in view v",
                              n_t_plus={v: int(tplus[v].sum()) for v in VIEWS},
                              n_t_minus={v: int((~tplus[v]).sum()) for v in VIEWS}, arms=split)

    out["arm_values"] = {arm: {v: dict(mean=d.mat(labs, v).mean(), per_set={s: d.mat(labs, v)[d.sid == j].mean()
                                                                           for j, s in enumerate(U9)}) for v in VIEWS}
                         for arm, labs in use.items() if labs}
    out["free_share"] = {arm: d.mat(labs, "free").mean() for arm, labs in use.items() if labs}

    def agreement(x):   # x: trusted agree and trusted groups over the run, then over its last LAST_STEPS steps
        return {"whole_run": x[0] / x[1] if x[1] else None, f"last_{LAST_STEPS}_steps": x[2] / x[3] if x[3] else None,
                "trusted_groups": int(x[1]), f"trusted_groups_last_{LAST_STEPS}_steps": int(x[3])}

    agree = {}
    for arm in ("TGI10", "TGI30"):
        if arm not in use:
            continue
        runs, tot = {}, np.zeros(4, np.int64)
        for lab in use[arm] or []:
            with open(logs[lab], newline="") as f:
                rows = list(csv.DictReader(f))
            step, a, g = (np.array([int(r[c]) for r in rows]) for c in ("step", "trusted_agree", "trusted_groups"))
            tail = step > step.max() - LAST_STEPS
            x = np.array([a.sum(), g.sum(), a[tail].sum(), g[tail].sum()])
            runs[lab] = dict(last_step=int(step.max()), **agreement(x))
            tot += x
        agree[arm] = dict(**agreement(tot), runs=runs) if use[arm] else None
    out["agreement_with_teacher"] = dict(
        source="training data (eval-mode greedy policy before each update)",
        definition=(f"sum(trusted_agree) / sum(trusted_groups) of TRAIN_DIR/checkpoints/ppo_<run>/trust_log.csv, over "
                    f"the whole run and over the rows with step > the run's last step - {LAST_STEPS:,}; per arm pooled "
                    "over the runs it uses on U9 (the runs of its U9 comparisons)"), arms=agree)
    best = {}
    for arm in ("TGI10", "TGI30", "TGP", "TRG", "P10", "G10", "GH", "PENT05"):
        if arm not in use:
            continue
        cost = {}
        for lab in ARMS[arm]:
            f = ctx.root.eval / "selection" / f"ppo_{lab}.json"
            if f.exists():
                cost[lab] = json.loads(f.read_text(encoding="utf-8"))["selected_cost"]
        b = min(cost, key=cost.get) if cost else None   # ties: the first seed
        ok = b is not None and use[arm] is not None and b in use[arm]
        best[arm] = dict(best_run=b, selected_cost=cost.get(b), n_selection_files=len(cost),
                         u9={v: d.v[(TEST, b)][v].mean() for v in VIEWS} if ok else None)
    out["best_of_k_on_V"] = best
    return out


FAMILIES = {"S-TG": fam_stg, "descriptive": fam_desc}


# ---------------------------------------------------------------- running a family

def run_family(name, root, cutoff=CUTOFF, late=None, quiet=False):
    """Check the inputs, compute the family, write eval/trust/<name>.json atomically. cutoff: files dated later
    count as missing; late: the late-seed rule applies (default: from the cutoff on)."""
    trust = root.eval / "trust"
    late = datetime.now() >= cutoff if late is None else late
    run = dict(ARMS_RUN)
    ctx = SimpleNamespace(root=root, run=run, data=lambda: U9Data(root, cutoff, late))
    body = FAMILIES[name](ctx)
    reading = (f"a file counts as late (missing) if its modification time is after {cutoff:%Y-%m-%d %H:%M:%S} local "
               "time (the convention of revision1.guidance_tests.CUTOFF)")
    res = plain(dict(family=name, plan=PLAN, holm_m=HOLM_M.get(name), cutoff=cutoff.isoformat(timespec="minutes"),
                     cutoff_reading=reading, late_seed_rule=late,
                     late_seed_minimum={a: f"{min_seeds(len(x))} of {len(x)}" for a, x in ARMS.items()},
                     arms_run=run, **body, created=datetime.now().isoformat(timespec="seconds")))
    out = trust / f"{name}.json"
    if not atomic_write_text(out, json.dumps(res, indent=1)):
        raise SystemExit(f"could not write {out}")
    if not quiet:
        print_table(res)
        print(f"wrote {out}")
    return res


def print_table(res):
    print(f"\n{res['family']}: Holm m = {res['holm_m']}; late-seed rule: {res['late_seed_rule']}")
    if "reason" in res:
        print(f"  {res['reason']}")
    for t in res.get("tests", []) + res.get("descriptive", []) + res.get("comparisons", []):
        if not t["completed"]:
            print(f"  {t['id']:28s} not completed: {t['reason']} (p = 1)")
            continue
        claim = "descriptive" if "claim" not in t else ("CLAIM" if t["claim"] else "no claim")
        print(f"  {t['id']:28s} {t['view']:4s} {t['test'][:4]} {len(t['seeds_A']):2d}v{len(t['seeds_B']):2d} "
              f"diff {t['mean_diff']:9.2f} ({100 * t['rel_diff']:6.2f}%)  W/L/T {t['wins']}/{t['losses']}/{t['ties']}"
              f"  p {t['p']:.4g}  Holm p {t.get('p_holm', float('nan')):.4g}  {claim}")


def main():
    ap = argparse.ArgumentParser(description="Tests of trust-gated guidance on the second test set")
    ap.add_argument("--family", choices=list(FAMILIES), required=True, help="the family to compute")
    args = ap.parse_args()
    try:
        run_family(args.family, SimpleNamespace(eval=EVAL_DIR, sets=SETS_DIR, train=TRAIN_DIR, sizes=U9_SIZES))
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
