"""
Policy behaviour, agreement with the network heuristic and cost decomposition.

    python -m revision1.behavior summary         # C12 (about 2 min)
    python -m revision1.behavior agreement       # C13: learners' designations against the H = 10 shadow actions
    python -m revision1.behavior decomposition   # C13: cost components against H = 10, all-free and each other

Reads the part files of revision1.evaluate_sets through figures.figure_utils.load_parts (pilot runs
are never read) and the problem sets (C_illness, N, d_g). Writes only to RUN/eval/summary:

summary -> behavior_arms.csv, behavior_seeds.csv, behavior_seed_counts.csv, behavior_epoch_profile.csv.
  Scopes: Set A (set_A_main, test episodes), each set of the first test set (U8 of revision1.guidance_tests:
  704 previously unused instances) and the pooled first test set ("U8").
  Arms: G and P (seeds s1-s5), G10 and P10 (s1-s5 plus the new seeds GN and PN), the network heuristic at
  H = 10 (network_heuristic) and H = 30, and all-free. Per episode, from the stored designations: share of
  group-epochs designated free; status changes over all groups (switches per episode) and per group; dwell
  time (mean length of a group's runs of one status, M / (changes + 1)); share of groups that never switch;
  Gini coefficient across groups of each group's share of epochs designated free (as in the submitted
  equity table); infection events per person (S->I plus V->I, illness_cost / C_illness / N; the V->I part
  is illness_cost / C_illness - total_infections). An instance's value is its episode mean, a seed's value
  the mean over the instances of the scope (each instance counts once), an arm's value the mean over its
  seeds. Seeds: share free, mean net cost, and three readings of "equal to all-free": every designation free
  in every episode; every episode cost equal to all-free's (common random numbers); the collapse rule of the
  guidance plan (share free >= 0.99 and mean net cost within 0.5% of all-free's). Epoch profile (Set A): share
  free at each epoch over the episodes still running.

agreement -> agreement.csv. Shadow runs <arm>_s<k>__shadow-network_heuristic on Set A and the three Set B
  strata (episodes 0-4): at each decision the learner acts and the H = 10 heuristic's designation in the same
  state is recorded. Cells are (decision, group); a seed's agreement is the share of its cells where the two
  designations are equal (cells pooled over instances, episodes and epochs); an arm's value is the mean over
  its seeds. Splits: all cells; the group's rank of price sensitivity d_g within the instance (1 = least
  sensitive); the infected share in the state of the decision, in bands 0-1%, 1-5%, 5-10%, 10-20%, 20-100%
  (only where revision1.repeat_doses recorded these states: G_s1-5 on Set A). Labels whose shadow files are
  incomplete are listed and left out.

decomposition -> decomposition.csv. Per episode: net cost = illness cost + subsidy outlay (free_vax_cost)
  - receipts (paid_vax_revenue); provision charge = c_V x paid doses; provision cost = net cost + provision
  charge; doses free and paid. Each learner arm against the H = 10 heuristic and all-free, and G against P
  (G10 against P10), on Set A and on the pooled first test set: means, difference and the two-level
  bootstrap 95% interval (seeds, then instances; 10,000 resamples), and the difference as a percentage of the
  scope's mean all-free net cost.

Set A was opened before the analysis plan; its rows carry that label (data_note). Every output is
descriptive. No table here splits instances by where the H = 10 heuristic beat all-free.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figures import figure_utils as fu  # noqa: E402
from revision1.analysis import two_level_bootstrap  # noqa: E402
from revision1.evaluate_sets import EPISODES, load_set  # noqa: E402
from revision1.guidance_tests import COLLAPSE_COST, COLLAPSE_FREE, U8  # noqa: E402


def two_arm_bootstrap(t, a_cols, b_cols, n_boot=5000, seed=0):
    """Arm A minus arm B, resampling the seeds of each arm and the instances jointly."""
    rng = np.random.default_rng(seed)
    A, B = t[a_cols].values, t[b_cols].values
    est = float((A.mean(1) - B.mean(1)).mean())
    boot = [(A[np.ix_(i, rng.integers(0, A.shape[1], A.shape[1]))].mean(1)
             - B[np.ix_(i, rng.integers(0, B.shape[1], B.shape[1]))].mean(1)).mean()
            for i in (rng.integers(0, len(t), len(t)) for _ in range(n_boot))]
    return est, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
from revision1.repeat_doses import OUT_DIR as REPEAT_DIR  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

SUMMARY_DIR = EVAL_DIR / "summary"
SET_A = "set_A_main"
B_SETS = ["set_B_stable", "set_B_borderline", "set_B_unstable"]
POOLED = "U8"   # the first test set, all 704 instances
AF, H10, H30 = "all_free", "network_heuristic", "network_heuristic_H30"
G5, GN, P5, PN = ([f"{a}_s{k}" for k in range(1, 6)] for a in ("G", "GN", "P", "PN"))
ARMS = {"G": G5, "P": P5, "G10": G5 + GN, "P10": P5 + PN, H10: [H10], H30: [H30], AF: [AF]}
LABELS = sorted({lab for labs in ARMS.values() for lab in labs})
SHADOW = "__shadow-network_heuristic"
BANDS = [0.0, 0.01, 0.05, 0.10, 0.20, 1.0 + 1e-9]
BAND_NAMES = ["0-1%", "1-5%", "5-10%", "10-20%", "20-100%"]
N_BOOT = 10_000
EVENT_TOL = 1e-6    # illness_cost / C_illness must be an integer within this relative error (float32 sums)


def data_note(scope):
    return "data seen before the analysis plan" if scope == SET_A else "first test set (704 previously unused instances)"


def problems(set_name):
    return {p.problem_id: p for p in load_set(set_name).problems}


def actions(s):
    """'11001;00110' -> int8 array (epochs x groups)."""
    rows = s.split(";") if s else []
    return np.array([[ord(c) - 48 for c in r] for r in rows], dtype=np.int8).reshape(len(rows), -1)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def check_pairs(df, set_name):
    """Every label holds the same (instance, episode, seed) keys, with the set's number of test episodes."""
    keys = {lab: set(zip(g["instance"], g["episode"], g["episode_seed"])) for lab, g in df.groupby("label")}
    first = next(iter(keys.values()))
    assert all(k == first for k in keys.values()), f"{set_name}: labels do not share their episodes"
    n_inst = df["instance"].nunique()
    assert len(first) == n_inst * EPISODES[set_name], f"{set_name}: {len(first)} episodes for {n_inst} instances"


def episode_table(set_name, labels):
    """One row per episode with the behaviour, event and cost measures (see the module docstring)."""
    df = fu.load_parts(set_name, labels)
    check_pairs(df, set_name)
    probs = problems(set_name)
    rows = []
    for r in df.itertuples(index=False):
        A = actions(r.actions)
        M, K = A.shape
        changes = np.abs(np.diff(A, axis=0)).sum(axis=0) if M > 1 else np.zeros(K, dtype=int)
        assert abs(A.mean() - r.free_frac) < 1e-9 and int(changes.sum()) == r.switches, (set_name, r.label, r.instance)
        p = probs[r.instance]
        events = r.illness_cost / p.C_illness
        assert abs(events - round(events)) <= EVENT_TOL * max(1.0, events), (set_name, r.label, r.instance, events)
        events = round(events)
        rows.append(dict(
            set=set_name, label=r.label, instance=r.instance, episode=r.episode, epochs=M,
            share_free=float(A.mean()), switches=int(changes.sum()), changes_per_group=float(changes.mean()),
            dwell_epochs=float(np.mean(M / (changes + 1))), groups_never_switch=float(np.mean(changes == 0)),
            gini_free_shares=gini(A.mean(axis=0)), all_free_every_epoch=bool(A.all()),
            events_per_person=events / p.N, s_to_i_per_person=r.total_infections / p.N,
            v_to_i_per_person=(events - r.total_infections) / p.N,
            net_cost=r.net_cost, illness_cost=r.illness_cost, subsidy_outlay=r.free_vax_cost,
            receipts=r.paid_vax_revenue, provision_charge=r.c_v * r.vax_paid, provision_cost=r.provision_cost,
            doses_free=r.vax_free, doses_paid=r.vax_paid))
    return pd.DataFrame(rows), df


MEASURES = ["share_free", "switches", "changes_per_group", "dwell_epochs", "groups_never_switch",
            "gini_free_shares", "events_per_person", "s_to_i_per_person", "v_to_i_per_person", "net_cost"]
COMPONENTS = ["net_cost", "illness_cost", "subsidy_outlay", "receipts", "provision_charge", "provision_cost",
              "doses_free", "doses_paid"]


def instance_means(ep, cols):
    return ep.groupby(["set", "label", "instance"], sort=False)[cols].mean().reset_index()


def load_scopes(labels, cols):
    """Instance means per scope (Set A, each U8 set, and the pooled U8), the episode tables per set,
    and the part-file table of Set A."""
    scopes, episodes = {}, {}
    for s in [SET_A] + U8:
        episodes[s], raw = episode_table(s, labels)
        scopes[s] = instance_means(episodes[s], cols)
        if s == SET_A:
            raw_a = raw
    scopes[POOLED] = pd.concat([scopes[s] for s in U8], ignore_index=True)
    assert scopes[POOLED].groupby("label")["instance"].size().eq(704).all(), "the first test set must hold 704 instances"
    return scopes, episodes, raw_a


# ---------------------------------------------------------------- C12

def seed_row(scope, lab, seed_means, every_free, ep, af_mean):
    """One learner seed: share free, mean net cost, and the three readings of 'equal to all-free'."""
    key = ["set", "instance", "episode"]
    ep_af = ep[ep["label"] == AF].set_index(key)["net_cost"]
    d = (ep[ep["label"] == lab].set_index(key)["net_cost"] - ep_af).abs()
    assert d.notna().all() and len(d) == len(ep_af)
    share, cost = float(seed_means.loc[lab, "share_free"]), float(seed_means.loc[lab, "net_cost"])
    return dict(scope=scope, arm=lab.rsplit("_s", 1)[0], label=lab, share_free=share, mean_net_cost=cost,
                all_free_mean_net_cost=af_mean, all_free_every_epoch=bool(every_free[lab] == 1.0),
                cost_equal_all_free=bool((d <= 1e-9 * np.maximum(1.0, ep_af.abs())).all()),
                max_abs_diff_to_all_free=float(d.max()),
                collapse_rule=bool(share >= COLLAPSE_FREE and abs(cost - af_mean) <= COLLAPSE_COST * af_mean),
                data_note=data_note(scope))


def cmd_summary(args):
    scopes, episodes, raw_a = load_scopes(LABELS, MEASURES + ["all_free_every_epoch"])
    arm_rows, seed_rows, count_rows = [], [], []
    for scope, im in scopes.items():
        seed_means = im.groupby("label")[MEASURES].mean()
        every_free = im.groupby("label")["all_free_every_epoch"].min()   # 1.0 only if every episode is all free
        af_mean = float(seed_means.loc[AF, "net_cost"])
        n_inst = int((im["label"] == AF).sum())
        for arm, labs in ARMS.items():
            m = seed_means.loc[labs]
            arm_rows.append(dict(scope=scope, arm=arm, n_seeds=len(labs), n_instances=n_inst, **m.mean().to_dict(),
                                 share_free_seed_min=float(m["share_free"].min()),
                                 share_free_seed_max=float(m["share_free"].max()), data_note=data_note(scope)))
        ep = pd.concat([episodes[s] for s in (U8 if scope == POOLED else [scope])], ignore_index=True)
        rows = [seed_row(scope, lab, seed_means, every_free, ep, af_mean) for lab in G5 + GN + P5 + PN]
        seed_rows += rows
        sr = pd.DataFrame(rows).set_index("label")
        for arm in ("G", "P", "G10", "P10"):
            s = sr.loc[ARMS[arm]]
            count_rows.append(dict(scope=scope, arm=arm, n_seeds=len(s),
                                   n_all_free_every_epoch=int(s["all_free_every_epoch"].sum()),
                                   n_cost_equal_all_free=int(s["cost_equal_all_free"].sum()),
                                   n_collapse_rule=int(s["collapse_rule"].sum()), data_note=data_note(scope)))
    arms, seeds, counts = pd.DataFrame(arm_rows), pd.DataFrame(seed_rows), pd.DataFrame(count_rows)
    profile = epoch_profile(raw_a)
    for name, table in (("behavior_arms", arms), ("behavior_seeds", seeds), ("behavior_seed_counts", counts),
                        ("behavior_epoch_profile", profile)):
        if not atomic_write_text(SUMMARY_DIR / f"{name}.csv", table.to_csv(index=False)):
            raise SystemExit(f"could not write {name}.csv")
    pd.set_option("display.width", 200)
    show = arms[arms["arm"].isin(["G", "P", "G10", "P10", H10, H30]) & arms["scope"].isin([SET_A, POOLED] + B_SETS)]
    print(show[["scope", "arm", "n_seeds", "share_free", "share_free_seed_min", "share_free_seed_max", "switches",
                "dwell_epochs", "groups_never_switch", "gini_free_shares", "events_per_person",
                "s_to_i_per_person"]].round(3).to_string(index=False))
    print(counts[counts["arm"].isin(["P", "P10"])].to_string(index=False))
    print(f"wrote behavior_arms.csv, behavior_seeds.csv, behavior_seed_counts.csv, behavior_epoch_profile.csv "
          f"to {SUMMARY_DIR}")


def epoch_profile(df):
    """Set A: share free at each epoch over the episodes still running, per arm (episodes weigh equally)."""
    rows = []
    for arm, labs in ARMS.items():
        acc = {}
        for s in df.loc[df["label"].isin(labs), "actions"]:
            for m, share in enumerate(actions(s).mean(axis=1)):
                tot, n = acc.get(m, (0.0, 0))
                acc[m] = (tot + share, n + 1)
        rows += [dict(scope=SET_A, arm=arm, epoch=m, share_free=tot / n, n_running_episodes=n,
                      data_note=data_note(SET_A)) for m, (tot, n) in sorted(acc.items())]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C13: agreement

def complete(set_name, label):
    """The label has a part file for every instance of the set."""
    ids, _ = fu.rev_instances(set_name)
    folder = EVAL_DIR / "sets" / set_name / "test" / label
    return folder.is_dir() and {f.stem for f in folder.glob("*.csv")} >= set(ids)


def infected_states(label, set_name, shadow):
    """Infected share at each decision from the repeat-dose records (None if the run is incomplete).
    The records' designations must equal the shadow run's (the same trajectories)."""
    ids, _ = fu.rev_instances(set_name)
    files = [REPEAT_DIR / set_name / label / f"{i}.csv" for i in ids]
    if set_name != SET_A or not all(f.exists() for f in files):
        return None
    rec = pd.concat([pd.read_csv(f, dtype={"instance": str, "actions": str, "infected_at_decision": str})
                     for f in files], ignore_index=True)
    rec["actions"] = rec["actions"].fillna("")
    sh = shadow.set_index(["instance", "episode"])["actions"]
    rec = rec.set_index(["instance", "episode"])
    assert rec.index.is_unique and set(rec.index) == set(sh.index), f"{label}: episodes differ"
    differ = int((rec["actions"] != sh.loc[rec.index]).sum())
    if differ:
        raise SystemExit(f"{label}: {differ} repeat-dose episodes have other designations than the shadow run")
    n = {i: p.N for i, p in problems(set_name).items()}
    return {k: np.array([int(v) for v in s.split(";")]) / n[k[0]] for k, s in rec["infected_at_decision"].items()}


def agreement_cells(set_name, shadow, probs, infected):
    """Concatenated cells of one shadow label: learner, teacher, d rank and infected band (-1 if unknown)."""
    learner, teacher, rank, band = [], [], [], []
    for r in shadow.itertuples(index=False):
        A, B = actions(r.actions), actions(r.shadow_actions)
        assert A.shape == B.shape, (set_name, r.label, r.instance, r.episode)
        d_rank = np.argsort(np.argsort(np.asarray(probs[r.instance].metadata["d_g"]))) + 1
        assert len(d_rank) == A.shape[1]
        learner.append(A.ravel())
        teacher.append(B.ravel())
        rank.append(np.tile(d_rank, A.shape[0]))
        if infected is None:
            band.append(np.full(A.size, -1))
        else:
            share = infected[(r.instance, r.episode)]
            assert len(share) == A.shape[0]
            band.append(np.repeat(np.digitize(share, BANDS[1:-1]), A.shape[1]))
    return tuple(np.concatenate(x) for x in (learner, teacher, rank, band))


def agree_row(a, b):
    return dict(n_cells=int(a.size), agreement=float((a == b).mean()), learner_free=float(a.mean()),
                teacher_free=float(b.mean()), learner_free_teacher_paid=float(((a == 1) & (b == 0)).mean()),
                learner_paid_teacher_free=float(((a == 0) & (b == 1)).mean()))


def cmd_agreement(args):
    rows, left_out = [], []
    for arm in ("G", "P"):
        cells = {}   # (set, seed label) -> cells
        for s in [SET_A] + B_SETS:
            probs = problems(s)
            for base in ARMS[arm]:
                label = base + SHADOW
                if not complete(s, label):
                    left_out.append(f"{s}/{label}")
                    continue
                shadow = fu.load_parts(s, label)
                assert shadow.groupby("instance")["episode"].apply(sorted).map(lambda e: e == list(range(5))).all()
                infected = infected_states(base, s, shadow)
                cells[(s, base)] = agreement_cells(s, shadow, probs, infected)
                # The shadow run follows the agent's own trajectory: the same designations as its test run
                plain = fu.load_parts(s, base).set_index(["instance", "episode"])["actions"]
                sh = shadow.set_index(["instance", "episode"])["actions"]
                n_differ = int((plain.loc[sh.index] != sh).sum())
                print(f"{s} {base}: {n_differ} of {len(sh)} shadow episodes differ from the test run's designations")
        scopes = {s: [s] for s in [SET_A] + B_SETS}
        scopes["set_B"] = B_SETS
        for scope, sets in scopes.items():
            if not all((s, b) in cells for s in sets for b in ARMS[arm]):   # an arm counts only with all its seeds
                continue
            per_seed = {b: tuple(np.concatenate([cells[(s, b)][j] for s in sets]) for j in range(4)) for b in ARMS[arm]}
            splits = [("all", "all", lambda c: np.ones(c[0].size, bool))]
            splits += [("d_rank", str(k), lambda c, k=k: c[2] == k) for k in range(1, 6)]
            if all((c[3] >= 0).all() for c in per_seed.values()):
                splits += [("infected_band", n, lambda c, j=j: c[3] == j) for j, n in enumerate(BAND_NAMES)]
            for kind, value, mask in splits:
                seed_rows = []
                for b, c in per_seed.items():
                    sel = mask(c)
                    if sel.any():
                        seed_rows.append(dict(scope=scope, arm=arm, seed=b, split_kind=kind, split=value,
                                              **agree_row(c[0][sel], c[1][sel])))
                rows += seed_rows
                if seed_rows:
                    t = pd.DataFrame(seed_rows)
                    rows.append(dict(scope=scope, arm=arm, seed=f"mean of {len(t)} seeds", split_kind=kind, split=value,
                                     n_cells=int(t["n_cells"].sum()),
                                     **t[["agreement", "learner_free", "teacher_free", "learner_free_teacher_paid",
                                          "learner_paid_teacher_free"]].mean().to_dict(),
                                     agreement_seed_min=float(t["agreement"].min()),
                                     agreement_seed_max=float(t["agreement"].max())))
    out = pd.DataFrame(rows)
    out["data_note"] = np.where(out["scope"] == SET_A, data_note(SET_A) + "; episodes 0-4",
                                "first test set, Set B strata; episodes 0-4")
    if not atomic_write_text(SUMMARY_DIR / "agreement.csv", out.to_csv(index=False)):
        raise SystemExit("could not write agreement.csv")
    pd.set_option("display.width", 200)
    print(out[out["seed"].str.startswith("mean")][["scope", "arm", "split_kind", "split", "n_cells", "agreement",
                                                   "agreement_seed_min", "agreement_seed_max", "learner_free",
                                                   "teacher_free"]].round(3).to_string(index=False))
    if left_out:
        print(f"left out (shadow files incomplete or absent): {len(left_out)}, e.g. {left_out[:4]}")
    print(f"wrote {SUMMARY_DIR / 'agreement.csv'}")


# ---------------------------------------------------------------- C13: decomposition

def cmd_decomposition(args):
    scopes, _, _ = load_scopes(LABELS, COMPONENTS)
    rows = []
    for scope in (SET_A, POOLED):
        im = scopes[scope]
        im = im.assign(key=im["set"] + "/" + im["instance"])
        af_mean = float(im[im["label"] == AF]["net_cost"].mean())
        for comp in COMPONENTS:
            t = im.pivot(index="key", columns="label", values=comp)
            assert t.notna().all().all()
            comparisons = [(arm, ref) for arm in ("G", "P", "G10", "P10") for ref in (H10, AF)]
            comparisons += [("G", "P"), ("G10", "P10")]
            for arm, ref in comparisons:
                a_cols = ARMS[arm]
                if ref in (H10, AF):
                    est, lo, hi = two_level_bootstrap(t, a_cols, ref, n_boot=N_BOOT)
                    mean_ref = float(t[ref].mean())
                else:
                    est, lo, hi = two_arm_bootstrap(t, a_cols, ARMS[ref], n_boot=N_BOOT)
                    mean_ref = float(t[ARMS[ref]].mean(axis=1).mean())
                rows.append(dict(scope=scope, component=comp, arm=arm, reference=ref, n_instances=len(t),
                                 n_seeds_arm=len(a_cols), mean_arm=float(t[a_cols].mean(axis=1).mean()),
                                 mean_reference=mean_ref, diff=est, ci_low=lo, ci_high=hi,
                                 pct_of_all_free_net_cost=100 * est / af_mean, all_free_mean_net_cost=af_mean,
                                 data_note=data_note(scope)))
    out = pd.DataFrame(rows)
    out["interval"] = f"two-level bootstrap (seeds, then instances), {N_BOOT} resamples, percentile 95%"
    if not atomic_write_text(SUMMARY_DIR / "decomposition.csv", out.to_csv(index=False)):
        raise SystemExit("could not write decomposition.csv")
    pd.set_option("display.width", 200)
    show = out[out["component"].isin(["net_cost", "illness_cost", "subsidy_outlay", "receipts", "provision_cost"])]
    print(show[["scope", "component", "arm", "reference", "mean_arm", "mean_reference", "diff", "ci_low", "ci_high",
                "pct_of_all_free_net_cost"]].round(1).to_string(index=False))
    print(f"wrote {SUMMARY_DIR / 'decomposition.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("summary", "agreement", "decomposition"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"summary": cmd_summary, "agreement": cmd_agreement, "decomposition": cmd_decomposition}[args.cmd](args)


if __name__ == "__main__":
    main()
