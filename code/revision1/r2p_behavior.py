"""
Trust-gated PPO in every experiment, behavior family: the trust-gated agents of the parity
runs (TGI30_s1-s10, code/revision1/run_tg_parity.py) in the behavior summary, the agreement with their own
teacher (the network heuristic with H = 30) in the shadow runs, and the cost components on the first test set.
No simulation: every number comes from part files and summaries already on disk.

    python -B -m revision1.r2p_behavior summary         # run from code/; a few minutes
    python -B -m revision1.r2p_behavior agreement       # about a minute
    python -B -m revision1.r2p_behavior decomposition   # a few minutes (10,000-resample bootstraps)
    python -B -m revision1.r2p_behavior case            # about a minute; check only, writes no result file
    python -B -m revision1.r2p_behavior all             # the four commands above

Each command first recomputes the stored rows of Guided PPO, pure PPO and the fixed policies through the code
path of revision1.behavior (or revision1.case_analysis) and stops (exit code 3) if one differs from the stored
file. The checks go to r2p_behavior_checks_<command>.csv. Outputs are new files in RUN/eval/summary; the module
never writes another file and holds no time stamp, so two runs give identical files.

summary -> r2p_behavior_arms.csv, r2p_behavior_seeds.csv, r2p_behavior_seed_counts.csv,
           r2p_behavior_epoch_profile.csv
    The rows of arm TGI30 (ten agents) with the columns and definitions of behavior_arms.csv, behavior_seeds.csv,
    behavior_seed_counts.csv and behavior_epoch_profile.csv (revision1.behavior summary): Set A, each set of the
    first test set (guidance_tests.U8) and the pooled first test set ("U8"). Check: every row of the four stored
    files.
agreement -> r2p_behavior_agreement.csv
    Shadow runs TGI30_s<k>__shadow-network_heuristic_H30 on Set A and the three Set B strata (episodes 0-4): at
    each decision the agent acts and its own teacher, the H = 30 heuristic, gives its designation in the same
    state. Cells, splits and means as in agreement.csv (revision1.behavior agreement, which compares Guided PPO
    and pure PPO with the H = 10 heuristic); column teacher names the heuristic. Check: every row of
    agreement.csv, and that each shadow run has the designations of the agent's own test run.
decomposition -> r2p_behavior_decomposition.csv
    Pooled first test set (704 instances): TGI30 minus the H = 10 heuristic and minus all-free, per cost
    component, with the two-level bootstrap of decomposition.csv (analysis.two_level_bootstrap: seeds, then
    instances; 10,000 resamples; seed 0). Check: every row of decomposition.csv.
case -> r2p_behavior_checks_case.csv only
    The rows of Table S8.7 (case_analysis.mechanism) for all-free, Guided PPO, pure PPO and Trust-gated PPO,
    recomputed from the stored case episodes, against case_mechanism.csv (all-free, Guided PPO) and
    r53_case_mechanism.csv (all four pairs), which the table script reads.

All trust-gated rows are exploratory: Set A and the first test set informed the design of trust-gated guidance.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figures import figure_utils as fu  # noqa: E402
from revision1 import behavior as bh  # noqa: E402
from revision1.analysis import two_level_bootstrap  # noqa: E402
from revision1.behavior import two_arm_bootstrap  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
PREFIX = "r2p_behavior_"
TG = [f"TGI30_s{k}" for k in range(1, 11)]
TG_ARMS = {"TGI30": TG}
TG_SHADOW = "__shadow-network_heuristic_H30"
H10_SHADOW = "__shadow-network_heuristic"          # revision1.behavior.SHADOW
TG_NOTE = "trust-gated parity runs (exploratory)"
RTOL, ATOL = 1e-12, 1e-9    # the code path is the same, so the numbers are equal


def tg_note(_scope):
    return TG_NOTE


def write_csv(name, df):
    if not atomic_write_text(SUMMARY / name, df.to_csv(index=False)):
        raise SystemExit(f"could not write {name}")
    print(f"wrote {SUMMARY / name}")


class Checks:
    """Reproduction checks of one command (the stored value against the recomputed one)."""

    def __init__(self, command):
        self.command, self.rows = command, []

    def frame(self, what, source, mine, stored):
        """Two tables with the same rows and columns: numbers within the tolerance, the rest equal."""
        mine, stored = mine.reset_index(drop=True), stored.reset_index(drop=True)
        ok = list(mine.columns) == list(stored.columns) and len(mine) == len(stored)
        diff = float("nan")
        if ok:
            num = [c for c in stored.columns if pd.api.types.is_numeric_dtype(stored[c])
                   and not pd.api.types.is_bool_dtype(stored[c])]
            a, b = mine[num].to_numpy(float), stored[num].to_numpy(float)
            ok = bool(np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True))
            diff = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
            for c in stored.columns:
                if c not in num:
                    ok &= bool((mine[c].astype(str).to_numpy() == stored[c].astype(str).to_numpy()).all())
        self.rows.append(dict(command=self.command, check=what, stored_in=source, n_values=int(mine.size),
                              max_abs_diff=diff, passed=bool(ok)))

    def equal(self, what, source, mine, stored):
        ok = bool(mine == stored)
        self.rows.append(dict(command=self.command, check=what, stored_in=source, n_values=1,
                              max_abs_diff=0.0 if ok else float("nan"), passed=ok))

    def finish(self):
        write_csv(f"{PREFIX}checks_{self.command}.csv", pd.DataFrame(self.rows))
        bad = [r for r in self.rows if not r["passed"]]
        print(f"{self.command}: {len(self.rows) - len(bad)} of {len(self.rows)} reproduction checks passed")
        if bad:
            for r in bad:
                print(f"  FAILED: {r['check']} ({r['stored_in']}, max abs diff {r['max_abs_diff']})")
            sys.exit(3)


def stored(name):
    return pd.read_csv(SUMMARY / name)


# ---------------------------------------------------------------- summary (revision1.behavior cmd_summary)

def load_all(cols):
    """Instance means per scope for the stored labels and the trust-gated agents (revision1.behavior.load_scopes)."""
    return bh.load_scopes(bh.LABELS + TG, cols)


def summary_tables(scopes, episodes, arms, learners, count_arms, note):
    """The arm, seed and count rows of revision1.behavior.cmd_summary for the given arms."""
    arm_rows, seed_rows, count_rows = [], [], []
    for scope, im in scopes.items():
        seed_means = im.groupby("label")[bh.MEASURES].mean()
        every_free = im.groupby("label")["all_free_every_epoch"].min()
        af_mean = float(seed_means.loc[bh.AF, "net_cost"])
        n_inst = int((im["label"] == bh.AF).sum())
        for arm, labs in arms.items():
            m = seed_means.loc[labs]
            arm_rows.append(dict(scope=scope, arm=arm, n_seeds=len(labs), n_instances=n_inst, **m.mean().to_dict(),
                                 share_free_seed_min=float(m["share_free"].min()),
                                 share_free_seed_max=float(m["share_free"].max()), data_note=note(scope)))
        ep = pd.concat([episodes[s] for s in (bh.U8 if scope == bh.POOLED else [scope])], ignore_index=True)
        rows = [dict(bh.seed_row(scope, lab, seed_means, every_free, ep, af_mean), data_note=note(scope))
                for lab in learners]
        seed_rows += rows
        sr = pd.DataFrame(rows).set_index("label")
        for arm in count_arms:
            s = sr.loc[arms[arm]]
            count_rows.append(dict(scope=scope, arm=arm, n_seeds=len(s),
                                   n_all_free_every_epoch=int(s["all_free_every_epoch"].sum()),
                                   n_cost_equal_all_free=int(s["cost_equal_all_free"].sum()),
                                   n_collapse_rule=int(s["collapse_rule"].sum()), data_note=note(scope)))
    return pd.DataFrame(arm_rows), pd.DataFrame(seed_rows), pd.DataFrame(count_rows)


def epoch_profile(df, arms, note):
    """Set A: share free at each epoch over the episodes still running (revision1.behavior.epoch_profile)."""
    rows = []
    for arm, labs in arms.items():
        acc = {}
        for s in df.loc[df["label"].isin(labs), "actions"]:
            for m, share in enumerate(bh.actions(s).mean(axis=1)):
                tot, n = acc.get(m, (0.0, 0))
                acc[m] = (tot + share, n + 1)
        rows += [dict(scope=bh.SET_A, arm=arm, epoch=m, share_free=tot / n, n_running_episodes=n,
                      data_note=note(bh.SET_A)) for m, (tot, n) in sorted(acc.items())]
    return pd.DataFrame(rows)


def cmd_summary(_):
    chk = Checks("summary")
    scopes, episodes, raw_a = load_all(bh.MEASURES + ["all_free_every_epoch"])
    arms, seeds, counts = summary_tables(scopes, episodes, bh.ARMS, bh.G5 + bh.GN + bh.P5 + bh.PN,
                                         ("G", "P", "G10", "P10"), bh.data_note)
    chk.frame("arm rows (G, P, G10, P10, H10, H30, all-free; 10 scopes)", "summary/behavior_arms.csv", arms,
              stored("behavior_arms.csv"))
    chk.frame("seed rows (G_s1-5, GN_s1-5, P_s1-5, PN_s1-5)", "summary/behavior_seeds.csv", seeds,
              stored("behavior_seeds.csv"))
    chk.frame("seed counts", "summary/behavior_seed_counts.csv", counts, stored("behavior_seed_counts.csv"))
    chk.frame("epoch profile (Set A)", "summary/behavior_epoch_profile.csv", epoch_profile(raw_a, bh.ARMS, bh.data_note),
              stored("behavior_epoch_profile.csv"))
    chk.finish()
    t_arms, t_seeds, t_counts = summary_tables(scopes, episodes, TG_ARMS, TG, ("TGI30",), tg_note)
    for name, table in (("arms", t_arms), ("seeds", t_seeds), ("seed_counts", t_counts),
                        ("epoch_profile", epoch_profile(raw_a, TG_ARMS, tg_note))):
        write_csv(f"{PREFIX}{name}.csv", table)
    pd.set_option("display.width", 220)
    print(t_arms[["scope", "n_seeds", "share_free", "share_free_seed_min", "share_free_seed_max", "changes_per_group",
                  "switches", "dwell_epochs", "groups_never_switch", "gini_free_shares", "events_per_person",
                  "v_to_i_per_person"]].round(3).to_string(index=False))
    print(t_counts.to_string(index=False))


# ---------------------------------------------------------------- agreement (revision1.behavior cmd_agreement)

def agreement_rows(arm, labels, suffix, teacher):
    """Rows of revision1.behavior.cmd_agreement for one arm whose shadow runs carry the given suffix,
    and, per (set, agent), the number of shadow episodes whose designations differ from the agent's test run."""
    rows, differ, cells = [], [], {}
    for s in [bh.SET_A] + bh.B_SETS:
        probs = bh.problems(s)
        for base in labels:
            label = base + suffix
            if not bh.complete(s, label):
                raise SystemExit(f"{s}/{label}: shadow part files incomplete")
            shadow = fu.load_parts(s, label)
            assert shadow.groupby("instance")["episode"].apply(sorted).map(lambda e: e == list(range(5))).all()
            infected = bh.infected_states(base, s, shadow)
            cells[(s, base)] = bh.agreement_cells(s, shadow, probs, infected)
            plain = fu.load_parts(s, base).set_index(["instance", "episode"])["actions"]
            sh = shadow.set_index(["instance", "episode"])["actions"]
            differ.append(dict(set=s, agent=base, n_differ=int((plain.loc[sh.index] != sh).sum()), n_episodes=len(sh)))
    scopes = {s: [s] for s in [bh.SET_A] + bh.B_SETS}
    scopes["set_B"] = bh.B_SETS
    for scope, sets in scopes.items():
        per_seed = {b: tuple(np.concatenate([cells[(s, b)][j] for s in sets]) for j in range(4)) for b in labels}
        splits = [("all", "all", lambda c: np.ones(c[0].size, bool))]
        splits += [("d_rank", str(k), lambda c, k=k: c[2] == k) for k in range(1, 6)]
        if all((c[3] >= 0).all() for c in per_seed.values()):
            splits += [("infected_band", n, lambda c, j=j: c[3] == j) for j, n in enumerate(bh.BAND_NAMES)]
        for kind, value, mask in splits:
            seed_rows = []
            for b, c in per_seed.items():
                sel = mask(c)
                if sel.any():
                    seed_rows.append(dict(scope=scope, arm=arm, seed=b, split_kind=kind, split=value,
                                          **bh.agree_row(c[0][sel], c[1][sel])))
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
    return out, pd.DataFrame(differ).assign(teacher=teacher)


def cmd_agreement(_):
    chk = Checks("agreement")
    old = []
    for arm in ("G", "P"):
        out, differ = agreement_rows(arm, bh.ARMS[arm], H10_SHADOW, bh.H10)
        old.append(out)
        chk.equal(f"{arm}: shadow designations equal the test run's (episodes 0-4, Set A and Set B strata)",
                  "part files", int(differ["n_differ"].sum()), 0)
    old = pd.concat(old, ignore_index=True)
    old["data_note"] = np.where(old["scope"] == bh.SET_A, bh.data_note(bh.SET_A) + "; episodes 0-4",
                                "first test set, Set B strata; episodes 0-4")
    chk.frame("agreement rows of G and P with the H = 10 heuristic", "summary/agreement.csv", old,
              stored("agreement.csv"))
    out, differ = agreement_rows("TGI30", TG, TG_SHADOW, bh.H30)
    chk.equal("TGI30: shadow designations equal the test run's (episodes 0-4, Set A and Set B strata)",
              "part files", int(differ["n_differ"].sum()), 0)
    chk.finish()
    out["teacher"] = bh.H30
    out["data_note"] = np.where(out["scope"] == bh.SET_A, TG_NOTE + "; Set A; episodes 0-4",
                                TG_NOTE + "; first test set, Set B strata; episodes 0-4")
    write_csv(f"{PREFIX}agreement.csv", out)
    pd.set_option("display.width", 220)
    print(out[out["seed"].str.startswith("mean")][["scope", "split_kind", "split", "n_cells", "agreement",
                                                   "agreement_seed_min", "agreement_seed_max", "learner_free",
                                                   "teacher_free"]].round(3).to_string(index=False))


# ---------------------------------------------------------------- decomposition (revision1.behavior cmd_decomposition)

def decomposition_rows(scopes, plan, arms, note):
    """Rows of revision1.behavior.cmd_decomposition; plan: scope -> list of (arm, reference)."""
    rows = []
    for scope, comparisons in plan.items():
        im = scopes[scope]
        im = im.assign(key=im["set"] + "/" + im["instance"])
        af_mean = float(im[im["label"] == bh.AF]["net_cost"].mean())
        for comp in bh.COMPONENTS:
            t = im.pivot(index="key", columns="label", values=comp)
            assert t.notna().all().all()
            for arm, ref in comparisons:
                a_cols = arms[arm]
                if ref in (bh.H10, bh.AF):
                    est, lo, hi = two_level_bootstrap(t, a_cols, ref, n_boot=bh.N_BOOT)
                    mean_ref = float(t[ref].mean())
                else:
                    est, lo, hi = two_arm_bootstrap(t, a_cols, arms[ref], n_boot=bh.N_BOOT)
                    mean_ref = float(t[arms[ref]].mean(axis=1).mean())
                rows.append(dict(scope=scope, component=comp, arm=arm, reference=ref, n_instances=len(t),
                                 n_seeds_arm=len(a_cols), mean_arm=float(t[a_cols].mean(axis=1).mean()),
                                 mean_reference=mean_ref, diff=est, ci_low=lo, ci_high=hi,
                                 pct_of_all_free_net_cost=100 * est / af_mean, all_free_mean_net_cost=af_mean,
                                 data_note=note(scope)))
    out = pd.DataFrame(rows)
    out["interval"] = f"two-level bootstrap (seeds, then instances), {bh.N_BOOT} resamples, percentile 95%"
    return out


def cmd_decomposition(_):
    chk = Checks("decomposition")
    scopes, _, _ = load_all(bh.COMPONENTS)
    comparisons = [(arm, ref) for arm in ("G", "P", "G10", "P10") for ref in (bh.H10, bh.AF)]
    comparisons += [("G", "P"), ("G10", "P10")]
    old = decomposition_rows(scopes, {bh.SET_A: comparisons, bh.POOLED: comparisons}, bh.ARMS, bh.data_note)
    chk.frame("decomposition rows (Set A and the first test set)", "summary/decomposition.csv", old,
              stored("decomposition.csv"))
    chk.finish()
    out = decomposition_rows(scopes, {bh.POOLED: [("TGI30", bh.H10), ("TGI30", bh.AF)]}, {**bh.ARMS, **TG_ARMS},
                             tg_note)
    write_csv(f"{PREFIX}decomposition.csv", out)
    pd.set_option("display.width", 220)
    print(out[["scope", "component", "arm", "reference", "mean_arm", "mean_reference", "diff", "ci_low", "ci_high",
               "pct_of_all_free_net_cost"]].round(1).to_string(index=False))


# ---------------------------------------------------------------- case (check of the stored Table S8.7 rows)

def cmd_case(_):
    from revision1 import case_analysis as ca
    from revision1 import case_eval as ce
    chk = Checks("case")
    h = "163f9d"
    full = ce.CASE_DIR / h / "report" / "full"
    n = json.loads((full / "report.json").read_text(encoding="utf-8"))["test_episodes"]
    C = ca.context(ce.load_calibration(h))
    arms = {"G": ca.ARMS["G"], "P": ca.ARMS["P"], "TGI30": ca.ARMS["TGI30"]}
    raw = {}
    for lab in [ca.REF, "all_free"] + [s for labs in arms.values() for s in labs]:
        df = ca.read_rows(ce.test_dir(h, lab), range(n))
        assert df is not None, f"rows of {lab} incomplete"
        ca.check_rows(df, C, f"test {lab}")
        raw[lab] = df
    first = raw[ca.REF]["init_hash"].tolist()
    assert all(df["init_hash"].tolist() == first for df in raw.values()), "common random numbers broken"
    data = {lab: ca.derive(raw[lab], C) for lab in (ca.REF, "all_free")}
    for arm, labs in arms.items():
        data[arm] = ca.mean_of([ca.derive(raw[s], C) for s in labs])
    _, sim_shares = ca.case_shares(data[ca.REF], C)
    pairs = [("all_free - age_tiered", "all_free"), ("G - age_tiered", "G"), ("P - age_tiered", "P"),
             ("TGI30 - age_tiered", "TGI30")]
    mech = ca.mechanism(data, C, pairs, sim_shares)
    cols = ["pair", "row", "quantity", "unit", "estimate", "lo", "hi"]
    case_old = pd.read_csv(full / "case_mechanism.csv")
    r53 = stored("r53_case_mechanism.csv")
    for name, _ in pairs:
        if name in ("all_free - age_tiered", "G - age_tiered"):
            chk.frame(f"Table S8.7 rows {name}", "case/163f9d/report/full/case_mechanism.csv",
                      mech[mech.pair == name][cols], case_old[case_old.pair == name][cols])
        chk.frame(f"Table S8.7 rows {name}", "summary/r53_case_mechanism.csv", mech[mech.pair == name][cols],
                  r53[r53.pair == name][cols])
    chk.finish()


COMMANDS = {"summary": cmd_summary, "agreement": cmd_agreement, "decomposition": cmd_decomposition, "case": cmd_case}


def main():
    ap = argparse.ArgumentParser(description="Behavior family: trust-gated rows of the behavior summary, "
                                             "the agreement with its own teacher and the cost components")
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    a = ap.parse_args()
    for name in (COMMANDS if a.command == "all" else [a.command]):
        COMMANDS[name](a)


if __name__ == "__main__":
    main()
