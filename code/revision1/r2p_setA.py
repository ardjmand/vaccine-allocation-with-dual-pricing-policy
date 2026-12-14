"""
Trust-gated PPO in every experiment, family setA: Trust-gated PPO (TGI30_s1-s10, ten agents) on the benchmark (Set A), on the 20
small instances with an exact optimum and against the per-instance best constant vector on Set A, by the code paths
that made the stored Guided PPO and pure PPO numbers. No simulation: every number comes from the part files of the
parity runs (revision1.run_tg_parity) and the stored summaries.

    python -B -m revision1.r2p_setA setA     # run from code/; about 30 seconds
    python -B -m revision1.r2p_setA exact    # seconds
    python -B -m revision1.r2p_setA const    # seconds
    python -B -m revision1.r2p_setA all      # the three commands in this order

Each command first reproduces the stored numbers through the same code path and stops (exit code 3) if one differs;
the checks go to r2p_setA_checks_<command>.csv. Outputs are new files RUN/eval/summary/r2p_setA_*.csv/json (the
script refuses any other name in that folder, so no stored summary is overwritten). No time stamp is written, so two runs give identical
files.

setA (Set A: 100 instances, 10 paired episodes; producer revision1.results_tables.cmd_setA, unchanged)
    r2p_setA_policies.csv, r2p_setA_gaps_af.csv, r2p_setA_seeds.csv, r2p_setA_summary.json
                    the outputs of results_tables setA, now with the row TGI30 (and its ten seed rows); every other
                    row equals setA_policies.csv, setA_gaps_af.csv and setA_seeds.csv (checked).
    r2p_setA_contrasts.csv  results_tables.compare (analysis.two_level_draws, seed 0) for G10, P10 and TGI30 against
                    the H = 10 heuristic (four views) and the per-instance best constant vector minus each (net,
                    provision), as r53_analyses setA (the G10 and P10 rows reproduce r53_setA10.csv); descriptive
                    extras: TGI30 minus P10, G10 and the H = 30 heuristic (four views).
    r2p_setA_ranks.csv      ranks (1 = lowest mean, ties share the better rank) over the 12 rows of main Table 7
                    (figures/tab_setA_r1.py FIXED + LEARNED) in four views, and the ranks among the 11 rows without
                    TGI30 for comparison.
    r2p_setA_agents.csv     each trust-gated agent (and, as checks, each G10 and P10 agent of r53_setA10_agents.csv):
                    share free, all groups free in every epoch, instances whose cost equals all-free's, mean costs.
exact (the 20 small instances, 100 episodes; producer revision1.results_tables.cmd_exact, unchanged)
    r2p_setA_exact_gaps.csv, r2p_setA_exact_summary.json
                    exact_gaps.csv and exact_summary.json with the rows TGI30 (ten agents) and TGI30_s1-s10 added.
const (Set A; the loop of revision1.results_tables.cmd_const with TGI30 added)
    r2p_setA_const_vectors.csv  const_vectors.csv (rows equal, checked) plus the best constant vector and the
                    deployable vector minus TGI30 in both views.

Implementation choices (one per line):
- The results_tables commands run unchanged; their two writers are swapped, for the call only, for writers of the
  r2p_setA_ names (redirected()), so the serialization is the stored one.
- Ten trust-gated agents: TGI30_s1-s10 (analysis.arm_of groups them as arm TGI30); every agent ran every instance
  and the episodes of G_s1 with the same episode seeds (checked by load_parts and results_tables.unit_episodes).
- Two arms with different agents are resampled independently (analysis.two_level_draws draws the seeds of each arm
  separately, then the instances); a fixed policy is one column.
- Percent base: the mean all-free cost of Set A (share_af), as Table 7 and Section 7.5; S2 tables use the H = 10 mean.
- Text formats follow the neighbours in the manuscript: Table 7 cells as figures/tab_setA_r1.py prints them; text
  values as $-3.5$ or $+3.8$ with bounds $-6.0$ or 3.2; a bound that rounds to zero gets up to three more
  decimals; supplement numbers through figures/table_utils_r1.num.
"""

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))

from revision1 import results_tables as rt  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
PREFIX = "r2p_setA_"
RTOL, ATOL = 1e-12, 1e-9
AF, H10, H30, ORACLE = "all_free", "network_heuristic", "network_heuristic_H30", "oracle_const"
G10 = [f"G_s{k}" for k in range(1, 6)] + [f"GN_s{k}" for k in range(1, 6)]
P10 = [f"P_s{k}" for k in range(1, 6)] + [f"PN_s{k}" for k in range(1, 6)]
TGI30 = [f"TGI30_s{k}" for k in range(1, 11)]
ARMS = {"G10": G10, "P10": P10, "TGI30": TGI30}
NEW_ROWS = {"TGI30"} | set(TGI30)          # rows that the parity runs add; every other row must reproduce


# ---------------------------------------------------------------- output and checks

def put(name, text):
    assert name.startswith(PREFIX), name   # never another summary file
    path = SUMMARY / name
    if not atomic_write_text(path, text):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")


def write_csv(name, df):
    put(name, df.to_csv(index=False, lineterminator="\n"))


@contextlib.contextmanager
def redirected(names):
    """Run a results_tables command with its writers sending each output to its r2p_setA_ name."""
    saved = rt.write_csv, rt.write_json

    def wcsv(name, df):   # the serialization of results_tables.write_csv
        put(names[name], df.to_csv(index=False))

    def wjson(name, obj):   # the serialization of results_tables.write_json
        put(names[name], json.dumps(obj, indent=2, default=float))

    rt.write_csv, rt.write_json = wcsv, wjson
    try:
        yield
    finally:
        rt.write_csv, rt.write_json = saved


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

    def equal(self, what, source, mine, stored):
        ok = bool(mine == stored)
        self.rows.append(dict(command=self.command, check=what, stored_in=source, n_values=1,
                              max_abs_diff=0.0 if ok else float("nan"), passed=ok))

    def frame(self, what, source, new, old, key):
        """Every row of the stored frame `old` is in `new` with equal values; `new` adds only NEW_ROWS."""
        new_keys = set(map(tuple, new[key].astype(str).to_numpy()))
        old_keys = set(map(tuple, old[key].astype(str).to_numpy()))
        added = {k for k in new_keys - old_keys}
        self.equal(f"{what}: stored rows all present", source, old_keys <= new_keys, True)
        self.equal(f"{what}: added rows are trust-gated only", source,
                   all(any(x in NEW_ROWS for x in k) for k in added), True)
        self.equal(f"{what}: same columns", source, list(new.columns), list(old.columns))
        m = old.merge(new, on=key, how="left", suffixes=("_old", "_new"))
        for c in old.columns:
            if c in key:
                continue
            a, b = m[f"{c}_new"], m[f"{c}_old"]
            if pd.api.types.is_numeric_dtype(b) and pd.api.types.is_numeric_dtype(a):
                self.close(f"{what}: column {c}", source, a.to_numpy(float), b.to_numpy(float))
            else:
                self.equal(f"{what}: column {c}", source, list(a.astype(str)), list(b.astype(str)))

    def finish(self):
        write_csv(f"{PREFIX}checks_{self.command}.csv", pd.DataFrame(self.rows))
        bad = [r for r in self.rows if not r["passed"]]
        print(f"{self.command}: {len(self.rows) - len(bad)} of {len(self.rows)} reproduction checks passed")
        if bad:
            for r in bad:
                print(f"  FAILED {r['check']} ({r['stored_in']}): max |diff| {r['max_abs_diff']}")
            sys.exit(3)


def stored(name):
    return pd.read_csv(SUMMARY / name)


def pct(x):
    return 100 * x


# ---------------------------------------------------------------- setA

def table7_rows():
    import tab_setA_r1 as t7
    return t7.FIXED + t7.LEARNED


def cmd_setA(_):
    chk = Checks("setA")
    with redirected({"setA_policies.csv": f"{PREFIX}policies.csv", "setA_gaps_af.csv": f"{PREFIX}gaps_af.csv",
                     "setA_seeds.csv": f"{PREFIX}seeds.csv", "setA_summary.json": f"{PREFIX}summary.json"}):
        rt.cmd_setA(None)
    pol, gaps, seeds = stored(f"{PREFIX}policies.csv"), stored(f"{PREFIX}gaps_af.csv"), stored(f"{PREFIX}seeds.csv")
    chk.frame("policies", "summary/setA_policies.csv", pol, stored("setA_policies.csv"), ["row"])
    chk.frame("gaps to all-free", "summary/setA_gaps_af.csv", gaps, stored("setA_gaps_af.csv"), ["row", "view"])
    chk.frame("seeds", "summary/setA_seeds.csv", seeds, stored("setA_seeds.csv"), ["row", "label"])
    new_sum = json.loads((SUMMARY / f"{PREFIX}summary.json").read_text(encoding="utf-8"))
    old_sum = json.loads((SUMMARY / "setA_summary.json").read_text(encoding="utf-8"))
    # the row count grows by the trust-gated rows (10 agents x 100 instances x 10 episodes); all else is equal
    chk.equal("summary: rows added = 10,000 trust-gated episode rows", "summary/setA_summary.json",
              new_sum["row_checks"]["rows"] - old_sum["row_checks"]["rows"], 10 * 100 * 10)
    new_sum["row_checks"]["rows"] = old_sum["row_checks"]["rows"]
    chk.equal("summary: every other entry", "summary/setA_summary.json", new_sum, old_sum)
    tg = pol.set_index("row").loc["TGI30"]
    chk.equal("TGI30 row: ten agents, 100 instances, 10 episodes", "r2p_setA_policies.csv",
              (int(tg["n_seeds"]), int(tg["n_instances"]), int(tg["n_episodes"]), tg["labels"]),
              (10, 100, 10, ";".join(TGI30)))

    # contrasts (the code of r53_analyses setA, with TGI30 added)
    df, _ = rt.load(rt.SET_A, labels=G10 + P10 + TGI30 + [AF, H10, H30, ORACLE])
    assert sorted(df["episode"].unique()) == list(range(10))
    tabs = {v: rt.table(df, rt.VIEW_COL[v]) for v in rt.VIEWS}
    rows = []

    def add(name, a_name, b_name, v, a_cols, b_cols, role):
        r = rt.compare(tabs[v], a_cols, b_cols)
        rows.append(dict(contrast=name, A=a_name, B=b_name, view=v, role=role, **r, pct=pct(r["share_af"]),
                         pct_lo=pct(r["share_af_low"]), pct_hi=pct(r["share_af_high"])))
        return r

    cols = ["mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "share_af", "share_af_low", "share_af_high",
            "median_diff", "wins", "losses", "ties", "p_wilcoxon"]
    r53 = stored("r53_setA10.csv").set_index(["contrast", "view"])
    g = gaps.set_index(["row", "view"])
    for v in rt.VIEWS:
        r = add("TGI30 - all_free", "TGI30", AF, v, TGI30, [AF], "key")
        chk.close(f"TGI30 minus all-free ({v}): contrast file = gaps file", "r2p_setA_gaps_af.csv",
                  [r[c] for c in cols], g.loc[("TGI30", v), cols])
        for arm, labs in ARMS.items():
            r = add(f"{arm} - {H10}", arm, H10, v, labs, [H10], "key" if arm == "TGI30" else "check")
            if arm != "TGI30":
                chk.close(f"{arm} minus H = 10 ({v})", "summary/r53_setA10.csv", [r[c] for c in cols],
                          r53.loc[(f"{arm} - {H10}", v), cols])
        for b, labs in (("P10", P10), ("G10", G10), (H30, [H30])):
            add(f"TGI30 - {b}", "TGI30", b, v, TGI30, labs, "descriptive")
    const = stored("const_vectors.csv")
    for v in ("net", "provision"):
        for arm, labs in ARMS.items():
            r = add(f"{ORACLE} - {arm}", ORACLE, arm, v, [ORACLE], labs, "key" if arm == "TGI30" else "check")
            if arm != "TGI30":
                s = const[(const.vector == ORACLE) & (const.other == arm) & (const.view == v)].iloc[0]
                chk.close(f"best constant vector minus {arm} ({v})", "summary/const_vectors.csv",
                          [r[c] for c in cols], s[cols])
                chk.close(f"best constant vector minus {arm} ({v})", "summary/r53_setA10.csv",
                          [r[c] for c in cols], r53.loc[(f"oracle_const - {arm}", v), cols])
    out = pd.DataFrame(rows)
    out.insert(0, "producer", "results_tables.compare (analysis.two_level_draws, seed 0)")

    # ranks over the 12 rows of main Table 7
    p = pol.set_index("row")
    t7 = table7_rows()
    assert len(t7) == 12 and set(t7) <= set(p.index), t7
    ranks = []
    for v in rt.VIEWS:
        means = p.loc[t7, f"mean_{v}"]
        r12 = means.rank(method="min")
        r11 = means.drop("TGI30").rank(method="min")
        for row in t7:
            ranks.append(dict(row=row, view=v, mean=float(means[row]), rank=int(r12[row]),
                              rank_without_TGI30=int(r11[row]) if row != "TGI30" else None, n_rows=len(t7)))
    ranks = pd.DataFrame(ranks)

    # each agent (G10 and P10 as the check of r53_setA10_agents.csv)
    agents = []
    net, af = tabs["net"], tabs["net"][AF].to_numpy()
    for arm, labs in ARMS.items():
        for lab in labs:
            rows_lab = df[df.label == lab]
            dd = net[lab].to_numpy() - af
            agents.append(dict(arm=arm, label=lab, free_share=rows_lab["free_frac"].mean(),
                               share_episodes_all_free_actions=rows_lab["all_free_actions"].mean(),
                               all_groups_free_every_epoch=bool((rows_lab["all_free_actions"] == 1).all()),
                               instances_cost_equal_AF=int((np.abs(dd) <= rt.TIE_REL * np.abs(af)).sum()),
                               n=len(af), mean_net=net[lab].mean(), mean_prov=tabs["provision"][lab].mean()))
    agents = pd.DataFrame(agents)
    old = stored("r53_setA10_agents.csv")
    mine = agents[agents.arm != "TGI30"].reset_index(drop=True)
    num_cols = ["free_share", "share_episodes_all_free_actions", "instances_cost_equal_AF", "n", "mean_net", "mean_prov"]
    chk.equal("G10 and P10 agents: labels", "summary/r53_setA10_agents.csv", list(mine.label), list(old.label))
    chk.close("G10 and P10 agents: values", "summary/r53_setA10_agents.csv", mine[num_cols], old[num_cols])
    chk.equal("G10 and P10 agents: all free in every epoch", "summary/r53_setA10_agents.csv",
              list(mine.all_groups_free_every_epoch), list(old.all_groups_free_every_epoch))
    seeds_tg = seeds[seeds.row == "TGI30"].set_index("label")
    tga = agents[agents.arm == "TGI30"].set_index("label")
    chk.close("TGI30 agents: mean net = seeds file", "r2p_setA_seeds.csv", tga.loc[TGI30, "mean_net"],
              seeds_tg.loc[TGI30, "mean_net"])
    chk.close("TGI30 agent range = policies file", "r2p_setA_policies.csv",
              [tga["mean_net"].min(), tga["mean_net"].max()], [tg["seed_min_net"], tg["seed_max_net"]])

    write_csv(f"{PREFIX}contrasts.csv", out)
    write_csv(f"{PREFIX}ranks.csv", ranks)
    write_csv(f"{PREFIX}agents.csv", agents)
    chk.finish()
    show = out[(out.A == "TGI30") | ((out.A == ORACLE) & (out.B == "TGI30"))]
    print(show[["contrast", "view", "mean_a", "mean_b", "pct", "pct_lo", "pct_hi"]].round(2).to_string(index=False))
    print(ranks.pivot(index="row", columns="view", values="rank").loc[table7_rows()].to_string())


# ---------------------------------------------------------------- exact

def cmd_exact(_):
    chk = Checks("exact")
    with redirected({"exact_gaps.csv": f"{PREFIX}exact_gaps.csv", "exact_summary.json": f"{PREFIX}exact_summary.json"}):
        rt.cmd_exact(None)
    new = stored(f"{PREFIX}exact_gaps.csv")
    chk.frame("exact gaps", "summary/exact_gaps.csv", new, stored("exact_gaps.csv"), ["row"])
    new_sum = json.loads((SUMMARY / f"{PREFIX}exact_summary.json").read_text(encoding="utf-8"))
    old_sum = json.loads((SUMMARY / "exact_summary.json").read_text(encoding="utf-8"))
    # the row count grows by the trust-gated rows (10 agents x 20 instances x 100 episodes); all else is equal
    chk.equal("exact summary: rows added = 20,000 trust-gated episode rows", "summary/exact_summary.json",
              new_sum["row_checks"]["rows"] - old_sum["row_checks"]["rows"], 10 * 20 * 100)
    new_sum["row_checks"]["rows"] = old_sum["row_checks"]["rows"]
    chk.equal("exact summary: every other entry", "summary/exact_summary.json", new_sum, old_sum)
    tg = new.set_index("row").loc["TGI30"]
    chk.equal("TGI30 row: ten agents, 20 instances, 100 episodes", "r2p_setA_exact_gaps.csv",
              (int(tg["n_seeds"]), int(tg["n_instances"]), int(tg["n_episodes"])), (10, 20, 100))
    seeds_ = new.set_index("row").loc[TGI30]
    chk.close("TGI30 gap = mean of its agents' gaps", "r2p_setA_exact_gaps.csv", seeds_["gap"].mean(), tg["gap"])
    chk.close("TGI30 agent range = seed rows", "r2p_setA_exact_gaps.csv",
              [seeds_["gap"].min(), seeds_["gap"].max()], [tg["seed_gap_min"], tg["seed_gap_max"]])
    chk.finish()
    print(new[new.row.isin(["exact_optimal", "network_heuristic", "G", "P", "TGI30", AF])][
        ["row", "n_seeds", "mean_sim", "gap", "gap_mc_se", "seed_gap_min", "seed_gap_max"]].round(3).to_string(index=False))


# ---------------------------------------------------------------- const

def cmd_const(_):
    """The comparison loop of results_tables.cmd_const, with TGI30 added to its `others`."""
    chk = Checks("const")
    gs, ps = [f"G_s{k}" for k in range(1, 6)], [f"P_s{k}" for k in range(1, 6)]
    gn, pn = [f"GN_s{k}" for k in range(1, 6)], [f"PN_s{k}" for k in range(1, 6)]
    fixed = ["threshold_rule_paid", "threshold_rule_free", AF, H10, H30]
    df, _ = rt.load(rt.SET_A, labels=[ORACLE, "deployable_const"] + fixed + gs + ps + gn + pn + TGI30)
    others = {"G": gs, "P": ps, "G10": gs + gn, "P10": ps + pn, **{f: [f] for f in fixed}, "TGI30": TGI30}
    rows = []
    for view in ("net", "provision"):
        t = rt.table(df, rt.VIEW_COL[view])
        for vec in (ORACLE, "deployable_const"):
            for name, cols in others.items():
                if vec == "deployable_const" and name == AF:
                    continue
                rows.append(dict(seen_before_plan=True, view=view, vector=vec, other=name, **rt.compare(t, [vec], cols)))
    out = pd.DataFrame(rows)
    chk.frame("constant vectors", "summary/const_vectors.csv", out, stored("const_vectors.csv"),
              ["view", "vector", "other"])
    write_csv(f"{PREFIX}const_vectors.csv", out)
    chk.finish()
    print(out[out.other == "TGI30"][["view", "vector", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high",
                                     "share_af", "share_af_low", "share_af_high"]].round(4).to_string(index=False))


# ---------------------------------------------------------------- main

COMMANDS = {"setA": cmd_setA, "exact": cmd_exact, "const": cmd_const}


def main():
    ap = argparse.ArgumentParser(description="Family setA: Trust-gated PPO on Set A and the small instances")
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    for name in (COMMANDS if a.command == "all" else [a.command]):
        COMMANDS[name](a)


if __name__ == "__main__":
    main()
