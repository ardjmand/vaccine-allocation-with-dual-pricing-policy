"""
Analyses of stored data for the second test set and the ten agents per training method. No simulation: every number comes from part files and summaries already on disk.

    python -B -m revision1.r53_analyses heldout           # run from code/; about a minute
    python -B -m revision1.r53_analyses heldout --rules   # also the twelve rule-based policies
    python -B -m revision1.r53_analyses setA              # seconds
    python -B -m revision1.r53_analyses byset             # under a minute
    python -B -m revision1.r53_analyses threshold         # under a minute
    python -B -m revision1.r53_analyses case              # about a minute (100,000-resample BCa intervals)
    python -B -m revision1.r53_analyses all               # the five commands above, without --rules (about 3 minutes)

Each command first reproduces stored numbers through the code path that made them and stops (exit code 3)
if one differs; the checks go to r53_checks_<command>.csv. Outputs are new files RUN/eval/summary/r53_*.csv;
the script never writes another file and holds no time stamp, so two runs give identical files.

heldout (second test set: the X_* sets, 704 instances; the reader and statistics of revision1.trust_tests)
    r53_heldout_panel.csv      every stored policy against all-free, per row (set) and over all 704 instances,
                               per view: mean cost, difference, % of the row's mean all-free cost, 95% intervals,
                               share free. Learned arms: all their agents (ten, ten, ten, five, three, ten).
    r53_heldout_contrasts.csv  paired differences of Table 6(b) and Section 7.4 (and the stored trust-gated
                               contrasts, recomputed as checks), per row and over all 704 instances.
    r53_heldout_split.csv      learner differences where the H = 10 heuristic beat all-free on the gate
                               episodes (T+) and elsewhere (T-), as % of the subset's mean all-free cost.
    r53_heldout_decomposition.csv  illness cost, subsidy outlay, receipts and provision charge of the three
                               training methods against all-free (over all 704 instances).
    r53_heldout_agents.csv     each agent: mean cost in both views, share free, all groups free in every epoch.
    With --rules the panel and agents files are named r53_heldout_panel_rules.csv (the other rows are the same).
setA (Set A, 100 instances, 10 episodes; the producer of setA_gaps_af.csv and const_vectors.csv:
      revision1.results_tables.compare, two-level bootstrap of revision1.analysis.two_level_draws, seed 0)
    r53_setA10.csv             Guided PPO and pure PPO (ten agents each) against all-free (four views), against
                               each other (four views), against the H = 10 heuristic (four views) and the
                               per-instance best constant vector minus each (net, provision).
    r53_setA10_agents.csv      each of the twenty agents: share free, share of episodes with every group free in
                               every epoch, instances where its cost equals all-free's (tie rule), mean costs.
byset (the eight sets of the first test set; the draws of revision1.by_set with ten agents per method)
    r53_byset10.csv            gap to all-free of Guided PPO and pure PPO (ten agents each) in both percent bases,
                               Guided PPO minus pure PPO in both bases, medians of the per-instance gaps to
                               all-free and to the H = 10 heuristic, share free.
threshold (Set C; revision1.threshold_analysis)
    r53_threshold_ci.csv       the partial Spearman rho-bar of the share free and the threshold position given
                               log price sensitivity, with a clustered bootstrap 95% interval (instances
                               resampled within the blocks), for G_s1-5, P_s1-5, G10, P10, H10, H30; and the
                               mean and the 2.5% and 97.5% points of the stored test's permutation distribution (same
                               draws; its p reproduces), against which rho-bar is read (its null is not 0).
case (calibrated influenza instance 163f9d; revision1.case_analysis read-only)
    r53_case4.csv              all-free, Trust-gated PPO (ten agents), pure PPO and Guided PPO (five each) minus the
                               age-tiered subsidy rule: 95% BCa intervals (100,000 resamples), medians, agents
                               that act exactly as all-free in every episode; both accountings, both views.
    r53_case_mechanism.csv     Table S8.7 rows (averted infections and value by age, dose side, net saving) for
                               all-free, Guided PPO, pure PPO and Trust-gated PPO.

Implementation choices (one per line):
- Held-out reader: trust_tests.U9Data (file listing first; refuses before the cutoff if any file is missing).
- Held-out intervals: trust_tests.instance_numbers: two-level bootstrap (agents of each arm, then instances within
  each set), 10,000 draws from default_rng(0) per interval; relative = mean difference / mean all-free cost of the
  same instances (the base of the S-TG tests). A row's interval resamples the instances of that set only.
- Two arms with different agents are resampled independently (paired = False), as in trust_tests.compare.
- Split: T+ in view v = gate-block (episodes 200-209) mean of network_heuristic below all_free's in view v
  (trust_extra.split); no mean of all-free or of the H = 10 heuristic on a subset is written.
- Decomposition: components from the same part files; the identity total = illness + outlay - receipts is checked.
- All-free in every epoch: every character of every episode's action string is 1 (share free = 1).
- Set A: results_tables.load and results_tables.compare, all ten episodes; ten agents = G_s1-5 + GN_s1-5, P_s1-5 +
  PN_s1-5 (results_tables.units).
- byset: regime_tests.episode_table; draws by_set.boot_draws(default_rng([20261210, 600 + k]), n, number of agents)
  with k the 1-based position of the set in guidance_tests.S_SETS, as by_set.py; with ten agents the instance draws
  are the same and the agent weights differ. The difference uses the same draws.
- threshold: threshold_analysis.geometry and share_matrix; the bootstrap draws rng.integers(0, n_b, (n_b, 10,000))
  per block in block order from default_rng([20261210, 51]); the same draws serve every policy.
- case: case_analysis.read_rows, check_rows, derive, mean_of and compare with Bonferroni factor 1 (95% BCa); the
  BCa seed comes from the differences (case_analysis.seed_from), so the stored descriptive rows reproduce.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.guidance_tests import G10, GATE, GH, P10, TEST, groups_of, seeds  # noqa: E402
from revision1.make_sets import U9_SIZES  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, TRAIN_DIR, atomic_write_text  # noqa: E402
from revision1.trust_tests import AF, AP, CUTOFF, H10, H30, PENT05, TGI30, U9, U9Data, instance_numbers  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
TRUST = EVAL_DIR / "trust"
TGI10X = seeds("TGI10x", 10)
PREFIX = "r53_"
RTOL, ATOL = 1e-12, 1e-9          # reproduction tolerance (the code path is the same, so the numbers are equal)
ROWS = {"X_A": "A", "X_B_stable": "B-stable", "X_B_borderline": "B-borderline", "X_B_unstable": "B-unstable",
        "X_C": "C", "X_D": "D", "X_E1000": "E1000", "X_F": "F"}
VIEWS = ("net", "prov")

# Held-out arms (trust_tests names) and their display names
U9_ARMS = {AF: [AF], AP: [AP], H10: [H10], H30: [H30], "P10": P10, "G10": G10, "TGI30": TGI30, "GH": GH,
           "PENT05": PENT05, "TGI10x": TGI10X}
DISPLAY = {AF: "All free", AP: "All paid", H10: "Network heuristic (H = 10)", H30: "Network heuristic (H = 30)",
           "P10": "Pure PPO", "G10": "Guided PPO (H = 10 teacher)", "TGI30": "Trust-gated PPO",
           "GH": "Guided PPO (H = 30 teacher)", "PENT05": "Tuned pure PPO",
           "TGI10x": "Trust-gated PPO, H = 10 teacher (exploratory)"}
CONTRASTS = [("TGI30", "P10"), ("TGI30", H30), ("TGI30", "G10"), ("TGI30", "GH"), ("TGI30", "PENT05"),
             ("G10", "P10"), ("G10", H10), ("GH", "P10"), ("GH", H30), ("PENT05", "P10"), ("PENT05", "G10")]
SPLIT = [("TGI30", "P10"), ("G10", "P10"), ("TGI30", "G10")]
METHODS = ["P10", "G10", "TGI30"]
COMPONENTS = {"illness_cost": "illness_cost", "subsidy_outlay": "free_vax_cost", "receipts": "paid_vax_revenue"}


# ---------------------------------------------------------------- output and checks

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

    def finish(self):
        write_csv(f"{PREFIX}checks_{self.command}.csv", pd.DataFrame(self.rows))
        bad = [r for r in self.rows if not r["passed"]]
        print(f"{self.command}: {len(self.rows) - len(bad)} of {len(self.rows)} reproduction checks passed")
        if bad:
            for r in bad:
                print(f"  FAILED {r['check']} ({r['stored_in']}): max |diff| {r['max_abs_diff']}")
            sys.exit(3)


def write_csv(name, df):
    assert name.startswith(PREFIX), name   # never another summary file
    path = SUMMARY / name
    if not atomic_write_text(path, df.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path} ({len(df)} rows)")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(x):
    return 100 * x


# ---------------------------------------------------------------- heldout

def u9_data():
    root = SimpleNamespace(eval=EVAL_DIR, sets=SETS_DIR, train=TRAIN_DIR, sizes=U9_SIZES)
    return U9Data(root, CUTOFF, datetime.now() >= CUTOFF)


def number_row(r):
    """The columns of one trust_tests.instance_numbers result (relative numbers in %)."""
    return dict(n=r["n"], mean_A=r["mean_A"], mean_B=r["mean_B"], mean_diff=r["mean_diff"],
                diff_lo=r["ci_abs"][0], diff_hi=r["ci_abs"][1], pct=pct(r["rel_diff"]),
                pct_lo=pct(r["ci_rel"][0]), pct_hi=pct(r["ci_rel"][1]), wins=r["wins"], losses=r["losses"],
                ties=r["ties"])


def by_rows(d, A, B, af, mask=None):
    """instance_numbers over all instances (stratified by set) and on each set; mask restricts the instances."""
    m = np.ones(len(d.sid), bool) if mask is None else mask
    groups = [g for g in (np.flatnonzero((d.sid == j) & m) for j in range(len(U9))) if len(g)]
    out = {"all": instance_numbers(A, B, af, groups, False)}
    if mask is None:
        for j, s in enumerate(U9):
            out[ROWS[s]] = instance_numbers(A, B, af, [np.flatnonzero(d.sid == j)], False)
    return out


def read_components(d, labels):
    """Instance means of the cost components of each label (the files and episodes of U9Data.read)."""
    out = {}
    for label in labels:
        vals = {c: [] for c in list(COMPONENTS) + ["provision_charge", "total_cost"]}
        for s in U9:
            for i, cv in zip(d.ids[s], d.c_v[s]):
                with open(d.root.eval / "sets" / s / TEST / label / f"{i}.csv", newline="") as f:
                    rows = sorted(csv.DictReader(f), key=lambda r: int(r["episode"]))
                assert [int(r["episode"]) for r in rows] == list(range(U9[s])), (s, label, i)
                col = lambda c: np.array([float(r[c]) for r in rows])  # noqa: E731
                tot, ill, out_, rec = col("total_cost"), col("illness_cost"), col("free_vax_cost"), col("paid_vax_revenue")
                dev = np.abs(tot - (ill + out_ - rec)).max()
                assert dev <= 1e-6 * max(1.0, np.abs(tot).max()), f"cost identity fails: {s} {label} {i} ({dev})"
                for c, x in (("illness_cost", ill), ("subsidy_outlay", out_), ("receipts", rec),
                             ("provision_charge", cv * col("vax_paid")), ("total_cost", tot)):
                    vals[c].append(x.mean())
        out[label] = {c: np.array(v) for c, v in vals.items()}
    return out


def cmd_heldout(a):
    chk = Checks("heldout")
    arms = dict(U9_ARMS)
    if a.rules:
        from revision1.run_u9_rules import RULES
        arms.update({r: [r] for r in RULES})
        DISPLAY.update({r: r for r in RULES})
    d = u9_data()
    use, _ = d.arms(arms)                     # refuses (exit 2) if a file is missing before the cutoff
    guse, _ = d.arms({H10: [H10], AF: [AF]}, GATE)
    labels = [lab for labs in use.values() for lab in labs]
    d.read(labels)
    d.read([H10, AF], GATE)
    af = {v: d.v[(TEST, AF)][v] for v in VIEWS}
    desc, stg = read_json(TRUST / "descriptive.json"), read_json(TRUST / "S-TG.json")
    extra, t10x = read_json(SUMMARY / "trust_extra.json"), read_json(TRUST / "TGI10x.json")

    # checks: arm means, per-set means and free shares of every arm in descriptive.json; all-free in S-TG
    chk.close("all-free mean cost (7,303.2)", "trust/S-TG.json tests[S-TG1].mean_AF", af["net"].mean(),
              stg["tests"][0]["mean_AF"])
    for arm, vals in desc["arm_values"].items():
        chk.equal(f"agents of {arm}", "trust/descriptive.json arms_used", use[arm], desc["arms_used"][arm])
        for v in VIEWS:
            M = d.mat(use[arm], v)
            chk.close(f"{arm} mean ({v})", "trust/descriptive.json arm_values", M.mean(), vals[v]["mean"])
            chk.close(f"{arm} per-set means ({v})", "trust/descriptive.json arm_values per_set",
                      [M[d.sid == j].mean() for j in range(len(U9))], [vals[v]["per_set"][s] for s in U9])
        chk.close(f"{arm} share free", "trust/descriptive.json free_share", d.mat(use[arm], "free").mean(),
                  desc["free_share"][arm])
    tx = {c["id"]: c for c in t10x["comparisons"]}
    for v in VIEWS:
        chk.close(f"TGI10x mean ({v})", "trust/TGI10x.json comparisons", d.mat(use["TGI10x"], v).mean(),
                  tx[f"TGI10x vs P10 ({v})"]["mean_A"])

    # panel: every policy against all-free
    panel = []
    for arm, labs in use.items():
        for v in VIEWS:
            A = d.mat(labs, v)
            free = d.mat(labs, "free").mean(1)
            res = None if arm == AF else by_rows(d, A, af[v][:, None], af[v])
            for row in ["all"] + [ROWS[s] for s in U9]:
                m = np.ones(len(d.sid), bool) if row == "all" else d.sid == list(ROWS.values()).index(row)
                rec = dict(policy=arm, display=DISPLAY[arm], kind="learned" if len(labs) > 1 else "fixed",
                           agents=len(labs) if len(labs) > 1 else 0, view=v, row=row, n=int(m.sum()),
                           mean=A[m].mean(1).mean(), mean_AF=af[v][m].mean(), free_share=free[m].mean())
                if res is not None:
                    r = number_row(res[row])
                    rec.update({k: r[k] for k in ("mean_diff", "diff_lo", "diff_hi", "pct", "pct_lo", "pct_hi",
                                                  "wins", "losses", "ties")})
                    rec["win_share_vs_AF"] = r["wins"] / r["n"]
                panel.append(rec)
    panel = pd.DataFrame(panel)
    comps = {c["id"]: c for c in desc["comparisons"]}
    for v in VIEWS:
        mine = panel[(panel.policy == "TGI30") & (panel.view == v)].set_index("row")
        c = comps[f"TGI30 vs all_free ({v})"]
        chk.close(f"Trust-gated PPO minus all-free, all 704 ({v})", "trust/descriptive.json comparisons",
                  mine.loc["all", ["mean_diff", "diff_lo", "diff_hi", "pct", "pct_lo", "pct_hi"]],
                  [c["mean_diff"], *c["ci_abs"], pct(c["rel_diff"]), *map(pct, c["ci_rel"])])
        chk.close(f"Trust-gated PPO minus all-free, per set ({v})", "trust/descriptive.json comparisons per_set",
                  mine.loc[[ROWS[s] for s in U9], ["mean_diff", "diff_lo", "diff_hi", "pct", "pct_lo", "pct_hi"]],
                  [[c["per_set"][s]["mean_diff"], *c["per_set"][s]["ci_abs"], pct(c["per_set"][s]["rel_diff"]),
                    *map(pct, c["per_set"][s]["ci_rel"])] for s in U9])

    # contrasts
    stored = {("TGI30", H30, "net"): ("trust/S-TG.json S-TG1", stg["tests"][0]),
              ("TGI30", H30, "prov"): ("trust/S-TG.json S-TG2", stg["tests"][1]),
              ("TGI30", "P10", "net"): ("trust/S-TG.json S-TG3", stg["tests"][2]),
              ("TGI30", "P10", "prov"): ("trust/S-TG.json S-TG4", stg["tests"][3])}
    for b in ("GH", "PENT05"):
        for v in VIEWS:
            stored[("TGI30", b, v)] = ("trust/descriptive.json", comps[f"TGI30 vs {b} ({v})"])
    for t in extra["intervals"]["tests"]:
        stored[("TGI30", "G10", t["view"])] = ("summary/trust_extra.json intervals", t)
    cons = []
    for x, y in CONTRASTS:
        for v in VIEWS:
            res = by_rows(d, d.mat(use[x], v), d.mat(use[y], v), af[v])
            key = (x, y, v)
            p_holm = stored[key][1].get("p_holm") if key in stored and "S-TG" in stored[key][0] else None
            for row, r in res.items():
                cons.append(dict(contrast=f"{x} - {y}", A=x, B=y, display=f"{DISPLAY[x]} minus {DISPLAY[y]}",
                                 agents_A=len(use[x]) if len(use[x]) > 1 else 0,
                                 agents_B=len(use[y]) if len(use[y]) > 1 else 0, view=v, row=row,
                                 **number_row(r), p_holm_m9=p_holm if row == "all" else None,
                                 stored_in=stored[key][0] if key in stored else ""))
            if key in stored:
                src, t = stored[key]
                chk.close(f"{x} minus {y}, all 704 ({v})", src,
                          [res["all"][k] for k in ("mean_A", "mean_B", "mean_diff")] + res["all"]["ci_abs"]
                          + [res["all"]["rel_diff"]] + res["all"]["ci_rel"] + [res["all"][k] for k in ("wins", "losses", "ties")],
                          [t[k] for k in ("mean_A", "mean_B", "mean_diff")] + t["ci_abs"] + [t["rel_diff"]] + t["ci_rel"]
                          + [t[k] for k in ("wins", "losses", "ties")])
                chk.close(f"{x} minus {y}, per set ({v})", src + " per_set",
                          [[res[ROWS[s]]["mean_diff"], *res[ROWS[s]]["ci_abs"], res[ROWS[s]]["rel_diff"],
                            *res[ROWS[s]]["ci_rel"]] for s in U9],
                          [[t["per_set"][s]["mean_diff"], *t["per_set"][s]["ci_abs"], t["per_set"][s]["rel_diff"],
                            *t["per_set"][s]["ci_rel"]] for s in U9])
    cons = pd.DataFrame(cons)

    # split by the quality of the H = 10 heuristic on the gate episodes
    split = []
    for v in VIEWS:
        tplus = d.v[(GATE, H10)][v] < d.v[(GATE, AF)][v]
        for name, m in (("t_plus", tplus), ("t_minus", ~tplus)):
            st = extra["split"]["views"][v][name]
            chk.equal(f"split size {name} ({v})", "summary/trust_extra.json split", int(m.sum()), st["n"])
            for x, y in SPLIT:
                r = by_rows(d, d.mat(use[x], v), d.mat(use[y], v), af[v], mask=m)["all"]
                rec = number_row(r)
                split.append(dict(view=v, subset=name, rule="T+: gate-block mean of the H = 10 heuristic below "
                                  "all-free's in this view", contrast=f"{x} - {y}",
                                  display=f"{DISPLAY[x]} minus {DISPLAY[y]}", **rec))
                sd = st["learner_differences"][f"{x} - {y}"]
                chk.close(f"split {x} minus {y}, {name} ({v})", "summary/trust_extra.json split",
                          [rec["mean_A"], rec["mean_B"], rec["mean_diff"], rec["wins"], rec["losses"], rec["ties"]],
                          [st["mean"][x], st["mean"][y], sd["mean_diff"], sd["wins"], sd["losses"], sd["ties"]])
    split = pd.DataFrame(split)

    # cost components of the three training methods against all-free
    comp = read_components(d, [lab for arm in METHODS + [AF] for lab in use[arm]])
    for lab in [lab for arm in METHODS + [AF] for lab in use[arm]]:
        chk.close(f"component reader total = U9Data net ({lab})", "U9Data.read", comp[lab]["total_cost"],
                  d.v[(TEST, lab)]["net"])
    dec = []
    for arm in METHODS:
        for c in list(COMPONENTS) + ["provision_charge"]:
            A = np.column_stack([comp[lab][c] for lab in use[arm]])
            B = comp[AF][c][:, None]
            r = instance_numbers(A, B, af["net"], groups_of(d.sid), False)
            dec.append(dict(component=c, arm=arm, display=DISPLAY[arm], agents=len(use[arm]), reference=AF,
                            n=r["n"], mean_arm=r["mean_A"], mean_AF=r["mean_B"], diff=r["mean_diff"],
                            diff_lo=r["ci_abs"][0], diff_hi=r["ci_abs"][1], pct_of_AF_net_cost=pct(r["rel_diff"]),
                            pct_lo=pct(r["ci_rel"][0]), pct_hi=pct(r["ci_rel"][1])))
    dec = pd.DataFrame(dec)

    # each agent
    agents = []
    for arm, labs in use.items():
        if len(labs) < 2:
            continue
        for lab in labs:
            free = d.v[(TEST, lab)]["free"]
            agents.append(dict(arm=arm, display=DISPLAY[arm], label=lab, mean_net=d.v[(TEST, lab)]["net"].mean(),
                               mean_prov=d.v[(TEST, lab)]["prov"].mean(), free_share=free.mean(),
                               all_groups_free_every_epoch=bool((free == 1.0).all()),
                               instances_all_free=int((free == 1.0).sum()), n=len(free)))
    agents = pd.DataFrame(agents)

    suffix = "_rules" if a.rules else ""
    write_csv(f"{PREFIX}heldout_panel{suffix}.csv", panel)
    write_csv(f"{PREFIX}heldout_agents{suffix}.csv", agents)
    if not a.rules:
        write_csv(f"{PREFIX}heldout_contrasts.csv", cons)
        write_csv(f"{PREFIX}heldout_split.csv", split)
        write_csv(f"{PREFIX}heldout_decomposition.csv", dec)
    chk.finish()
    show = panel[panel.row == "all"].pivot(index="policy", columns="view", values="pct")
    print((show.round(2)).to_string())


# ---------------------------------------------------------------- setA

def cmd_setA(_):
    from revision1 import results_tables as rt
    chk = Checks("setA")
    g10 = [f"G_s{k}" for k in range(1, 6)] + [f"GN_s{k}" for k in range(1, 6)]
    p10 = [f"P_s{k}" for k in range(1, 6)] + [f"PN_s{k}" for k in range(1, 6)]
    assert g10 == G10 and p10 == P10
    df, _ = rt.load(rt.SET_A, labels=g10 + p10 + [AF, H10, H30, "oracle_const"])
    assert sorted(df["episode"].unique()) == list(range(10))
    tabs = {v: rt.table(df, rt.VIEW_COL[v]) for v in rt.VIEWS}
    arms = {"G10": g10, "P10": p10}
    rows = []

    def add(name, a_name, b_name, v, a_cols, b_cols):
        r = rt.compare(tabs[v], a_cols, b_cols)
        rows.append(dict(contrast=name, A=a_name, B=b_name, view=v, **r,
                         pct=pct(r["share_af"]), pct_lo=pct(r["share_af_low"]), pct_hi=pct(r["share_af_high"])))
        return r

    gaps, const = pd.read_csv(SUMMARY / "setA_gaps_af.csv"), pd.read_csv(SUMMARY / "const_vectors.csv")
    cols = ["mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "share_af", "share_af_low", "share_af_high",
            "wins", "losses", "ties"]
    for v in rt.VIEWS:
        for arm, labs in arms.items():
            r = add(f"{arm} - all_free", arm, AF, v, labs, [AF])
            s = gaps[(gaps.row == arm) & (gaps.view == v)].iloc[0]
            chk.close(f"{arm} minus all-free ({v})", "summary/setA_gaps_af.csv", [r[c] for c in cols], s[cols])
        add("G10 - P10", "G10", "P10", v, g10, p10)
        for arm, labs in arms.items():
            add(f"{arm} - {H10}", arm, H10, v, labs, [H10])
    for v in ("net", "provision"):
        for arm, labs in arms.items():
            r = add(f"oracle_const - {arm}", "oracle_const", arm, v, ["oracle_const"], labs)
            s = const[(const.vector == "oracle_const") & (const.other == arm) & (const.view == v)].iloc[0]
            chk.close(f"best constant vector minus {arm} ({v})", "summary/const_vectors.csv", [r[c] for c in cols],
                      s[cols])
    out = pd.DataFrame(rows)
    out.insert(0, "producer", "results_tables.compare (analysis.two_level_draws, seed 0)")

    pol = pd.read_csv(SUMMARY / "setA_policies.csv").set_index("row")
    agents = []
    net, af = tabs["net"], tabs["net"]["all_free"].to_numpy()
    for arm, labs in arms.items():
        free = df[df.label.isin(labs)].groupby("label")["free_frac"].mean()
        chk.close(f"{arm} share free", "summary/setA_policies.csv free_frac", free[labs].mean(), pol.loc[arm, "free_frac"])
        for lab in labs:
            rows_lab = df[df.label == lab]
            dd = net[lab].to_numpy() - af
            agents.append(dict(arm=arm, label=lab, free_share=rows_lab["free_frac"].mean(),
                               share_episodes_all_free_actions=rows_lab["all_free_actions"].mean(),
                               all_groups_free_every_epoch=bool((rows_lab["all_free_actions"] == 1).all()),
                               instances_cost_equal_AF=int((np.abs(dd) <= rt.TIE_REL * np.abs(af)).sum()),
                               n=len(af), mean_net=net[lab].mean(), mean_prov=tabs["provision"][lab].mean()))
    agents = pd.DataFrame(agents)
    write_csv(f"{PREFIX}setA10.csv", out)
    write_csv(f"{PREFIX}setA10_agents.csv", agents)
    chk.finish()
    print(out[out.view.isin(["net", "provision"])][["contrast", "view", "mean_diff", "pct", "pct_lo", "pct_hi"]]
          .round(3).to_string(index=False))
    print(agents.groupby("arm")["all_groups_free_every_epoch"].sum().to_string())


# ---------------------------------------------------------------- byset

def cmd_byset(_):
    from revision1 import by_set as bs
    from revision1 import regime_tests as rgt
    from revision1.guidance_tests import S_SETS, U8
    chk = Checks("byset")
    stored, regime = pd.read_csv(SUMMARY / "by_set.csv"), read_json(rgt.STATS_DIR / "regime_tests.json")
    per_stratum = {(t["learner"], t["reference"], t["view"]): t["per_stratum"] for t in regime["tests"]
                   if t["hypothesis"] == "Set B"}
    out = []
    for s in U8:
        k = S_SETS.index(s) + 1
        f = rgt.features(s)
        ids, n = f.index, len(f)
        tab = rgt.episode_table(s, rgt.TEN["G"] + rgt.TEN["P"] + [AF, H10], ids)
        af = rgt.all_free(tab, ids)
        for agents, arms in ((5, rgt.LEARNERS), (10, rgt.TEN)):
            inst, (wg, wp) = bs.boot_draws(np.random.default_rng([rgt.GEN, 600 + k]), n, agents)
            for view in rgt.VIEWS:
                row = dict(set=s, view=view, n=n, agents=agents)
                mg, mp = rgt.mat(tab, arms["G"], view, ids), rgt.mat(tab, arms["P"], view, ids)
                for name, m, w in (("G", mg, wg), ("P", mp, wp)):
                    x = m.mean(1)
                    rel, ratio = bs.boot_gaps(m @ w, af, inst)
                    for col, point, dr in (("gap_pct", pct(((x - af) / af).mean()), rel),
                                           ("gap_ratio_pct", pct((x - af).sum() / af.sum()), ratio)):
                        row[f"{name}_{col}"], row[f"{name}_{col}_lo"], row[f"{name}_{col}_hi"] = bs.summarize(point, dr)
                    row[f"{name}_free"] = float(rgt.mat(tab, arms[name], "free", ids).mean(1).mean())
                    for ref, tag in ((AF, "AF"), (H10, "H10")):
                        r = rgt.gap(tab, arms[name], ref, view, ids)
                        row[f"{name}_median_gap_{tag}_pct"], row[f"{name}_mean_gap_{tag}_pct"] = \
                            pct(float(np.median(r))), pct(float(np.mean(r)))
                # Guided PPO minus pure PPO, with the same instance draws and agent weights
                g, p = mg.mean(1), mp.mean(1)
                db = np.take_along_axis(mg @ wg - mp @ wp, inst, 0)
                afb = af[inst]
                for col, point, dr in (("GminusP_pct", pct(((g - p) / af).mean()), pct((db / afb).mean(0))),
                                       ("GminusP_ratio_pct", pct((g - p).sum() / af.sum()), pct(db.sum(0) / afb.sum(0)))):
                    row[col], row[f"{col}_lo"], row[f"{col}_hi"] = bs.summarize(point, dr)
                out.append(row)
                if agents == 5:   # reproduction of by_set.csv and of the regime-test strata medians
                    st = stored[(stored.set == s) & (stored.view == view)].iloc[0]
                    cols = [f"{a}_{c}{e}" for a in ("G", "P") for c in ("gap_pct", "gap_ratio_pct")
                            for e in ("", "_lo", "_hi")] + ["G_free", "P_free"]
                    chk.close(f"five-agent gaps {s} ({view})", "summary/by_set.csv", [row[c] for c in cols], st[cols])
                    if s in rgt.SET_B:
                        for name in ("G", "P"):
                            for ref, tag in ((AF, "AF"), (H10, "H10")):
                                ps = per_stratum[(name, ref, view)][s]
                                chk.close(f"five-agent stratum median and mean {name} vs {tag} {s} ({view})",
                                          "stats/regime_tests.json per_stratum",
                                          [row[f"{name}_median_gap_{tag}_pct"], row[f"{name}_mean_gap_{tag}_pct"]],
                                          [pct(ps["median"]), pct(ps["mean"])])
    out = pd.DataFrame(out)
    out.insert(1, "base", "gap_pct: mean of (X - AF)/AF over instances (base i); gap_ratio_pct: mean difference over "
                          "mean AF (base ii)")
    write_csv(f"{PREFIX}byset10.csv", out[out.agents == 10].reset_index(drop=True))
    chk.finish()
    show = out[out.agents == 10][["set", "view", "G_gap_pct", "P_gap_pct", "GminusP_pct", "GminusP_pct_lo",
                                  "GminusP_pct_hi", "G_median_gap_AF_pct"]]
    print(show.round(2).to_string(index=False))


# ---------------------------------------------------------------- threshold (I-10)

J_BOOT_RHO = 51


def spearman_cols(x, y):
    from revision1.guidance_tests import spearman
    return spearman(x, y)


def partial_cols(f, z, d):
    """Partial Spearman of f and z given d, column by column (each column one draw)."""
    rfz, rfd, rzd = spearman_cols(f, z), spearman_cols(f, d), spearman_cols(z, d)
    den = np.sqrt((1 - rfd ** 2) * (1 - rzd ** 2))
    return np.divide(rfz - rfd * rzd, den, out=np.zeros(np.shape(rfz)), where=den > 0)


def perm_null(F, blocks, thr, logd, w, j):
    """The permutation draws of threshold_analysis.clustered_test, recomputed with its generator and code: rho-bar
    after the offsets are permuted within the blocks, and the two-sided p (which must equal the stored p). The
    null distribution is not centred at 0, so a bootstrap interval of rho-bar is read against it, not against 0."""
    from revision1 import threshold_analysis as ta
    parts = []
    for b in sorted(set(blocks)):
        inst = np.flatnonzero((blocks == b) & thr)
        if len(inst):
            parts.append((inst, F[inst].ravel(), logd[inst].ravel(), np.repeat(np.arange(len(inst)), ta.K)))
    n_pairs = np.array([len(f) for _, f, _, _ in parts])
    rng = np.random.default_rng([ta.GEN, j])
    perms = [np.empty((ta.N_PERM, len(inst))) for inst, _, _, _ in parts]
    for k in range(ta.N_PERM):
        for (inst, _, _, _), pm in zip(parts, perms):
            pm[k] = rng.permutation(w[inst])
    obs = sum(n * float(ta.partial(f, ld + w[inst][pos], ld)) for n, (inst, f, ld, pos) in zip(n_pairs, parts))
    obs /= n_pairs.sum()
    perm = sum(n * ta.partial(f, ld[:, None] + pm[:, pos].T, ld) for n, (inst, f, ld, pos), pm
               in zip(n_pairs, parts, perms)) / n_pairs.sum()
    return perm, (1 + int((np.abs(perm) >= abs(obs) - 1e-12).sum())) / (1 + ta.N_PERM)


def cmd_threshold(_):
    from revision1 import regime_tests as rgt
    from revision1 import threshold_analysis as ta
    chk = Checks("threshold")
    fc, tab = ta.load()
    blocks = fc["block"].to_numpy(int)
    thr, z, logd, w, _, _, _ = ta.geometry(fc, blocks)
    F = {name: ta.share_matrix(tab, labels, fc.index) for name, labels in ta.POLICIES.items()}
    stored = read_json(rgt.SUMMARY_DIR / "setC_threshold.json")
    stat = {t["policy"]: t["statistic"] for t in stored["tests"]}
    stat.update({k: v["statistic"] for k, v in stored["descriptive"]["same_test_other_policies"].items()})
    p_stored = {t["policy"]: t["p"] for t in stored["tests"]}
    p_stored.update({k: v["p"] for k, v in stored["descriptive"]["same_test_other_policies"].items()})
    parts = [np.flatnonzero((blocks == b) & thr) for b in sorted(set(blocks))]
    parts = [p for p in parts if len(p)]
    rng = np.random.default_rng([rgt.GEN, J_BOOT_RHO])
    draws = [rng.integers(0, len(p), (len(p), ta.N_BOOT)) for p in parts]
    K = ta.K
    out = []
    for name, labels in ta.POLICIES.items():
        pairs = np.array([len(p) * K for p in parts])
        point, boot = 0.0, np.zeros(ta.N_BOOT)
        for inst, dr in zip(parts, draws):
            f, ld = F[name][inst], logd[inst]
            zz = ld + w[inst][:, None]
            point += len(inst) * K * float(partial_cols(f.ravel(), zz.ravel(), ld.ravel()))
            pick = inst[dr]                                       # n_b x N_BOOT instance indices
            stack = lambda X: X[pick].transpose(0, 2, 1).reshape(len(inst) * K, ta.N_BOOT)  # noqa: E731
            boot += len(inst) * K * partial_cols(stack(F[name]), stack(logd + w[:, None]), stack(logd))
        point, boot = point / pairs.sum(), boot / pairs.sum()
        chk.close(f"partial Spearman rho-bar {name}", "summary/setC_threshold.json", point, stat[name])
        perm, p = perm_null(F[name], blocks, thr, logd, w, ta.J_CT[name])
        chk.close(f"clustered permutation p {name}", "summary/setC_threshold.json", p, p_stored[name])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        nlo, nhi = np.percentile(perm, [2.5, 97.5])
        out.append(dict(policy=name, labels=";".join(labels), agents=len(labels) if len(labels) > 1 else 0,
                        rho_bar=point, ci_lo=float(lo), ci_hi=float(hi), n_boot=ta.N_BOOT,
                        perm_p=p, perm_null_mean=float(perm.mean()), perm_null_lo=float(nlo), perm_null_hi=float(nhi),
                        instances_with_threshold=int(thr.sum()), pairs=int(pairs.sum()),
                        bootstrap="instances resampled within each block (all five groups of an instance together); "
                                  f"default_rng([{rgt.GEN}, {J_BOOT_RHO}]); the same draws for every policy",
                        frozen_test="CT1 (G) and CT2 (P) of setC_threshold.json; the others are descriptive"))
    out = pd.DataFrame(out)
    write_csv(f"{PREFIX}threshold_ci.csv", out)
    chk.finish()
    print(out[["policy", "agents", "rho_bar", "ci_lo", "ci_hi", "perm_p", "perm_null_mean", "perm_null_lo",
               "perm_null_hi"]].round(4).to_string(index=False))


# ---------------------------------------------------------------- case

def cmd_case(_):
    from revision1 import case_analysis as ca
    from revision1 import case_eval as ce
    chk = Checks("case")
    h = "163f9d"
    full = ce.CASE_DIR / h / "report" / "full"
    report = read_json(full / "report.json")
    n = report["test_episodes"]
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
    seed_data = {lab: ca.derive(raw[lab], C) for lab in raw if lab not in (ca.REF, "all_free")}
    data = {lab: ca.derive(raw[lab], C) for lab in (ca.REF, "all_free")}
    for arm, labs in arms.items():
        data[arm] = ca.mean_of([seed_data[s] for s in labs])
    fade = data[ca.REF]["inf"].sum(1) <= ca.FADE_OUT
    stats_df = pd.read_csv(full / "case_stats.csv")
    seeds_df = pd.read_csv(full / "case_seeds.csv").set_index("label")
    cols = ["mean", "bca_lo", "bca_hi", "median", "median_lo", "median_hi", "wins", "losses", "ties"]
    M_FAMILY = report["bonferroni"]
    rows = []
    for pol in ("all_free", "TGI30", "P", "G"):
        labs = arms.get(pol, [])
        af_actions = raw["all_free"]["actions"].tolist()
        equal = {s: int(sum(x == y for x, y in zip(raw[s]["actions"], af_actions))) for s in labs}
        for s in labs:
            chk.equal(f"episodes equal to all-free {s}", "case/163f9d/report/full/case_seeds.csv", equal[s],
                      int(seeds_df.loc[s, "episodes_equal_to_all_free"]))
        for acc in ca.ACCOUNTINGS:
            for view in ("net", "prov"):
                D = data[pol][(acc, view)] - data[ca.REF][(acc, view)]
                st = stats_df[(stats_df.policy == pol) & (stats_df.against == ca.REF) & (stats_df.accounting == acc)
                              & (stats_df.view == view)].iloc[0]
                if int(st["bonferroni"]) != 1:   # in-family row: reproduce the stored adjusted interval first
                    r_fam = ca.compare(D, M_FAMILY, fade)
                    chk.close(f"{pol} {acc} {view} (factor {M_FAMILY})", "case/163f9d/report/full/case_stats.csv",
                              [r_fam[c] for c in cols], st[cols])
                r = ca.compare(D, 1, fade)
                if int(st["bonferroni"]) == 1:
                    chk.close(f"{pol} {acc} {view} (95%)", "case/163f9d/report/full/case_stats.csv",
                              [r[c] for c in cols], st[cols])
                rows.append(dict(policy=pol, display={"all_free": "All free", "TGI30": "Trust-gated PPO",
                                                      "P": "Pure PPO", "G": "Guided PPO"}[pol],
                                 agents=len(labs),
                                 agents_all_free_every_episode=sum(v == n for v in equal.values()) if labs else None,
                                 accounting=acc, view=view, n=r["n"], ref_mean=float(data[ca.REF][(acc, view)].mean()),
                                 policy_mean=float(data[pol][(acc, view)].mean()), mean_diff=r["mean"],
                                 bca95_lo=r["bca_lo"], bca95_hi=r["bca_hi"],
                                 median_diff=r["median"], median_lo=r["median_lo"], median_hi=r["median_hi"],
                                 wins=r["wins"], losses=r["losses"], ties=r["ties"], win_rate=r["win_rate"],
                                 adjusted_lo=st["bca_lo"], adjusted_hi=st["bca_hi"],
                                 adjusted_factor=int(st["bonferroni"])))
    out = pd.DataFrame(rows)
    out.insert(len(out.columns), "units", "units of $20 per 1,000-person community-season; D = policy - rule")

    # Table S8.7 rows (case_analysis.mechanism) for all four policies; the stored all-free and G rows reproduce
    share_rows, sim_shares = ca.case_shares(data[ca.REF], C)
    pairs = [("all_free - age_tiered", "all_free"), ("G - age_tiered", "G"), ("P - age_tiered", "P"),
             ("TGI30 - age_tiered", "TGI30")]
    mech = ca.mechanism(data, C, pairs, sim_shares)
    old = pd.read_csv(full / "case_mechanism.csv")
    for name in ("all_free - age_tiered", "G - age_tiered"):
        a_, b_ = mech[mech.pair == name], old[old.pair == name]
        chk.equal(f"mechanism rows {name}", "case/163f9d/report/full/case_mechanism.csv",
                  list(a_["row"] + "|" + a_["quantity"]), list(b_["row"] + "|" + b_["quantity"]))
        chk.close(f"mechanism estimates {name}", "case/163f9d/report/full/case_mechanism.csv",
                  a_[["estimate", "lo", "hi"]].to_numpy(), b_[["estimate", "lo", "hi"]].to_numpy())
    write_csv(f"{PREFIX}case4.csv", out)
    write_csv(f"{PREFIX}case_mechanism.csv", mech)
    chk.finish()
    print(out[["policy", "accounting", "view", "mean_diff", "bca95_lo", "bca95_hi", "median_diff",
               "agents_all_free_every_episode"]].round(1).to_string(index=False))


# ---------------------------------------------------------------- main

COMMANDS = {"heldout": cmd_heldout, "setA": cmd_setA, "byset": cmd_byset, "threshold": cmd_threshold,
            "case": cmd_case}


def main():
    ap = argparse.ArgumentParser(description="Analyses of stored data: the second test set and the ten agents per training method")
    ap.add_argument("command", choices=list(COMMANDS) + ["all"])
    ap.add_argument("--rules", action="store_true",
                    help="heldout only: add the twelve rule-based policies (refuses if a file is missing)")
    a = ap.parse_args()
    from revision1.guidance_tests import Refused
    try:
        for name in (COMMANDS if a.command == "all" else [a.command]):
            COMMANDS[name](a)
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
