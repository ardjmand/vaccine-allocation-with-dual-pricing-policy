"""
Trust-gated PPO in every experiment, family 'robust': the parity runs of Trust-gated PPO (TGI30_s1-s10, ten agents)
under degraded information, misspecified price sensitivity and full rewiring of the observed edges (f = 1), and of
Trust-gated PPO and pure PPO (P_s1-s5) under the four model variants. No simulation: the script reads the part files.

    cd code && python -B -m revision1.r2p_robust          # about 5 minutes

Estimators: the functions of revision1.robustness and revision1.encoder_tests, imported unchanged (Set A, test
episodes 0-4; two-level bootstrap with 10,000 resamples, default_rng(0) per comparison; a perturbed or rewired
run is paired with the same agents' unperturbed episodes; a gap to all-free resamples the agents of the policy
on their own; ratio of mean costs with its 95% interval; paired Wilcoxon test as in robustness.py; the +-2% rule
of encoder_tests.margin_class). The learner dictionary robustness.SEEDS gets the entry TGI30 in memory only, so
that the same functions read the ten trust-gated agents.

Reproduction checks (run first; the script stops unless each passes): the same code path recomputes every stored
row of robust_change.csv, robust_gap_af.csv and robust_variants.csv (with the six stored variant policies) and
every row of rewiring.csv, and every value must equal the stored one (numbers to the last bit after a CSV round
trip, text exactly). The SHA-256 of every stored file is the same before and after the run.

Outputs (new files in RUN/eval/summary/; the stored files are read only):
- r2p_robust_change.csv: Trust-gated PPO against its own unperturbed episodes under the eight perturbations, both
  views (columns of robust_change.csv).
- r2p_robust_gap_af.csv: Trust-gated PPO's gap to all-free without and with each perturbation; pure PPO's and
  Trust-gated PPO's gaps under the four model variants (columns of robust_gap_af.csv).
- r2p_robust_variants.csv: every variant and view, all eight policies that ran (Guided PPO, pure PPO,
  Trust-gated PPO, all-free, all-paid, composite score, H = 10 heuristic with the base mean field, the matching
  heuristic), columns of robust_variants.csv; rank_variant_with_matching is the rank among the eight,
  rank_variant among the seven without the matching heuristic, rank_base among the seven base-model policies.
- r2p_robust_rewiring.csv: Trust-gated PPO at f = 1, degree-preserving and random, both views (columns of
  rewiring.csv, with margin_class from encoder_tests).
- r2p_robust.json: metadata and the checks.
"""

import hashlib
import io
import json
import time
from pathlib import Path

import pandas as pd

from revision1 import robustness as rb
from revision1.encoder_tests import ARMS as ENC_ARMS, REWIRING, TYPES, episode_costs, summary
from revision1.settings import SETS_DIR, atomic_write_text
from rl.evaluation import ProblemSet

TGI30 = [f"TGI30_s{i}" for i in range(1, 11)]
rb.SEEDS["TGI30"] = TGI30  # in memory only: the robustness helpers read a learner's agents from this dict
SPECS = rb.INFO + rb.DSPEC
VARIANT8 = ["G", "P", "TGI30", "all_free", "all_paid", "composite_score", "network_heuristic"]  # + matching
OUT = rb.OUT
STORED = ["robust_change.csv", "robust_gap_af.csv", "robust_variants.csv", "rewiring.csv", "robust.json",
          "encoder.csv", "encoder_tests.json"]


def sha(name):
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def csv_round_trip(rows):
    """The rows as robustness.py stores them, read back with the parser of the stored files."""
    return pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)), float_precision="round_trip")


def reproduce(name, rows, keys):
    """Compare recomputed rows with a stored file: same rows and columns, every value equal."""
    old = pd.read_csv(OUT / name, float_precision="round_trip").set_index(keys).sort_index()
    new = csv_round_trip(rows).set_index(keys).sort_index()
    if list(old.columns) != list(new.columns) or not old.index.equals(new.index):
        raise SystemExit(f"{name}: rows or columns differ from the stored file")
    dev, text_diff = 0.0, []
    for col in old.columns:
        a, b = old[col], new[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and a.dtype != bool:
            both_nan = a.isna() & b.isna()
            d = (a - b).abs()[~both_nan]
            dev = max(dev, float(d.max()) if len(d) else 0.0)
            if d.isna().any():
                text_diff.append(col)
        elif not (a.astype(str) == b.astype(str)).all():
            text_diff.append(col)
    out = dict(file=name, rows=len(new), columns=len(new.columns), max_abs_deviation=dev, text_columns_differ=text_diff,
               passed=dev == 0.0 and not text_diff)
    if not out["passed"]:
        raise SystemExit(f"reproduction check failed: {out}")
    return out


def variant_rows(var, base, vdf, policies):
    """robustness.variant_rows with the policy list as an argument (it reads a module constant). With
    robustness.VARIANT_POLICIES it must give the stored rows; with VARIANT8 the ranks are among eight."""
    match = f"network_heuristic_{var}"
    pols = policies + [match]
    rows = []
    for view, col in rb.VIEWS.items():
        m_base = {p: float(rb.matrix(base, rb.labels(p), col).mean()) for p in policies}
        m_var = {p: float(rb.matrix(vdf, rb.labels(p), col).mean()) for p in pols}
        r_base = pd.Series(m_base).rank(method="min")
        r_var5 = pd.Series({p: m_var[p] for p in policies}).rank(method="min")
        r_var6 = pd.Series(m_var).rank(method="min")
        for p in pols:
            bp = p if p != match else "network_heuristic"
            lb, lv = rb.labels(bp), rb.labels(p)
            rows.append(dict(
                variant=var, policy=p, base_policy=bp, view=view, n_seeds=len(lv), mean_base=m_base[bp],
                mean_variant=m_var[p], rank_base=int(r_base[bp]),
                rank_variant=int(r_var5[p]) if p in r_var5 else None, rank_variant_with_matching=int(r_var6[p]),
                share_free_base=float(rb.matrix(base, lb, "free_frac").mean()),
                share_free_variant=float(rb.matrix(vdf, lv, "free_frac").mean()),
                doses_base=float(rb.matrix(base, lb, "doses").mean()),
                doses_variant=float(rb.matrix(vdf, lv, "doses").mean()),
                bt_base=float(rb.matrix(base, lb, "breakthroughs").mean()),
                bt_variant=float(rb.matrix(vdf, lv, "breakthroughs").mean()),
                designations_changed=rb.designations_changed(vdf, lv, base, lb),
                uses_data_seen_before_plan=rb.seen(*[("test", lab) for lab in lb])))
    return rows


def rewiring_rows(df, arm, labs, f, af):
    """encoder_tests.main's rewiring rows of one arm and fraction (both types, both views)."""
    rows = []
    for t, name in TYPES.items():
        pert = [f"{lab}__{t}-{f}" for lab in labs]
        same = episode_costs(df, pert) == episode_costs(df, labs)
        for view, col in rb.VIEWS.items():
            s, d = rb.compare(rb.matrix(df, pert, col), rb.matrix(df, labs, col), paired=True)
            rows.append(dict(arm=arm, rewiring=name, f=float(f), labels=";".join(pert), n_seeds=len(pert), view=view,
                             **summary(s, d, af),
                             share_free_base=float(rb.matrix(df, labs, "free_frac").mean()),
                             share_free_rewired=float(rb.matrix(df, pert, "free_frac").mean()),
                             n_episodes_unchanged=int(same.sum()), n_episodes=int(same.size),
                             uses_data_seen_before_plan=rb.seen(*[("test", lab) for lab in labs])))
    return rows


def run():
    t0 = time.time()
    before = {n: sha(n) for n in STORED}
    c_i = {p.problem_id: float(p.C_illness) for p in ProblemSet.load(SETS_DIR / "bench" / f"{rb.SET}.pkl").problems}
    checks = {}

    # Degraded information and price sensitivity (test block)
    base_pols = ["all_free", "G", "P", "network_heuristic", "all_paid", "threshold_rule_paid",
                 "price_sensitive_free", "composite_score"]
    base = rb.load("test", [lab for p in base_pols + ["TGI30"] for lab in rb.labels(p)], c_i)
    ref = rb.pairing_reference(base)
    af = rb.matrix(base, ["all_free"], "net_cost")[0]
    pert_labels = [lab for spec in SPECS for p in rb.POLICIES[spec] + ["TGI30"] for lab in rb.labels(p, spec)]
    pert = rb.load("test", pert_labels, c_i)
    checks["paired_episodes_test_block"] = rb.check_pairing(base, ref) + rb.check_pairing(pert, ref)

    old_change, old_gap, new_change, new_gap = [], [], [], []
    for view in rb.VIEWS:
        for p in base_pols[1:]:
            old_gap.append(rb.gap_row("none", "unperturbed", p, rb.labels(p), "test", base, base, ["all_free"], "test",
                                      view, af))
        new_gap.append(rb.gap_row("none", "unperturbed", "TGI30", TGI30, "test", base, base, ["all_free"], "test",
                                  view, af))
        for spec in SPECS:
            kind = "information" if spec in rb.INFO else "price sensitivity"
            for p in rb.POLICIES[spec] + ["TGI30"]:
                c = rb.change_row(spec, p, view, base, pert, af)
                g = rb.gap_row(spec, kind, p, rb.labels(p, spec), "test", pert, base, ["all_free"], "test", view, af)
                (new_change if p == "TGI30" else old_change).append(c)
                (new_gap if p == "TGI30" else old_gap).append(g)

    # Model variants
    old_var, new_var, old_vgap = [], [], []
    for var in rb.VARIANTS:
        block = f"test__{var}"
        match = f"network_heuristic_{var}"
        vdf = rb.load(block, [lab for p in VARIANT8 + [match] for lab in rb.labels(p)], c_i)
        checks[f"paired_episodes_{block}"] = rb.check_pairing(vdf, ref)
        af_v = rb.matrix(vdf, ["all_free"], "net_cost")[0]
        for view in rb.VIEWS:
            for p in [q for q in rb.VARIANT_POLICIES if q != "all_free"] + [match]:
                old_vgap.append(rb.gap_row(var, "model variant", p, rb.labels(p), block, vdf, vdf, ["all_free"], block,
                                           view, af_v))
            for p in ("P", "TGI30"):
                new_gap.append(rb.gap_row(var, "model variant", p, rb.labels(p), block, vdf, vdf, ["all_free"], block,
                                          view, af_v))
        old_var += variant_rows(var, base, vdf, rb.VARIANT_POLICIES)
        new_var += variant_rows(var, base, vdf, VARIANT8)

    # Rewiring of the observed edges (encoder_tests: every stored row; Trust-gated PPO at f = 1)
    rew_arms = sorted({a for a, _ in REWIRING})
    rew_labels = [f"{lab}__{t}-{f}" for a, f in REWIRING for t in TYPES for lab in ENC_ARMS[a]]
    rew_labels += [f"{lab}__{t}-1.0" for t in TYPES for lab in TGI30]
    rdf = rb.load("test", sorted({lab for a in rew_arms for lab in ENC_ARMS[a]} | {"all_free"} | set(TGI30))
                  + rew_labels, c_i)
    checks["paired_episodes_rewiring"] = rb.check_pairing(rdf, rb.pairing_reference(rdf))
    af_r = rb.matrix(rdf, ["all_free"], "net_cost")[0]
    old_rew = [r for a, f in REWIRING for r in rewiring_rows(rdf, a, ENC_ARMS[a], f, af_r)]
    new_rew = rewiring_rows(rdf, "TGI30", TGI30, "1.0", af_r)

    checks["reproduction"] = [
        reproduce("robust_change.csv", old_change, ["condition", "policy", "view"]),
        reproduce("robust_gap_af.csv", old_gap + old_vgap, ["condition", "policy", "view"]),
        reproduce("robust_variants.csv", old_var, ["variant", "policy", "view"]),
        reproduce("rewiring.csv", old_rew, ["arm", "rewiring", "f", "view"])]
    stored_var = pd.read_csv(OUT / "robust_variants.csv", float_precision="round_trip").set_index(
        ["variant", "policy", "view"])
    v8 = csv_round_trip(new_var).set_index(["variant", "policy", "view"])
    same_cols = [c for c in stored_var.columns if not c.startswith("rank")]
    common = v8.loc[stored_var.index, same_cols]
    checks["variants_eight_vs_stored_non_rank_columns_equal"] = bool(
        ((common.select_dtypes("number") - stored_var[same_cols].select_dtypes("number")).abs().max().max() == 0))
    if not checks["variants_eight_vs_stored_non_rank_columns_equal"]:
        raise SystemExit("the eight-policy variant rows differ from the stored rows outside the ranks")
    checks["breakthroughs_nonnegative"] = bool(min(base["breakthroughs"].min(), pert["breakthroughs"].min()) >= 0)

    files = {"r2p_robust_change.csv": new_change, "r2p_robust_gap_af.csv": new_gap,
             "r2p_robust_variants.csv": new_var, "r2p_robust_rewiring.csv": new_rew}
    for name, rows in files.items():
        if not atomic_write_text(OUT / name, pd.DataFrame(rows).to_csv(index=False)):
            raise SystemExit(f"could not write {name}")
    after = {n: sha(n) for n in STORED}
    checks["stored_files_unchanged"] = dict(passed=before == after, sha256=after)
    if before != after:
        raise SystemExit("a stored file changed during the run")
    meta = dict(
        script="code/revision1/r2p_robust.py",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helpers=dict(robustness=rb.script_hash(), encoder_tests=hashlib.sha256(
            (rb.CODE_DIR / "revision1" / "encoder_tests.py").read_bytes()).hexdigest()),
        set=rb.SET, episodes=rb.EPISODES, n_boot=rb.N_BOOT, views=rb.VIEWS,
        agents=dict(G=rb.SEEDS["G"], P=rb.SEEDS["P"], TGI30=TGI30),
        variant_policies=VARIANT8 + ["network_heuristic_<variant>"],
        not_run=["Trust-gated PPO rewired at f = 0.1, 0.25 and 0.5",
                 "combined misreport and delay"],
        outputs=sorted(files), checks=checks)
    if not atomic_write_text(OUT / "r2p_robust.json", json.dumps(meta, indent=1)):
        raise SystemExit("could not write r2p_robust.json")
    print(json.dumps(checks, indent=1))
    print(f"{len(new_change)} change rows, {len(new_gap)} gap rows, {len(new_var)} variant rows, {len(new_rew)} "
          f"rewiring rows; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    run()
