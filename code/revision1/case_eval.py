"""
Case-study driver for revision 1.

    python -m revision1.case_eval calib --eta 0.0105 --base <b>        # coverage runs of the eta grid (3.3)
    python -m revision1.case_eval select --bits 10010 --calib <h>       # selection episodes 10,000-10,099
    python -m revision1.case_eval test --block 0 --policy age_tiered --calib <h>
    python -m revision1.case_eval test --block 0 --checkpoint <file.pt> --label G_s1 --calib <h>
    python -m revision1.case_eval sweep --variant d_x0.5 --policy all_free --calib <h>
    python -m revision1.case_eval dry-run [--checkpoint <file.pt>]     # checks of Section 5.5, nothing kept

<b> hashes every input of the instance except eta, and the simulator code (SIM_FILES). <h> hashes calibration.json, which
`revision1.case_analysis fit` writes once the eta grid is done. jobs.py (_case_jobs) creates
the jobs; the fit, the choice of the best constant vector and the report are in case_analysis.

Common random numbers (Section 4.1): episode e uses the seed episode_seed_for(42, e) for every
policy, so every policy sees the same contact graph (graph seed 42), the same initial state and
the same random numbers. Blocks: test 0-999 (b0-b3, 250 episodes each), sweep 0-499 or 0-199,
selection 10,000-10,099, calibration 20,000-20,049. The random baseline draws from
default_rng([seed, 99]), as in evaluate_sets.

Each row is one episode: the columns of evaluate_sets.episode_row, the recorder's counts by group
(case_study.recorder; <key>_<g> for group g), the breakthrough count, the last action, a hash of
the initial state and graph, the instance hash and the code version. Coverage runs also keep the
daily cumulative counts ("|" between days, ";" between groups). One CSV per chunk of 25 episodes
(10 in calibration), written atomically; a restart skips finished chunks. CPU only, one thread.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__":   # the random numbers depend on the device: CPU only (set before torch loads)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread in manual runs too
        os.environ.setdefault(_v, "1")

import numpy as np

_code = str(Path(__file__).resolve().parent.parent)
if _code not in sys.path:   # jobs.py reloads this module every poll of the launcher
    sys.path.insert(0, _code)

from case_study.calibration import ETA_GRID_R1, SIM_VARIANTS_R1, build_calibration_r1  # noqa: E402
from revision1.settings import CODE_DIR, EVAL_DIR, atomic_write_text  # noqa: E402

CASE_DIR = EVAL_DIR / "case"
DEPLOYABLE_FILE = EVAL_DIR / "deployable_const.json"
INSTANCE_ID = "flu_2022_23_r1"
PROBLEM = {"seed": 42, "max_steps": 50, "decision_interval": 100, "dt": 0.01}   # instance seed 42; one epoch = one day

BLOCK, N_BLOCKS = 250, 4             # test episodes 0-999 (D7)
CHUNK, CAL_CHUNK = 25, 10
SELECT_FIRST, SELECT_N = 10_000, 100
CAL_FIRST, CAL_N = 20_000, 50
CAL_VECTORS = ("11001", "11111")     # age-tiered rule and all-free (Section 3.3)
REFERENCE, AGE_TIERED_BITS = "age_tiered", "11001"
ALL_BITS = ["".join(str((j >> k) & 1) for k in range(5)) for j in range(32)]   # group 0 first, as in jobs.py
STATIC = ["all_free", "all_paid", "random", "half_free", "high_risk_free", "price_sensitive_free",
          "largest_groups_free", "most_infected_free", "composite_score", "network_heuristic",
          "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5"]   # Section 4.2
THRESHOLD_RULES = {"threshold_rule_paid": "all_paid", "threshold_rule_free": "all_free"}   # identity checks
SWEEP_EPISODES = {"read_tiered": 500, "read_free": 500, **dict.fromkeys(SIM_VARIANTS_R1, 200)}   # Section 4.8
GROUP_KEYS = ("s_to_i", "v_to_i", "ever_infected", "doses_free", "doses_paid", "ever_vaccinated",
              "S_end", "I_end", "V_end", "S_never_vax_end")
CODE_FILES = ["environment.py", "rl/gym_env.py", "rl/policies.py", "rl/evaluation.py", "case_study/case_study_env.py",
              "case_study/case_study_problem.py", "case_study/recorder.py", "revision1/evaluate_sets.py",
              "revision1/case_eval.py"]
# The simulator: an edit to one of these files changes <b>, so new jobs and folders are made (no mixed chunks)
SIM_FILES = ["environment.py", "params.py", "rl/gym_env.py", "case_study/case_study_env.py",
             "case_study/case_study_problem.py", "case_study/recorder.py"]


def sweep_policies(variant):
    """11001 against 11111 in every variant; the two eta-reading variants also run H = 10."""
    return [REFERENCE, "all_free"] + (["network_heuristic"] if variant.startswith("read_") else [])


# ---------------------------------------------------------------- instance and hashes

def _canonical(cal, with_eta=True):
    d = {k: v for k, v in asdict(cal).items()
         if k not in ("label", "eta_mode", "notes") and (with_eta or k != "eta")}
    d["problem"] = PROBLEM
    return json.dumps(d, sort_keys=True, default=lambda o: o.tolist())


def _sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def base_hash():
    """<b>: every input of the main instance except eta, and the simulator code (6 hex digits)."""
    h = hashlib.sha256(_canonical(build_calibration_r1(ETA_GRID_R1[0]), with_eta=False).encode())
    for f in SIM_FILES:
        h.update((CODE_DIR / f).read_bytes())
    return h.hexdigest()[:6]


def instance_hash(cal):
    """Every input of one instance, eta included (kept in each row)."""
    return _sha(_canonical(cal))[:12]


def file_hash(path):
    """<h> when `path` is calibration.json."""
    return _sha(Path(path).read_bytes())[:6]


def eta_tag(eta):
    return f"e{int(round(float(eta) * 1e4)):04d}"


def code_version():
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update((CODE_DIR / f).read_bytes())
    return h.hexdigest()[:8]


def cal_dir(b, eta, bits, root=CASE_DIR):
    return root / f"base_{b}" / "cal" / eta_tag(eta) / f"const_{bits}"


def select_dir(h, bits, root=CASE_DIR):
    return root / h / "select" / f"const_{bits}"


def test_dir(h, label, root=CASE_DIR):
    return root / h / "test" / label


def sweep_dir(h, variant, label, root=CASE_DIR):
    return root / h / "sweep" / variant / label


def chunk_files(first, count, chunk=CHUNK):
    """Names of the chunk files that hold episodes first .. first + count - 1."""
    return [f"ep{s:05d}-{min(s + chunk, first + count) - 1:05d}.csv" for s in range(first, first + count, chunk)]


def load_calibration(h):
    """calibration.json of <h>; refuses when the file or the instance code changed since the fit."""
    path = CASE_DIR / h / "calibration.json"
    if file_hash(path) != h:
        raise SystemExit(f"{path} does not hash to {h}")
    calib = json.loads(path.read_text(encoding="utf-8"))
    if calib["base_hash"] != base_hash():
        raise SystemExit(f"the instance code changed after the fit (base hash {base_hash()}, fitted "
                         f"{calib['base_hash']}); this job is obsolete")
    return calib


def calibration_for(calib, variant=None):
    """Calibration of the main instance (variant None), of an eta-reading variant (read_tiered,
    read_free: only eta changes) or of a key of SIM_VARIANTS_R1 (the main eta)."""
    key = {"read_tiered": "eta_read_tiered", "read_free": "eta_read_free"}.get(variant, "eta")
    return build_calibration_r1(calib[key], variant if variant in SIM_VARIANTS_R1 else None)


def make_problem(cal):
    from case_study.case_study_problem import CaseStudyProblem
    return CaseStudyProblem.from_calibration(cal, INSTANCE_ID, **PROBLEM)


# ---------------------------------------------------------------- policies

def deployable_bits():
    return json.loads(DEPLOYABLE_FILE.read_text(encoding="utf-8"))["bits"] if DEPLOYABLE_FILE.exists() else None


def oracle_sources(h, root=CASE_DIR):
    """{oracle_pop, oracle_age: label whose test rows it uses}. An oracle vector equal to a constant
    vector already in the test (age_tiered, all_free, all_paid, deployable_const) or to the other
    oracle is not run again."""
    oracle = json.loads((root / h / "oracle.json").read_text(encoding="utf-8"))
    known = {AGE_TIERED_BITS: REFERENCE, "11111": "all_free", "00000": "all_paid"}
    dep = deployable_bits()
    if dep:
        known.setdefault(dep, "deployable_const")
    out = {}
    for label in ("oracle_pop", "oracle_age"):
        out[label] = known.setdefault(oracle[label], label)
    return out


def make_policy(name, h=None, checkpoint=None, root=CASE_DIR):
    import torch
    from rl.policies import TrainedPolicy, get_policy
    if checkpoint:
        return TrainedPolicy.from_checkpoint(checkpoint, device=torch.device("cpu"), deterministic=True,
                                             policy_name=name)   # the mode of the action distribution (P14)
    if name == REFERENCE:
        return get_policy(f"const_{AGE_TIERED_BITS}")
    if name == "deployable_const":
        if not deployable_bits():
            raise SystemExit(f"{DEPLOYABLE_FILE} does not exist")
        return get_policy(f"const_{deployable_bits()}")
    if name in ("oracle_pop", "oracle_age"):
        return get_policy("const_" + json.loads((root / h / "oracle.json").read_text(encoding="utf-8"))[name])
    return get_policy(name)


class FirstState:
    """Acts as `policy`; at the first decision of an episode it hashes the node states and the
    edges (the initial state and the graph), so the analysis can check that every policy saw the
    same start in every episode."""

    def __init__(self, policy):
        self.policy, self.name, self.first = policy, policy.name, None

    def reset(self):
        self.policy.reset()
        self.first = None

    def get_action(self, obs, env):
        if self.first is None:
            sim = env.sim_env
            self.first = _sha(sim.data.x[:, :3].numpy().tobytes() + sim.data.edge_index.numpy().tobytes())[:12]
        return self.policy.get_action(obs, env)


# ---------------------------------------------------------------- episodes

def episode_record(e, label, prob, ep, seed, env, rec, first, meta, coverage_run):
    """One row; stops the job if the recorder's counts disagree with the episode's own totals."""
    from revision1.evaluate_sets import episode_row
    inf = sum(rec["s_to_i"]) + sum(rec["v_to_i"])
    if (sum(rec["s_to_i"]) != e.total_infections
            or abs(e.illness_cost - prob.C_illness * inf) > 1e-5 * max(1.0, abs(e.illness_cost))):
        raise SystemExit(f"{label}, episode {ep}: recorder counts disagree with the episode totals")
    row = episode_row(e, label, prob, ep, seed)
    row.update(meta)
    row.update(breakthroughs=env._episode_info["total_breakthroughs"], init_hash=first,
               last_action=row["actions"].split(";")[-1])
    for key in GROUP_KEYS:
        for g, v in enumerate(rec[key]):
            row[f"{key}_{g}"] = v
    if coverage_run:
        for key in ("daily_ever_vaccinated", "daily_infections"):
            row[key] = "|".join(";".join(str(v) for v in day) for day in rec[key])
    return row


def run_episodes(policy, label, prob, cal, episodes, out_dir, chunk, coverage_run=False, variant="main",
                 quiet=False):
    """Run `episodes` (episode indices) in chunks; skip chunk files that exist."""
    import pandas as pd
    import torch
    from case_study.recorder import make_env_r1
    from rl.evaluation import Evaluator, episode_seed_for
    from rl.policies import RandomPolicy
    torch.set_num_threads(1)
    env = make_env_r1(prob, coverage_run=coverage_run)
    ev = Evaluator(None, device=torch.device("cpu"), verbose=False)
    meta = dict(run="coverage" if coverage_run else "cost", variant=variant,
                instance_hash=instance_hash(cal), code_version=code_version())
    watched = FirstState(policy)
    episodes = list(episodes)
    for i in range(0, len(episodes), chunk):
        part = episodes[i:i + chunk]
        out = Path(out_dir) / f"ep{part[0]:05d}-{part[-1]:05d}.csv"
        if out.exists():
            continue
        rows = []
        for ep in part:
            seed = episode_seed_for(prob.seed, ep)
            if isinstance(policy, RandomPolicy):   # reproducible random baseline
                policy.rng = np.random.default_rng([seed, 99])
            e = ev.evaluate_episode(watched, env, seed=seed, store_actions=True)
            rows.append(episode_record(e, label, prob, ep, seed, env, env.sim_env.record(), watched.first, meta,
                                       coverage_run))
        if not atomic_write_text(out, pd.DataFrame(rows).to_csv(index=False)):
            raise SystemExit(f"could not write {out}")
        if not quiet:
            print(f"{label}: episodes {part[0]}-{part[-1]} written", flush=True)


# ---------------------------------------------------------------- modes

def cmd_calib(a):
    b = base_hash()
    if a.base and a.base != b:
        raise SystemExit(f"base hash is {b}, the job expects {a.base}: obsolete job")
    cal = build_calibration_r1(a.eta)
    prob = make_problem(cal)
    for bits in CAL_VECTORS:
        run_episodes(make_policy(f"const_{bits}"), f"const_{bits}", prob, cal, range(CAL_FIRST, CAL_FIRST + CAL_N),
                     cal_dir(b, a.eta, bits), CAL_CHUNK, coverage_run=True)


def cmd_select(a):
    cal = calibration_for(load_calibration(a.calib))
    run_episodes(make_policy(f"const_{a.bits}"), f"const_{a.bits}", make_problem(cal), cal,
                 range(SELECT_FIRST, SELECT_FIRST + SELECT_N), select_dir(a.calib, a.bits), CHUNK)


def cmd_test(a):
    if a.checkpoint and not a.label:
        raise SystemExit("--checkpoint needs --label (checkpoint file names repeat across runs)")
    if a.checkpoint and not (EVAL_DIR / "guidance" / "GF.json").exists():
        raise SystemExit("learned rows are blinded until eval/guidance/GF.json exists (D15)")
    label = a.label or a.policy
    cal = calibration_for(load_calibration(a.calib))
    run_episodes(make_policy(label, a.calib, a.checkpoint), label, make_problem(cal), cal,
                 range(BLOCK * a.block, BLOCK * (a.block + 1)), test_dir(a.calib, label), CHUNK)


def cmd_sweep(a):
    cal = calibration_for(load_calibration(a.calib), a.variant)
    run_episodes(make_policy(a.policy), a.policy, make_problem(cal), cal, range(SWEEP_EPISODES[a.variant]),
                 sweep_dir(a.calib, a.variant, a.policy), CHUNK, variant=a.variant)


def cmd_dry_run(a):
    """Section 5.5 on a few episodes, fixed policies only, in a temporary folder that is deleted at the
    end. Prints pass/fail, episode lengths of fixed policies and times; never a cost. The learned
    policy (--checkpoint) runs one episode with nothing written; only its time per epoch is printed."""
    import pandas as pd
    import torch
    from case_study.recorder import check_instance, check_recorder_identity, make_env_r1
    from rl.evaluation import Evaluator, episode_seed_for
    torch.set_num_threads(1)
    cal = build_calibration_r1(a.eta)
    prob = make_problem(cal)
    tmp = Path(tempfile.mkdtemp(prefix="case_dry_"))
    checks, per_epoch, lengths = {}, {}, {}
    try:
        seeds = [episode_seed_for(prob.seed, 90_000 + k) for k in range(3)]   # outside every result block
        inst = check_instance(prob, seeds)
        checks["exact initial counts, one graph"] = inst["exact_counts_ok"] and inst["distinct_graphs"] == 1
        t_plain = t_rec = 0.0
        ident = True
        for name in ("const_11001", "const_11111"):
            for seed in seeds:
                r = check_recorder_identity(prob, make_policy(name), seed)
                ident &= r["identical"] and r["totals_ok"] and r["illness_identity_ok"]
                t_plain, t_rec = t_plain + r["time_plain"], t_rec + r["time_recorder"]
        checks["recorder against plain environment (2 policies x 3 seeds)"] = ident
        overhead = 100 * (t_rec / t_plain - 1)

        labels = [REFERENCE] + STATIC + ["network_heuristic_H30"] + list(THRESHOLD_RULES)
        rows = {}
        for label in labels:   # the first test episodes (block b0); the illness identity is checked per row
            t0 = time.perf_counter()
            run_episodes(make_policy(label), label, prob, cal, range(a.episodes), tmp / "test" / label, CHUNK,
                         quiet=True)
            rows[label] = pd.concat([pd.read_csv(f, dtype=str) for f in sorted((tmp / "test" / label).glob("ep*.csv"))],
                                    ignore_index=True)
            lengths[label] = rows[label]["episode_length"].astype(int).tolist()
            per_epoch[label] = (time.perf_counter() - t0) / sum(lengths[label])
        checks["illness-cost identity on every row"] = True   # run_episodes stops otherwise
        same = ["total_cost", "actions"] + [c for c in rows["all_paid"] if c.split("_")[-1].isdigit()]
        checks["threshold rules equal all-paid and all-free"] = all(
            rows[t][same].equals(rows[ref][same]) for t, ref in THRESHOLD_RULES.items())
        checks["same initial state and graph for every policy (hash)"] = all(
            rows[label]["init_hash"].tolist() == rows[REFERENCE]["init_hash"].tolist() for label in labels)

        t0 = time.perf_counter()   # coverage run (61 epochs, no stop), as in the calibration jobs
        run_episodes(make_policy("const_11001"), "const_11001", prob, cal, range(CAL_FIRST, CAL_FIRST + 1),
                     tmp / "cal", CAL_CHUNK, coverage_run=True, quiet=True)
        per_epoch["coverage run"] = (time.perf_counter() - t0) / 61

        unit = tmp / "resume"   # resume: delete one finished chunk, run again, compare
        run_episodes(make_policy("all_paid"), "all_paid", prob, cal, range(2), unit, 1, quiet=True)
        before = {f.name: f.read_bytes() for f in unit.glob("*.csv")}
        kept_mtime = (unit / "ep00001-00001.csv").stat().st_mtime_ns
        (unit / "ep00000-00000.csv").unlink()
        run_episodes(make_policy("all_paid"), "all_paid", prob, cal, range(2), unit, 1, quiet=True)
        after = {f.name: f.read_bytes() for f in unit.glob("*.csv")}
        checks["resume after a deleted chunk"] = (before == after and len(after) == 2
                                                  and (unit / "ep00001-00001.csv").stat().st_mtime_ns == kept_mtime)

        if a.checkpoint:   # learned policy: runs, nothing written or printed but its speed
            policy = make_policy("smoke", checkpoint=a.checkpoint)
            env = make_env_r1(prob)
            t0 = time.perf_counter()
            e = Evaluator(None, device=torch.device("cpu"), verbose=False).evaluate_episode(
                policy, env, seed=episode_seed_for(prob.seed, 90_000))
            per_epoch["learned (smoke)"] = (time.perf_counter() - t0) / e.episode_length
            del e
            checks["learned policy runs"] = True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"recorder overhead: {overhead:+.1f}% of the plain episode time")
    print("seconds per epoch (one thread, under the current machine load):")
    for k, v in per_epoch.items():
        extra = f"   episode lengths {lengths[k]}" if k in lengths else ""
        print(f"  {k:<28} {v:.3f}{extra}")
    print_cpu_hours(per_epoch)
    for k, v in checks.items():
        print(f"{'OK    ' if v else 'FAILED'} {k}")
    ok = all(checks.values())
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


def print_cpu_hours(per_epoch):
    """CPU-hours of the full plan from the measured seconds per epoch, at mean episode lengths of 25
    and 50 epochs (Section 6). Learned labels use the smoke time, or H30's when no smoke ran."""
    fixed = [REFERENCE, "all_free", "all_paid", "half_free", "high_risk_free", "price_sensitive_free"]
    learned_s = per_epoch.get("learned (smoke)", per_epoch["network_heuristic_H30"])
    stages = {   # stage: list of (episodes, seconds per epoch); None = mean episode length
        "calibration (coverage runs, 61 epochs)": [(33 * 2 * CAL_N, per_epoch["coverage run"] * 61)],
        "selection (32 x 100)": [(32 * SELECT_N, per_epoch["all_paid"])],
        "test, fixed (15 labels + deployable + 2 oracles, 1,000 each; threshold rules 250 each)":
            [(1000, per_epoch[k]) for k in [REFERENCE] + STATIC + ["network_heuristic_H30"]]
            + [(3000, np.mean([per_epoch[k] for k in fixed]))]
            + [(250, per_epoch[k]) for k in THRESHOLD_RULES],
        "test, learned (11 x 1,000)": [(11 * 1000, learned_s)],
        "sensitivity (2 x 3 x 500 + 9 x 2 x 200)": [(2 * 500, per_epoch[REFERENCE]), (2 * 500, per_epoch["all_free"]),
                                                    (2 * 500, per_epoch["network_heuristic"]),
                                                    (9 * 200, per_epoch[REFERENCE]), (9 * 200, per_epoch["all_free"])],
    }
    print("CPU-hours of the full plan (mean episode length 25 / 50 epochs):")
    tot = np.zeros(2)
    for name, parts in stages.items():
        if name.startswith("calibration"):
            h = np.full(2, sum(n * s for n, s in parts) / 3600)
        else:
            h = np.array([sum(n * L * s for n, s in parts) / 3600 for L in (25, 50)])
        tot += h
        print(f"  {name:<90} {h[0]:6.1f} / {h[1]:6.1f}")
    print(f"  {'total':<90} {tot[0]:6.1f} / {tot[1]:6.1f}")
    print(f"  {'optional GH (5 x 1,000)':<90} {5000 * 25 * learned_s / 3600:6.1f} / {5000 * 50 * learned_s / 3600:6.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("calib", help="coverage runs of one eta of the grid, both vectors")
    p.add_argument("--eta", type=float, required=True)
    p.add_argument("--base", help="base hash the job was created for")
    p = sub.add_parser("select", help="one constant vector on the selection episodes")
    p.add_argument("--bits", required=True, choices=ALL_BITS)
    p.add_argument("--calib", required=True, help="<h>")
    p = sub.add_parser("test", help="one policy on one block of 250 test episodes")
    p.add_argument("--block", type=int, required=True, choices=range(N_BLOCKS))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--policy", help="registered name, const_<bits>, age_tiered, deployable_const, oracle_pop, oracle_age")
    g.add_argument("--checkpoint", help="trained checkpoint (.pt); needs --label")
    p.add_argument("--label")
    p.add_argument("--calib", required=True, help="<h>")
    p = sub.add_parser("sweep", help="one policy in one sensitivity variant (Section 4.8)")
    p.add_argument("--variant", required=True, choices=list(SWEEP_EPISODES))
    p.add_argument("--policy", required=True, choices=[REFERENCE, "all_free", "network_heuristic"])
    p.add_argument("--calib", required=True, help="<h>")
    p = sub.add_parser("dry-run", help="checks of Section 5.5 in a temporary folder")
    p.add_argument("--eta", type=float, default=0.0105, help="eta of the check instance (the closed-form pre-check)")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--checkpoint", help="learned checkpoint for the smoke run (nothing is kept)")
    a = ap.parse_args()
    if a.mode == "sweep" and a.policy == "network_heuristic" and not a.variant.startswith("read_"):
        raise SystemExit("H = 10 runs only in the eta-reading variants")
    {"calib": cmd_calib, "select": cmd_select, "test": cmd_test, "sweep": cmd_sweep, "dry-run": cmd_dry_run}[a.mode](a)


if __name__ == "__main__":
    main()
