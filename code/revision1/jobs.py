"""
Job queue for the revision-1 experiments.

Every job is idempotent: running it again after it finished exits at once,
and running it after an interruption continues from what is on disk
(train.py --auto-resume; evaluation part files). The launcher re-reads this
file on every poll, so jobs can be added while it runs.

Training recipe "P" is the published guided recipe: 16 environments x 128
steps per update, minibatch 64, 10 optimization epochs, entropy 0.01,
learning rate 1e-3 (constant: the published linear schedule barely moved), 30-epoch training episodes, H=10 teacher with
temperature 1, KL weight 1 -> 0 by step 60,000. Every arm uses this recipe
and changes one thing.
"""

from .settings import PYTHON, RUNS_ROOT, TRAIN_DIR, EVAL_DIR, SETS_DIR, run_path

HORIZON = 150_000          # training steps per run (published checkpoint: 100,352)
ANNEAL_END = 60_000        # step at which the KL weight reaches 0 (as published)
ABLATION_HORIZON = 100_000  # ablation and sensitivity runs (compared at matched steps)


def _recipe_p(total=HORIZON):
    return [
        "--algorithm", "ppo", "--num-envs", "16", "--sequential",
        "--n-steps", "128", "--batch-size", "64", "--n-epochs", "10",
        "--learning-rate", "1e-3", "--lr-schedule", "constant", "--ent-coef", "0.01",
        "--max-episode-steps", "30", "--decision-interval", "100",
        "--checkpoint-freq", "10000", "--eval-freq", "1000000000",
        "--batched-kl-probs", "--graph-batch-size", "32",
        "--save-latest", "--auto-resume",
        "--total-timesteps", str(total), "--output-dir", str(TRAIN_DIR),
    ]


def _guided(anneal_end=ANNEAL_END, total=HORIZON, coef=1.0, temp=1.0, horizon=10):
    return [
        "--kl-regularization", "--kl-coef", str(coef), "--kl-coef-end", "0.0",
        "--kl-schedule", "linear", "--kl-anneal-fraction", f"{anneal_end / total:.6f}",
        "--heuristic-horizon", str(horizon), "--heuristic-temperature", str(temp),
    ]


def _train_job(run, seed, extra, priority, total=HORIZON, note=""):
    cmd = [PYTHON, "train.py"] + _recipe_p(total) + extra + ["--seed", str(seed), "--run-name", run]
    return dict(id=run, kind="train", resource="any", priority=priority, cmd=cmd,
                after=[], total_steps=total, run_name=f"ppo_{run}", note=note)


def _validate_job(run, priority):
    cmd = [PYTHON, "-m", "revision1.validate", "--run", f"ppo_{run}"]
    return dict(id=f"val_{run}", kind="task", resource="cpu", priority=priority, cmd=cmd,
                after=[run, "make_sets"], note=f"validation curve of {run}")


def _select_job(run):
    cmd = [PYTHON, "-m", "revision1.analysis", "select", "--run", f"ppo_{run}"]
    return dict(id=f"sel_{run}", kind="task", resource="cpu", priority=0, cmd=cmd,
                after=[f"val_{run}"], note=f"checkpoint of {run} chosen on V")


def build_jobs():
    jobs = []

    # Problem sets for the revision (validation set V first)
    jobs.append(dict(id="make_sets", kind="task", resource="cpu", priority=0,
                     cmd=[PYTHON, "-m", "revision1.make_sets"], after=[],
                     note="build the validation set V"))

    arms = []
    # Wave 1: the main pair, 5 seeds each
    arms += [(f"G_s{i}", 100 + i, _guided(), 1, HORIZON, "guided agent") for i in range(1, 6)]
    arms += [(f"P_s{i}", 200 + i, [], 1, HORIZON, "pure PPO") for i in range(1, 6)]

    # Ablation and sensitivity runs: 100k steps (measured machine speed, 2026-11-30: about
    # 23 steps/s in total). The KL weight still reaches 0 at 60k, as in the main runs, so
    # every arm has 40k steps of pure RL after the guidance ends; arms are compared with
    # the guided agent at matched step counts.
    H_ABL = ABLATION_HORIZON

    def guided(**kw):
        return _guided(total=H_ABL, **kw)

    # Wave 2: guidance mechanism and encoder
    const_kl = ["--kl-regularization", "--kl-coef", "0.3", "--kl-coef-end", "0.3",
                "--kl-schedule", "constant", "--heuristic-horizon", "10", "--heuristic-temperature", "1.0"]
    bc_teacher = ["--kl-regularization", "--guidance-loss", "cross_entropy", "--imitation-until", "40000",
                  "--imitation-teacher-acts", "--kl-coef", "0.0", "--kl-coef-end", "0.0",
                  "--kl-schedule", "constant", "--heuristic-horizon", "10"]
    dagger = ["--kl-regularization", "--guidance-loss", "cross_entropy", "--imitation-until", "60000",
              "--kl-coef", "0.0", "--kl-coef-end", "0.0", "--kl-schedule", "constant",
              "--heuristic-horizon", "10"]
    shaping = ["--kl-regularization", "--shaping", "--kl-coef", "0.0", "--kl-coef-end", "0.0",
               "--kl-schedule", "constant", "--heuristic-horizon", "10"]
    for i in range(1, 4):
        arms.append((f"KLc_s{i}", 300 + i, const_kl, 2, H_ABL,
                     "constant KL weight 0.3 (the decaying schedule's mean over 100k steps)"))
        arms.append((f"BCT_s{i}", 380 + i, bc_teacher, 2, H_ABL,
                     "behaviour cloning on teacher trajectories for 40k steps, then PPO"))
        arms.append((f"DAG_s{i}", 320 + i, dagger, 2, 60_000, "imitation only (DAgger-style)"))
        arms.append((f"NOISY_s{i}", 330 + i, guided() + ["--teacher-flip-prob", "0.3"], 2, H_ABL,
                     "teacher with 30% label errors"))
        arms.append((f"KICK_s{i}", 390 + i, guided() + ["--guidance-loss", "cross_entropy"], 2, H_ABL,
                     "kickstarting form: cross-entropy to teacher actions, same decaying weight"))
        arms.append((f"SHAPE_s{i}", 395 + i, shaping, 2, H_ABL,
                     "potential-based reward shaping with the teacher's lookahead cost, no KL"))
        arms.append((f"PRIOR_s{i}", 370 + i, guided() + ["--teacher-prior-prob", "0.336"], 2, H_ABL,
                     "no teacher: fixed prior P(free) = 0.336"))
        arms.append((f"MLPDEG_s{i}", 350 + i, guided() + ["--encoder", "mlp_deg"], 2, H_ABL,
                     "no-edge encoder with node degree"))
        arms.append((f"GAT_s{i}", 360 + i, guided() + ["--encoder", "gat"], 2, H_ABL,
                     "graph attention encoder"))
    for i in range(1, 6):
        arms.append((f"MLP_s{i}", 340 + i, guided() + ["--encoder", "mlp"], 2, H_ABL,
                     "no-edge encoder"))

    # Wave 3: sensitivity of the guidance settings, 2 seeds each
    sens = {
        "LAM03": (guided(coef=0.3), "initial KL weight 0.3"),
        "LAM3": (guided(coef=3.0), "initial KL weight 3"),
        "ANN30": (guided(anneal_end=30_000), "KL weight reaches 0 at 30k"),
        "ANN80": (guided(anneal_end=80_000), "KL weight reaches 0 at 80k"),
        "TEMP05": (guided(temp=0.5), "teacher temperature 0.5"),
        "TEMP2": (guided(temp=2.0), "teacher temperature 2"),
    }
    for j, (name, (extra, note)) in enumerate(sens.items()):
        for i in range(1, 3):
            arms.append((f"{name}_s{i}", 400 + 10 * j + i, extra, 3, H_ABL, note))

    # Wave 4: pure PPO with other settings, screening
    tuned = {
        "PENT05": (["--ent-coef", "0.05"], "pure PPO, entropy 0.05"),
        "PLR3": (["--learning-rate", "3e-4"], "pure PPO, learning rate 3e-4"),
        "PEP4": (["--n-epochs", "4", "--batch-size", "256"], "pure PPO, 4 epochs, minibatch 256"),
    }
    for j, (name, (extra, note)) in enumerate(tuned.items()):
        arms.append((f"{name}_s1", 500 + j, extra, 2, HORIZON, note))  # priority 2 (guidance tests)

    # Guidance analysis plan: the guided agent with
    # the better teacher chosen on V (GH, listed first), five new seeds of the main pair, the
    # potential-guided agent, the no-teacher control, and two more seeds of the pure-PPO setting
    # chosen on V (PT); all at 150k steps
    ht = teacher_horizon()
    if ht and ht != 10:
        for i in range(1, 6):
            arms.append((f"GH_s{i}", 620 + i, _guided(horizon=ht), 1, HORIZON,
                         f"guided agent, teacher with horizon {ht} (chosen on V)"))
    for i in range(1, 6):
        arms.append((f"GN_s{i}", 105 + i, _guided(), 1, HORIZON, "guided agent, new seed"))
        arms.append((f"PN_s{i}", 205 + i, [], 1, HORIZON, "pure PPO, new seed"))
        arms.append((f"SH150_s{i}", 600 + i, shaping, 1, HORIZON, "potential-guided agent, 150k steps"))
        arms.append((f"PRIOR150_s{i}", 610 + i, _guided() + ["--teacher-prior-prob", "0.336"], 2, HORIZON,
                     "no teacher: fixed prior P(free) = 0.336, 150k steps"))
    best = best_pure_setting(list(tuned))
    if best:
        for i, seed in ((2, 503), (3, 504)):
            arms.append((f"{best}_s{i}", seed, tuned[best][0], 2, HORIZON, f"{tuned[best][1]} (PT seed)"))
    for i in range(1, 4):
        arms.append((f"T21a_s{i}", 700 + i, ["--reward-view", "provision"], 4, HORIZON,
                     "pure PPO trained on the provision-cost reward (T21a)"))
        arms.append((f"PMLP_s{i}", 710 + i, ["--encoder", "mlp"], 4, ABLATION_HORIZON, "pure PPO, no-edge encoder"))

    for run, seed, extra, prio, total, note in arms:
        jobs.append(_train_job(run, seed, extra, prio, total, note))
        if run.startswith(("T21a_", "PMLP_")):  # start after sel_PEP4_s1, which creates the PT seeds,
            jobs[-1]["after"] = ["sel_PEP4_s1"]  # so that the PT seeds (priority 2) take the GPU first
        jobs.append(_validate_job(run, 0))  # validations go first once their run is done (lower = sooner)
        jobs.append(_select_job(run))  # same rule as select_checkpoints, applied per run (2026-12-02)

    # Reference policies on V (the lines in the training-curve figure)
    for name in ["all_free", "all_paid", "network_heuristic", "composite_score"]:
        jobs.append(dict(id=f"val_ref_{name}", kind="task", resource="cpu", priority=0,  # needed to read the curves
                         cmd=[PYTHON, "-m", "revision1.validate", "--policy", name],
                         after=["make_sets"], note=f"{name} on V"))

    # Exact optimum on the 20 small instances
    jobs.append(dict(id="exact_solve", kind="task", resource="cpu", priority=6,
                     cmd=[PYTHON, "-m", "revision1.exact_small", "--build", "--solve"], after=[],
                     note="exact optimal policy, small instances"))

    # Fixed policies on the benchmark sets, paired episodes
    for set_name in BENCH_SETS:
        for name in STATIC_POLICIES:
            prio = 1 if set_name == "set_A_main" and name in DP2_POLICIES else 7
            if set_name in U8_REST and name in ("all_free", "network_heuristic"):
                prio = 2  # guidance tests: needed first
            jobs.append(dict(id=f"ev_{set_name}_{name}", kind="task", resource="cpu", priority=prio,
                             cmd=[PYTHON, "-m", "revision1.evaluate_sets", "--set", set_name, "--policy", name],
                             after=[], note=f"{name} on {set_name}"))

    # Small instances: every fixed policy and the exact optimum in the simulator (100 episodes)
    for name in STATIC_POLICIES + ["exact_optimal"]:
        jobs.append(dict(id=f"ev_small_{name}", kind="task", resource="cpu", priority=8,
                         cmd=[PYTHON, "-m", "revision1.evaluate_sets", "--set", "small_exact",
                              "--policy", name, "--episodes", "100"],
                         after=["exact_solve"], note=f"{name} on the small instances"))

    # The 32 fixed free/paid vectors: on V (to choose one deployable vector) and on
    # selection episodes of Set A (to choose the best vector per instance, the oracle)
    for j in range(32):
        bits = "".join(str((j >> k) & 1) for k in range(5))
        jobs.append(dict(id=f"val_const_{bits}", kind="task", resource="cpu", priority=1,
                         cmd=[PYTHON, "-m", "revision1.validate", "--policy", f"const_{bits}"],
                         after=["make_sets"], note=f"constant vector {bits} on V"))
        jobs.append(dict(id=f"sel_A_const_{bits}", kind="task", resource="cpu", priority=6,
                         cmd=[PYTHON, "-m", "revision1.evaluate_sets", "--set", "set_A_main",
                              "--policy", f"const_{bits}", "--episode-offset", "100", "--episodes", "5"],
                         after=[], note=f"constant vector {bits}, Set A selection episodes"))

    jobs += _extra_jobs([j["id"] for j in jobs if j["kind"] == "train"])
    try:
        jobs += _case_jobs()  # case-study rework, gated by CASE_JOBS (below)
    except Exception as exc:  # a broken case input must not freeze the whole queue
        print(f"case jobs skipped: {exc!r}", flush=True)
    jobs += _trust_jobs()  # trust-gated guidance, gated by TRUST_JOBS (below)
    return jobs


def _ev(job_id, args, priority, after=(), note=""):
    return dict(id=job_id, kind="task", resource="cpu", priority=priority,
                cmd=[PYTHON, "-m", "revision1.evaluate_sets"] + args, after=list(after), note=note)


def _extra_jobs(train_ids):
    """Mean-field validation, extra sets, robustness checks, and (once the checkpoints
    are selected) every evaluation of the trained agents."""
    import json
    jobs = []
    # Mean-field validation: 15 cells
    for topo in ("renyi", "barabasi", "expo"):
        for n in (100, 300, 500, 1000, 2000):
            jobs.append(dict(id=f"mf_{topo}_N{n}", kind="task", resource="cpu", priority=6,
                             cmd=[PYTHON, "-m", "revision1.meanfield_validation", "--cell", topo, str(n)],
                             after=[], note=f"mean-field validation, {topo}, N={n}"))

    # Mean-field error on the benchmark instances, 20 episodes per instance and vector
    for s in ("set_A_main", "set_B_stable", "set_B_borderline", "set_B_unstable"):
        jobs.append(dict(id=f"mf_bench_{s}", kind="task", resource="cpu", priority=3 if s.startswith("set_B") else 7,
                         cmd=[PYTHON, "-m", "revision1.meanfield_validation", "--bench", s, "--episodes", "20"],
                         after=[], note=f"mean-field error per instance, {s}"))

    # Fixed policies on the extra sets (low prevalence, many groups, large N)
    extra_sets = ["set_F_lowprev", "set_G_K10", "set_G_K15", "set_G_K20", "set_E_scale_N5000", "set_E_scale_N10000"]
    extra_pols = ["all_free", "all_paid", "composite_score", "network_heuristic", "threshold_rule_paid"]
    for s in extra_sets:
        # Set F gets every fixed policy of the panel; Sets G and E at N = 5,000/10,000
        # are reported outside the 17-test panel
        for pol in (STATIC_POLICIES if s == "set_F_lowprev" else extra_pols):
            prio = 2 if s in U8_REST and pol in ("all_free", "network_heuristic") else 7
            jobs.append(_ev(f"ev_{s}_{pol}", ["--set", s, "--policy", pol], prio, note=f"{pol} on {s}"))

    # Guidance analysis: the replication set A-prime (built before the tests were fixed, so that
    # its hash is recorded) and, only after they were fixed, the gate episodes and A-prime evaluations
    jobs.append(dict(id="make_aprime", kind="task", resource="cpu", priority=0,
                     cmd=[PYTHON, "-m", "revision1.make_sets", "--aprime"], after=[],
                     note="build the replication set A-prime (300 instances)"))
    ht = teacher_horizon()
    if ht and ht != 10:
        pol = f"network_heuristic_H{ht}"
        for s in BENCH_SETS + ["set_F_lowprev"]:
            jobs.append(_ev(f"ev_{s}_{pol}", ["--set", s, "--policy", pol], 2 if s in U8_REST else 7,
                            note=f"{pol} (the better teacher) on {s}"))
        if GUIDANCE_JOBS:
            jobs.append(_ev(f"ev_{APRIME}_{pol}", ["--set", APRIME, "--policy", pol, "--episodes", "10"], 2,
                            after=["make_aprime"], note=f"{pol} (the better teacher) on A-prime"))
    if GUIDANCE_JOBS:
        for pol in ("all_free", "all_paid", "composite_score", "network_heuristic"):
            jobs.append(_ev(f"ev_{APRIME}_{pol}", ["--set", APRIME, "--policy", pol, "--episodes", "10"], 2,
                            after=["make_aprime"], note=f"{pol} on A-prime"))
        for s in [APRIME] + U8_REST:
            for pol in ("all_free", "network_heuristic"):
                jobs.append(_ev(f"gate_{s}_{pol}", ["--set", s, "--policy", pol, "--episode-offset", "200",
                                                    "--episodes", "10"], 2,
                                after=["make_aprime"] if s == APRIME else [],
                                note=f"{pol} on {s}, gate episodes 200-209"))

    # Robustness of the fixed policies on Set A, 5 paired episodes
    for var in ("sirv", "btv", "cap05", "cap10"):
        for pol in ("all_free", "all_paid", "composite_score", "network_heuristic", "matching_heuristic"):
            jobs.append(_ev(f"rob_{var}_{pol}", ["--set", "set_A_main", "--policy", pol, "--variant", var,
                                                  "--episodes", "5"], 8, note=f"{pol} under model variant {var}"))
    info_specs = ["misreport:0.1", "misreport:0.25", "delay:1", "rewire_deg:1.0", "rewire_rand:1.0"]
    d_specs = ["dbias:0.5", "dbias:0.8", "dbias:1.25", "dbias:1.5", "dnoise:0.5"]
    for spec in info_specs + d_specs:
        for pol in ["network_heuristic"] + (["threshold_rule_paid", "price_sensitive_free", "composite_score"]
                                            if spec in d_specs else []):
            jobs.append(_ev(f"rob_{pol}_{spec.replace(':', '-')}", ["--set", "set_A_main", "--policy", pol,
                                                                    "--perturb", spec, "--episodes", "5"], 8,
                            note=f"{pol} under {spec}"))

    # Step-size check (Delta t = 0.002 instead of 0.01, tau kept at 1): first 20 Set A instances
    for pol in ("all_free", "all_paid", "network_heuristic"):
        for dt_args, tag in (([], "dt01"), (["--dt", "0.002"], "dt002")):
            jobs.append(_ev(f"dtcheck_{tag}_{pol}", ["--set", "set_A_main", "--policy", pol, "--instances", "20",
                                                     "--episodes", "10"] + dt_args, 8,
                            note=f"step-size check {tag}, {pol}"))

    # Best constant vectors: choose per instance on selection episodes (oracle) and one
    # vector on V (deployable); then evaluate both on test episodes
    const_ids = [f"sel_A_const_{''.join(str((j >> k) & 1) for k in range(5))}" for j in range(32)]
    const_ids += [f"val_const_{''.join(str((j >> k) & 1) for k in range(5))}" for j in range(32)]
    jobs.append(dict(id="choose_const", kind="task", resource="cpu", priority=6,
                     cmd=[PYTHON, "-m", "revision1.analysis", "oracle"], after=const_ids,
                     note="best constant vector per instance (oracle) and on V (deployable)"))
    if (EVAL_DIR / "oracle_choice.json").exists():
        jobs.append(_ev("ev_set_A_main_oracle_const", ["--set", "set_A_main", "--policy", "oracle_const"], 7,
                        after=["choose_const"], note="per-instance best constant vector, test episodes"))
    dep_file = EVAL_DIR / "deployable_const.json"
    if dep_file.exists():
        bits = json.loads(dep_file.read_text(encoding="utf-8"))["bits"]
        for s in BENCH_SETS + ["set_F_lowprev"] + ([APRIME] if GUIDANCE_JOBS else []):
            jobs.append(_ev(f"ev_{s}_deployable_const", ["--set", s, "--policy", f"const_{bits}",
                                                         "--label", "deployable_const"]
                            + (["--episodes", "10"] if s == APRIME else []), 2 if s == APRIME else 7,
                            after=["choose_const"] + (["make_aprime"] if s == APRIME else []),
                            note=f"deployable constant vector {bits} on {s}"))

    # Checkpoint selection and validation curves, after every validation job
    val_ids = [f"val_{r}" for r in train_ids]
    jobs.append(dict(id="select_checkpoints", kind="task", resource="cpu", priority=5,
                     cmd=[PYTHON, "-m", "revision1.analysis", "select"], after=val_ids,
                     note="pick each run's checkpoint on V (same rule for every run)"))
    jobs.append(dict(id="validation_curves", kind="task", resource="cpu", priority=5,
                     cmd=[PYTHON, "-m", "revision1.analysis", "curves"], after=val_ids,
                     note="validation curves per arm (Fig. 4)"))

    # Trained agents: generated per run once its selection file exists (the launcher re-reads
    # this file). The main pair on Set A and the submitted checkpoints go first.
    published = {"G_published": "../outputs/checkpoints/ppo_20260519_163244/checkpoint_100352.pt",
                 "P_published": "../outputs/checkpoints/ppo_20260521_141528/checkpoint_200064.pt"}
    for label, path in published.items():
        jobs.append(_ev(f"ev_set_A_main_{label}", ["--set", "set_A_main", "--checkpoint", path, "--label", label], 1,
                        note=f"submitted checkpoint ({label}) on Set A, reference row"))
    sel = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((EVAL_DIR / "selection").glob("*.json"))}
    for run, info in sorted(sel.items()):
        label = run[4:] if run.startswith("ppo_") else run
        ck = run_path(info.get("selected_path"))
        if not ck:
            continue
        arm = info.get("arm", "")
        if arm in TRUST_ARMS:  # trust-gated arms: U9 only here (their other runs: revision1.run_tg_parity)
            continue
        if arm in ("G", "P"):
            sets = BENCH_SETS + extra_sets
            for s in sets:
                prio = 0 if s == "set_A_main" else (2 if GUIDANCE_JOBS and s in U8_REST else 7)
                jobs.append(_ev(f"ev_{s}_{label}", ["--set", s, "--checkpoint", ck, "--label", label],
                                prio, note=f"{label} on {s}"))
        elif arm == "T21a":  # the set's default episodes, as the main pair on Set A
            jobs.append(_ev(f"ev_set_A_main_{label}", ["--set", "set_A_main", "--checkpoint", ck, "--label", label],
                            4, note=f"{label} on Set A"))
        elif arm not in NEW + ("PRIOR150",):
            jobs.append(_ev(f"ev_set_A_main_{label}", ["--set", "set_A_main", "--checkpoint", ck, "--label", label,
                                                       "--episodes", "5"], 7, note=f"{label} on Set A"))
        if GUIDANCE_JOBS:
            pt = best_pure_setting(["PENT05", "PLR3", "PEP4"])
            if arm in ("G", "P") + NEW or arm == "PRIOR150" or (pt and arm == pt):
                prio = 2 if arm in ("G", "P") + NEW else 3
                jobs.append(_ev(f"ev_{APRIME}_{label}", ["--set", APRIME, "--checkpoint", ck, "--label", label,
                                                         "--episodes", "10"], prio, after=["make_aprime"],
                                note=f"{label} on A-prime"))
                if arm not in ("G", "P"):
                    for s in U8_REST:
                        jobs.append(_ev(f"ev_{s}_{label}", ["--set", s, "--checkpoint", ck, "--label", label],
                                        prio, note=f"{label} on {s}"))
            if arm in NEW:
                jobs.append(_ev(f"ev_set_A_main_{label}", ["--set", "set_A_main", "--checkpoint", ck, "--label",
                                                           label, "--episodes", "10"], 8,
                                note=f"{label} on Set A (descriptive)"))
            if arm == "P":
                for spec in info_specs + d_specs:
                    jobs.append(_ev(f"rob_{label}_{spec.replace(':', '-')}",
                                    ["--set", "set_A_main", "--checkpoint", ck, "--label", label, "--perturb", spec,
                                     "--episodes", "5"], 8, note=f"{label} under {spec}"))
        if arm in ("G", "P"):
            jobs.append(_ev(f"ev_small_{label}", ["--set", "small_exact", "--checkpoint", ck, "--label", label,
                                                  "--episodes", "100"], 7, note=f"{label} on the small instances"))
        if arm == "G":
            for s in ("set_A_main", "set_B_stable", "set_B_borderline", "set_B_unstable"):
                jobs.append(_ev(f"shadow_{s}_{label}", ["--set", s, "--checkpoint", ck, "--label", label,
                                                        "--shadow", "network_heuristic", "--episodes", "5"], 8,
                                note=f"{label} with the teacher's choice recorded, {s}"))
            if label == "G_s1":
                for dt_args, tag in (([], "dt01"), (["--dt", "0.002"], "dt002")):
                    jobs.append(_ev(f"dtcheck_{tag}_{label}", ["--set", "set_A_main", "--checkpoint", ck, "--label",
                                                              label, "--instances", "20", "--episodes", "10"]
                                    + dt_args, 8, note=f"step-size check {tag}, {label}"))
            for var in ("sirv", "btv", "cap05", "cap10"):
                jobs.append(_ev(f"rob_{var}_{label}", ["--set", "set_A_main", "--checkpoint", ck, "--label", label,
                                                        "--variant", var, "--episodes", "5"], 8,
                                note=f"{label} under model variant {var}"))
            for spec in info_specs + d_specs + ["rewire_deg:0.1", "rewire_deg:0.25", "rewire_deg:0.5",
                                                "rewire_rand:0.1", "rewire_rand:0.25", "rewire_rand:0.5"]:
                jobs.append(_ev(f"rob_{label}_{spec.replace(':', '-')}",
                                ["--set", "set_A_main", "--checkpoint", ck, "--label", label, "--perturb", spec,
                                 "--episodes", "5"], 8, note=f"{label} under {spec}"))
        if arm in ("GAT", "MLPDEG"):
            for spec in ("rewire_deg:1.0", "rewire_rand:1.0"):
                jobs.append(_ev(f"rob_{label}_{spec.replace(':', '-')}",
                                ["--set", "set_A_main", "--checkpoint", ck, "--label", label, "--perturb", spec,
                                 "--episodes", "5"], 8, note=f"{label} under {spec}"))
    # The five pure-PPO seeds with the H = 10 teacher's choice recorded, on Sets A and B,
    # as the guided seeds above (agreement with the teacher)
    for i in range(1, 6):
        label = f"P_s{i}"
        ck = run_path(sel.get(f"ppo_{label}", {}).get("selected_path"))
        if ck:
            for s in ("set_A_main", "set_B_stable", "set_B_borderline", "set_B_unstable"):
                jobs.append(_ev(f"shadow_{s}_{label}", ["--set", s, "--checkpoint", ck, "--label", label,
                                                        "--shadow", "network_heuristic", "--episodes", "5"], 8,
                                note=f"{label} with the teacher's choice recorded, {s}"))

    # Repeat doses on Set A, episodes 0-4, for the five guided seeds and all-free
    # (revision1.repeat_doses: one part file per instance, resumable); then the summary in eval/summary
    rd = []
    for i in range(1, 6):
        ck = run_path(sel.get(f"ppo_G_s{i}", {}).get("selected_path"))
        if ck:
            rd.append(dict(id=f"repeat_doses_G_s{i}", kind="task", resource="cpu", priority=8,
                           cmd=[PYTHON, "-m", "revision1.repeat_doses", "run", "--checkpoint", ck, "--label", f"G_s{i}"],
                           after=[], note=f"G_s{i}: repeat doses on Set A, episodes 0-4"))
    rd.append(dict(id="repeat_doses_all_free", kind="task", resource="cpu", priority=8,
                   cmd=[PYTHON, "-m", "revision1.repeat_doses", "run", "--policy", "all_free"], after=[],
                   note="all_free: repeat doses on Set A, episodes 0-4"))
    jobs += rd + [dict(id="repeat_doses_summary", kind="task", resource="cpu", priority=8,
                       cmd=[PYTHON, "-m", "revision1.repeat_doses", "summary"], after=[j["id"] for j in rd],
                       note="share of repeat doses on Set A")]

    if GUIDANCE_JOBS:
        matched = {f"G100_s{i}": TRAIN_DIR / "checkpoints" / f"ppo_G_s{i}" / "checkpoint_100352.pt" for i in range(1, 6)}
        matched["P100_s5"] = TRAIN_DIR / "checkpoints" / "ppo_P_s5" / "checkpoint_61440.pt"
        for label, ck in matched.items():
            jobs.append(_ev(f"ev_set_A_main_{label}", ["--set", "set_A_main", "--checkpoint", str(ck), "--label", label,
                                                       "--episodes", "5"], 3,
                            note=f"{label}: checkpoint chosen on V with the 100k cap (matched steps)"))
    return jobs


def best_pure_setting(names):
    """The wave-4 pure-PPO setting with the lowest V cost, once all three are selected (else None)."""
    import json
    names = [n for n in ["PENT05", "PLR3", "PEP4"] if n in names]
    files = [EVAL_DIR / "selection" / f"ppo_{n}_s1.json" for n in names]
    if len(files) < 3 or not all(f.exists() for f in files):
        return None
    costs = [json.loads(f.read_text(encoding="utf-8"))["selected_cost"] for f in files]
    return names[costs.index(min(costs))]  # ties go to the first setting in the fixed order


def teacher_horizon():
    """Horizon of the better teacher HT chosen on V (revision1.choose_teacher), or None."""
    import json
    f = EVAL_DIR / "teacher_choice.json"
    return json.loads(f.read_text(encoding="utf-8"))["horizon"] if f.exists() else None


# Guidance analysis: A-prime, the gate episodes and the
# evaluations of the new arms on the rest of U8.
GUIDANCE_JOBS = True
APRIME = "set_A_prime"
U8_REST = ["set_B_stable", "set_B_borderline", "set_B_unstable", "set_C_threshold_grid", "set_D_topology_grid",
           "set_E_scale_N1000", "set_F_lowprev"]
NEW = ("GN", "PN", "SH150", "GH")

BENCH_SETS = [
    "set_A_main", "set_B_stable", "set_B_borderline", "set_B_unstable", "set_C_threshold_grid",
    "set_D_topology_grid", "set_E_scale_N300", "set_E_scale_N500", "set_E_scale_N1000", "set_E_scale_N2000",
]

# Fixed policies on Set A that the narrative decision needs first
DP2_POLICIES = ["all_free", "all_paid", "network_heuristic", "composite_score"]

# H=1 is not listed: it is identical to all_paid (shown analytically and checked
# numerically); H=20 stays excluded.
STATIC_POLICIES = [
    "all_free", "all_paid", "random", "half_free", "high_risk_free", "price_sensitive_free",
    "largest_groups_free", "most_infected_free", "composite_score",
    "network_heuristic", "network_heuristic_H1_sub10", "network_heuristic_H2", "network_heuristic_H5",
    "threshold_rule_paid", "threshold_rule_free",
]


# Case-study rework. Off until the dry runs of
# Section 5.5 pass; then set CASE_JOBS = True (and start the launcher again if it has exited).
CASE_JOBS = True
CASE_GH_JOBS = False   # optional rows GH_s1-5
CASE_TGI30_JOBS = True  # T13: trust-gated agents (H = 30 teacher), pre-committed in the analysis plan, 12.6


def _case_jobs():
    """Coverage runs of the eta grid and the fit (priority 3); once the fit has written calibration.json,
    the selection, test (block-major), sensitivity and report jobs (priority 7). Downstream jobs are
    created only when their input file exists, and every `after` id must exist in this list."""
    if not CASE_JOBS:
        return []
    import importlib
    import json
    from case_study import calibration, data_sources
    from . import case_eval as ce
    for m in (data_sources, calibration, ce):   # the launcher keeps modules loaded: hash the current code
        importlib.reload(m)

    def task(job_id, module, args, priority, after=(), note=""):
        return dict(id=job_id, kind="task", resource="cpu", priority=priority,
                    cmd=[PYTHON, "-m", f"revision1.{module}"] + args, after=list(after), note=note)

    b = ce.base_hash()
    jobs = [task(f"case_{b}_cal_{ce.eta_tag(eta)}", "case_eval", ["calib", "--eta", f"{eta:.4f}", "--base", b], 3,
                 note=f"case study: coverage runs, eta {eta:.4f}") for eta in ce.ETA_GRID_R1]
    grid = ce._sha(json.dumps(ce.ETA_GRID_R1.tolist()))[:4]   # a widened grid (Section 3.3) gets a new fit job
    jobs.append(task(f"case_{b}_fit_{grid}", "case_analysis", ["fit", "--base", b], 3, after=[j["id"] for j in jobs],
                     note="case study: eta fit, fixed graph, coverage checks"))
    calib_file = ce.CASE_DIR / f"base_{b}" / "calibration.json"
    if calib_file.exists():
        h = ce.file_hash(calib_file)
        calib = json.loads(calib_file.read_text(encoding="utf-8"))
        c = ["--calib", h]
        sel = [task(f"case_{h}_sel_{bits}", "case_eval", ["select", "--bits", bits] + c, 7,
                    note=f"case study: vector {bits}, selection episodes") for bits in ce.ALL_BITS]
        choose = f"case_{h}_choose"
        jobs += sel + [task(choose, "case_analysis", ["choose"] + c, 7, after=[j["id"] for j in sel],
                            note="case study: best constant vector per illness accounting")]
        fixed = [ce.REFERENCE] + ce.STATIC + ["network_heuristic_H30"] + (["deployable_const"] if ce.deployable_bits() else [])
        oracle_file = ce.CASE_DIR / h / "oracle.json"
        oracles = [lab for lab, src in ce.oracle_sources(h).items() if src == lab] if oracle_file.exists() else []
        learned = {}
        if (EVAL_DIR / "guidance" / "GF.json").exists():   # D15: no learned-policy cost on disk before the GF gate
            for lab in [f"{arm}_s{i}" for arm in ("G", "P") + (("GH",) if CASE_GH_JOBS else ()) for i in range(1, 6)]:
                f = EVAL_DIR / "selection" / f"ppo_{lab}.json"
                ck = run_path(json.loads(f.read_text(encoding="utf-8")).get("selected_path")) if f.exists() else None
                if ck:
                    learned[lab] = ck
            learned["G_published"] = "../outputs/checkpoints/ppo_20260519_163244/checkpoint_100352.pt"
        thr_blocks = range(ce.N_BLOCKS) if calib["threshold_exists"] else [0]   # identity check on b0 only
        fixed_ids = []
        for k in range(ce.N_BLOCKS):   # block-major: every label's b0 first, so episodes 0-499 complete first
            units = [(lab, ["--policy", lab], []) for lab in fixed]
            units += [(t, ["--policy", t], []) for t in ce.THRESHOLD_RULES if k in thr_blocks]
            units += [(lab, ["--policy", lab], [choose]) for lab in oracles]
            for lab, args, after in units:
                fixed_ids.append(f"case_{h}_ev_{lab}_b{k}")
                jobs.append(task(fixed_ids[-1], "case_eval", ["test", "--block", str(k)] + args + c, 7, after,
                                 note=f"case study: {lab}, test block {k}"))
            for lab, ck in learned.items():
                jobs.append(task(f"case_{h}_ev_{lab}_b{k}", "case_eval",
                                 ["test", "--block", str(k), "--checkpoint", ck, "--label", lab] + c, 7,
                                 note=f"case study: {lab}, test block {k}"))
        sweep_ids = []
        for variant in ce.SWEEP_EPISODES:
            for pol in ce.sweep_policies(variant):
                sweep_ids.append(f"case_{h}_sw_{variant}_{pol}")
                jobs.append(task(sweep_ids[-1], "case_eval", ["sweep", "--variant", variant, "--policy", pol] + c, 7,
                                 note=f"case study: {pol}, sensitivity variant {variant}"))
        if oracle_file.exists():   # the reports wait until the oracle jobs exist, so they are in the after lists
            jobs.append(task(f"case_{h}_report_fixed", "case_analysis", ["report", "--fixed-only"] + c, 7,
                             after=fixed_ids + [choose] + sweep_ids, note="case study: report without the learned rows"))
            if (EVAL_DIR / "guidance" / "GF.json").exists():   # D15: learned rows only after the GF gate
                jobs.append(task(f"case_{h}_report", "case_analysis", ["report"] + c, 7,
                                 after=[j["id"] for j in jobs], note="case study: full report"))
        # T13: the ten
        # trust-gated agents with the H = 30 teacher at their V-selected checkpoints, run as the G and P seeds above;
        # then the full report again, which adds their descriptive rows (outside the x38 family) and changes no other row
        if CASE_TGI30_JOBS and oracle_file.exists() and (EVAL_DIR / "guidance" / "GF.json").exists():
            cks = {}
            for i in range(1, 11):
                f = EVAL_DIR / "selection" / f"ppo_TGI30_s{i}.json"
                ck = run_path(json.loads(f.read_text(encoding="utf-8")).get("selected_path")) if f.exists() else None
                if ck:
                    cks[f"TGI30_s{i}"] = ck
            t13 = [task(f"case_{h}_ev_{lab}_b{k}", "case_eval",
                        ["test", "--block", str(k), "--checkpoint", ck, "--label", lab] + c, 7,
                        note=f"case study: {lab}, test block {k} (T13)")
                   for k in range(ce.N_BLOCKS) for lab, ck in cks.items()]   # block-major, as above
            if t13:
                jobs += t13 + [task(f"case_{h}_report_t13", "case_analysis", ["report"] + c, 7,
                                    after=[j["id"] for j in t13],
                                    note="case study: full report with the trust-gated rows (T13)")]
    ids = [j["id"] for j in jobs]
    missing = [a for j in jobs for a in j["after"] if a not in ids]
    assert not missing and len(ids) == len(set(ids)), f"case jobs: unknown after ids {missing} or repeated ids"
    return jobs


# Trust-gated guidance: the label pool, the second test set U9 and the trust-gated runs; every evaluation on U9.
TRUST_JOBS = True
TRUST_ARMS = ("TGI30", "TGI10x")  # no Set A jobs
TRUST_OMEGA = 0.3  # weight of the pull toward free designation, chosen by a short pilot on the validation set V
U9_EPISODES = {"X_A": 10, "X_B_stable": 10, "X_B_borderline": 10, "X_B_unstable": 10,
               "X_C": 5, "X_D": 5, "X_E1000": 5, "X_F": 10}   # test block as U8 (evaluate_sets.EPISODES lacks U9)


def _trust_train(label, mode, omega):
    """Guidance flags of trust-gated guidance (revision1.trust_train): constant weight 1 on the cross-entropy
    to the target of trusted episodes, omega toward all-free on untrusted ones; labels and teacher H10 or H30."""
    return ["--kl-regularization", "--guidance-loss", "cross_entropy", "--kl-coef", "1.0", "--kl-coef-end", "1.0",
            "--kl-schedule", "constant", "--heuristic-horizon", label[1:],
            "--trust-pool", str(RUNS_ROOT / "trust" / "pool" / "pool.csv"), "--trust-label", label,
            "--trust-mode", mode, "--trust-omega", str(omega)]


def _trust_jobs():
    """Label pool (60 chunks, then the assembly), U9 and the trust-gated runs; U9 evaluations of each earlier
    run once its selection file exists, and of each trust-gated run together with its training job (they wait
    for its selection job)."""
    if not TRUST_JOBS:
        return []
    import json

    def task(job_id, args, priority, after=(), note=""):
        return dict(id=job_id, kind="task", resource="cpu", priority=priority,
                    cmd=[PYTHON, "-m"] + args, after=list(after), note=note)

    chunks = [f"trust_pool_c{k:03d}" for k in range(60)]
    jobs = [task("make_u9", ["revision1.make_sets", "--u9"], 0, note="build the fresh test set U9 (704 instances)")]
    jobs += [task(c, ["revision1.trust_pool", "--chunk", str(k)], 0, note=f"trust labels, pool seeds {500 * k}-"
                  f"{500 * k + 499}") for k, c in enumerate(chunks)]
    jobs.append(task("trust_pool_assemble", ["revision1.trust_pool", "--assemble"], 0, chunks + ["make_u9"],
                     note="assemble the trust-label pool (30,000 seeds) and check it against U9"))
    # Trust-gated PPO (H = 30 teacher) and the exploratory agents with the H = 10 teacher (priority 4)
    wave = [(f"TGI30_s{i}", 810 + i, _trust_train("H30", "teacher", TRUST_OMEGA), 1,
             "trust-gated guidance, H = 30 teacher") for i in range(1, 11)]
    wave += [(f"TGI10x_s{i}", 800 + i, _trust_train("H10", "teacher", TRUST_OMEGA), 4,
              "exploratory: trust-gated guidance, H = 10 teacher") for i in range(1, 11)]
    for run, seed, extra, prio, note in wave:
        jobs.append(_train_job(run, seed, extra, prio, HORIZON, note))
        jobs[-1]["after"] = ["trust_pool_assemble"]
        jobs.append(_validate_job(run, 0))
        jobs.append(_select_job(run))

    # U9, after the pool so that the pool gets the machine first
    after = ["make_u9", "trust_pool_assemble"]
    for s, n in U9_EPISODES.items():
        for pol, prio in (("network_heuristic", 2), ("network_heuristic_H30", 3), ("all_free", 3), ("all_paid", 3)):
            jobs.append(_ev(f"u9_{s}_{pol}", ["--set", s, "--policy", pol, "--episodes", str(n)], prio, after,
                            note=f"{pol} on {s}"))
        for pol in ("network_heuristic", "all_free"):
            jobs.append(_ev(f"u9gate_{s}_{pol}", ["--set", s, "--policy", pol, "--episode-offset", "200",
                                                  "--episodes", "10"], 3, after,
                            note=f"{pol} on {s}, gate episodes 200-209"))
    arms = [("P", 5, 2), ("PN", 5, 2), ("TGI30", 10, 2), ("G", 5, 3), ("GN", 5, 3), ("GH", 5, 3), ("PENT05", 3, 3),
            ("TGI10x", 10, 4)]
    # Earlier runs: once their selection file exists. Trust-gated runs: from the start (revision1.eval_selected reads the
    # selection file), so the launcher never finds every job done between a run's selection and its U9 jobs.
    wave_runs = [w[0] for w in wave]
    for arm, n_seeds, prio in arms:
        for i in range(1, n_seeds + 1):
            label = f"{arm}_s{i}"
            if label in wave_runs:
                for s, n in U9_EPISODES.items():
                    jobs.append(task(f"u9_{s}_{label}", ["revision1.eval_selected", "--run", label, "--set", s,
                                                         "--episodes", str(n)], prio, [f"sel_{label}"],
                                     note=f"{label} on {s}"))
                continue
            f = EVAL_DIR / "selection" / f"ppo_{label}.json"
            ck = run_path(json.loads(f.read_text(encoding="utf-8")).get("selected_path")) if f.exists() else None
            if ck:
                for s, n in U9_EPISODES.items():
                    jobs.append(_ev(f"u9_{s}_{label}", ["--set", s, "--checkpoint", ck, "--label", label,
                                                        "--episodes", str(n)], prio, after, note=f"{label} on {s}"))
    return jobs
