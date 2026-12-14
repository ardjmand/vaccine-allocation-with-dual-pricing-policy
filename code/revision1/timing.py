"""
Timing and memory measurements (Table 5 and Section 7.2, the supplementary
time-and-memory table).

    python -B -m revision1.timing                 # full plan; refuses while the job launcher, one of
                                                  # its jobs or another timing worker is alive
    python -B -m revision1.timing --units teacher train_guided_gpu   # a subset (names or prefixes)
    python -B -m revision1.timing --summary       # one CSV table from the finished units, printed
    python -B -m revision1.timing --sizes small --force --out <scratch dir>  # smoke test

Units (one JSON file each, written atomically under --out; a rerun skips finished units):
  teacher_H{10,30}_{cpu,gpu}       time per call of the network heuristic as the teacher: the 16
                                   training environments of recipe P (N = 1000, G = 5) are stepped
                                   under a fixed random policy, and the teacher is called once per
                                   environment and step, in the trainer's order (so the group mixing
                                   matrix is rebuilt at every call, as in training)
  policy_{cpu,gpu}_<size>          time per decision of the trained policy (G_s1, checkpoint chosen on V):
                                   the evaluation path (actor and value network) and the actor alone
  heuristic_H{10,30}_cpu_<size>    time per decision of the network heuristic
  heuristic_H10_gpu_N1000          the same on the GPU (the device of the submitted Table 5)
  sim_{cpu,gpu}_<size>             time per decision interval of the simulator (one environment step)
  train_{guided,pure}_{gpu,cpu}    a few PPO updates with recipe P (revision1.jobs) in a scratch folder:
                                   environment steps per second and the shares of the teacher, the
                                   simulator and the PPO update in the wall-clock time
  campaign                         wall-clock per stage of the real campaign and per run from instance
                                   generation to the evaluated checkpoint, from launcher.log (start and
                                   end events) and the job state files
  B7 units (added 2026-12-10, measured on the idle machine after every other job):
  heuristic_{H1_sub10,H2,H5}_cpu_N1000   time per decision of the presets network_heuristic_H1_sub10 (the
                                   myopic rule), network_heuristic_H2 and network_heuristic_H5, measured as
                                   heuristic_H10_cpu_N1000
  label_pairs_cpu                  label pairs of trust-gated guidance: the pool rows of revision1.trust_pool
                                   for 200 pool seeds, with a timer around each part; a label pair is the
                                   all-free and the H=30 episode of one seed (common random numbers)
  train_trust_{gpu,cpu}            as train_guided_*, with the trust-gated recipe of the TGI30 runs (H=30
                                   teacher on trusted episodes, pull weight 0.3 toward all-free elsewhere)
<size> is N300 ... N10000 (Set E, G = 5) or G10, G15, G20 (Set G, N = 1000). Decisions and
simulator steps come from evaluation episodes of the set's first instances.

Every unit runs in a fresh subprocess with one thread (OMP_NUM_THREADS=1, as the launcher's jobs),
pinned to the performance cores, so its peak resident memory (Windows peak working set) is its own;
GPU units also record torch's peak allocated memory. Warm-up repeats are discarded; each unit
reports the median, the quartiles, the 90th percentile, the maximum and the number of repeats, with
the hardware, the library versions and the load (other Python programs, CPU use) when it started
and ended. --sizes small and --force need --out, so that their results never land in EVAL_DIR/timing.
"""

import argparse
import itertools
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.settings import (  # noqa: E402
    CODE_DIR, DEFAULT_LAUNCHER_CONFIG, EVAL_DIR, JOBS_DIR, LAUNCHER_CONFIG, PYTHON, RUNS_ROOT, TRAIN_DIR,
    atomic_write_text,
)

SET_E = [f"set_E_scale_N{n}" for n in (300, 500, 1000, 2000, 5000, 10000)]
SET_G = [f"set_G_K{g}" for g in (10, 15, 20)]
PLANS = {
    # instances: first k instances of a set; warm/rep: warm-up and timed decisions per unit;
    # teacher_*: environment steps (one teacher call per environment); train_*: PPO updates
    "full": dict(sets=SET_E + SET_G, instances=3, warm=5, rep=150,
                 teacher_envs=16, teacher_warm=1, teacher_rep=30,
                 train_warm=1, train_rep=3, train_extra=[]),
    "small": dict(sets=["set_E_scale_N300", "set_G_K10"], instances=1, warm=2, rep=5,
                  teacher_envs=2, teacher_warm=1, teacher_rep=2,
                  train_warm=1, train_rep=1,
                  train_extra=["--num-envs", "2", "--n-steps", "4", "--batch-size", "4", "--n-epochs", "1"]),
}
MOVER_SEED = 0     # the random policy that moves the environments in the teacher and simulator units
TRAIN_SEED = 101   # both training units: the same initial weights and training instances
# B7: trust-gated recipe of the TGI30 runs (revision1.jobs._trust_train arguments; every
# train/checkpoints/ppo_TGI30_s*/trust_config.json records label H30, mode teacher, omega 0.3)
TGI30 = ("H30", "teacher", 0.3)
LABEL_BOOT_SEED = 20261210  # B7: bootstrap of the hours for the whole label pool
# Logical CPUs of the 8 performance cores of the i9-13900K (GetLogicalProcessorInformationEx:
# efficiency class 1, two threads each); 16-31 are the efficiency cores
P_CORES = list(range(16))
MAIN_ARMS = ("G", "P", "GH", "GN", "PN")  # arms with a whole-process row in the campaign unit


class _Stop(Exception):
    """Ends a timed training run after the planned number of PPO updates."""


# ---------------------------------------------------------------- helpers

def size_label(set_name):
    return set_name.split("_")[-1].replace("K", "G")  # set_E_scale_N300 -> N300, set_G_K10 -> G10


def build_plan(sizes):
    cfg = PLANS[sizes]
    units = [dict(name=f"teacher_H{h}_{d}", kind="teacher", device=d, H=h) for d in ("cpu", "gpu") for h in (10, 30)]
    for s in cfg["sets"]:
        lab = size_label(s)
        units += [dict(name=f"policy_{d}_{lab}", kind="policy", device=d, set=s) for d in ("cpu", "gpu")]
        units += [dict(name=f"heuristic_H{h}_cpu_{lab}", kind="heuristic", device="cpu", H=h, set=s) for h in (10, 30)]
        if lab == "N1000":  # the submitted Table 5 timed the heuristic on the GPU (7.5 ms)
            units.append(dict(name="heuristic_H10_gpu_N1000", kind="heuristic", device="gpu", H=10, set=s))
        units += [dict(name=f"sim_{d}_{lab}", kind="sim", device=d, set=s) for d in ("cpu", "gpu")]
    units += [dict(name=f"train_{a}_{d}", kind="train", device=d, arm=a) for d in ("gpu", "cpu") for a in ("guided", "pure")]
    units.append(dict(name="campaign", kind="campaign", device="cpu"))
    # B7 units: the size of Table 5 (N = 1000, G = 5; the first set in the smoke test)
    b7_set = "set_E_scale_N1000" if "set_E_scale_N1000" in cfg["sets"] else cfg["sets"][0]
    for preset, h, tag, what in (("network_heuristic_H1_sub10", 1, "H1_sub10", "H=1, 10 substeps: the myopic rule"),
                                 ("network_heuristic_H2", 2, "H2", "H=2"), ("network_heuristic_H5", 5, "H5", "H=5")):
        units.append(dict(name=f"heuristic_{tag}_cpu_{size_label(b7_set)}", kind="heuristic", device="cpu", H=h,
                          preset=preset, what=what, set=b7_set))
    units.append(dict(name="label_pairs_cpu", kind="label", device="cpu", seeds=200 if sizes == "full" else 3, warm=1))
    units += [dict(name=f"train_trust_{d}", kind="train", device=d, arm="trust") for d in ("gpu", "cpu")]
    if sizes == "small":  # smoke test: the only GPU work is a few forward passes of the policy
        first = f"policy_gpu_{size_label(cfg['sets'][0])}"
        units = [u for u in units if u["device"] != "gpu" or u["name"] == first]
    return units


def clock(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize()
    return time.perf_counter()


def summary_row(quantity, unit, values):
    v = np.asarray(values, dtype=float)
    q25, med, q75, q90 = np.percentile(v, [25, 50, 75, 90])
    return dict(quantity=quantity, unit=unit, median=float(med), q25=float(q25), q75=float(q75), q90=float(q90),
                max=float(v.max()), mean=float(v.mean()), count=int(v.size))  # not "n": it would clash with N


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def launcher_config():
    """The launcher's settings, read only (revision1.launcher.load_config writes the file when it is missing)."""
    cfg = dict(DEFAULT_LAUNCHER_CONFIG)
    if LAUNCHER_CONFIG.exists():
        cfg.update(json.loads(LAUNCHER_CONFIG.read_text(encoding="utf-8")))
    return cfg


def machine_busy():
    """Why the measurements must wait (the job launcher, one of its jobs or another timing worker,
    for example one left by a killed driver, is alive), or None."""
    from revision1.launcher import launcher_alive, process_alive, read_state
    if launcher_alive():
        return "the job launcher is running"
    alive = [d.name for d in JOBS_DIR.iterdir() if d.is_dir()
             and (st := read_state(d.name)).get("status") == "running"
             and process_alive(st.get("pid"), st.get("create_time"))]
    if alive:
        return f"{len(alive)} job(s) still run ({', '.join(alive[:5])})"
    workers = [p.pid for p in psutil.process_iter(["cmdline"])
               if {"revision1.timing", "--worker"} <= set(p.info["cmdline"] or [])]
    return f"a timing worker is alive (pid {', '.join(map(str, workers))})" if workers else None


def load_now():
    """Other Python programs (a venv python.exe and the interpreter it starts count once) and CPU use."""
    me = psutil.Process()
    own = {me.pid} | {p.pid for p in me.parents()} | {p.pid for p in me.children(recursive=True)}
    procs = {p.pid: p.info for p in psutil.process_iter(["name", "ppid", "cmdline"])}

    def is_python(pid):
        return pid in procs and (procs[pid]["name"] or "").lower().startswith("python")

    def venv_child(pid):  # the venv's python.exe starts the real interpreter with the same arguments
        ppid = procs[pid]["ppid"]
        return is_python(ppid) and (procs[pid]["cmdline"] or [])[1:] == (procs[ppid]["cmdline"] or [None])[1:]

    others = [pid for pid in procs if is_python(pid) and pid not in own and not venv_child(pid)]
    return dict(time=datetime.now().isoformat(timespec="seconds"), other_python_programs=len(others),
                cpu_percent=psutil.cpu_percent(interval=1.0))


def machine_info():
    import winreg
    import torch
    import torch_geometric
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as k:
        build, release = (winreg.QueryValueEx(k, v)[0] for v in ("CurrentBuild", "DisplayVersion"))
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
                          f"--id={launcher_config()['gpu_index']}"], capture_output=True, text=True).stdout.strip()
    info = dict(cpu=cpu, cores=psutil.cpu_count(logical=False), threads=psutil.cpu_count(),
                ram_gb=round(psutil.virtual_memory().total / 2**30), cpu_affinity=psutil.Process().cpu_affinity(),
                os=platform.platform(),  # Python 3.10 names Windows 11 "Windows-10"; builds >= 22000 are Windows 11
                windows_build=build, windows_release=release, gpu_name_driver=smi,
                python=platform.python_version(), torch=torch.__version__,
                torch_geometric=torch_geometric.__version__, numpy=np.__version__,
                torch_threads=torch.get_num_threads(), omp_num_threads=os.environ.get("OMP_NUM_THREADS"))
    if torch.cuda.is_available():
        info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return info


def policy_checkpoint():
    """Checkpoint of G_s1 chosen on V (only its path is read from the selection file)."""
    from revision1.settings import run_path
    return run_path(json.loads((EVAL_DIR / "selection" / "ppo_G_s1.json").read_text(encoding="utf-8"))["selected_path"])


def import_load_set():
    """revision1.evaluate_sets sets CUDA_VISIBLE_DEVICES=-1 when imported (its evaluations run on the
    CPU). GPU units initialise CUDA before this import; the variable is restored after it."""
    saved = os.environ["CUDA_VISIBLE_DEVICES"]
    from revision1.evaluate_sets import load_set
    os.environ["CUDA_VISIBLE_DEVICES"] = saved
    return load_set


# ---------------------------------------------------------------- measurements

def measure_teacher(unit, cfg, device, out):
    from rl.policies import MultiStepNetworkHeuristicPolicy, RandomPolicy
    from rl.vec_env import VecEnv
    rss_ready = rss_mb()  # after the imports, before any data
    # The training environments of recipe P (train.py with --num-envs 16 --sequential
    # --decision-interval 100 --max-episode-steps 30); the device follows CUDA_VISIBLE_DEVICES
    venv = VecEnv(num_envs=cfg["teacher_envs"], randomize=True, decision_interval=100, max_episode_steps=30,
                  terminate_on_eradication=False, sequential=True, seed=TRAIN_SEED)
    teacher = MultiStepNetworkHeuristicPolicy(horizon=unit["H"], discount=0.99)  # as PPOTrainer builds it
    mover = RandomPolicy(seed=MOVER_SEED)
    obs = venv.reset()
    calls = []
    for _ in range(cfg["teacher_warm"] + cfg["teacher_rep"]):
        for o, env in zip(obs, venv.envs):
            t0 = clock(device)
            teacher.get_action(o, env)
            calls.append(clock(device) - t0)
        obs = venv.step_and_reset([mover.get_action(o, env) for o, env in zip(obs, venv.envs)])[0]
    ms = np.array(calls[cfg["teacher_warm"] * venv.num_envs:]) * 1e3
    sim = venv.envs[0].sim_env
    return ([summary_row(f"teacher (network heuristic, H={unit['H']}), time per call", "ms", ms)],
            dict(N=int(sim.N), G=int(sim.K), envs=venv.num_envs, env_device=str(sim.device), rss_ready_mb=rss_ready,
                 warm_up_steps=cfg["teacher_warm"], state_policy=f"random, seed {MOVER_SEED}"))


def measure_decisions(unit, cfg, device, out):
    """Policy, heuristic and simulator units: evaluation episodes of the set's first instances
    (episode seeds as in revision1.evaluate_sets), cycling until enough decisions are timed."""
    import torch
    load_set = import_load_set()
    from rl.evaluation import episode_seed_for
    from rl.policies import MultiStepNetworkHeuristicPolicy, RandomPolicy, TrainedPolicy
    rss_ready = rss_mb()  # after the imports, before any data
    problems = load_set(unit["set"]).problems[:cfg["instances"]]
    info = dict(N=int(problems[0].N), G=int(problems[0].K), instances=[p.problem_id for p in problems],
                rss_ready_mb=rss_ready)
    actor = None
    if unit["kind"] == "policy":
        info["checkpoint"] = policy_checkpoint()
        policy = TrainedPolicy.from_checkpoint(info["checkpoint"], device=device, deterministic=True, policy_name="G_s1")
        what = "trained policy (G_s1), evaluation path (actor and value network), time per decision"

        def actor(obs):  # deployment: the actor alone decides (probability > 0.5, as the deterministic forward)
            with torch.no_grad():
                return (policy.model.get_action_probs(obs) > 0.5).cpu().numpy()
    elif unit["kind"] == "heuristic" and "preset" in unit:  # B7 units: the registered preset
        from rl.policies import get_policy
        policy = get_policy(unit["preset"])
        what = f"network heuristic ({unit['what']}), time per decision"
    elif unit["kind"] == "heuristic":
        policy = MultiStepNetworkHeuristicPolicy(horizon=unit["H"])
        what = f"network heuristic (H={unit['H']}), time per decision"
    else:
        policy = RandomPolicy(seed=MOVER_SEED)
        info["state_policy"] = f"random, seed {MOVER_SEED}"
        what = "simulator, time per decision interval"
    n = cfg["warm"] + cfg["rep"]
    episodes = ((prob, ep) for ep in itertools.count() for prob in problems)
    times, edges, n_episodes = [], {}, 0  # times: (decision, actor-only decision, environment step) in s, edges
    while len(times) < n:
        prob, ep = next(episodes)
        n_episodes += 1
        env = prob.create_env(device=device)
        obs, _ = env.reset(seed=episode_seed_for(prob.seed, ep))
        edges[prob.problem_id] = int(env.sim_env.data.edge_index.shape[1])  # directed edges
        policy.reset()
        done = False
        while not done and len(times) < n:
            t0 = clock(device)
            action = policy.get_action(obs, env)
            t1 = clock(device)
            if actor is not None:
                actor(obs)
            t2 = clock(device)
            obs, _, terminated, truncated, _ = env.step(action)
            times.append((t1 - t0, t2 - t1, clock(device) - t2, edges[prob.problem_id]))
            done = terminated or truncated
    timed = np.array(times[cfg["warm"]:])
    decide_ms, actor_ms, step_ms = timed[:, :3].T * 1e3
    info.update(episodes=n_episodes, edges=edges, mean_edges=float(timed[:, 3].mean()), warm_up_decisions=cfg["warm"],
                dt_steps_per_interval=int(problems[0].decision_interval))
    rows = [summary_row(what, "ms", step_ms if unit["kind"] == "sim" else decide_ms)]
    if actor is not None:
        rows.append(summary_row("trained policy (G_s1), actor only (deployment), time per decision", "ms", actor_ms))
    return rows, info


def measure_train(unit, cfg, device, out):
    """Short training runs with recipe P, timed from outside train.py: the teacher's calls, the
    simulator's steps and the PPO updates are wrapped with timers, and the run stops after the
    planned number of updates. One cycle runs from one rollout's start to the next (rollout, PPO
    update, logging and latest.pt); the first cycles are warm-up."""
    import train as train_script
    from rl.policies import MultiStepNetworkHeuristicPolicy
    from rl.ppo_trainer import PPOTrainer
    from rl.vec_env import VecEnv
    from revision1.jobs import _guided, _recipe_p
    rss_ready = rss_mb()  # after the imports, before any data

    run_dir = out / "_train" / unit["name"]
    shutil.rmtree(run_dir.parent, ignore_errors=True)  # never resume an earlier attempt
    args = _recipe_p() + (_guided() if unit["arm"] == "guided" else [])
    if unit["arm"] == "trust":  # B7: the TGI30 recipe instead
        from revision1.jobs import _trust_train
        args = _recipe_p() + _trust_train(*TGI30)
    args[args.index("--output-dir") + 1] = str(run_dir)
    args += cfg["train_extra"] + ["--seed", str(TRAIN_SEED), "--run-name", f"timing_{unit['arm']}"]

    n_cycles = cfg["train_warm"] + cfg["train_rep"]
    starts, cycles, cur = [], [], {}

    def timed(fn, key):
        def wrapper(*a, **kw):
            t0 = clock(device)
            result = fn(*a, **kw)
            cur[key] += clock(device) - t0
            return result
        return wrapper

    def collect(self, observations):
        now = clock(device)
        if starts:  # the previous cycle is complete
            cycles.append(dict(cur, wall=now - starts[-1]))
        if len(cycles) == n_cycles:
            self.close()  # release the TensorBoard file before the folder is removed
            raise _Stop
        starts.append(now)
        cur.update(teacher=0.0, sim=0.0, update=0.0, rollout=0.0, steps=self.config.n_steps * self.num_envs,
                   kl_weight=float(self.kl_coef) if self.use_kl_regularization else 0.0)
        if unit["arm"] == "trust":  # B7: the trust log's no-grad pass and the teacher's calls
            cur.update(trust_log=0.0, calls=0)
        return rollout(self, observations)

    rollout = timed(PPOTrainer._collect_rollouts, "rollout")
    PPOTrainer._collect_rollouts = collect
    PPOTrainer._ppo_update = timed(PPOTrainer._ppo_update, "update")
    VecEnv.step_and_reset = timed(VecEnv.step_and_reset, "sim")
    MultiStepNetworkHeuristicPolicy.get_action = timed(MultiStepNetworkHeuristicPolicy.get_action, "teacher")
    if unit["arm"] == "trust":  # B7: the teacher is called on trusted transitions only; count the calls
        from revision1.trust_train import TrustGate
        TrustGate._greedy_counts = timed(TrustGate._greedy_counts, "trust_log")
        teacher_call = MultiStepNetworkHeuristicPolicy.get_action

        def counted(*a, **kw):
            cur["calls"] += 1
            return teacher_call(*a, **kw)
        MultiStepNetworkHeuristicPolicy.get_action = counted

    sys.argv = ["train.py"] + args
    try:
        train_script.main()
    except _Stop:
        pass
    else:  # train.py catches KeyboardInterrupt and returns: a short result must not be stored as finished
        raise SystemExit("train.py ended before the planned updates (interrupted?); nothing written")
    finally:
        shutil.rmtree(run_dir.parent, ignore_errors=True)

    timed_cycles = cycles[cfg["train_warm"]:]

    def col(key):
        return np.array([c[key] for c in timed_cycles], dtype=float)

    wall, steps = col("wall"), col("steps")
    rows = [summary_row("environment steps per second", "1/s", steps / wall),
            summary_row("wall-clock per PPO update", "s", wall),
            summary_row("simulator share of wall-clock", "%", 100 * col("sim") / wall),
            summary_row("PPO update share of wall-clock", "%", 100 * col("update") / wall)]
    if unit["arm"] == "guided":
        rows += [summary_row("teacher time per environment step", "ms", 1e3 * col("teacher") / steps),
                 summary_row("teacher share of wall-clock", "%", 100 * col("teacher") / wall)]
    if unit["arm"] == "trust":  # B7
        rows += [summary_row("teacher time per environment step", "ms", 1e3 * col("teacher") / steps),
                 summary_row("teacher share of wall-clock", "%", 100 * col("teacher") / wall),
                 summary_row("teacher time per call (trusted transitions)", "ms", 1e3 * col("teacher") / col("calls")),
                 summary_row("teacher calls per environment step (share of trusted transitions)", "%",
                             100 * col("calls") / steps),
                 summary_row("trust-log pass share of wall-clock", "%", 100 * col("trust_log") / wall)]
    return rows, dict(N=1000, G=5, train_args=args, cycles=cycles, warm_up_updates=cfg["train_warm"],
                      rss_ready_mb=rss_ready)


def measure_label(unit, cfg, device, out):
    """B7: label pairs of trust-gated guidance. For each sampled pool seed, the pool row of
    revision1.trust_pool.label_seed is rebuilt with the same calls in the same order (the features at s_0,
    then the all-free, H=10 and H=30 episodes with common random numbers), with a timer around each part.
    A label pair is the all-free and the H=30 episode of one seed. The seeds are every (30,000 / seeds)-th
    pool seed; the first one also runs untimed as the warm-up. The episode results are compared with the
    stored pool (read only), and the hours for the whole pool are 30,000 x the mean time per pair."""
    import pandas as pd
    from rl.policies import AllFreePolicy, MultiStepNetworkHeuristicPolicy
    from revision1.trust_pool import (N_POOL, POOL_FILE, TEACHERS, features_at_s0, label_env, pool_seeds,
                                      run_episode)
    rss_ready = rss_mb()  # after the imports, before any data
    seeds = pool_seeds()[::N_POOL // unit["seeds"]][:unit["seeds"]]
    env = label_env()

    def pool_row(seed):
        t, res = {}, {}
        t0 = clock(device)
        env.reset(seed=seed)
        features_at_s0(env)
        t["features"] = clock(device) - t0
        t0 = clock(device)
        res["AF"] = run_episode(AllFreePolicy(), env, seed)[1]
        t["AF"] = clock(device) - t0
        for T, H in TEACHERS.items():  # a fresh teacher per episode
            t0 = clock(device)
            res[T] = run_episode(MultiStepNetworkHeuristicPolicy(horizon=H, discount=0.99), env, seed)[1]
            t[T] = clock(device) - t0
        return t, res

    for _ in range(unit["warm"]):
        pool_row(seeds[0])
    parts, results = zip(*(pool_row(s) for s in seeds))
    sec = {k: np.array([t[k] for t in parts]) for k in parts[0]}
    pair = sec["AF"] + sec["H30"]
    whole = pair + sec["features"] + sec["H10"]

    cols = [f"{v}_{p}" for p in ("AF", "H10", "H30") for v in ("net", "prov", "episode_length")]
    pool = pd.read_csv(POOL_FILE, usecols=["seed"] + cols, float_precision="round_trip").set_index("seed")
    mine = pd.DataFrame([{f"{v}_{p}": r[p][v] for p in r for v in ("net", "prov", "episode_length")}
                         for r in results], index=list(seeds))[cols]
    diff = (mine - pool.loc[list(seeds), cols]).abs()
    epochs = (mine["episode_length_AF"] + mine["episode_length_H30"]).to_numpy(float)
    pool_epochs = float((pool["episode_length_AF"] + pool["episode_length_H30"]).sum())
    boot = np.random.default_rng(LABEL_BOOT_SEED).integers(0, pair.size, (10_000, pair.size))
    lo, hi = np.percentile(pair[boot].mean(axis=1), [2.5, 97.5]) * N_POOL / 3600

    n_pool = f"{N_POOL:,}"
    rows = [summary_row("label pair (all-free and network heuristic H=30 episodes of one pool seed, common random "
                        "numbers), time per pair", "s", pair),
            dict(quantity=f"{n_pool} label pairs: hours on one thread of the idle machine ({n_pool} x the mean "
                          f"pair time)", unit="h", median=N_POOL * pair.mean() / 3600,
                 mean=N_POOL * pair.mean() / 3600, count=int(pair.size)),
            summary_row("all-free label episode, time per episode", "s", sec["AF"]),
            summary_row("network heuristic (H=30) label episode, time per episode", "s", sec["H30"]),
            summary_row("pool row (features at s_0, all-free, H=10 and H=30 episodes), time per seed", "s", whole)]
    return rows, dict(
        N=int(env.sim_env.N), G=int(env.sim_env.K), rss_ready_mb=rss_ready, warm_up_rows=unit["warm"],
        seed_rule=f"every {N_POOL // unit['seeds']}-th seed of revision1.trust_pool.pool_seeds()", seeds=list(seeds),
        seconds=[dict(seed=s, **{k: float(v) for k, v in t.items()}) for s, t in zip(seeds, parts)],
        hours_all_pairs=dict(mean_based=N_POOL * pair.mean() / 3600, bootstrap_95=[float(lo), float(hi)],
                             median_based=N_POOL * float(np.median(pair)) / 3600,
                             epoch_ratio=pool_epochs * pair.sum() / epochs.sum() / 3600),
        hours_all_pool_rows=N_POOL * whole.mean() / 3600,
        epochs_per_pair=dict(sample_mean=float(epochs.mean()), pool_mean=pool_epochs / len(pool)),
        pool_check=dict(columns=cols, max_abs_diff=float(diff.to_numpy().max()),
                        seeds_identical=int((diff == 0).all(axis=1).sum())))


# The launcher writes "<YYYY-mm-dd HH:MM:SS>  <message>"
LOG_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)  (.*)$")
STARTED = re.compile(r"^started (\S+) on (\w+)")
ENDED = re.compile(r"^(?:done (\S+)$|stopped (\S+) \(|(\S+) exited with|FAILED (\S+) \(|adopted job (\S+) ended)")
INTERRUPTED = re.compile(r"^job (\S+) was interrupted")
STARTUP = re.compile(r"^(?:adopted running job|job \S+ was interrupted|launcher running with)")
EVALUATION = "evaluation (one job: one policy on one set)"
STAGES = [("make_", "instance generation"), ("sel_A_const_", EVALUATION),
          ("sel_", "selection"), ("select_", "selection"), ("choose_", "selection"),
          ("validation_curves", "selection"), ("ev_", EVALUATION), ("gate_", EVALUATION),
          ("rob_", EVALUATION), ("shadow_", EVALUATION), ("dtcheck_", EVALUATION)]


def job_intervals(log_file):
    """{job: [(start, end, device), ...]} from launcher.log. A job interrupted by a launcher restart
    ends at the last line the previous launcher wrote; an interval still open ends now."""
    open_, spans, last = {}, {}, None
    for line in log_file.read_text(encoding="utf-8").splitlines():
        m = LOG_LINE.match(line)
        if not m:
            continue
        ts, msg = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S"), m[2]
        job, end = None, ts
        if (s := STARTED.match(msg)):
            open_[s[1]] = (ts, s[2])
        elif (e := ENDED.match(msg)):
            job = next(g for g in e.groups() if g)
        elif (i := INTERRUPTED.match(msg)):
            job, end = i[1], last
        if job in open_:
            start, dev = open_.pop(job)
            spans.setdefault(job, []).append((start, end, dev))
        if not STARTUP.match(msg):
            last = ts
    for job, (start, dev) in open_.items():
        spans.setdefault(job, []).append((start, datetime.now(), dev))
    return spans


def is_run(job):
    return (TRAIN_DIR / "checkpoints" / f"ppo_{job}").is_dir()


def arm_of(run):
    return run.rsplit("_s", 1)[0]  # G_s1 -> G


def stage_of(job):
    if is_run(job):
        return "training"
    if job.startswith("val_"):
        return "validation, all checkpoints of one run" if is_run(job[4:]) else "validation, one fixed policy"
    return next((stage for prefix, stage in STAGES if job.startswith(prefix)),
                "other (mean-field validation, exact optimum)")


def measure_campaign(unit, cfg, device, out):
    from revision1.launcher import read_state
    jobs = []
    for job, spans in sorted(job_intervals(RUNS_ROOT / "launcher.log").items()):
        jobs.append(dict(job=job, stage=stage_of(job), status=read_state(job).get("status"),
                         device="+".join(sorted({d for _, _, d in spans})), starts=len(spans),
                         hours=sum((e - s).total_seconds() for s, e, _ in spans) / 3600,
                         first=min(s for s, _, _ in spans).isoformat(), last=max(e for _, e, _ in spans).isoformat()))
    done = {j["job"]: j for j in jobs if j["status"] == "done"}
    rows = []
    for stage in sorted({j["stage"] for j in done.values()} - {"training"}):  # training runs: per arm below
        h = [j["hours"] for j in done.values() if j["stage"] == stage]
        rows.append(dict(summary_row(f"{stage}: wall-clock per job", "h", h), total=float(sum(h))))
    runs = [j for j in done.values() if j["stage"] == "training"]
    for arm, dev in sorted({(arm_of(j["job"]), j["device"]) for j in runs}):
        h = [j["hours"] for j in runs if arm_of(j["job"]) == arm and j["device"] == dev]
        rows.append(dict(summary_row(f"training run, arm {arm}, device {dev}: wall-clock per run", "h", h),
                         total=float(sum(h))))
    # The whole process of one run: instance generation, training, validation of its checkpoints,
    # selection and every evaluation of the selected checkpoint (ev_<set>_<run>); the robustness,
    # shadow and step-size checks are analyses, not part of it
    generation = sum(j["hours"] for j in done.values() if j["stage"] == "instance generation")
    pipelines = []
    for r in runs:
        run = r["job"]
        if arm_of(run) not in MAIN_ARMS or f"val_{run}" not in done or f"sel_{run}" not in done:
            continue
        ev = [j["hours"] for name, j in done.items() if name.startswith("ev_") and name.endswith(f"_{run}")]
        parts = dict(instance_generation=generation, training=r["hours"], validation=done[f"val_{run}"]["hours"],
                     selection=done[f"sel_{run}"]["hours"], evaluation=sum(ev))
        pipelines.append(dict(run=run, arm=arm_of(run), device=r["device"], evaluation_jobs=len(ev), **parts,
                              total=sum(parts.values())))
    for arm, dev in sorted({(p["arm"], p["device"]) for p in pipelines}):
        h = [p["total"] for p in pipelines if p["arm"] == arm and p["device"] == dev]
        rows.append(dict(summary_row(f"whole process of one run (instance generation to evaluated checkpoint), "
                                     f"arm {arm}, device {dev}: job-hours per run", "h", h), total=float(sum(h))))
    first = min(datetime.fromisoformat(j["first"]) for j in jobs)
    last = max(datetime.fromisoformat(j["last"]) for j in jobs)
    rows.append(dict(quantity="campaign, first start to last end", unit="h",
                     median=(last - first).total_seconds() / 3600, count=len(jobs),
                     total=float(sum(j["hours"] for j in jobs))))
    launcher_cfg = launcher_config()
    return rows, dict(first_start=first.isoformat(), last_end=last.isoformat(), pipelines=pipelines, jobs=jobs,
                      not_covered="work outside the launcher (sets built by hand, manual runs)",
                      shared_machine=f"up to {launcher_cfg['max_cpu_jobs']} CPU jobs (one thread each) and "
                                     f"{launcher_cfg['max_gpu_jobs']} GPU jobs ran at the same time")


MEASURE = dict(teacher=measure_teacher, policy=measure_decisions, heuristic=measure_decisions,
               sim=measure_decisions, train=measure_train, campaign=measure_campaign)
MEASURE["label"] = measure_label  # B7


def run_unit(unit, sizes, out):
    """Worker: measure one unit in this (fresh) process and write its JSON file."""
    import torch
    from revision1.power import no_throttle
    no_throttle(os.getpid())  # as the launcher does for its jobs
    psutil.Process().cpu_affinity(P_CORES)  # never an efficiency core (Windows may place one thread there)
    if unit["device"] == "gpu":
        # The CUDA context exists before revision1.evaluate_sets is imported (see import_load_set)
        # and before the memory baselines are taken
        torch.zeros(1, device="cuda")
    device = torch.device("cuda" if unit["device"] == "gpu" else "cpu")
    record = dict(unit=unit, sizes=sizes, machine=machine_info(), load_start=load_now(), rss_start_mb=rss_mb())
    t0 = time.time()
    rows, info = MEASURE[unit["kind"]](unit, PLANS[sizes], device, out)
    record.update(rows=rows, info=info, seconds=time.time() - t0, load_end=load_now(),
                  peak_rss_mb=psutil.Process().memory_info().peak_wset / 2**20)
    if device.type == "cuda":
        record.update(gpu_peak_allocated_mb=torch.cuda.max_memory_allocated() / 2**20,
                      gpu_peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20)
    if not atomic_write_text(out / f"{unit['name']}.json", json.dumps(record, indent=2)):
        raise SystemExit(f"could not write {out / unit['name']}.json")


# ---------------------------------------------------------------- driver and summary

def run_plan(plan, sizes, out, force):
    gpu = str(launcher_config()["gpu_index"])
    t_all = time.time()
    for k, unit in enumerate(plan, 1):
        result = out / f"{unit['name']}.json"
        if result.exists():
            print(f"[{k}/{len(plan)}] {unit['name']}: finished earlier, skipped", flush=True)
            continue
        if not force and (why := machine_busy()):  # checked before every unit of the long plan
            raise SystemExit(f"Not measuring {unit['name']}: {why}. The timings need an idle machine; finished "
                             f"units are kept and a rerun continues (--force with --out only for a smoke test).")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=gpu if unit["device"] == "gpu" else "-1")
        log = out / "logs" / f"{unit['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([PYTHON, "-m", "revision1.timing", "--worker", unit["name"], "--sizes", sizes,
                                 "--out", str(out)], cwd=str(CODE_DIR), env=env, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        if rc != 0 or not result.exists():
            print(f"[{k}/{len(plan)}] {unit['name']}: FAILED (exit {rc}) after {time.time() - t0:.0f} s; see {log}",
                  flush=True)
            continue
        r = json.loads(result.read_text(encoding="utf-8"))
        row = r["rows"][0]
        print(f"[{k}/{len(plan)}] {unit['name']}: {row['quantity']}: median {row['median']:.4g} {row['unit']} "
              f"(n={row['count']}), peak memory {r['peak_rss_mb']:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    print(f"plan finished in {(time.time() - t_all) / 60:.1f} min")


def training_estimates(out):
    """Whole runs of recipe P from the measured rates on the same device. The trainer updates every
    2,048 steps and stops at the first update at or past HORIZON (151,552 steps); the teacher labels
    every step until the first update at or past ANNEAL_END (61,440 steps), where the KL weight
    reaches 0, and the guided run is as fast as pure PPO after that. The run with the H=30 teacher
    (arm GH) swaps the H=10 teacher time for the time per call of teacher_H30 on the same device."""
    from revision1.jobs import ANNEAL_END, HORIZON, _recipe_p
    args = _recipe_p()
    per_update = int(args[args.index("--n-steps") + 1]) * int(args[args.index("--num-envs") + 1])
    total = math.ceil(HORIZON / per_update) * per_update
    taught = math.ceil(ANNEAL_END / per_update) * per_update
    rows = []
    for dev in ("gpu", "cpu"):
        files = [out / f"train_{arm}_{dev}.json" for arm in ("guided", "pure")]
        if not all(f.exists() for f in files):
            continue
        g, p = ({r["quantity"]: r["median"] for r in json.loads(f.read_text(encoding="utf-8"))["rows"]} for f in files)
        rate_g, rate_p = g["environment steps per second"], p["environment steps per second"]
        guided_s = taught / rate_g + (total - taught) / rate_p
        teacher_s = taught * g["teacher time per environment step"] / 1e3
        meta = dict(id=f"train_estimate_{dev}", kind="train_estimate", device=dev, N=1000, G=5)
        rows += [dict(meta, quantity=f"guided run of {total:,} steps (teacher for {taught:,}), estimated wall-clock",
                      unit="h", median=guided_s / 3600),
                 dict(meta, quantity=f"pure PPO run of {total:,} steps, estimated wall-clock", unit="h",
                      median=total / rate_p / 3600),
                 dict(meta, quantity="teacher share of the guided run's wall-clock", unit="%",
                      median=100 * teacher_s / guided_s)]
        h30 = out / f"teacher_H30_{dev}.json"
        if h30.exists():
            t30_s = taught * json.loads(h30.read_text(encoding="utf-8"))["rows"][0]["median"] / 1e3
            gh_s = guided_s - teacher_s + t30_s
            rows += [dict(meta, H=30, quantity=f"guided run with the H=30 teacher (arm GH), estimated wall-clock",
                          unit="h", median=gh_s / 3600),
                     dict(meta, H=30, quantity="H=30 teacher share of that run's wall-clock", unit="%",
                          median=100 * t30_s / gh_s)]
        trust = out / f"train_trust_{dev}.json"
        if trust.exists():  # B7: the trust-gated run keeps its teacher on trusted episodes for the whole run
            rate_t = {r["quantity"]: r["median"] for r in json.loads(trust.read_text(encoding="utf-8"))["rows"]}
            rows.append(dict(meta, H=30, quantity=f"trust-gated run of {total:,} steps (H=30 teacher on trusted "
                                                  f"episodes throughout), estimated wall-clock", unit="h",
                             median=total / rate_t["environment steps per second"] / 3600))
    return rows


def write_summary(out):
    import pandas as pd
    files = sorted(out.glob("*.json"))
    if not files:
        raise SystemExit(f"no finished unit in {out}")
    rows = []
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        u, info = r["unit"], r["info"]
        ready = info.get("rss_ready_mb")  # after the imports, before any data (not in the campaign unit)
        meta = dict(id=u["name"], kind=u["kind"], device=u["device"], H=u.get("H"), N=info.get("N"),
                    G=info.get("G"), mean_edges=info.get("mean_edges"), rss_ready_mb=ready,
                    peak_rss_mb=r["peak_rss_mb"], rss_increment_mb=None if ready is None else r["peak_rss_mb"] - ready,
                    gpu_peak_allocated_mb=r.get("gpu_peak_allocated_mb"),
                    other_python=r["load_start"]["other_python_programs"],
                    cpu_percent=r["load_start"]["cpu_percent"], sizes=r["sizes"])
        rows += [dict(meta, **row) for row in r["rows"]]
    rows += training_estimates(out)
    df = pd.DataFrame(rows)
    df[["H", "N", "G", "count"]] = df[["H", "N", "G", "count"]].astype("Int64")  # blank where not applicable
    path = out / "timing_summary.csv"
    if not atomic_write_text(path, df.to_csv(index=False)):
        raise SystemExit(f"could not write {path}")
    with pd.option_context("display.width", 300, "display.max_rows", None, "display.max_columns", None,
                           "display.max_colwidth", 60, "display.float_format", "{:.4g}".format):
        print(df.drop(columns=["mean", "sizes"]).to_string(index=False))
    print(f"\nwritten {path}")


def main():
    ap = argparse.ArgumentParser(description="Timing and memory measurements (revision 1)")
    ap.add_argument("--units", nargs="+", help="unit names or name prefixes (default: every unit)")
    ap.add_argument("--sizes", choices=list(PLANS), default="full", help="full plan, or small (smoke test)")
    ap.add_argument("--force", action="store_true", help="run although the job launcher or its jobs are alive")
    ap.add_argument("--out", type=Path, help="result folder (default: EVAL_DIR/timing; required with "
                                                 "--sizes small or --force)")
    ap.add_argument("--summary", action="store_true", help="write timing_summary.csv from the finished units")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.out is None and (args.sizes == "small" or args.force):
        raise SystemExit("--sizes small and --force need --out (a scratch folder), so that their results "
                         "never land in EVAL_DIR/timing")
    out = args.out or EVAL_DIR / "timing"
    plan = build_plan(args.sizes)
    if args.worker:
        run_unit(next(u for u in plan if u["name"] == args.worker), args.sizes, out)
        return
    if args.summary:
        write_summary(out)
        return
    if args.units:
        plan = [u for u in plan if any(u["name"].startswith(x) for x in args.units)]
        if not plan:
            raise SystemExit("no unit matches --units")
    run_plan(plan, args.sizes, out, args.force)


if __name__ == "__main__":
    main()
