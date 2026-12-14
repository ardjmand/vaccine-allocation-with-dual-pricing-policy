"""
Run the trust-gated agents (TGI30_s1-s10) wherever Guided PPO and pure PPO ran, and pure PPO under the model
variants, so that the three PPO variants are reported in every experiment.

    python -B -m revision1.run_tg_parity --wait-pid 26456

The jobs mirror jobs.py for arms G and P: the benchmark and extra sets with their default episodes, Set A' (10
episodes), the small instances (100 episodes), the shadow runs on Sets A and B (5 episodes; trust-gated agents
record their own H = 30 teacher's choice), the perturbations of Set A (5 episodes; info_specs + d_specs, rewiring
at f = 1 included) and the four model variants (5 episodes). Each job is revision1.evaluate_sets, which writes one
part file per instance and skips finished instances, so a restart resumes. Checkpoints are the selected_path of
eval/selection/ppo_<label>.json. At most MAX_JOBS jobs run at once, each on
one CPU thread; logs and a status file go to RUNS_ROOT/manual/tg_parity/.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.jobs import APRIME, BENCH_SETS  # noqa: E402
from revision1.settings import CODE_DIR, EVAL_DIR, RUNS_ROOT, atomic_write_text, run_path  # noqa: E402

EXTRA_SETS = ["set_F_lowprev", "set_G_K10", "set_G_K15", "set_G_K20", "set_E_scale_N5000", "set_E_scale_N10000"]
INFO_SPECS = ["misreport:0.1", "misreport:0.25", "delay:1", "rewire_deg:1.0", "rewire_rand:1.0"]   # jobs.py L283
D_SPECS = ["dbias:0.5", "dbias:0.8", "dbias:1.25", "dbias:1.5", "dnoise:0.5"]                     # jobs.py L284
VARIANTS = ["sirv", "btv", "cap05", "cap10"]
SHADOW_SETS = ["set_A_main", "set_B_stable", "set_B_borderline", "set_B_unstable"]
TG = [f"TGI30_s{i}" for i in range(1, 11)]
PURE = [f"P_s{i}" for i in range(1, 6)]
MAX_JOBS = 16
LOG_DIR = RUNS_ROOT / "manual" / "tg_parity"


def checkpoint(label):
    sel = json.loads((EVAL_DIR / "selection" / f"ppo_{label}.json").read_text(encoding="utf-8"))
    path = run_path(sel["selected_path"])
    assert Path(path).exists(), path
    return path


def jobs():
    """(name, evaluate_sets arguments), the largest jobs first."""
    out = []
    for lab in TG:
        ck = ["--checkpoint", checkpoint(lab), "--label", lab]
        out.append((f"{APRIME}__{lab}", ["--set", APRIME, "--episodes", "10"] + ck))
    for lab in TG:
        ck = ["--checkpoint", checkpoint(lab), "--label", lab]
        out.append((f"set_A_main__{lab}", ["--set", "set_A_main"] + ck))
    for lab in TG:
        ck = ["--checkpoint", checkpoint(lab), "--label", lab]
        out += [(f"perturb_{s.replace(':', '-')}__{lab}", ["--set", "set_A_main", "--perturb", s, "--episodes", "5"] + ck)
                for s in INFO_SPECS + D_SPECS]
    for lab in TG + PURE:
        ck = ["--checkpoint", checkpoint(lab), "--label", lab]
        out += [(f"variant_{v}__{lab}", ["--set", "set_A_main", "--variant", v, "--episodes", "5"] + ck)
                for v in VARIANTS]
    for lab in TG:
        ck = ["--checkpoint", checkpoint(lab), "--label", lab]
        out += [(f"shadow_{s}__{lab}", ["--set", s, "--shadow", "network_heuristic_H30", "--episodes", "5"] + ck)
                for s in SHADOW_SETS]
        out += [(f"{s}__{lab}", ["--set", s] + ck) for s in BENCH_SETS + EXTRA_SETS if s != "set_A_main"]
        out.append((f"small_exact__{lab}", ["--set", "small_exact", "--episodes", "100"] + ck))
    names = [n for n, _ in out]
    assert len(names) == len(set(names)) == 380, len(names)
    return out


def _pid_alive(pid):
    res = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, default=None)
    a = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    todo = jobs()
    while a.wait_pid and _pid_alive(a.wait_pid):   # compute etiquette: one heavy job set at a time
        atomic_write_text(LOG_DIR / "status.txt", time.strftime("%Y-%m-%d %H:%M:%S")
                          + f"\nwaiting for process {a.wait_pid} to end; {len(todo)} jobs queued\n")
        time.sleep(60)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="-1")
    tries = {n: 0 for n, _ in todo}
    running, done, failed, total = {}, [], [], len(todo)
    while todo or running:
        while todo and len(running) < MAX_JOBS:
            name, args = todo.pop(0)
            tries[name] += 1
            log = open(LOG_DIR / f"{name}.log", "a", encoding="utf-8")
            cmd = [sys.executable, "-B", "-u", "-m", "revision1.evaluate_sets"] + args
            running[name] = (subprocess.Popen(cmd, cwd=str(CODE_DIR), env=env, stdout=log, stderr=subprocess.STDOUT),
                             log, args)
        time.sleep(30)
        for name, (proc, log, args) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[name]
            if proc.returncode == 0:
                done.append(name)
            elif tries[name] < 3:
                todo.append((name, args))
            else:
                failed.append(name)
        atomic_write_text(LOG_DIR / "status.txt", "\n".join(
            [time.strftime("%Y-%m-%d %H:%M:%S"),
             f"done {len(done)}, running {len(running)}, waiting {len(todo)}, failed {len(failed)} (of {total})"]
            + [f"running {n}" for n in running] + [f"FAILED {n}" for n in failed]) + "\n")
    print("finished" if not failed else f"finished with {len(failed)} failed jobs: {failed}", flush=True)


if __name__ == "__main__":
    main()
