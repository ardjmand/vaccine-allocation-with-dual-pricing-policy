"""
Run the twelve rule-based panel policies on the second test set (U9, the X_* sets).

    python -B -m revision1.run_u9_rules

Added so that the trust-gated agents are compared with every reported policy on that set. Each job is one (set, policy) pair run by revision1.evaluate_sets with the episode counts of U9, so the
episodes share their seeds with every stored U9 label. evaluate_sets writes one part file per instance and skips
finished instances, so a restart of this script resumes. At most 12 jobs run at once, each on one CPU thread.
Logs and a status file go to RUNS_ROOT/manual/u9_rules/.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.jobs import STATIC_POLICIES, U9_EPISODES  # noqa: E402
from revision1.settings import CODE_DIR, RUNS_ROOT, atomic_write_text  # noqa: E402

DONE_ON_U9 = {"all_free", "all_paid", "network_heuristic"}  # run by the trust jobs (with network_heuristic_H30)
RULES = [p for p in STATIC_POLICIES if p not in DONE_ON_U9]
SIZE = {"X_A": 300, "X_B_stable": 30, "X_B_borderline": 30, "X_B_unstable": 30,
        "X_C": 180, "X_D": 54, "X_E1000": 20, "X_F": 60}  # instances per set
MAX_JOBS = 12
LOG_DIR = RUNS_ROOT / "manual" / "u9_rules"


def main():
    assert len(RULES) == 12, RULES
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1",
               CUDA_VISIBLE_DEVICES="-1")
    # largest jobs first, so that the 3,000-episode X_A jobs set the length
    todo = sorted(((s, p) for p in RULES for s in U9_EPISODES), key=lambda sp: -SIZE[sp[0]] * U9_EPISODES[sp[0]])
    attempts = {sp: 0 for sp in todo}
    running, done, failed = {}, [], []
    while todo or running:
        while todo and len(running) < MAX_JOBS:
            s, p = todo.pop(0)
            attempts[(s, p)] += 1
            cmd = [sys.executable, "-B", "-u", "-m", "revision1.evaluate_sets", "--set", s, "--policy", p,
                   "--episodes", str(U9_EPISODES[s])]
            log = open(LOG_DIR / f"{s}__{p}.log", "a", encoding="utf-8")
            running[(s, p)] = (subprocess.Popen(cmd, cwd=str(CODE_DIR), env=env, stdout=log,
                                                stderr=subprocess.STDOUT), log)
        time.sleep(30)
        for sp, (proc, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[sp]
            if proc.returncode == 0:
                done.append(sp)
            elif attempts[sp] < 3:
                todo.append(sp)
            else:
                failed.append(sp)
        status = [time.strftime("%Y-%m-%d %H:%M:%S"),
                  f"done {len(done)}, running {len(running)}, waiting {len(todo)}, failed {len(failed)} (of 96)"]
        status += [f"running {s} {p}" for s, p in running] + [f"FAILED {s} {p}" for s, p in failed]
        atomic_write_text(LOG_DIR / "status.txt", "\n".join(status) + "\n")
    print("finished" if not failed else f"finished with {len(failed)} failed jobs: {failed}", flush=True)


if __name__ == "__main__":
    main()
