"""Paths and shared settings for the revision-1 experiments."""

import os
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = CODE_DIR.parent

# The run root: problem sets, weights, summaries and the outputs of every run (evaluation part files, logs).
# The repository ships it as runs/ next to code/; set VAXREV_RUNS_ROOT to use another folder (an absolute path).
# Each checkpoint stores its log paths: pass --tb-log-dir and --log-file to train.py --resume.
RUNS_ROOT = Path(os.environ.get("VAXREV_RUNS_ROOT", str(PROJECT_DIR / "runs")))

TRAIN_DIR = RUNS_ROOT / "train"          # train.py --output-dir
JOBS_DIR = RUNS_ROOT / "jobs"            # one folder per job: state + logs
EVAL_DIR = RUNS_ROOT / "eval"            # evaluation part files
SETS_DIR = RUNS_ROOT / "problem_sets"    # problem sets built for the revision
LAUNCHER_CONFIG = RUNS_ROOT / "launcher_config.json"

# Human-readable compute status (an optional copy goes to VAXREV_STATUS_MIRROR)
STATUS_MD = RUNS_ROOT / "status.md"
STATUS_MIRROR = Path(os.environ.get("VAXREV_STATUS_MIRROR", str(STATUS_MD)))

PYTHON = sys.executable


def run_path(path):
    """A checkpoint path of a selection file: absolute as revision1.analysis writes it, or relative to RUNS_ROOT
    (the selection files shipped with the code). None stays None."""
    return None if path is None else str(RUNS_ROOT / path)

DEFAULT_LAUNCHER_CONFIG = {
    "max_cpu_jobs": 12,        # concurrent CPU processes (one thread each)
    "max_gpu_jobs": 2,         # concurrent processes on GPU 0
    "gpu_index": 0,            # the GPU that the jobs use
    "gpu_pause_temp_c": 80,    # no new GPU jobs at or above this temperature
    "gpu_stop_temp_c": 86,     # stop the newest GPU job at or above this (it resumes later)
    "paused": False,           # True: start nothing new (running jobs continue)
    "poll_seconds": 30,
    "max_attempts": 4,         # failed starts before a job is marked FAILED
    "retry_seconds": 120,      # wait before restarting a failed job
    "job_priority": "normal",  # "normal" or "below_normal" (below-normal runs on efficiency cores)
}


def atomic_write_text(path: Path, text: str, attempts: int = 10) -> bool:
    """Write text through a temporary file and an atomic rename.

    Returns False (instead of raising) if the target stays locked, so a
    status write never stops a long job.
    """
    import time
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    for i in range(attempts):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError:  # a sync client or editor may hold the file briefly
            time.sleep(0.3 * (i + 1))
    return False
