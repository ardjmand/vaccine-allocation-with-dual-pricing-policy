"""
Start the job launcher as an independent background process.

    python -m revision1.start_detached

The launcher keeps running after this window or the editor closes.
After a reboot, run this again; finished work is kept and interrupted jobs resume.
"""

import subprocess
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.settings import CODE_DIR, PYTHON, RUNS_ROOT  # noqa: E402

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def main():
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    out = open(RUNS_ROOT / "launcher_console.log", "a", encoding="utf-8")
    cmd = [PYTHON, "-m", "revision1.launcher"]
    flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        p = subprocess.Popen(cmd, cwd=str(CODE_DIR), stdout=out, stderr=subprocess.STDOUT,
                             creationflags=flags | CREATE_BREAKAWAY_FROM_JOB)
    except OSError:
        p = subprocess.Popen(cmd, cwd=str(CODE_DIR), stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
    time.sleep(8)
    if p.poll() is None:
        print(f"Launcher running (pid {p.pid}). Status: {RUNS_ROOT / 'status.md'}")
    else:
        tail = (RUNS_ROOT / "launcher_console.log").read_text(encoding="utf-8", errors="ignore").splitlines()[-5:]
        print("The launcher did not stay up (another one may be running already). Last lines:")
        print("\n".join(tail))


if __name__ == "__main__":
    main()
