"""
Job launcher for the revision-1 experiments.

    python -m revision1.launcher            # run the queue (one instance only)
    python -m revision1.launcher --stop     # stop the launcher and every job it runs
    python -m revision1.launcher --status   # print the status table once

How it survives interruptions
- Every job is idempotent (see jobs.py), so a job that was running when the
  computer stopped is simply started again; training resumes from its newest
  checkpoint and evaluations skip finished part files.
- Job states live on disk (RUNS_ROOT/jobs/<id>/state.json). After a restart the
  launcher adopts jobs that are still running and restarts the others.
- Limits are re-read every poll from RUNS_ROOT/launcher_config.json, so the
  load can be changed while it runs (max_cpu_jobs, max_gpu_jobs, paused).

Load and heat
- CPU jobs run one thread each at normal priority (job_priority in the config).
- Only GPU 0 is used. New GPU jobs wait while its temperature is at or above
  gpu_pause_temp_c; at gpu_stop_temp_c the newest GPU job is stopped (it
  resumes later) and the GPU rests for 10 minutes.
"""

import argparse
import importlib
import json
import os
import msvcrt
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.power import no_throttle  # noqa: E402
from revision1.settings import (  # noqa: E402
    CODE_DIR, JOBS_DIR, LAUNCHER_CONFIG, RUNS_ROOT, STATUS_MD, STATUS_MIRROR, TRAIN_DIR,
    DEFAULT_LAUNCHER_CONFIG, atomic_write_text,
)

LOCK_FILE = RUNS_ROOT / "launcher.lock"      # pid/create time, for display and --stop
LOCK_HANDLE_FILE = RUNS_ROOT / "launcher.lck"  # OS lock held while the launcher lives
_lock_handle = None
STOP_FILE = RUNS_ROOT / "STOP"
LOG_FILE = RUNS_ROOT / "launcher.log"

CREATE_NO_WINDOW = 0x08000000
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
NORMAL_PRIORITY_CLASS = 0x00000020
# Windows 11 sends below-normal work to the slower efficiency cores (measured: 1.2 vs 2.9 steps/s),
# so jobs run at normal priority; the load is limited by max_cpu_jobs instead.
PRIORITY = {"normal": NORMAL_PRIORITY_CLASS, "below_normal": BELOW_NORMAL_PRIORITY_CLASS}


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_config(prev=None):
    """Current limits; an unreadable or briefly missing file keeps the last good values."""
    if not LAUNCHER_CONFIG.exists():
        if prev is not None:
            return prev
        cfg = dict(DEFAULT_LAUNCHER_CONFIG)
        atomic_write_text(LAUNCHER_CONFIG, json.dumps(cfg, indent=2))
        return cfg
    try:
        cfg = dict(DEFAULT_LAUNCHER_CONFIG)
        cfg.update(json.loads(LAUNCHER_CONFIG.read_text(encoding="utf-8")))
        return cfg
    except (json.JSONDecodeError, OSError) as exc:
        log(f"config unreadable ({exc}); keeping the last good values")
        return prev if prev is not None else dict(DEFAULT_LAUNCHER_CONFIG)


def load_jobs():
    name = os.environ.get("VAXREV_JOBS_MODULE", "revision1.jobs")  # override for tests only
    jobs_module = importlib.import_module(name)
    importlib.reload(jobs_module)
    return jobs_module.build_jobs()


# ---------------------------------------------------------------- job state

def state_path(job_id):
    return JOBS_DIR / job_id / "state.json"


def read_state(job_id):
    p = state_path(job_id)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"status": "pending", "attempts": 0}


def write_state(job_id, st):
    atomic_write_text(state_path(job_id), json.dumps(st, indent=2))


def process_alive(pid, create_time):
    try:
        p = psutil.Process(pid)
        return abs(p.create_time() - create_time) < 1.0 and p.is_running()
    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError):
        return False


# ---------------------------------------------------------------- GPU

def gpu_temperature(index):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", f"--id={index}"],
            capture_output=True, text=True, timeout=20, creationflags=CREATE_NO_WINDOW)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


# ---------------------------------------------------------------- progress

def training_progress(run_name):
    """(step, unix time of the log line's file mtime) from the newest JSONL line."""
    log_dir = TRAIN_DIR / "logs" / run_name
    files = sorted(log_dir.glob("training_*.jsonl"), key=lambda p: p.stat().st_mtime) if log_dir.exists() else []
    if not files:
        return None
    f = files[-1]
    try:
        with open(f, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 8192))
            lines = fh.read().decode("utf-8", errors="ignore").strip().splitlines()
        return int(json.loads(lines[-1])["timesteps"])
    except Exception:
        return None


# ---------------------------------------------------------------- launcher

class Launcher:
    def __init__(self):
        self.procs = {}          # job_id -> psutil.Process (or Popen wrapper)
        self.popens = {}         # job_id -> subprocess.Popen (jobs started by this launcher)
        self.rates = {}          # job_id -> list of (time, step)
        self.gpu_rest_until = 0.0
        self.last_temp = None
        self.temp_fail = 0
        self.cfg = None
        self.unthrottled = set()   # pids already opted out of power throttling

    # -- startup: adopt jobs that still run, reset the others
    def adopt(self, jobs):
        for job in jobs:
            st = read_state(job["id"])
            if st.get("status") != "running":
                continue
            if process_alive(st.get("pid"), st.get("create_time")):
                self.procs[job["id"]] = psutil.Process(st["pid"])
                log(f"adopted running job {job['id']} (pid {st['pid']})")
            else:
                st["status"] = "pending"
                write_state(job["id"], st)
                log(f"job {job['id']} was interrupted; it will restart")

    def unthrottle(self):
        """Opt every job process (and its children: the venv python.exe starts the
        real interpreter as a child) out of Windows power throttling, once."""
        for proc in list(self.procs.values()):
            try:
                family = [proc] + proc.children(recursive=True)
            except psutil.Error:
                continue
            for q in family:
                if q.pid not in self.unthrottled and no_throttle(q.pid):
                    self.unthrottled.add(q.pid)

    def running(self, device=None):
        ids = list(self.procs)
        if device is None:
            return ids
        return [j for j in ids if read_state(j).get("device") == device]

    def start(self, job, device, cfg):
        st = read_state(job["id"])
        attempt = st.get("attempts", 0) + 1
        job_dir = JOBS_DIR / job["id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        env["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu_index"]) if device == "gpu" else "-1"
        logf = open(job_dir / "log.txt", "a", encoding="utf-8")
        logf.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} start (run {attempt}) on {device}\n"
                   f"{' '.join(job['cmd'])}\n")
        logf.flush()
        p = subprocess.Popen(job["cmd"], cwd=str(CODE_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT,
                             creationflags=CREATE_NO_WINDOW | PRIORITY[cfg.get("job_priority", "normal")])
        logf.close()
        ps = psutil.Process(p.pid)
        st.update(status="running", pid=p.pid, create_time=ps.create_time(), device=device,
                  started=datetime.now().isoformat(timespec="seconds"), runs=st.get("runs", 0) + 1)
        if job["kind"] == "train":
            st["start_step"] = training_progress(job["run_name"])
        st.setdefault("devices", [])
        if not st["devices"] or st["devices"][-1] != device:
            st["devices"].append(device)
        write_state(job["id"], st)
        self.procs[job["id"]] = ps
        self.popens[job["id"]] = p
        log(f"started {job['id']} on {device} (pid {p.pid})")

    def stop(self, job_id, reason):
        proc = self.procs.pop(job_id, None)
        self.popens.pop(job_id, None)
        if proc is not None:
            kill_tree(proc)
        st = read_state(job_id)
        st["status"] = "pending"
        write_state(job_id, st)
        log(f"stopped {job_id} ({reason}); it will resume later")

    def reap(self, cfg, jobs_by_id):
        for job_id in list(self.procs):
            proc = self.procs[job_id]
            popen = self.popens.get(job_id)
            if popen is not None:
                rc = popen.poll()
                if rc is None:
                    continue
            else:
                try:
                    if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                        continue
                except psutil.NoSuchProcess:
                    pass
                rc = None  # adopted job: exit code unknown
            self.procs.pop(job_id)
            self.popens.pop(job_id, None)
            st = read_state(job_id)
            st["finished"] = datetime.now().isoformat(timespec="seconds")
            st["last_exit"] = rc
            if rc == 0:
                st["status"] = "done"
                log(f"done {job_id}")
            elif rc is None:
                st["status"] = "pending"  # re-run once; idempotent jobs exit at once if finished
                log(f"adopted job {job_id} ended; re-checking it")
            else:
                job = jobs_by_id.get(job_id)
                progressed = False
                if job is not None and job["kind"] == "train":
                    now_step = training_progress(job["run_name"])
                    start_step = st.get("start_step")
                    progressed = now_step is not None and now_step > (start_step if start_step is not None else -1)
                # A crash after real progress does not count towards the failure limit
                st["attempts"] = 1 if progressed else st.get("attempts", 0) + 1
                if st["attempts"] >= cfg["max_attempts"]:
                    st["status"] = "failed"
                    log(f"FAILED {job_id} (exit {rc}, {st['attempts']} attempts); see its log.txt")
                else:
                    st["status"] = "pending"
                    st["retry_after"] = time.time() + cfg.get("retry_seconds", 120)
                    log(f"{job_id} exited with {rc}; retry {st['attempts']}")
            write_state(job_id, st)

    def schedule(self, jobs, cfg):
        # Thermal guard first (it also works while paused). Three failed readings
        # in a row count as overheating: never run the GPU blind.
        temp = gpu_temperature(cfg["gpu_index"])
        self.last_temp = temp
        self.temp_fail = 0 if temp is not None else self.temp_fail + 1
        gpu_jobs = self.running("gpu")
        hot = temp is not None and temp >= cfg["gpu_stop_temp_c"]
        blind = self.temp_fail >= 3
        if (hot or blind) and gpu_jobs:
            newest = max(gpu_jobs, key=lambda j: read_state(j).get("started", ""))
            self.stop(newest, f"GPU at {temp:.0f} C" if hot else "no GPU temperature reading")
            self.gpu_rest_until = time.time() + 600
        if cfg.get("paused"):
            return
        gpu_ok = temp is not None and temp < cfg["gpu_pause_temp_c"] and time.time() >= self.gpu_rest_until

        states = {j["id"]: read_state(j["id"]) for j in jobs}
        order = sorted(range(len(jobs)), key=lambda i: (jobs[i]["priority"], i))
        for i in order:
            job = jobs[i]
            st = states[job["id"]]
            if st.get("status") not in ("pending", None) or job["id"] in self.procs:
                continue
            if st.get("retry_after", 0) > time.time():
                continue
            dep_status = [states.get(d, {}).get("status") for d in job.get("after", [])]
            if any(s in ("failed", "blocked") for s in dep_status):
                st["status"] = "blocked"
                write_state(job["id"], st)
                states[job["id"]] = st
                log(f"{job['id']} blocked: a job it needs has failed")
                continue
            if any(s != "done" for s in dep_status):
                continue
            n_cpu, n_gpu = len(self.running("cpu")), len(self.running("gpu"))
            device = None
            if job["resource"] in ("gpu", "any") and gpu_ok and n_gpu < cfg["max_gpu_jobs"]:
                device = "gpu"
            elif job["resource"] in ("cpu", "any") and n_cpu < cfg["max_cpu_jobs"]:
                device = "cpu"
            if device is None:
                continue
            self.start(job, device, cfg)
            states[job["id"]] = read_state(job["id"])

    def write_status(self, jobs, cfg):
        now = time.time()
        counts = {}
        lines = []
        for job in jobs:
            st = read_state(job["id"])
            status = st.get("status", "pending")
            counts[status] = counts.get(status, 0) + 1
            prog = ""
            if job["kind"] == "train":
                step = training_progress(job["run_name"])
                if step is not None:
                    hist = self.rates.setdefault(job["id"], [])
                    if not hist or hist[-1][1] != step:
                        hist.append((now, step))
                    hist[:] = [h for h in hist if now - h[0] < 3600]
                    eta = ""
                    if status == "running" and len(hist) >= 2 and hist[-1][1] > hist[0][1]:
                        rate = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0])
                        eta = f", {rate:.1f} steps/s, ~{(job['total_steps'] - step) / rate / 3600:.1f} h left"
                    prog = f"{step:,} / {job['total_steps']:,} steps{eta}"
            lines.append(f"| {job['id']} | {job.get('note', '')} | {status} | {st.get('device', '')} | "
                         f"{prog} | {st.get('started', '')} | {st.get('runs', 0)} |")
        temp = f"{self.last_temp:.0f} C" if self.last_temp is not None else "n/a"
        head = [
            "# Compute status (revision 1)",
            "",
            f"Updated {datetime.now():%Y-%m-%d %H:%M:%S} by the job launcher (refreshes every "
            f"{cfg['poll_seconds']} s while it runs).",
            "",
            f"- Jobs: {', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}.",
            f"- Running now: {len(self.running('cpu'))} on CPU (max {cfg['max_cpu_jobs']}), "
            f"{len(self.running('gpu'))} on GPU {cfg['gpu_index']} (max {cfg['max_gpu_jobs']}); "
            f"GPU temperature {temp}.",
            f"- Paused: {cfg.get('paused')}. Change limits in `{LAUNCHER_CONFIG}`.",
            f"- Run outputs: `{RUNS_ROOT}`.",
            "",
            "| Job | What | Status | Device | Progress | Last start | Starts |",
            "|---|---|---|---|---|---|---|",
        ]
        text = "\n".join(head + lines) + "\n"
        atomic_write_text(STATUS_MD, text)
        atomic_write_text(STATUS_MIRROR, text)

    def run(self):
        jobs = load_jobs()
        self.adopt(jobs)
        log(f"launcher running with {len(jobs)} jobs")
        while True:
            self.cfg = cfg = load_config(self.cfg)
            if STOP_FILE.exists():
                for job_id in list(self.procs):
                    self.stop(job_id, "stop requested")
                STOP_FILE.unlink(missing_ok=True)
                self.write_status(jobs, cfg)
                log("launcher stopped on request")
                return
            try:
                try:
                    jobs = load_jobs()
                except Exception as exc:  # a broken edit of jobs.py must not stop running jobs
                    log(f"jobs.py could not be loaded ({exc}); keeping the previous list")
                self.reap(cfg, {j["id"]: j for j in jobs})
                self.schedule(jobs, cfg)
                self.unthrottle()
                self.write_status(jobs, cfg)
                if all(read_state(j["id"]).get("status") in ("done", "failed", "blocked") for j in jobs):
                    log("all jobs finished")
                    return
            except Exception:  # never let one bad poll stop the queue
                log("error in the poll loop (continuing):\n" + traceback.format_exc())
            time.sleep(cfg["poll_seconds"])


def kill_tree(proc):
    """Kill a process and its children (the venv python.exe starts the real interpreter as a child)."""
    try:
        children = proc.children(recursive=True)
    except psutil.Error:
        children = []
    for child in children:
        try:
            child.kill()
        except psutil.Error:
            pass
    try:
        proc.kill()
        proc.wait(timeout=30)
    except psutil.Error:
        pass


def acquire_lock():
    """Hold an OS-level lock for the launcher's whole life (Windows releases it on exit)."""
    global _lock_handle
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_HANDLE_FILE, "a+b")
    try:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        fh.close()
        return False
    _lock_handle = fh
    me = psutil.Process(os.getpid())
    atomic_write_text(LOCK_FILE, json.dumps({"pid": me.pid, "create_time": me.create_time()}))
    return True


def launcher_alive():
    try:
        info = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        return process_alive(info["pid"], info["create_time"])
    except (OSError, json.JSONDecodeError, KeyError):
        return False


def stop_without_launcher():
    """Stop jobs that still run although no launcher is alive (e.g. after a launcher crash)."""
    stopped = []
    for job in load_jobs():
        st = read_state(job["id"])
        if st.get("status") == "running" and process_alive(st.get("pid"), st.get("create_time")):
            kill_tree(psutil.Process(st["pid"]))
            stopped.append(job["id"])
        if st.get("status") == "running":
            st["status"] = "pending"
            write_state(job["id"], st)
    return stopped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop", action="store_true", help="stop the launcher and its jobs")
    ap.add_argument("--status", action="store_true", help="print the status table once")
    args = ap.parse_args()
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    if args.stop:
        if launcher_alive():
            STOP_FILE.write_text("stop", encoding="utf-8")
            print("Stop requested; the launcher stops its jobs within one poll interval.")
        else:
            stopped = stop_without_launcher()
            print(f"No launcher was running; stopped {len(stopped)} job(s) directly: {', '.join(stopped)}")
        return
    if args.status:
        print(STATUS_MD.read_text(encoding="utf-8") if STATUS_MD.exists() else "no status yet")
        return
    if not acquire_lock():
        print("Another launcher is already running; nothing to do.")
        return
    STOP_FILE.unlink(missing_ok=True)  # a stale stop request must not stop a fresh start
    try:
        Launcher().run()
    finally:
        try:
            LOCK_FILE.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()
