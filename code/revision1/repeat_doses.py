"""
Repeat doses on Set A.

    python -m revision1.repeat_doses run --checkpoint <file.pt> --label G_s1   # one job per policy
    python -m revision1.repeat_doses run --policy all_free
    python -m revision1.repeat_doses summary    # RUN/eval/summary/repeat_doses.json, once every job is done
    python -m revision1.repeat_doses dry-run    # 2 instances in a temporary folder: exact match, kill, resume

The SIV model returns a recovered person to S, so a person can be vaccinated (S -> V), infected
through a breakthrough (V -> I), recover (I -> S) and be vaccinated again in the same episode.
RepeatDoseEnvironment counts these doses. It wraps the simulator's transition step through super()
(as case_study.recorder does): it reads the node states before and after each dt step, keeps a dose
count per person, and draws no random numbers, so the dynamics and the random numbers are those of
the plain simulator. Definitions, per episode:
- doses_repeat: doses given to a person who already had a dose earlier in the same episode
  (split into doses_repeat_free and doses_repeat_paid by the group's designation at that moment);
- doses_prior: doses given to a person vaccinated before, either earlier in the episode or at the
  start (V(0)); doses_prior >= doses_repeat;
- persons_dosed, persons_multi: persons with at least one dose and with two or more doses;
- infected_at_decision: number of infected people in the state of each decision (";"-separated),
  read from the observation; revision1.behavior uses it to split the agreement with the network
  heuristic by infected share.

Runs: Set A (set_A_main), episodes 0-4 (the episode seeds of revision1.evaluate_sets), CPU, one
thread. One CSV per instance under RUN/eval/repeat_doses/set_A_main/<label>/, written atomically; a
restart skips the finished instances. Every episode is checked before its instance is saved: the
recorder's dose total equals the episode's free plus paid doses, and every column of
evaluate_sets.episode_row equals the stored part file of the plain simulator
(RUN/eval/sets/set_A_main/test/<label>/<instance>.csv). A mismatch stops the job.
Set A was opened before the analysis plan: the summary carries that label.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# CPU only: the simulator's random numbers depend on the device (set before torch loads)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread, as the launcher's jobs
        os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environment import VaccineAllocationEnvironment  # noqa: E402
from params import COMPARTMENT_I, COMPARTMENT_S, COMPARTMENT_V, GROUP_PARAM_FREE  # noqa: E402
from rl.evaluation import Evaluator, episode_seed_for  # noqa: E402
from rl.policies import TrainedPolicy, get_policy  # noqa: E402
from revision1.evaluate_sets import episode_row, load_set  # noqa: E402
from revision1.settings import CODE_DIR, EVAL_DIR, atomic_write_text, run_path  # noqa: E402

SET = "set_A_main"
EPISODES = 5                                    # episodes 0-4
LABELS = [f"G_s{k}" for k in range(1, 6)] + ["all_free"]
OUT_DIR = EVAL_DIR / "repeat_doses"
PLAIN_DIR = EVAL_DIR / "sets" / SET / "test"
SUMMARY_FILE = EVAL_DIR / "summary" / "repeat_doses.json"
SELECTION_DIR = EVAL_DIR / "selection"
REC_KEYS = ("doses_total", "doses_repeat", "doses_repeat_free", "doses_repeat_paid", "doses_prior",
            "persons_dosed", "persons_multi", "initial_v")
DATA_NOTE = "Set A: data seen before the analysis plan"


class RepeatDoseEnvironment(VaccineAllocationEnvironment):
    """The plain simulator plus a dose count per person (see the module docstring)."""

    def _initialize_states(self, init_compartments):
        super()._initialize_states(init_compartments)
        self.initial_v = self.data.x[:, COMPARTMENT_V] > 0.5
        self.dose_count = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self._repeat_free = torch.zeros((), dtype=torch.long, device=self.device)
        self._repeat_paid = torch.zeros((), dtype=torch.long, device=self.device)
        self._prior = torch.zeros((), dtype=torch.long, device=self.device)

    def _execute_transitions(self, trans_probs):
        x = self.data.x
        was_s = x[:, COMPARTMENT_S] > 0.5
        counts = super()._execute_transitions(trans_probs)
        if int(counts["S_to_V"]) > 0:   # one sync per dt step (cheap on the CPU)
            vax = was_s & (x[:, COMPARTMENT_V] > 0.5)   # S -> V in this step (a breakthrough needs V before)
            free = self.group_params[self.group_assignment, GROUP_PARAM_FREE] > 0.5
            repeat = vax & (self.dose_count > 0)
            self._repeat_free += (repeat & free).sum()
            self._repeat_paid += (repeat & ~free).sum()
            self._prior += (vax & ((self.dose_count > 0) | self.initial_v)).sum()
            self.dose_count += vax.long()
        return counts

    def record(self):
        """Counts of the episode so far (ints)."""
        rf, rp = int(self._repeat_free), int(self._repeat_paid)
        assert rf + rp == int((self.dose_count - 1).clamp(min=0).sum()), "repeat-dose counts disagree"
        return dict(doses_total=int(self.dose_count.sum()), doses_repeat=rf + rp, doses_repeat_free=rf,
                    doses_repeat_paid=rp, doses_prior=int(self._prior),
                    persons_dosed=int((self.dose_count > 0).sum()), persons_multi=int((self.dose_count > 1).sum()),
                    initial_v=int(self.initial_v.sum()))


class DecisionStateRecorder:
    """Acts as `policy` and records the number of infected people in the state of each decision."""

    def __init__(self, policy):
        self.policy = policy
        self.name = policy.name
        self.infected = []

    def reset(self):
        self.policy.reset()
        self.infected = []

    def get_action(self, obs, env):
        self.infected.append(int(round(float(obs["node_features"][:, COMPARTMENT_I].sum()))))
        return self.policy.get_action(obs, env)


def read_plain(path):
    """Stored episodes of the plain simulator, keyed by episode (floats parsed exactly)."""
    if not path.exists():
        raise SystemExit(f"no part file of the plain simulator: {path}")
    df = pd.read_csv(path, dtype={"label": str, "instance": str, "actions": str}, float_precision="round_trip")
    df["actions"] = df["actions"].fillna("")
    return {int(r["episode"]): r for r in df.to_dict("records")}


def mismatches(row, plain):
    """Columns of episode_row whose value differs from the plain simulator's stored row."""
    return [k for k, v in row.items() if not (v == plain[k] or (isinstance(v, float) and np.isnan(v)
                                                                 and np.isnan(plain[k])))]


def make_policy(args):
    if args.checkpoint:
        label = args.label or Path(args.checkpoint).stem
        return label, TrainedPolicy.from_checkpoint(args.checkpoint, device=torch.device("cpu"),
                                                    deterministic=True, policy_name=label)
    return args.label or args.policy, get_policy(args.policy)


def cmd_run(args):
    torch.set_num_threads(1)
    label, policy = make_policy(args)
    ps = load_set(SET)
    if args.instances:
        ps.problems = ps.problems[:args.instances]
    out_dir = Path(args.out_dir) / SET / label
    ev = Evaluator(ps, device=torch.device("cpu"), verbose=False)
    rec_policy = DecisionStateRecorder(policy)
    done = skipped = 0
    for prob in ps:
        out_file = out_dir / f"{prob.problem_id}.csv"
        if out_file.exists():
            done += 1
            skipped += 1
            continue
        plain = read_plain(PLAIN_DIR / label / f"{prob.problem_id}.csv")
        rows = []
        for ep in range(EPISODES):
            seed = episode_seed_for(prob.seed, ep)
            env = prob.create_env(device=torch.device("cpu"))
            env.sim_env_cls = RepeatDoseEnvironment   # before the first reset
            e = ev.evaluate_episode(rec_policy, env, seed=seed, store_actions=True)
            row = episode_row(e, label, prob, ep, seed)
            rec = env.sim_env.record()
            bad = mismatches(row, plain[ep]) if ep in plain else ["episode missing in the plain part file"]
            if bad or rec["doses_total"] != row["vax_free"] + row["vax_paid"] \
                    or len(rec_policy.infected) != row["episode_length"]:
                raise SystemExit(f"{label} {prob.problem_id} episode {ep}: recorder disagrees with the plain "
                                 f"simulator ({bad}; doses {rec['doses_total']} vs {row['vax_free'] + row['vax_paid']})")
            row.update(rec)
            row["infected_at_decision"] = ";".join(str(n) for n in rec_policy.infected)
            rows.append(row)
        if not atomic_write_text(out_file, pd.DataFrame(rows).to_csv(index=False)):
            raise SystemExit(f"could not write {out_file}")
        done += 1
        print(f"{SET} {label}: {done}/{len(ps)} instances", flush=True)
    print(f"repeat-dose run complete ({skipped} instances skipped as done)")


def load_records(out_dir=OUT_DIR):
    """Every label's part files; refuses unless each label has every instance with episodes 0-4."""
    ids = [p.problem_id for p in load_set(SET).problems]
    frames, missing = [], []
    for label in LABELS:
        for i in ids:
            f = Path(out_dir) / SET / label / f"{i}.csv"
            if not f.exists():
                missing.append(f"{label}/{i}")
                continue
            part = pd.read_csv(f, dtype={"label": str, "instance": str, "actions": str})
            if sorted(part["episode"]) != list(range(EPISODES)):
                missing.append(f"{label}/{i} (episodes {sorted(part['episode'])})")
            frames.append(part)
    if missing:
        raise SystemExit(f"Refused: {len(missing)} part files missing or incomplete, e.g. {missing[:5]}")
    return pd.concat(frames, ignore_index=True)


def shares(df):
    """Ratios of sums over the episodes of df (each dose counts once)."""
    s = df[list(REC_KEYS) + ["vax_free", "vax_paid"]].sum()
    return dict(
        n_episodes=int(len(df)), doses_total=int(s.doses_total), doses_repeat=int(s.doses_repeat),
        share_repeat=float(s.doses_repeat / s.doses_total),
        share_repeat_of_free_doses=float(s.doses_repeat_free / s.vax_free) if s.vax_free else None,
        share_repeat_of_paid_doses=float(s.doses_repeat_paid / s.vax_paid) if s.vax_paid else None,
        share_prior=float(s.doses_prior / s.doses_total),
        share_of_dosed_persons_with_2plus=float(s.persons_multi / s.persons_dosed),
        persons_multi_per_episode=float(df["persons_multi"].mean()),
        doses_repeat_per_episode=float(df["doses_repeat"].mean()))


def cmd_summary(args):
    df = load_records(args.out_dir)
    per_label = {lab: shares(g) for lab, g in df.groupby("label")}
    g_labels = [lab for lab in LABELS if lab.startswith("G_s")]
    seed_shares = [per_label[lab]["share_repeat"] for lab in g_labels]
    sel = {lab: json.loads((SELECTION_DIR / f"ppo_{lab}.json").read_text(encoding="utf-8"))["selected_path"]
           for lab in g_labels}
    out = dict(
        description="Repeat doses on Set A: share of doses given to a person who already had a dose earlier in "
                    "the same episode (ratio of sums over episodes); share_prior also counts persons vaccinated "
                    "at the start (V(0)).",
        data_note=DATA_NOTE, set=SET, episodes=list(range(EPISODES)), n_instances=int(df["instance"].nunique()),
        checkpoints=sel, created=datetime.now().isoformat(timespec="seconds"),
        per_label=per_label,
        guided_5_seeds=dict(mean_of_seed_shares=float(np.mean(seed_shares)), seed_min=float(min(seed_shares)),
                            seed_max=float(max(seed_shares)),
                            pooled=shares(df[df["label"].isin(g_labels)])))
    if not atomic_write_text(SUMMARY_FILE, json.dumps(out, indent=2)):
        raise SystemExit(f"could not write {SUMMARY_FILE}")
    for lab, s in per_label.items():
        print(f"{lab:9s} repeat {s['share_repeat']:.4f}  prior {s['share_prior']:.4f}  "
              f"persons with 2+ doses {s['share_of_dosed_persons_with_2plus']:.4f}  ({s['n_episodes']} episodes)")
    print(f"guided (5 seeds): mean share {out['guided_5_seeds']['mean_of_seed_shares']:.4f} "
          f"({out['guided_5_seeds']['seed_min']:.4f}-{out['guided_5_seeds']['seed_max']:.4f}); wrote {SUMMARY_FILE}")


def _run_cmd(extra, out_dir):
    return [sys.executable, "-B", "-m", "revision1.repeat_doses", "run", "--instances", "2",
            "--out-dir", str(out_dir)] + extra


def cmd_dry_run(args):
    """Two instances in a temporary folder (deleted afterwards): G_s1 is killed after its first instance
    and resumed; all_free runs once. Every saved episode is then compared with the stored plain part file
    (inside the runs) and with a fresh plain simulation now; the timing gives the CPU-hours of the batch."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1")
    ck = run_path(json.loads((SELECTION_DIR / "ppo_G_s1.json").read_text(encoding="utf-8"))["selected_path"])
    tmp = Path(tempfile.mkdtemp(prefix="repeat_doses_dry_"))
    ok = True
    try:
        g_cmd = _run_cmd(["--checkpoint", ck, "--label", "G_s1"], tmp)
        folder = tmp / SET / "G_s1"
        t0 = time.perf_counter()
        p = subprocess.Popen(g_cmd, cwd=CODE_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        while not list(folder.glob("*.csv")) and p.poll() is None:
            time.sleep(0.1)
        p.kill()   # stops this process only (by its handle, that is, its PID)
        p.wait()
        n_killed = len(list(folder.glob("*.csv")))
        print(f"killed the G_s1 run (PID {p.pid}) after {time.perf_counter() - t0:.1f} s with {n_killed} instance(s) saved")
        ok &= n_killed == 1
        res = subprocess.run(g_cmd, cwd=CODE_DIR, env=env, capture_output=True, text=True)
        print("resumed:", res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-500:])
        ok &= res.returncode == 0 and "(1 instances skipped as done)" in res.stdout
        t1 = time.perf_counter()
        res = subprocess.run(_run_cmd(["--policy", "all_free"], tmp), cwd=CODE_DIR, env=env,
                             capture_output=True, text=True)
        t_af = time.perf_counter() - t1
        print("all_free:", res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-500:])
        ok &= res.returncode == 0

        # A fresh plain simulation of the same episodes (no recorder), compared column by column
        torch.set_num_threads(1)
        ps = load_set(SET)
        ps.problems = ps.problems[:2]
        ev = Evaluator(ps, device=torch.device("cpu"), verbose=False)
        policies = {"G_s1": TrainedPolicy.from_checkpoint(ck, device=torch.device("cpu"), deterministic=True,
                                                          policy_name="G_s1"),
                    "all_free": get_policy("all_free")}
        t_plain, n_plain = {}, {}
        for label, pol in policies.items():
            for prob in ps:
                saved = read_plain(tmp / SET / label / f"{prob.problem_id}.csv")
                ok &= sorted(saved) == list(range(EPISODES))
                for ep in range(EPISODES):
                    seed = episode_seed_for(prob.seed, ep)
                    t = time.perf_counter()
                    e = ev.evaluate_episode(pol, prob.create_env(device=torch.device("cpu")), seed=seed,
                                            store_actions=True)
                    t_plain[label] = t_plain.get(label, 0.0) + time.perf_counter() - t
                    n_plain[label] = n_plain.get(label, 0) + 1
                    bad = mismatches(episode_row(e, label, prob, ep, seed), saved[ep])
                    ok &= not bad
                    if bad:
                        print(f"  {label} {prob.problem_id} episode {ep}: differs from a fresh plain run in {bad}")
                r = pd.read_csv(tmp / SET / label / f"{prob.problem_id}.csv")
                print(f"  {label} {prob.problem_id}: total cost of episodes 0-4 "
                      f"{', '.join(f'{c:.6f}' for c in r['total_cost'])}; repeat doses {r['doses_repeat'].tolist()} "
                      f"of {r['doses_total'].tolist()}")
        per_ep = {lab: t_plain[lab] / n_plain[lab] for lab in t_plain}
        n_batch = 100 * EPISODES
        est = (5 * per_ep["G_s1"] + per_ep["all_free"]) * n_batch / 3600
        print(f"plain time per episode: G_s1 {per_ep['G_s1']:.2f} s, all_free {per_ep['all_free']:.2f} s "
              f"(all_free with the recorder, incl. start-up: {t_af / (2 * EPISODES):.2f} s); "
              f"batch of {len(LABELS)} labels x {n_batch} episodes: about {est:.2f} CPU-hours plus the recorder overhead")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one policy on Set A, episodes 0-4")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--policy", help="registered policy name")
    g.add_argument("--checkpoint", help="trained checkpoint (.pt)")
    r.add_argument("--label", help="name in the results (default: the policy name)")
    r.add_argument("--instances", type=int, help="use only the first n instances of Set A")
    r.add_argument("--out-dir", default=str(OUT_DIR))
    s = sub.add_parser("summary", help="share of repeat doses per label (needs every job)")
    s.add_argument("--out-dir", default=str(OUT_DIR))
    sub.add_parser("dry-run", help="two instances in a temporary folder; nothing kept")
    args = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary, "dry-run": cmd_dry_run}[args.cmd](args)


if __name__ == "__main__":
    main()
