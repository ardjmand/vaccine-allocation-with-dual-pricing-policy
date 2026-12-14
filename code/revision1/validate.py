"""
Validation curves on the validation set V (checkpoint selection, Fig. 4).

    python -m revision1.validate --run ppo_G_s1        # every checkpoint of a run
    python -m revision1.validate --policy all_free     # a fixed reference policy

Each checkpoint (or reference policy) is scored on all instances of V with
the same paired episode seeds, so differences between checkpoints, runs and
policies are not confounded by different random numbers. Results go to one
CSV part file per checkpoint, written atomically; a restart skips the part
files that exist, so an interruption costs at most one checkpoint.
"""

import argparse
import os

# Paired evaluation runs on the CPU: the simulator's random numbers depend on the device
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.evaluation import Evaluator, ProblemSet  # noqa: E402
from rl.policies import TrainedPolicy, get_policy  # noqa: E402
from revision1.make_sets import VAL_NAME  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, TRAIN_DIR, atomic_write_text  # noqa: E402

EPISODES = 2


def episode_rows(policy_eval, label, step, K):
    rows = []
    for ep, e in enumerate(policy_eval.episodes):
        acts = np.asarray(e.actions, dtype=float) if e.actions else np.zeros((0, K))
        rows.append(dict(
            label=label, step=step, instance=policy_eval.problem_id, episode=ep,
            total_cost=e.total_cost, illness_cost=e.illness_cost, free_vax_cost=e.free_vax_cost,
            paid_vax_revenue=e.paid_vax_revenue, total_infections=e.total_infections,
            vax_free=e.total_vaccinations_free, vax_paid=e.total_vaccinations_paid,
            peak_infected=e.peak_infected_frac, final_vaccinated=e.final_vaccinated_frac,
            episode_length=e.episode_length,
            free_frac=float(acts.mean()) if acts.size else float("nan"),
        ))
    return rows


def score(policy, label, step, ps, out_file):
    if out_file.exists():
        return
    ev = Evaluator(ps, device=torch.device("cpu"), verbose=False)
    rows = []
    for prob in ps:
        pe = ev.evaluate_policy_on_problem(policy, prob, n_episodes=EPISODES, store_actions=True)
        rows += episode_rows(pe, label, step, prob.K)
    if not atomic_write_text(out_file, pd.DataFrame(rows).to_csv(index=False)):
        raise SystemExit(f"could not write {out_file}")
    df = pd.DataFrame(rows)
    print(f"{label} step {step}: mean cost {df.total_cost.mean():.1f}, free fraction {df.free_frac.mean():.3f}",
          flush=True)


def checkpoint_steps(ck_dir):
    """Unique (step, path) pairs; a final checkpoint replaces a numbered one at the same step."""
    found = {}
    for p in ck_dir.glob("checkpoint_*.pt"):
        found[int(re.findall(r"(\d+)\.pt$", p.name)[0])] = p
    for p in ck_dir.glob("final_*.pt"):
        found[int(re.findall(r"(\d+)\.pt$", p.name)[0])] = p
    return sorted(found.items())


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="training run folder name, e.g. ppo_G_s1")
    g.add_argument("--policy", help="registered policy name, e.g. all_free")
    args = ap.parse_args()

    ps = ProblemSet.load(SETS_DIR / f"{VAL_NAME}.pkl")
    if args.run:
        ck_dir = TRAIN_DIR / "checkpoints" / args.run
        out_dir = EVAL_DIR / "val" / args.run
        steps = checkpoint_steps(ck_dir)
        if not steps:
            raise SystemExit(f"No checkpoints in {ck_dir}")
        for step, path in steps:
            out_file = out_dir / f"step_{step:07d}.csv"
            if out_file.exists():
                continue
            pol = TrainedPolicy.from_checkpoint(str(path), device=torch.device("cpu"),
                                                deterministic=True, policy_name=f"{args.run}@{step}")
            score(pol, args.run, step, ps, out_file)
    else:
        out_file = EVAL_DIR / "val" / "_reference" / f"{args.policy}.csv"
        score(get_policy(args.policy), args.policy, -1, ps, out_file)
    print("validation complete")


if __name__ == "__main__":
    main()
