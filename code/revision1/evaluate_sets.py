"""
Paired evaluation of one policy on one benchmark set (revision 1).

    python -m revision1.evaluate_sets --set set_A_main --policy all_free
    python -m revision1.evaluate_sets --set set_A_main --checkpoint <path.pt> --label G_s1
    python -m revision1.evaluate_sets --set set_A_main --policy const_10010 --episode-offset 100 --episodes 5

Every policy sees the same instances (fixed graph, grouping and group
parameters per instance) and, in episode e, the same initial state and the
same random numbers (seed from (instance seed, e)). ``--episode-offset``
selects a disjoint block of episodes, e.g. for choosing the best constant
vector on episodes that are not used for testing.

One CSV part file per instance is written atomically; a restart skips the
instances that are done. Each row is one episode; ``actions`` holds the
free/paid vector of every epoch ("11001;11011;...").
"""

import argparse
import os

# Paired evaluation runs on the CPU: the simulator's random numbers depend on the device
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.evaluation import Evaluator, ProblemSet, episode_seed_for  # noqa: E402
from rl.policies import RandomPolicy, TrainedPolicy, get_policy  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text  # noqa: E402

BENCH_DIR = SETS_DIR / "bench"

EPISODES = {
    "set_A_main": 10,
    "set_B_stable": 10, "set_B_borderline": 10, "set_B_unstable": 10,
    "set_C_threshold_grid": 5,
    "set_D_topology_grid": 5,
    "set_E_scale_N300": 5, "set_E_scale_N500": 5, "set_E_scale_N1000": 5, "set_E_scale_N2000": 5,
    "set_F_lowprev": 10,
    "set_G_K10": 5, "set_G_K15": 5, "set_G_K20": 5,
    "set_E_scale_N5000": 3, "set_E_scale_N10000": 3,
    "set_A_prime": 10,
}


def load_set(name):
    for d in (BENCH_DIR, SETS_DIR):
        p = d / f"{name}.pkl"
        if p.exists():
            return ProblemSet.load(p)
    raise SystemExit(f"Problem set {name} not found under {SETS_DIR}")


class OracleConstPolicy:
    """Best constant free/paid vector per instance, chosen beforehand on separate
    selection episodes (revision1.analysis oracle writes the choice table)."""

    name = "oracle_const"

    def __init__(self, table_file):
        import json
        self.choice = json.loads(Path(table_file).read_text(encoding="utf-8"))
        self.action = None

    def set_instance(self, problem):
        self.action = np.array([int(b) for b in self.choice[problem.problem_id]], dtype=np.int32)

    def reset(self):
        pass

    def get_action(self, obs, env):
        return self.action.copy()


class ShadowRecorder:
    """Acts as `policy` and records, at every decision, what `shadow` would have chosen
    in the same state (the shadow never acts). Used to measure the agreement between the
    guided agent and its teacher along the agent's own trajectories."""

    def __init__(self, policy, shadow):
        self.policy, self.shadow = policy, shadow
        self.name = policy.name
        self.shadow_actions = []

    def reset(self):
        self.policy.reset()
        self.shadow.reset()
        self.shadow_actions = []

    def get_action(self, obs, env):
        self.shadow_actions.append(np.asarray(self.shadow.get_action(obs, env), dtype=int))
        return self.policy.get_action(obs, env)


def episode_row(e, label, problem, ep, seed):
    acts = np.asarray(e.actions, dtype=int) if e.actions else np.zeros((0, problem.K), dtype=int)
    switches = int(np.abs(np.diff(acts, axis=0)).sum()) if len(acts) > 1 else 0
    return dict(
        label=label, instance=problem.problem_id, episode=ep, episode_seed=seed,
        total_cost=e.total_cost, illness_cost=e.illness_cost, free_vax_cost=e.free_vax_cost,
        paid_vax_revenue=e.paid_vax_revenue, total_infections=e.total_infections,
        vax_free=e.total_vaccinations_free, vax_paid=e.total_vaccinations_paid,
        peak_infected=e.peak_infected_frac, final_vaccinated=e.final_vaccinated_frac,
        final_infected=e.final_infected_frac, episode_length=e.episode_length,
        free_frac=float(acts.mean()) if acts.size else float("nan"), switches=switches,
        actions=";".join("".join(str(a) for a in row) for row in acts),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--policy", help="registered policy name")
    g.add_argument("--checkpoint", help="trained checkpoint (.pt)")
    ap.add_argument("--label", help="name in the results (default: the policy name)")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--episode-offset", type=int, default=0)
    ap.add_argument("--variant", help="simulator variant (revision1.variants.VARIANTS: sirv, btv, cap05, cap10)")
    ap.add_argument("--perturb", help="information perturbation spec (revision1.obs_wrappers), e.g. rewire_deg:0.5")
    ap.add_argument("--dt", type=float, help="simulator step (default: the instance's 0.01); the decision "
                                                 "interval keeps tau = 1 (step-size check)")
    ap.add_argument("--instances", type=int, help="use only the first n instances of the set")
    ap.add_argument("--shadow", help="also record the action this registered policy would take at each decision")
    args = ap.parse_args()

    ps = load_set(args.set)
    if args.instances:
        ps.problems = ps.problems[:args.instances]
    if args.dt:
        for prob in ps.problems:
            prob.dt = args.dt
            prob.decision_interval = int(round(1.0 / args.dt))  # tau = decision_interval * dt = 1
    n_ep = args.episodes or EPISODES.get(args.set, 5)
    if args.checkpoint:
        label = args.label or Path(args.checkpoint).stem
        policy = TrainedPolicy.from_checkpoint(args.checkpoint, device=torch.device("cpu"),
                                               deterministic=True, policy_name=label)
    elif args.policy == "exact_optimal":
        from revision1.exact_small import ExactTablePolicy
        label = args.label or "exact_optimal"
        policy = ExactTablePolicy()
    elif args.policy == "oracle_const":
        from revision1.settings import EVAL_DIR as _E
        label = args.label or "oracle_const"
        policy = OracleConstPolicy(_E / "oracle_choice.json")
    elif args.policy == "matching_heuristic":  # the network heuristic with the variant's mean field
        from revision1.variants import MATCHING_HEURISTIC
        policy = MATCHING_HEURISTIC[args.variant]()
        label = args.label or policy.name
    else:
        label = args.label or args.policy
        policy = get_policy(args.policy)
    sim_cls = None
    if args.variant:
        from revision1.variants import VARIANTS
        sim_cls = VARIANTS[args.variant]
    if args.perturb:
        from revision1.obs_wrappers import wrap_policy
        policy = wrap_policy(policy, args.perturb)
        label = f"{label}__{args.perturb.replace(':', '-')}"
    if args.shadow:
        policy = ShadowRecorder(policy, get_policy(args.shadow))
        label = f"{label}__shadow-{args.shadow}"
    block = f"ep{args.episode_offset}" if args.episode_offset else "test"
    if args.variant:
        block += f"__{args.variant}"  # variant results never mix with base-model results
    if args.dt:
        block += f"__dt{args.dt:g}"  # a different step size has different random numbers
    out_dir = EVAL_DIR / "sets" / args.set / block / label

    ev = Evaluator(ps, device=torch.device("cpu"), verbose=False)
    done = 0
    for prob in ps:
        out_file = out_dir / f"{prob.problem_id}.csv"
        if out_file.exists():
            done += 1
            continue
        rows = []
        if hasattr(policy, "set_instance"):  # per-instance tables (exact optimum)
            policy.set_instance(prob)
        for k in range(n_ep):
            ep = args.episode_offset + k
            seed = episode_seed_for(prob.seed, ep)
            base = getattr(policy, "base", policy)
            if isinstance(base, RandomPolicy):  # reproducible random baseline
                base.rng = np.random.default_rng([seed, 99])
            if hasattr(policy, "set_episode_seed"):  # perturbation draws keyed by the episode
                policy.set_episode_seed(seed)
            env = prob.create_env(device=torch.device("cpu"))
            if sim_cls is not None:
                env.sim_env_cls = sim_cls  # before the first reset
            e = ev.evaluate_episode(policy, env, seed=seed, store_actions=True)
            row = episode_row(e, label, prob, ep, seed)
            if args.shadow:
                row["shadow_actions"] = ";".join("".join(str(a) for a in r) for r in policy.shadow_actions)
            rows.append(row)
        if not atomic_write_text(out_file, pd.DataFrame(rows).to_csv(index=False)):
            raise SystemExit(f"could not write {out_file}")
        done += 1
        print(f"{args.set} {label}: {done}/{len(ps)} instances", flush=True)
    print("evaluation complete")


if __name__ == "__main__":
    main()
