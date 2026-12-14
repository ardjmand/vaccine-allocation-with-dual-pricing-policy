"""
Per-group event recorder for the revision-1 case study
(paper/ASOC/revision_1/CASE_STUDY_PLAN.md, Sections 3.7 and 4.4).

CaseRecorderEnvironment wraps the parent's transition step through super():
it reads the node states before and after each dt step and counts, by group,
infections (S->I and breakthrough V->I) and doses (while the group is
designated free, and while it is paid). It keeps two flags per person
(vaccinated at least once, infected at least once) and, after every epoch,
the cumulative counts by group. It draws no random numbers and does not copy
the parent's code, so it cannot change the dynamics or the random numbers.

Use from code/ (the driver builds the gym env itself):
    cal = build_calibration_r1(eta)                       # case_study.calibration
    prob = CaseStudyProblem.from_calibration(cal, "flu_2022_23_r1", seed=42)
    env = make_env_r1(prob)                               # 50 epochs, stop at eradication
    env = make_env_r1(prob, coverage_run=True)            # 61 epochs, no stop
    e = Evaluator(...).evaluate_episode(policy, env, seed=episode_seed_for(42, k))
    rec = env.sim_env.record()                            # counts by group, per-day record
    cov = coverage_by_day(rec)                            # (days + 1, K) coverage path

Dry-run checks (CPU, one thread, fixed policies only, nothing saved):
    python -m case_study.recorder
"""

import argparse
import hashlib
import os
import time
from typing import Any, Dict

if __name__ == "__main__":   # the dry-run checks run on the CPU: the random numbers depend on the device
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

from case_study.case_study_env import CaseStudyEnvironment
from case_study.case_study_problem import CaseStudyGymEnv
from params import COMPARTMENT_S, COMPARTMENT_I, COMPARTMENT_V, GROUP_PARAM_FREE


class CaseRecorderEnvironment(CaseStudyEnvironment):
    """CaseStudyEnvironment that also records events by group (see the module docstring)."""

    def _initialize_states(self, init_compartments: Dict[str, float]) -> None:
        super()._initialize_states(init_compartments)
        x, K, dev = self.data.x, self.K, self.device
        self.ever_vax = x[:, COMPARTMENT_V] > 0.5   # V(0) counts as vaccinated at least once
        self.ever_inf = torch.zeros(self.N, dtype=torch.bool, device=dev)  # initial infections excluded
        self._s_to_i = torch.zeros(K, dtype=torch.long, device=dev)
        self._v_to_i = torch.zeros(K, dtype=torch.long, device=dev)
        self._doses_free = torch.zeros(K, dtype=torch.long, device=dev)
        self._doses_paid = torch.zeros(K, dtype=torch.long, device=dev)
        self._daily = {"ever_vaccinated": [], "infections": [], "doses": []}
        self._snapshot()   # day 0

    def _by_group(self, mask: torch.Tensor) -> torch.Tensor:
        return torch.bincount(self.group_assignment[mask], minlength=self.K)

    def _execute_transitions(self, trans_probs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = self.data.x
        was_s = x[:, COMPARTMENT_S] > 0.5
        was_v = x[:, COMPARTMENT_V] > 0.5
        counts = super()._execute_transitions(trans_probs)
        # One sync per dt step (cheap on the CPU, where the case jobs run); most steps have no event
        if int(counts["S_to_I"] + counts["V_to_I"] + counts["S_to_V"]) > 0:
            now_i = x[:, COMPARTMENT_I] > 0.5
            inf_s, inf_v = was_s & now_i, was_v & now_i
            vax = was_s & (x[:, COMPARTMENT_V] > 0.5)
            self._s_to_i += self._by_group(inf_s)
            self._v_to_i += self._by_group(inf_v)
            vax_g = self._by_group(vax)
            free = self.group_params[:, GROUP_PARAM_FREE] > 0.5
            self._doses_free += vax_g * free
            self._doses_paid += vax_g * ~free
            self.ever_vax |= vax
            self.ever_inf |= inf_s | inf_v
        return counts

    def step(self, *args, **kwargs):
        out = super().step(*args, **kwargs)
        self._snapshot()   # the gym env calls step() once per epoch (one day)
        return out

    def _snapshot(self) -> None:
        self._daily["ever_vaccinated"].append(self._by_group(self.ever_vax).tolist())
        self._daily["infections"].append((self._s_to_i + self._v_to_i).tolist())
        self._daily["doses"].append((self._doses_free + self._doses_paid).tolist())

    def record(self) -> Dict[str, Any]:
        """Counts by group (lists of K ints) so far; daily_* hold cumulative counts at
        day 0 (the initial state) and after each epoch."""
        S, I, V = (t.round().long().tolist() for t in self._get_group_state_counts())
        all_nodes = torch.ones(self.N, dtype=torch.bool, device=self.device)
        return {
            "group_sizes": self._by_group(all_nodes).tolist(),
            "s_to_i": self._s_to_i.tolist(),
            "v_to_i": self._v_to_i.tolist(),
            "ever_infected": self._by_group(self.ever_inf).tolist(),
            "doses_free": self._doses_free.tolist(),
            "doses_paid": self._doses_paid.tolist(),
            "ever_vaccinated": self._by_group(self.ever_vax).tolist(),
            "S_end": S, "I_end": I, "V_end": V,
            # susceptible and never vaccinated: the only people whose next dose adds coverage
            "S_never_vax_end": self._by_group((self.data.x[:, COMPARTMENT_S] > 0.5) & ~self.ever_vax).tolist(),
            "daily_ever_vaccinated": [list(r) for r in self._daily["ever_vaccinated"]],
            "daily_infections": [list(r) for r in self._daily["infections"]],
            "daily_doses": [list(r) for r in self._daily["doses"]],
        }


def coverage_by_day(record: Dict[str, Any]) -> np.ndarray:
    """Coverage measure of plan Section 3.7: the share of each group vaccinated at
    least once (V(0) plus every first S->V event; repeat doses after a breakthrough
    infection do not count), at day 0 and after each epoch. Shape (days + 1, K)."""
    return np.asarray(record["daily_ever_vaccinated"], dtype=np.float64) / np.asarray(record["group_sizes"])


def make_env_r1(problem, coverage_run: bool = False, recorder: bool = True,
                device: torch.device = torch.device("cpu")) -> CaseStudyGymEnv:
    """Gym env for a revision-1 case instance. Cost runs: problem.max_steps epochs (50),
    stopping at the first epoch with no one infected. Coverage runs: 61 epochs
    (to 30 November), no stop. recorder=False gives the plain environment."""
    from case_study.data_sources import COVERAGE_RUN_DAYS_R1
    return CaseStudyGymEnv(
        env_params=problem.to_env_params(),
        randomize=False,
        max_episode_steps=COVERAGE_RUN_DAYS_R1 if coverage_run else problem.max_steps,
        decision_interval=problem.decision_interval,
        terminate_on_eradication=not coverage_run,
        device=device,
        sim_env_cls=CaseRecorderEnvironment if recorder else None,
    )


# ----------------------------------------------------------------------
# Dry-run checks (plan Section 5.5)
# ----------------------------------------------------------------------

def _state_hash(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().numpy().tobytes()).hexdigest()


def trace_episode(env, policy, seed: int):
    """Per-epoch (node-state hash, step cost, illness, free-dose cost, receipts), the
    edge hash, and the wall time of one episode."""
    t0 = time.perf_counter()
    policy.reset()
    obs, _ = env.reset(seed=seed)
    edges = _state_hash(env.sim_env.data.edge_index)
    trace, done = [_state_hash(env.sim_env.data.x)], False
    while not done:
        obs, _, term, trunc, info = env.step(policy.get_action(obs, env))
        trace.append((_state_hash(env.sim_env.data.x), info["step_cost"], info["illness_cost"],
                      info["free_vax_cost"], info["paid_vax_revenue"]))
        done = term or trunc
    return trace, edges, time.perf_counter() - t0


def check_recorder_identity(problem, policy, seed: int, coverage_run: bool = False) -> Dict[str, Any]:
    """Run one episode with the plain environment and one with the recorder (same seed,
    same policy). Checks identical per-epoch states and costs, and that the recorder's
    totals equal the episode's own counts (illness cost within relative 1e-5)."""
    plain, edges_p, t_plain = trace_episode(make_env_r1(problem, coverage_run, recorder=False), policy, seed)
    env = make_env_r1(problem, coverage_run, recorder=True)
    rec_trace, edges_r, t_rec = trace_episode(env, policy, seed)
    rec, info = env.sim_env.record(), env._episode_info
    infections = sum(rec["s_to_i"]) + sum(rec["v_to_i"])
    illness_ok = abs(info["total_illness_cost"] - env.sim_env.C_illness * infections) <= \
        1e-5 * max(1.0, abs(info["total_illness_cost"]))
    totals_ok = (sum(rec["s_to_i"]) == info["total_infections"]
                 and sum(rec["v_to_i"]) == info["total_breakthroughs"]
                 and sum(rec["doses_free"]) == info["total_vaccinations_free"]
                 and sum(rec["doses_paid"]) == info["total_vaccinations_paid"]
                 and rec["daily_infections"][-1] == [a + b for a, b in zip(rec["s_to_i"], rec["v_to_i"])]
                 and len(rec["daily_ever_vaccinated"]) == len(rec_trace))
    return {"identical": plain == rec_trace and edges_p == edges_r, "totals_ok": totals_ok,
            "illness_identity_ok": illness_ok, "epochs": len(plain) - 1,
            "time_plain": t_plain, "time_recorder": t_rec}


def check_instance(problem, seeds) -> Dict[str, Any]:
    """Exact initial counts by group, initial infections among the unvaccinated, and the
    same contact graph in every episode when graph_seed is set."""
    cs = problem.metadata["case_study"]
    env = make_env_r1(problem, recorder=True)
    ok_counts, edge_hashes = True, set()
    for seed in seeds:
        env.reset(seed=seed)
        sim = env.sim_env
        S, I, V = (t.round().long().tolist() for t in sim._get_group_state_counts())
        rec = sim.record()
        ok_counts &= (V == list(cs["init_counts_by_group"]["V"]) and sum(I) == cs["init_counts_by_group"]["I"]
                      and rec["group_sizes"] == list(cs["group_sizes"]) and sum(rec["ever_vaccinated"]) == sum(V))
        edge_hashes.add(_state_hash(sim.data.edge_index))
    return {"exact_counts_ok": bool(ok_counts), "distinct_graphs": len(edge_hashes)}


def main():
    ap = argparse.ArgumentParser(description="Dry-run checks of the revision-1 case instance and recorder.")
    ap.add_argument("--eta", type=float, default=0.0105, help="eta for the checks (default: the closed-form pre-check)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--policies", default="const_11001,const_11111")
    args = ap.parse_args()

    from case_study.calibration import build_calibration, build_calibration_r1
    from case_study.case_study_problem import CaseStudyProblem
    from rl.evaluation import episode_seed_for
    from rl.policies import get_policy

    torch.set_num_threads(1)
    prob = CaseStudyProblem.from_calibration(build_calibration_r1(args.eta), "flu_2022_23_r1", seed=42)
    redraw = CaseStudyProblem.from_calibration(build_calibration_r1(args.eta, "graph_redraw"), "redraw", seed=42)
    old = CaseStudyProblem.from_calibration(build_calibration(eta_mode="empirical", include_mortality=True),
                                            "submitted_instance", seed=42)
    seeds = [episode_seed_for(42, 90_000 + k) for k in range(args.seeds)]   # outside every result block
    redraw_seeds = [episode_seed_for(42, 90_000 + k) for k in range(2)]      # two episodes, whatever --seeds is

    inst = check_instance(prob, seeds)
    print(f"instance: exact initial counts {'OK' if inst['exact_counts_ok'] else 'FAILED'}; "
          f"{inst['distinct_graphs']} distinct graph(s) over {len(seeds)} episodes (expected 1)")
    ok = inst["exact_counts_ok"] and inst["distinct_graphs"] == 1
    for name, p in (("graph_redraw variant", redraw), ("submitted instance (no graph_seed)", old)):
        n = len({_state_hash(_graph_of(p, s)) for s in redraw_seeds})
        ok &= n == 2
        print(f"{name}: {n} distinct graphs over 2 episodes (expected 2)")
    t_plain = t_rec = 0.0
    for pol_name in args.policies.split(","):
        for coverage_run in (False, True):
            for seed in seeds:
                r = check_recorder_identity(prob, get_policy(pol_name), seed, coverage_run)
                ok &= r["identical"] and r["totals_ok"] and r["illness_identity_ok"]
                t_plain, t_rec = t_plain + r["time_plain"], t_rec + r["time_recorder"]
                print(f"{pol_name} {'coverage' if coverage_run else 'cost'} run, {r['epochs']} epochs: "
                      f"identical={r['identical']} totals={r['totals_ok']} illness={r['illness_identity_ok']}")
    print(f"recorder overhead: {100 * (t_rec / t_plain - 1):+.1f}% of the plain episode time")
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


def _graph_of(problem, seed):
    env = make_env_r1(problem, recorder=False)
    env.reset(seed=seed)
    return env.sim_env.data.edge_index


if __name__ == "__main__":
    main()
