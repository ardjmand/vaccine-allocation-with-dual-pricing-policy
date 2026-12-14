"""
Model variants for robustness checks of modelling choices (revision 1).

Simulator variants (subclasses of VaccineAllocationEnvironment):

- ``sirv``:  recovery gives permanent immunity. A person who recovers moves
             I -> V and is never infected again. The V compartment then holds
             vaccinated people (breakthrough rate gamma_k) and recovered
             people (no breakthrough); the observation shows both as V, and
             the simulator keeps a per-person flag ``recovered``.
- ``btv``:   a person infected through a breakthrough (V -> I) returns to V
             on recovery; a person infected from S returns to S. People who
             are infected at the start count as infected from S.
- ``capXX``: at most floor(XX% of N) vaccinations, free and paid together,
             per decision interval (one call of step()). When the would-be
             vaccinations of a sub-step exceed the doses left, a uniformly
             random subset of exactly that size is vaccinated.

Pairing: every variant draws the base class's 4 x N uniforms per sub-step
from the simulator's generator, in the same order. SIR-V uses the base
breakthrough draw and drops the events of recovered people, so it takes no
extra draws. The dose cap takes N more uniforms every sub-step from a
dedicated generator (seeded from the episode's numpy generator), whether or
not the cap binds. So the number of
draws never depends on the action, and all policies see the same random
numbers within a variant. With a cap that never binds, the dose-cap
simulator reproduces the base simulator exactly.

Each variant has a matching network heuristic: the group-level mean field of
the published teacher (Euler steps, one step per decision interval) with the
variant's flows.

Usage. revision1.evaluate_sets cannot run variants (it has no hook for
sim_env_cls). A variant driver sets the simulator class as below and puts the
variant key in its output path, so that its part files never mix with
base-model results or with another variant's results:

    env = problem.create_env(device=torch.device("cpu"))
    env.sim_env_cls = VARIANTS["sirv"]          # before the first reset
    obs, _ = env.reset(seed=episode_seed)
    policy = MATCHING_HEURISTIC["sirv"]()       # network_heuristic_sirv, H = 10

VaccineAllocationGymEnv(..., sim_env_cls=VARIANTS["sirv"]) works the same way.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environment import VaccineAllocationEnvironment  # noqa: E402
from params import COMPARTMENT_I, COMPARTMENT_S, COMPARTMENT_V, GROUP_PARAM_FREE  # noqa: E402
from rl.policies import MultiStepNetworkHeuristicPolicy  # noqa: E402


# =============================================================================
# Simulator variants
# =============================================================================

class _VariantEnvironment(VaccineAllocationEnvironment):
    """Base-class transitions with three hooks: which vaccinations happen,
    which breakthroughs happen, and which recovering people return to V
    instead of S. With the default hooks it reproduces the base class exactly."""

    def _limit_vaccinations(self, will_vaccinate: torch.Tensor) -> torch.Tensor:
        return will_vaccinate

    def _allow_breakthroughs(self, will_breakthrough: torch.Tensor) -> torch.Tensor:
        """Breakthrough draws that become V -> I events (all of them in the base model)."""
        return will_breakthrough

    def _recovers_to_v(self, will_recover: torch.Tensor, will_breakthrough: torch.Tensor) -> torch.Tensor:
        """Recovering nodes that return to V (none in the base model)."""
        return torch.zeros_like(will_recover)

    def _execute_transitions(self, trans_probs):
        x = self.data.x
        is_S = x[:, COMPARTMENT_S] > 0.5
        is_I = x[:, COMPARTMENT_I] > 0.5
        is_V = x[:, COMPARTMENT_V] > 0.5

        # The base class's four draws, in the same order
        rand_S_to_I = torch.rand(self.N, device=self.device, generator=self.torch_generator)
        rand_I_to_S = torch.rand(self.N, device=self.device, generator=self.torch_generator)
        rand_S_to_V = torch.rand(self.N, device=self.device, generator=self.torch_generator)
        rand_V_to_I = torch.rand(self.N, device=self.device, generator=self.torch_generator)

        will_infect = is_S & (rand_S_to_I < trans_probs['S_to_I'])
        will_vaccinate = self._limit_vaccinations(is_S & ~will_infect & (rand_S_to_V < trans_probs['S_to_V']))
        will_recover = is_I & (rand_I_to_S < trans_probs['I_to_S'])
        will_breakthrough = self._allow_breakthroughs(is_V & (rand_V_to_I < trans_probs['V_to_I']))
        to_v = self._recovers_to_v(will_recover, will_breakthrough)

        is_free = self.group_params[self.group_assignment, GROUP_PARAM_FREE] > 0.5
        counts = {
            'S_to_I': will_infect.sum(),
            'S_to_V': will_vaccinate.sum(),
            'I_to_S': will_recover.sum(),  # every recovery, to S or V (step() reports it as new_recoveries)
            'V_to_I': will_breakthrough.sum(),
            'S_to_V_free': (will_vaccinate & is_free).sum(),
            'S_to_V_paid': (will_vaccinate & ~is_free).sum(),
        }

        x[will_infect, COMPARTMENT_S] = 0
        x[will_infect, COMPARTMENT_I] = 1
        x[will_vaccinate, COMPARTMENT_S] = 0
        x[will_vaccinate, COMPARTMENT_V] = 1
        x[will_recover, COMPARTMENT_I] = 0
        x[will_recover & ~to_v, COMPARTMENT_S] = 1
        x[to_v, COMPARTMENT_V] = 1
        x[will_breakthrough, COMPARTMENT_V] = 0
        x[will_breakthrough, COMPARTMENT_I] = 1
        return counts


class SIRVEnvironment(_VariantEnvironment):
    """Recovery I -> V instead of I -> S. Recovered people are immune: they
    stay in V and never have a breakthrough infection."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # True for a person who has recovered (immune, shown as V)
        self.recovered = torch.zeros(self.N, dtype=torch.bool, device=self.device)

    def _allow_breakthroughs(self, will_breakthrough):
        return will_breakthrough & ~self.recovered

    def _recovers_to_v(self, will_recover, will_breakthrough):
        self.recovered |= will_recover  # in place, so that a shallow copy of the simulator sees it
        return will_recover


class BreakthroughToVEnvironment(_VariantEnvironment):
    """People infected through a breakthrough (V -> I) return to V on recovery."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # True for an infected person whose infection was a breakthrough
        self.infected_from_v = torch.zeros(self.N, dtype=torch.bool, device=self.device)

    def _recovers_to_v(self, will_recover, will_breakthrough):
        to_v = will_recover & self.infected_from_v
        # In place, so that a shallow copy of the simulator sees the current flag
        self.infected_from_v &= ~will_recover
        self.infected_from_v |= will_breakthrough
        return to_v


class DoseCapEnvironment(_VariantEnvironment):
    """At most floor(cap_frac * N) vaccinations, free and paid together, per
    decision interval (per call of step()). Use make_dose_cap_env(cap_frac)."""

    cap_frac = 1.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dose_cap = int(self.cap_frac * self.N + 1e-9)  # floor, safe against float rounding
        # Dedicated stream: choosing who is vaccinated leaves the simulator's own stream untouched
        self.cap_generator = torch.Generator(device=self.device)
        self.cap_generator.manual_seed(int(self.np_rng.integers(0, 2**31)))
        self._doses_left = None

    def step(self, *args, **kwargs):
        self._doses_left = torch.tensor(self.dose_cap, device=self.device)
        return super().step(*args, **kwargs)

    def _limit_vaccinations(self, will_vaccinate):
        # N uniforms every sub-step, whether or not the cap binds
        u = torch.rand(self.N, device=self.device, generator=self.cap_generator)
        # Would-be vaccinees first, in random order; keep the first doses_left of them
        order = torch.argsort(u.masked_fill(~will_vaccinate, 2.0))
        rank = torch.empty_like(order)
        rank[order] = torch.arange(self.N, device=self.device)
        keep = will_vaccinate & (rank < self._doses_left)
        self._doses_left = self._doses_left - keep.sum()
        return keep


def make_dose_cap_env(cap_frac: float) -> type:
    """Simulator class with a cap of floor(cap_frac * N) vaccinations per decision interval."""
    return type(f"DoseCap{round(cap_frac * 100):02d}Environment", (DoseCapEnvironment,), {"cap_frac": cap_frac})


# =============================================================================
# Matching network heuristics
# =============================================================================

class _VariantHeuristic(MultiStepNetworkHeuristicPolicy):
    """Network heuristic whose group-level mean field follows a simulator variant.

    Same candidate actions, cost terms and discounting as the base class, with
    the published teacher's settings (Euler steps, one step per decision
    interval). A subclass gives the start state and one Euler step.
    """

    tag = ""

    def __init__(self, horizon: int = 10, discount: float = 0.99, max_enumerate: int = 6):
        super().__init__(horizon=horizon, discount=discount, max_enumerate=max_enumerate)
        self._sim = None

    @property
    def name(self) -> str:
        suffix = "" if self.horizon == 10 else f"_H{self.horizon}"
        return f"network_heuristic_{self.tag}{suffix}"

    def get_action(self, obs, env):
        self._sim = env.sim_env  # the rollout reads variant-specific state from the simulator
        return super().get_action(obs, env)

    def _start_state(self, S_g, I_g, V_g, N_g):
        return [S_g, I_g, V_g]

    def _euler_step(self, state, E, B_mat, p, tau, N_g):
        """One decision interval: returns (new state, vaccinations U, new infections H), as fractions."""
        raise NotImplementedError

    def _rollout_cost(self, S_g, I_g, V_g, N_g, action, B, params, tau):
        # The greedy search (K > max_enumerate) scores one action at a time
        return self._rollout_cost_batched(S_g, I_g, V_g, N_g, action.unsqueeze(0), B, params, tau)[0]

    def _rollout_cost_batched(self, S_g, I_g, V_g, N_g, actions, B_mat, params, tau):
        n = actions.size(0)
        E = torch.where(actions == 1, params['E_free'], params['E_paid_g'])  # [n, K] vaccination rates
        free = (actions == 1).float()
        state = [s.unsqueeze(0).expand(n, -1) for s in self._start_state(S_g, I_g, V_g, N_g)]
        total = torch.zeros(n, device=S_g.device)
        discount = 1.0
        for _ in range(self.horizon):
            state, U, H = self._euler_step(state, E, B_mat, params, tau, N_g)
            state = [s.clamp(0, 1) for s in state]
            norm = sum(state) + self.epsilon
            state = [s / norm for s in state]
            U, H = U * N_g, H * N_g
            step_cost = (params['c_I'] * H.sum(-1) + params['c_V'] * (U * free).sum(-1)
                         - params['p_paid'] * (U * (1 - free)).sum(-1))
            total = total + discount * step_cost
            discount *= self.discount
        return total


class SIRVHeuristic(_VariantHeuristic):
    """Four group states: S, I, V (vaccinated, open to breakthrough) and R
    (recovered, immune, shown as V). Recovery flows to R."""

    tag = "sirv"

    def _start_state(self, S_g, I_g, V_g, N_g):
        sim = self._sim
        rec = sim.data.x[:, COMPARTMENT_V] * sim.recovered.float()
        R = torch.zeros_like(S_g).scatter_add_(0, sim.group_assignment, rec) / N_g.clamp(min=1)
        return [S_g, I_g, V_g - R, R]

    def _euler_step(self, state, E, B_mat, p, tau, N_g):
        S, I, V, R = state
        L = I @ B_mat.T
        inf_S, inf_V, vax, rec = p['beta_g'] * S * L, p['gamma_g'] * V * L, E * S, p['delta_g'] * I
        new = [S - tau * (inf_S + vax),
               I + tau * (inf_S + inf_V - rec),
               V + tau * (vax - inf_V),
               R + tau * rec]
        return new, tau * vax, tau * (inf_S + inf_V)


class BTVHeuristic(_VariantHeuristic):
    """Four group states: S, I_S (infected from S), I_V (infected from V), V.
    I_S recovers to S and I_V recovers to V."""

    tag = "btv"

    def _start_state(self, S_g, I_g, V_g, N_g):
        sim = self._sim
        from_v = sim.data.x[:, COMPARTMENT_I] * sim.infected_from_v.float()
        I_V = torch.zeros_like(S_g).scatter_add_(0, sim.group_assignment, from_v) / N_g.clamp(min=1)
        return [S_g, I_g - I_V, I_V, V_g]

    def _euler_step(self, state, E, B_mat, p, tau, N_g):
        S, I_S, I_V, V = state
        L = (I_S + I_V) @ B_mat.T
        inf_S, inf_V, vax = p['beta_g'] * S * L, p['gamma_g'] * V * L, E * S
        rec_S, rec_V = p['delta_g'] * I_S, p['delta_g'] * I_V
        new = [S + tau * (rec_S - inf_S - vax),
               I_S + tau * (inf_S - rec_S),
               I_V + tau * (inf_V - rec_V),
               V + tau * (vax + rec_V - inf_V)]
        return new, tau * vax, tau * (inf_S + inf_V)


class DoseCapHeuristic(_VariantHeuristic):
    """Base mean field with the simulator's dose cap: when the expected
    vaccinations of an interval exceed the cap, every group's vaccinations
    shrink by the same factor."""

    tag = "cap"

    def _euler_step(self, state, E, B_mat, p, tau, N_g):
        S, I, V = state
        doses = tau * (E * S * N_g).sum(-1, keepdim=True)
        E = E * torch.clamp(self._sim.dose_cap / doses.clamp(min=self.epsilon), max=1.0)
        L = I @ B_mat.T
        inf_S, inf_V, vax, rec = p['beta_g'] * S * L, p['gamma_g'] * V * L, E * S, p['delta_g'] * I
        new = [S + tau * (rec - inf_S - vax),
               I + tau * (inf_S + inf_V - rec),
               V + tau * (vax - inf_V)]
        return new, tau * vax, tau * (inf_S + inf_V)


# One class per cap, so that each cap's results carry their own policy name.
# Both read the cap from the simulator.
class DoseCap05Heuristic(DoseCapHeuristic):
    tag = "cap05"


class DoseCap10Heuristic(DoseCapHeuristic):
    tag = "cap10"


# =============================================================================
# Registry
# =============================================================================

# Bound at module level under their own names, so that pickle can find them
DoseCap05Environment = make_dose_cap_env(0.05)
DoseCap10Environment = make_dose_cap_env(0.10)

VARIANTS = {
    'sirv': SIRVEnvironment,
    'btv': BreakthroughToVEnvironment,
    'cap05': DoseCap05Environment,
    'cap10': DoseCap10Environment,
}

# Policy class for each variant; calling it with no arguments gives horizon 10
MATCHING_HEURISTIC = {
    'sirv': SIRVHeuristic,
    'btv': BTVHeuristic,
    'cap05': DoseCap05Heuristic,
    'cap10': DoseCap10Heuristic,
}
