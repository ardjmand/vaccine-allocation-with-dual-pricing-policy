"""
Policies that decide on perturbed information while the simulator keeps the
true state (revision 1: edge perturbation, degraded information, misspecified
price sensitivity).

At each decision epoch the wrapper builds a proxy of the gym environment. Its
simulator is a shallow copy of the real one with a new contact graph, new node
states and/or new price sensitivities d_g. The observation is rebuilt from the
proxy with the gym environment's own ``_get_observation``. So a policy that
reads the observation (trained GNN policy) and a policy that reads the
simulator (network heuristic, threshold rule) see the same information. The
real environment and simulator are never modified.

Specs (combine with '+', for example 'misreport:0.1+delay:1'):
    none             no perturbation (the proxy shows the true information)
    rewire_deg:<f>   a fraction f of the undirected edges is rewired by
                     degree-preserving double-edge swaps; each selected edge is
                     in one swap, and a swap that would make a self-loop or a
                     duplicate edge is skipped
    rewire_rand:<f>  a fraction f of the undirected edges is replaced by
                     uniformly random node pairs; the edge count stays the same
                     (f = 1 gives an Erdos-Renyi graph with the same edge count)
    misreport:<f>    at each epoch each node, with probability f, reports one of
                     the two wrong compartments (uniformly); a new draw each epoch
    delay:1          the policy sees the node states of the previous epoch (at
                     epoch 0 the current ones); all other information is current;
                     with misreport also set, the delayed states are misreported
    dbias:<c>        every group's d_g is multiplied by c
    dnoise:<s>       each d_g is multiplied by an independent lognormal(0, s)
                     factor, fixed for the episode

Pairing: the graph and the d_g factors are drawn once per episode; the
misreports are drawn at every epoch with a fixed number of draws (2N). All
draws come from numpy Generators seeded from the episode seed (one stream per
perturbation kind), never from the simulator's generators. So every policy
sees the same simulator random numbers and the same perturbations.

    policy = wrap_policy(get_policy("network_heuristic"), "rewire_rand:1.0")
    policy.set_episode_seed(seed)       # before each episode
    result = evaluator.evaluate_episode(policy, env, seed=seed)

policy.name (here 'network_heuristic_H10__rewire_rand-1.0') is safe as a folder
name. set_instance passes through to the base policy; any other set-up of the
base policy (for example re-seeding a RandomPolicy) is done on policy.base.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from params import FEAT_D, GROUP_PARAM_D, NUM_COMPARTMENTS  # noqa: E402
from rl.policies import BasePolicy  # noqa: E402

KINDS = ("rewire_deg", "rewire_rand", "misreport", "delay", "dbias", "dnoise")
# One numpy stream per perturbation kind: combining specs does not change the
# draws of each kind.
EDGE_STREAM, STATE_STREAM, D_STREAM = 7101, 7102, 7103


def parse_spec(spec):
    """'misreport:0.1+delay:1' -> {'misreport': 0.1, 'delay': 1.0}; 'none' -> {}."""
    out = {}
    for part in spec.split("+"):
        if part == "none":
            continue
        kind, _, value = part.partition(":")
        if kind not in KINDS or kind in out or not value:
            raise ValueError(f"bad perturbation {part!r} in spec {spec!r}")
        out[kind] = float(value)
    ok = (not ("rewire_deg" in out and "rewire_rand" in out)
          and all(0.0 <= out[k] <= 1.0 for k in ("rewire_deg", "rewire_rand", "misreport") if k in out)
          and out.get("delay", 1.0) == 1.0 and out.get("dbias", 1.0) > 0.0 and out.get("dnoise", 0.0) >= 0.0)
    if not ok:
        raise ValueError(f"bad perturbation spec {spec!r}")
    return out


def _key(u, v):
    return (int(u), int(v)) if u < v else (int(v), int(u))


def undirected_edges(edge_index):
    """[m, 2] array of the undirected edges (u < v) of a symmetric edge_index."""
    ei = edge_index.cpu().numpy()
    return ei[:, ei[0] < ei[1]].T.copy()


def to_edge_index(edges, device):
    """Symmetric [2, 2m] edge_index from [m, 2] undirected edges."""
    e = torch.as_tensor(edges.T, dtype=torch.long, device=device)
    return torch.cat([e, e.flip(0)], dim=1)


def rewire_degree_preserving(edges, frac, rng):
    """Pair a random fraction of the edges and swap endpoints within each pair:
    (a,b),(c,d) -> (a,d),(c,b) or (a,c),(b,d), whichever is valid (random order)."""
    edges = edges.copy()
    m = len(edges)
    n_pairs = int(round(frac * m)) // 2
    order = rng.permutation(m)
    flip = rng.random(n_pairs) < 0.5
    present = {_key(u, v) for u, v in edges}
    for k in range(n_pairs):
        i, j = order[2 * k], order[2 * k + 1]
        (a, b), (c, d) = edges[i], edges[j]
        options = [((a, d), (c, b)), ((a, c), (b, d))]
        if flip[k]:
            options.reverse()
        for (u1, v1), (u2, v2) in options:
            k1, k2 = _key(u1, v1), _key(u2, v2)
            if u1 != v1 and u2 != v2 and k1 != k2 and k1 not in present and k2 not in present:
                present -= {_key(a, b), _key(c, d)}
                present |= {k1, k2}
                edges[i], edges[j] = k1, k2
                break
    return edges


def rewire_random(edges, frac, rng, n_nodes):
    """Replace a random fraction of the edges by uniformly random new node pairs
    (no self-loops, no duplicates); the other edges stay."""
    edges = edges.copy()
    m = len(edges)
    replaced = rng.permutation(m)[:int(round(frac * m))]
    keep = np.ones(m, dtype=bool)
    keep[replaced] = False
    present = {_key(u, v) for u, v in edges[keep]}
    for i in replaced:
        while True:
            u, v = rng.integers(0, n_nodes, size=2)
            if u != v and _key(u, v) not in present:
                break
        present.add(_key(u, v))
        edges[i] = _key(u, v)
    return edges


class PerturbedInfoPolicy(BasePolicy):
    """Runs ``base`` on a proxy environment that shows perturbed information."""

    def __init__(self, base, spec):
        self.base = base
        self.spec = spec
        self.perturb = parse_spec(spec)
        self._seed = None
        self._real_sim = None
        if hasattr(base, "set_instance"):  # per-instance tables (exact optimum)
            self.set_instance = base.set_instance

    @property
    def name(self):
        # No '|' or ':', which Windows does not allow in file or folder names
        return f"{self.base.name}__{self.spec.replace(':', '-')}"

    def set_episode_seed(self, seed):
        self._seed = int(seed)

    def reset(self):
        self.base.reset()
        self._real_sim = None

    def _start_episode(self, sim):
        if self._seed is None:
            raise RuntimeError(f"{self.name}: call set_episode_seed(seed) before each episode")
        seed, self._seed = self._seed, None
        p = self.perturb
        self._real_sim = sim
        self._edge_index = sim.data.edge_index
        if "rewire_deg" in p or "rewire_rand" in p:
            rng = np.random.default_rng([seed, EDGE_STREAM])
            edges = undirected_edges(sim.data.edge_index)
            if "rewire_deg" in p:
                edges = rewire_degree_preserving(edges, p["rewire_deg"], rng)
            else:
                edges = rewire_random(edges, p["rewire_rand"], rng, sim.N)
            self._edge_index = to_edge_index(edges, sim.data.edge_index.device)
        self._d_factor = None
        if "dbias" in p or "dnoise" in p:
            rng = np.random.default_rng([seed, D_STREAM])
            f = p.get("dbias", 1.0) * rng.lognormal(0.0, p.get("dnoise", 0.0), sim.K)
            self._d_factor = torch.as_tensor(f, dtype=sim.group_params.dtype, device=sim.group_params.device)
        self._state_rng = np.random.default_rng([seed, STATE_STREAM])
        self._prev_states = None
        # One proxy simulator for the whole episode. It stays alive, so its id()
        # (the network heuristic's cache key for the group mixing matrix) cannot
        # be taken by another object during the episode. A new episode gets a
        # new proxy, created while the old one is still alive, so the key changes.
        self._proxy_sim = copy.copy(sim)

    def _proxy_env(self, env):
        """Shallow copy of the gym env whose simulator shows the perturbed information.
        Call it once per decision: each call draws new misreports and moves the delay buffer."""
        sim, p = env.sim_env, self.perturb
        if sim is not self._real_sim:  # first epoch of a new episode
            self._start_episode(sim)
        x = sim.data.x.clone()
        shown = x[:, :NUM_COMPARTMENTS].clone()  # the simulator updates data.x in place
        if "delay" in p:
            shown, self._prev_states = (shown if self._prev_states is None else self._prev_states), shown
        if "misreport" in p:
            wrong = torch.from_numpy(self._state_rng.random(sim.N) < p["misreport"]).to(x.device)
            shift = torch.from_numpy(self._state_rng.integers(1, NUM_COMPARTMENTS, sim.N)).to(x.device)
            true_c = shown.argmax(dim=1)
            reported = torch.where(wrong, (true_c + shift) % NUM_COMPARTMENTS, true_c)
            shown = torch.nn.functional.one_hot(reported, NUM_COMPARTMENTS).to(x.dtype)
        x[:, :NUM_COMPARTMENTS] = shown
        gp = sim.group_params.clone()  # current free/paid column included
        proxy = self._proxy_sim
        # Take every current attribute of the real simulator (it rebinds some of
        # them, for example effective_prices), then set the perturbed ones below
        proxy.__dict__.update(sim.__dict__)
        if self._d_factor is not None:
            gp[:, GROUP_PARAM_D] *= self._d_factor
            x[:, FEAT_D] *= self._d_factor[sim.group_assignment]
            w = sim.group_sizes
            # the instance-level mean d (an observation feature) moves with the group-size-weighted mean
            proxy.d_mean = sim.d_mean * float((w * gp[:, GROUP_PARAM_D]).sum()
                                              / (w * sim.group_params[:, GROUP_PARAM_D]).sum())
        proxy.data = Data(x=x, edge_index=self._edge_index)
        proxy.group_params = gp
        penv = copy.copy(env)  # fresh each epoch: step counter and cumulative cost are current
        penv.sim_env = proxy
        return penv

    def get_action(self, obs, env):
        penv = self._proxy_env(env)
        return self.base.get_action(penv._get_observation(), penv)


def wrap_policy(policy, spec):
    """Policy that decides on the information described by ``spec`` (see module doc)."""
    return PerturbedInfoPolicy(policy, spec)
