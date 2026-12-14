"""
Mean-field validation at the experimental sizes (revision 1).

    python -m revision1.meanfield_validation --build-set          # build the instance set (once)
    python -m revision1.meanfield_validation --cell renyi 1000    # run one (topology, N) cell
    python -m revision1.meanfield_validation --test --out DIR     # tiny run: 1 draw, N = 100, 5 episodes

Instances: 5 parameter draws from the training ranges (R0 filter [1, 3],
G = 5 groups), each combined with 3 topologies (renyi, barabasi, expo) and
N in {100, 300, 500, 1000, 2000}. Within a draw only N and the topology
change: the group parameters (beta, delta, gamma, d per group) are drawn once
per draw and written into every instance of the draw (FixedGroupSim), and the
initial compartment shares are the draw's Dirichlet shares with the infected
share capped at 0.10 (the excess goes to S). Rebuild an instance with
make_env(problem), not with problem.create_env() alone.

The R0 filter uses the mean parameters, but the realized group parameters
are clamped at 0.01 and can make a draw subcritical. So a candidate draw is
kept only if rho_unvax (rl.theorem_analysis, realized group parameters on the
realized graph) exceeds RHO_MIN in all 15 of its instances; otherwise the next
candidate is tried. Each instance stores rho_unvax and lambda_max_A in its
metadata, and both go into the CSVs. On barabasi and expo they grow with N
(the hub degrees grow), so within a draw the regime is not fixed across N:
report rho_unvax with any trend in N.

Each instance runs under two fixed free/paid vectors held for all 50 epochs
(all paid "00000" and mixed "11000", 1 = free), with 100 stochastic episodes
and no early stop. Episode e uses the seed episode_seed_for(instance seed, e),
so both vectors see the same initial states and random numbers. The episodes
of a unit advance together (simulate); each one draws its random numbers from
its own simulator, so it follows the simulator's trajectory exactly, and every
unit checks episode 0 against the simulator's step().

From the realized initial state of every episode, three mean-field
predictions are integrated and then averaged over the episodes:
  node    node-level N-intertwined mean field (equations of environment_nimf.py),
          Euler steps of dt = 0.01
  group   group-level mean field of the network heuristic (its mixing matrix B
          and its step function), Euler steps of dt = 0.01
  coarse  the same group-level step with one Euler step per decision interval
          (tau = 1), which is what the heuristic uses in its lookahead

Outputs under EVAL_DIR/meanfield/ (or --out):
  parts/<topology>_N<N>/<instance>_<action>.csv  one part file per unit (instance, action)
  <topology>_N<N>_traj.csv      per-epoch rows, assembled from the parts
  <topology>_N<N>_metrics.csv   error metrics per (instance, action, method)
Read the CSVs with dtype={"action": str}, or "00000" becomes 0.

Trajectory rows: scope "all" (population) or "g0".."g4" (one group). For S, I
and V (shares): the episode mean, sd, 2.5 and 97.5 percentiles, and each
method's prediction. Cumulative new infections (S->I plus V->I) and
vaccinations per person, for scope "all" only (the simulator reports
population totals). "extinct" is the share of episodes with no one infected
in the scope at that epoch.

Metrics: RMSE over epochs 1..50 of the population S, I and V shares; the
signed relative error of the cumulative infections and vaccinations at epoch
50; the extinction share at epoch 50; mc_se_I, the root mean square over
epochs 1..50 of the Monte Carlo standard error of the mean infected share.
The coarse metrics run open loop from epoch 0 to 50. The heuristic restarts
from the realized state at every epoch and looks 10 epochs ahead, so the
error over epochs 1..10 (take it from the traj CSV) is closer to its working
error; do not call the 50-epoch number the heuristic's error.

Every unit is written atomically; a restart skips finished units, so an
interruption loses at most one unit (about 2 minutes at N = 2000).
"""

import argparse
import dataclasses
import functools
import os

# Runs on the CPU: the simulator's random numbers depend on the device
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environment import VaccineAllocationEnvironment  # noqa: E402
from params import (  # noqa: E402
    FEAT_BETA, FEAT_D, GROUP_PARAM_BETA, GROUP_PARAM_D, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA,
    NUM_COMPARTMENTS,
)
from rl.evaluation import ProblemSet, episode_seed_for  # noqa: E402
from rl.policies import MultiStepNetworkHeuristicPolicy  # noqa: E402
from rl.theorem_analysis import compute_theorem_quantities  # noqa: E402
from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text  # noqa: E402

SET_NAME = "meanfield_validation"
DRAW_SEED = 990001          # instance seeds 990001 + 1000 d + 100 t + j, disjoint from other sets
N_DRAWS = 5
N_CANDIDATES = 20           # candidate draws screened for RHO_MIN
R0_RANGE = (1.0, 3.0)
RHO_MIN = 1.2               # a draw needs rho_unvax > RHO_MIN in every instance
I0_CAP = 0.10
TOPOLOGIES = ("renyi", "barabasi", "expo")
SIZES = (100, 300, 500, 1000, 2000)
ACTIONS = ("00000", "11000")
EPISODES = 100
METHODS = ("node", "group", "coarse")
OUT_DIR = EVAL_DIR / "meanfield"


# ---------------------------------------------------------------- instances

class FixedGroupSim(VaccineAllocationEnvironment):
    """Simulator with given group parameters, so all instances of a draw share them."""

    def __init__(self, group_values, **kwargs):
        self.group_values = group_values  # [K, 4]: beta, delta, gamma, d
        super().__init__(**kwargs)

    def _build_graph(self):
        super()._build_graph()
        v = torch.tensor(self.group_values, dtype=torch.float32, device=self.device)
        self.group_params[:, GROUP_PARAM_BETA:GROUP_PARAM_D + 1] = v
        self.data.x[:, FEAT_BETA:FEAT_D + 1] = v[self.group_assignment]


def make_env(problem):
    """Gym environment of an instance, with the group parameters of its draw (validation
    set) or with the instance's own seeded group parameters (benchmark sets)."""
    env = problem.create_env(device=torch.device("cpu"))
    if "group_values" in problem.metadata:
        env.sim_env_cls = functools.partial(FixedGroupSim, group_values=problem.metadata["group_values"])
    return env


def draw_group_values(p, rng):
    """Group parameters [K, 4] (beta, delta, gamma, d), drawn as the simulator draws them."""
    beta = np.maximum(rng.normal(p.beta_mean, p.beta_std, p.K), 0.01)
    delta = np.maximum(rng.normal(p.delta_mean, p.delta_std, p.K), 0.01)
    d = np.maximum(rng.normal(p.d_mean, p.d_std, p.K), 0.01)
    return np.stack([beta, delta, p.gamma_beta_ratio * beta, d], axis=1).tolist()


def build_problems(n_draws=N_DRAWS, sizes=SIZES):
    """Instances of the first n_draws candidate draws with rho_unvax > RHO_MIN in
    all their instances (every topology and every N in SIZES, whatever `sizes`)."""
    candidates = ProblemSet.generate_random(n_problems=N_CANDIDATES, seed=DRAW_SEED, r0_range=R0_RANGE,
                                            N=(1000, 1000), K=(5, 5))
    problems, d = [], 0
    for i, base in enumerate(candidates):
        group_values = draw_group_values(base, np.random.default_rng([DRAW_SEED, i]))
        init_I = min(base.init_I, I0_CAP)
        draw = []
        for t, topology in enumerate(TOPOLOGIES):
            for j, n in enumerate(SIZES):
                p = dataclasses.replace(
                    base, problem_id=f"mf_d{d}_{topology}_N{n}",
                    seed=DRAW_SEED + 1000 * d + 100 * t + j,
                    N=n, network_type=topology,
                    init_S=base.init_S + base.init_I - init_I, init_I=init_I,
                    metadata=dict(draw=d, candidate=i, group_values=group_values))
                env = make_env(p)
                env.reset(seed=p.seed)  # the graph and groups depend only on p.seed
                q = compute_theorem_quantities(env)
                p.metadata.update(rho_unvax=q["rho_unvax"], lambda_max_A=q["lambda_max_A"])
                draw.append(p)
        rho = min(p.metadata["rho_unvax"] for p in draw)
        if not rho > RHO_MIN:
            print(f"candidate draw {i} rejected: smallest rho_unvax {rho:.2f} <= {RHO_MIN}", flush=True)
            continue
        problems += [p for p in draw if p.N in sizes]
        d += 1
        if d == n_draws:
            return problems
    raise SystemExit(f"only {d} of {N_CANDIDATES} candidate draws have rho_unvax > {RHO_MIN}")


def build_set():
    target = SETS_DIR / f"{SET_NAME}.pkl"
    if target.exists():
        print(f"{target} exists; nothing to do.")
        return
    ps = ProblemSet(problems=build_problems(), name=SET_NAME,
                    description="Mean-field validation: 5 draws x 3 topologies x 5 sizes",
                    metadata=dict(draw_seed=DRAW_SEED, r0_range=R0_RANGE, i0_cap=I0_CAP, rho_min=RHO_MIN))
    # Write into a temporary folder, then move the finished files into place
    tmp_dir = SETS_DIR / "_tmp_meanfield"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    ps.save(tmp_dir / SET_NAME)
    os.replace(tmp_dir / f"{SET_NAME}.json", SETS_DIR / f"{SET_NAME}.json")
    os.replace(tmp_dir / f"{SET_NAME}.pkl", target)  # the .pkl marks completion
    shutil.rmtree(tmp_dir)
    for p in ps.problems[::len(TOPOLOGIES) * len(SIZES)]:
        rho = [q.metadata["rho_unvax"] for q in ps.problems if q.metadata["draw"] == p.metadata["draw"]]
        print(f"draw {p.metadata['draw']}: R0 {p.R0:.2f}, rho_unvax {min(rho):.2f}-{max(rho):.2f}, "
              f"init S/I/V {p.init_S:.3f}/{p.init_I:.3f}/{p.init_V:.3f}, e {p.e:.2f}, p_paid {p.p_paid:.2f}, "
              f"d_mean {p.d_mean:.2f}")


# ---------------------------------------------------------------- simulation

def state_shares(se):
    """[1 + K, 3]: S, I, V shares of the population (row 0) and of each group."""
    x = se.data.x[:, :NUM_COMPARTMENTS]
    counts = torch.zeros(se.K, NUM_COMPARTMENTS).index_add_(0, se.group_assignment, x)
    return torch.cat([counts.sum(0, keepdim=True) / se.N, counts / se.group_sizes[:, None]]).numpy()


def simulator_episode(env, problem, bits, ep):
    """One episode with the simulator's own step(): shares [M+1, 1+K, 3] and
    cumulative new infections and vaccinations per person [M+1, 2]."""
    M, N = problem.max_steps, problem.N
    env.reset(seed=episode_seed_for(problem.seed, ep))
    se = env.sim_env
    se.set_pricing_decision(bits)
    shares = np.zeros((M + 1, problem.K + 1, NUM_COMPARTMENTS))
    cum = np.zeros((M + 1, 2))
    shares[0] = state_shares(se)
    total = np.zeros(2)
    for m in range(1, M + 1):
        _, _, d = se.step(num_dt=env.decision_interval, return_details=True)
        total += (d["new_infections"] + d["new_breakthroughs"], d["new_vaccinations"])
        shares[m] = state_shares(se)
        cum[m] = total / N
    return shares, cum


def simulate(env, problem, bits, episodes):
    """Stochastic episodes, all advanced together (the simulator's step() runs
    one episode at a time and costs about 4 s per episode in call overhead).

    Episode e starts from the simulator built with its episode seed and, in
    every sub-step, draws the 4 x N uniforms of _execute_transitions from that
    simulator's generator in the same order; the transition probabilities are
    written as in _compute_transition_probabilities. Episode 0 is checked
    against step() in run_unit.

    Returns shares [E, M+1, 1+K, 3], cumulative new infections (S->I plus
    V->I) and vaccinations per person [E, M+1, 2], initial states [E, N, 3].
    """
    gens, x0 = [], []
    for ep in range(episodes):
        env.reset(seed=episode_seed_for(problem.seed, ep))
        gens.append(env.sim_env.torch_generator)
        x0.append(env.sim_env.data.x[:, :NUM_COMPARTMENTS].clone())
    se = env.sim_env  # the graph, groups and group parameters are the same in every episode
    se.set_pricing_decision(bits)
    E, N, K, M, dt = episodes, se.N, se.K, problem.max_steps, se.dt
    g = se.group_assignment
    beta = se.group_params[g, GROUP_PARAM_BETA]
    gamma = se.group_params[g, GROUP_PARAM_GAMMA]
    p_rec = 1 - torch.exp(-se.group_params[g, GROUP_PARAM_DELTA] * dt)
    vax_rate = se.e * torch.exp(-se.group_params[g, GROUP_PARAM_D] * se.effective_prices)
    p_vax = 1 - torch.exp(-vax_rate * dt)
    src, dst = se.data.edge_index.numpy()
    A_T = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(N, N))  # edge j -> i at [j, i]
    x0 = torch.stack(x0)
    S, I, V = (x0[..., c] > 0.5 for c in range(NUM_COMPARTMENTS))  # [E, N] each
    r = torch.empty(E, 4 * N)
    shares = np.zeros((E, M + 1, K + 1, NUM_COMPARTMENTS))
    cum = np.zeros((E, M + 1, 2))
    total = torch.zeros(2, E, dtype=torch.long)
    for m in range(M + 1):
        if m > 0:
            for _ in range(env.decision_interval):
                n_inf = torch.from_numpy(I.numpy().astype(np.float32) @ A_T)  # infected neighbours [E, N]
                p_inf = 1 - torch.exp(-(beta * n_inf) * dt)
                p_bt = 1 - torch.exp(-(gamma * n_inf) * dt)
                for e, gen in enumerate(gens):
                    r[e].uniform_(generator=gen)
                u = r.view(E, 4, N)  # order of draws: S->I, I->S, S->V, V->I
                infect = S & (u[:, 0] < p_inf)
                vax = S & ~infect & (u[:, 2] < p_vax)
                recover = I & (u[:, 1] < p_rec)
                bt = V & (u[:, 3] < p_bt)
                S = (S & ~infect & ~vax) | recover
                I = (I & ~recover) | infect | bt
                V = (V & ~bt) | vax
                total[0] += infect.sum(1) + bt.sum(1)
                total[1] += vax.sum(1)
        for c, y in enumerate((S, I, V)):
            counts = torch.zeros(E, K).index_add_(1, g, y.float())
            shares[:, m, 0, c] = (counts.sum(1) / N).numpy()
            shares[:, m, 1:, c] = (counts / se.group_sizes).numpy()
        cum[:, m] = total.T.numpy() / N
    return shares, cum, x0.numpy()


def node_mean_field(se, x0, M, steps, dt):
    """Node-level N-intertwined mean field from each initial state in x0 [E, N, 3].
    Same rates as the simulator; the E episodes are integrated together."""
    N, K, E = se.N, se.K, x0.shape[0]
    src, dst = se.data.edge_index.numpy()
    A = sp.csr_matrix((np.ones(len(src)), (dst, src)), shape=(N, N))
    g = se.group_assignment.numpy()
    gp = se.group_params.numpy().astype(np.float64)
    beta, delta, gamma = (gp[g, c][:, None] for c in (GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA))
    vax_rate = (se.e * np.exp(-gp[g, GROUP_PARAM_D] * se.effective_prices.numpy()))[:, None]
    group_mean = sp.csr_matrix((1.0 / np.bincount(g, minlength=K)[g], (g, np.arange(N))), shape=(K, N))
    q, k, b = (np.ascontiguousarray(x0[:, :, c].T, dtype=np.float64) for c in range(NUM_COMPARTMENTS))  # [N, E]
    shares = np.zeros((E, M + 1, K + 1, NUM_COMPARTMENTS))
    cum = np.zeros((E, M + 1, 2))
    total = np.zeros((2, E))
    for m in range(M + 1):
        if m > 0:
            for _ in range(steps):
                lam = A @ k                       # infected neighbours, in expectation
                inf_s = beta * q * lam
                inf_v = gamma * b * lam
                vax = vax_rate * q
                rec = delta * k
                q = q + dt * (rec - inf_s - vax)
                k = k + dt * (inf_s + inf_v - rec)
                b = b + dt * (vax - inf_v)
                total[0] += dt * (inf_s + inf_v).sum(0)
                total[1] += dt * vax.sum(0)
        for c, y in enumerate((q, k, b)):
            shares[:, m, 0, c] = y.mean(0)
            shares[:, m, 1:, c] = (group_mean @ y).T
        cum[:, m] = total.T / N
    return shares, cum


def group_mean_field(env, heur, init, bits, M, steps, tau):
    """Group-level mean field of the network heuristic from each initial group
    state init [E, K, 3], with `steps` Euler steps of length tau per epoch."""
    se = env.sim_env
    K, E = se.K, init.shape[0]
    gp = se.group_params
    params = dict(
        beta_g=gp[:, GROUP_PARAM_BETA], delta_g=gp[:, GROUP_PARAM_DELTA], gamma_g=gp[:, GROUP_PARAM_GAMMA],
        E_free=torch.full((K,), se.e), E_paid_g=se.e * torch.exp(-gp[:, GROUP_PARAM_D] * se.p_paid),
    )
    B = heur._compute_group_mixing_matrix(env)
    n_g = se.group_sizes
    acts = bits.long().expand(E, K)
    S, I, V = (torch.tensor(init[:, :, c], dtype=torch.float32) for c in range(NUM_COMPARTMENTS))
    shares = np.zeros((E, M + 1, K + 1, NUM_COMPARTMENTS))
    cum = np.zeros((E, M + 1, 2))
    total = torch.zeros(2, E)
    for m in range(M + 1):
        if m > 0:
            for _ in range(steps):
                S, I, V, U, H = heur._mean_field_step_batched(S, I, V, acts, B, params, tau)
                total[0] += (H * n_g).sum(-1)
                total[1] += (U * n_g).sum(-1)
        for c, y in enumerate((S, I, V)):
            shares[:, m, 0, c] = ((y * n_g).sum(-1) / se.N).numpy()
            shares[:, m, 1:, c] = y.numpy()
        cum[:, m] = total.T.numpy() / se.N
    return shares, cum


def unit_rows(problem, action, sim, cum, preds):
    """Per-epoch rows of one unit; preds maps method -> (shares, cum)."""
    E, M1, n_scopes, _ = sim.shape
    scope = np.tile(["all"] + [f"g{k}" for k in range(n_scopes - 1)], M1)
    df = pd.DataFrame(dict(
        instance=problem.problem_id, draw=problem.metadata.get("draw", -1), topology=problem.network_type,
        N=problem.N, rho_unvax=problem.metadata["rho_unvax"], lambda_max_A=problem.metadata["lambda_max_A"],
        action=action, epoch=np.repeat(np.arange(M1), n_scopes), scope=scope, n_episodes=E))
    lo, hi = np.percentile(sim, [2.5, 97.5], axis=0)
    for c, name in enumerate("SIV"):
        df[f"{name}_mean"] = sim[..., c].mean(0).ravel()
        df[f"{name}_sd"] = sim[..., c].std(0, ddof=1).ravel()
        df[f"{name}_lo"] = lo[..., c].ravel()
        df[f"{name}_hi"] = hi[..., c].ravel()
        for meth, (shares, _) in preds.items():
            df[f"{name}_{meth}"] = shares[..., c].mean(0).ravel()
    pop = scope == "all"
    for c, name in enumerate(("cuminf", "cumvax")):
        x = cum[..., c]
        values = dict(mean=x.mean(0), sd=x.std(0, ddof=1), lo=np.percentile(x, 2.5, axis=0),
                      hi=np.percentile(x, 97.5, axis=0))
        values.update({meth: p_cum[..., c].mean(0) for meth, (_, p_cum) in preds.items()})
        for stat, v in values.items():
            col = np.full(len(df), np.nan)
            col[pop] = v
            df[f"{name}_{stat}"] = col
    df["extinct"] = (sim[..., 1] == 0).mean(0).ravel()
    return df


def run_unit(problem, action, episodes, heur):
    env = make_env(problem)
    bits = torch.tensor([float(c) for c in action])
    M, steps, dt = problem.max_steps, problem.decision_interval, problem.dt
    t0 = time.time()
    sim, cum, x0 = simulate(env, problem, bits, episodes)
    t1 = time.time()
    init = sim[:, 0, 1:, :]  # realized initial group shares [E, K, 3]
    block = max(1, 50_000 // problem.N)  # blocks of episodes keep the [N, block] arrays in the CPU cache
    node = [node_mean_field(env.sim_env, x0[s:s + block], M, steps, dt) for s in range(0, episodes, block)]
    preds = {
        "node": tuple(np.concatenate(p) for p in zip(*node)),
        "group": group_mean_field(env, heur, init, bits, M, steps, dt),
        "coarse": group_mean_field(env, heur, init, bits, M, 1, steps * dt),
    }
    t2 = time.time()
    ref_shares, ref_cum = simulator_episode(env, problem, bits, 0)
    if not (np.array_equal(ref_shares, sim[0]) and np.array_equal(ref_cum, cum[0])):
        raise SystemExit(f"{problem.problem_id} {action}: episode 0 differs from the simulator's step()")
    print(f"  {problem.problem_id} {action}: {episodes} episodes in {t1 - t0:.1f} s, mean field "
          f"{t2 - t1:.1f} s, check against step() {time.time() - t2:.1f} s", flush=True)
    return unit_rows(problem, action, sim, cum, preds)


# ---------------------------------------------------------------- metrics and cells

def cell_metrics(traj):
    rows = []
    pop = traj[traj.scope == "all"]
    for (instance, action), d in pop.groupby(["instance", "action"], sort=False):
        d = d.sort_values("epoch")
        last, e = d.iloc[-1], d[d.epoch > 0]
        for meth in METHODS:
            rows.append(dict(
                instance=instance, draw=last.draw, topology=last.topology, N=last.N, action=action,
                method=meth, n_episodes=last.n_episodes,
                rmse_S=float(np.sqrt(((e[f"S_{meth}"] - e.S_mean) ** 2).mean())),
                rmse_I=float(np.sqrt(((e[f"I_{meth}"] - e.I_mean) ** 2).mean())),
                rmse_V=float(np.sqrt(((e[f"V_{meth}"] - e.V_mean) ** 2).mean())),
                relerr_inf=last[f"cuminf_{meth}"] / last.cuminf_mean - 1,
                relerr_vax=last[f"cumvax_{meth}"] / last.cumvax_mean - 1,
                extinct50=last.extinct, rho_unvax=last.rho_unvax, lambda_max_A=last.lambda_max_A,
                mc_se_I=float(np.sqrt((e.I_sd ** 2 / e.n_episodes).mean())),
                cuminf_sim=last.cuminf_mean, cumvax_sim=last.cumvax_mean,
            ))
    return pd.DataFrame(rows)


def run_cell(problems, topology, n, out_dir, episodes):
    name = f"{topology}_N{n}"
    metrics_file = out_dir / f"{name}_metrics.csv"
    if metrics_file.exists():
        print(f"{metrics_file} exists; nothing to do.")
        return
    cell = [p for p in problems if p.network_type == topology and p.N == n]
    if not cell:
        raise SystemExit(f"no instances for {name}")
    heur = MultiStepNetworkHeuristicPolicy()
    parts = []
    for prob in cell:
        for action in ACTIONS:
            part = out_dir / "parts" / name / f"{prob.problem_id}_{action}.csv"
            parts.append(part)
            if part.exists():
                continue
            df = run_unit(prob, action, episodes, heur)
            if not atomic_write_text(part, df.to_csv(index=False)):
                raise SystemExit(f"could not write {part}")
        print(f"{name}: {prob.problem_id} done", flush=True)
    traj = pd.concat([pd.read_csv(p, dtype={"action": str}) for p in parts], ignore_index=True)
    if not atomic_write_text(out_dir / f"{name}_traj.csv", traj.to_csv(index=False)):
        raise SystemExit(f"could not write the trajectories of {name}")
    if not atomic_write_text(metrics_file, cell_metrics(traj).to_csv(index=False)):  # marks completion
        raise SystemExit(f"could not write {metrics_file}")
    print(f"{name} complete")


def run_bench(set_name, episodes):
    """Mean-field error on every instance of a benchmark set (does the error
    of the approximation explain where the learned policy gains on its teacher?)."""
    from revision1.evaluate_sets import load_set
    out_dir = OUT_DIR / "bench" / set_name
    metrics_file = out_dir / "metrics.csv"
    if metrics_file.exists():
        print(f"{metrics_file} exists; nothing to do.")
        return
    heur = MultiStepNetworkHeuristicPolicy()
    parts = []
    for prob in load_set(set_name):
        for action in ACTIONS:
            part = out_dir / "parts" / f"{prob.problem_id}_{action}.csv"
            parts.append(part)
            if part.exists():
                continue
            df = run_unit(prob, action, episodes, heur)
            if not atomic_write_text(part, df.to_csv(index=False)):
                raise SystemExit(f"could not write {part}")
    traj = pd.concat([pd.read_csv(p, dtype={"action": str}) for p in parts], ignore_index=True)
    if not atomic_write_text(out_dir / "traj.csv", traj.to_csv(index=False)):
        raise SystemExit(f"could not write the trajectories of {set_name}")
    if not atomic_write_text(metrics_file, cell_metrics(traj).to_csv(index=False)):  # marks completion
        raise SystemExit(f"could not write {metrics_file}")
    print(f"{set_name} complete")


def main():
    ap = argparse.ArgumentParser(description="Mean-field validation (revision 1)")
    ap.add_argument("--build-set", action="store_true", help="build the instance set once")
    ap.add_argument("--cell", nargs=2, metavar=("TOPOLOGY", "N"), help="run one (topology, N) cell")
    ap.add_argument("--test", action="store_true", help="tiny run: 1 draw, N = 100, 5 episodes")
    ap.add_argument("--out", help="output folder for --test")
    ap.add_argument("--bench", help="mean-field error on every instance of this benchmark set")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per unit for --bench")
    args = ap.parse_args()
    if args.bench:
        run_bench(args.bench, args.episodes)
    if args.build_set:
        build_set()
    if args.cell:
        set_file = SETS_DIR / f"{SET_NAME}.pkl"
        if not set_file.exists():
            raise SystemExit(f"{set_file} not found; run --build-set first")
        run_cell(ProblemSet.load(set_file).problems, args.cell[0], int(args.cell[1]), OUT_DIR, EPISODES)
    if args.test:
        if not args.out:
            ap.error("--test needs --out")
        problems = build_problems(n_draws=1, sizes=(100,))
        for topology in TOPOLOGIES:
            run_cell(problems, topology, 100, Path(args.out), 5)


if __name__ == "__main__":
    main()
