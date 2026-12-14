"""
Exact optimal policy on small instances.

For N individuals (3^N joint states) and G groups (2^G actions) the SIV model
is a continuous-time Markov chain. Within a decision interval of length tau
the action is fixed, so the transition matrix is P_a = expm(Q_a tau) and the
expected cost of the interval is r_a = int_0^tau expm(Q_a s) c_a ds, where
c_a is the cost rate. Both come from uniformization. Backward induction over
the M decision epochs gives the optimal (non-stationary, full-information)
policy and its expected cost. As in the simulator, an episode ends at a
decision epoch (after the first one) when no one is infected.

    python -m revision1.exact_small --build      # build the small instances
    python -m revision1.exact_small --solve      # solve every instance (part files)
    python -m revision1.exact_small --fixed      # exact cost of every constant action vector (part files)

Outputs: RUNS_ROOT/eval/exact/<instance>.npz (value at time 0 for every
state, the optimal action table) and <instance>.json (expected optimal cost
from the instance's initial distribution).
With --fixed: RUNS_ROOT/eval/exact/fixed_<instance>.json, the exact expected cost, from the same
initial distribution, of holding each of the 2^G constant action vectors at every epoch (keys are
bit strings, group 0 first, as in const_<bits>).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.settings import EVAL_DIR, SETS_DIR, atomic_write_text  # noqa: E402

SMALL_SET = "small_exact"
OUT_DIR = EVAL_DIR / "exact"


def build_small_set(n=20, seed=880001):
    from rl.evaluation import ProblemSet
    target = SETS_DIR / f"{SMALL_SET}.pkl"
    if target.exists():
        print(f"{target} exists")
        return
    ps = ProblemSet.generate_random(
        n_problems=n, seed=seed, name=SMALL_SET, r0_range=(0.8, 3.0),
        N=(10, 10), K=(3, 3), avg_deg=(2.0, 4.0),
    )
    for p in ps.problems:
        p.problem_id = p.problem_id.replace("random_", "small_")
    ps.save(SETS_DIR / SMALL_SET)


def instance_arrays(problem):
    """Realized graph, groups and parameters of a problem (seeded structure)."""
    from params import GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D
    import torch
    env = problem.create_env(device=torch.device("cpu"))
    env.reset(seed=0)  # the structure does not depend on the episode seed
    se = env.sim_env
    N, K = se.N, se.K
    A = np.zeros((N, N), dtype=np.int64)
    ei = se.data.edge_index.cpu().numpy()
    A[ei[1], ei[0]] = 1
    gp = se.group_params.cpu().numpy()
    return dict(
        N=N, K=K, A=A, group=se.group_assignment.cpu().numpy(),
        beta=gp[:, GROUP_PARAM_BETA], delta=gp[:, GROUP_PARAM_DELTA],
        gamma=gp[:, GROUP_PARAM_GAMMA], d=gp[:, GROUP_PARAM_D],
        eta=float(se.e), p=float(se.p_paid), c_I=float(se.C_illness), c_V=float(se.C_free_vax),
        tau=env.decision_interval * se.dt, M=problem.max_steps,
        init=np.array([problem.init_S, problem.init_I, problem.init_V]),
    )


def build_generators(inst):
    """Infection/recovery generator (action-free) and per-group vaccination parts."""
    N, K = inst["N"], inst["K"]
    n_states = 3 ** N
    digits = np.zeros((n_states, N), dtype=np.int8)
    idx = np.arange(n_states)
    for i in range(N):
        digits[:, i] = (idx // 3 ** i) % 3
    pow3 = 3 ** np.arange(N)
    is_I = (digits == 1).astype(np.int64)
    n_inf_nb = is_I @ inst["A"].T              # [states, N]: infected neighbours of node i
    g = inst["group"]
    rows, cols, vals = [], [], []
    inf_rate = np.zeros(n_states)               # expected new infections per unit time
    for i in range(N):
        S_i = digits[:, i] == 0
        I_i = digits[:, i] == 1
        V_i = digits[:, i] == 2
        r_si = inst["beta"][g[i]] * n_inf_nb[:, i] * S_i
        r_is = inst["delta"][g[i]] * I_i
        r_vi = inst["gamma"][g[i]] * n_inf_nb[:, i] * V_i
        for rate, delta_digit in ((r_si, 1), (r_is, -1), (r_vi, -1)):
            nz = np.nonzero(rate)[0]
            rows.append(nz)
            cols.append(nz + delta_digit * pow3[i])
            vals.append(rate[nz])
        inf_rate += r_si + r_vi
    Q_inf = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_states, n_states))
    # Vaccination S -> V of nodes in group k at unit rate
    M_vax, n_S_group = [], []
    for k in range(K):
        r, c = [], []
        cnt = np.zeros(n_states)
        for i in np.nonzero(g == k)[0]:
            S_i = np.nonzero(digits[:, i] == 0)[0]
            r.append(S_i)
            c.append(S_i + 2 * pow3[i])
            cnt[S_i] += 1
        r = np.concatenate(r) if r else np.zeros(0, dtype=np.int64)
        c = np.concatenate(c) if c else np.zeros(0, dtype=np.int64)
        M_vax.append(sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n_states, n_states)))
        n_S_group.append(cnt)
    no_infected = ~(digits == 1).any(axis=1)
    return dict(Q_inf=Q_inf, M_vax=M_vax, n_S_group=np.array(n_S_group), inf_rate=inf_rate,
                digits=digits, no_infected=no_infected)


def action_parts(inst, gen, a):
    """Generator Q_a (with diagonal) and cost rate c_a for action bits a (1 = free)."""
    K = inst["K"]
    vax = np.where(np.asarray(a) == 1, inst["eta"], inst["eta"] * np.exp(-inst["d"] * inst["p"]))
    Q = gen["Q_inf"].copy()
    cost = inst["c_I"] * gen["inf_rate"]
    for k in range(K):
        Q = Q + vax[k] * gen["M_vax"][k]
        unit = inst["c_V"] if a[k] == 1 else -inst["p"]
        cost = cost + unit * vax[k] * gen["n_S_group"][k]
    exit_rate = np.asarray(Q.sum(axis=1)).ravel()
    return Q.tocsr(), exit_rate, cost


class Uniformized:
    """P v and the interval cost for one action, by uniformization."""

    def __init__(self, Q, exit_rate, cost, tau, tol=1e-12):
        self.Lam = max(float(exit_rate.max()), 1e-9)
        self.U = (Q / self.Lam).tocsr()
        self.stay = 1.0 - exit_rate / self.Lam          # diagonal of I + Q/Lam
        lt = self.Lam * tau
        kmax = int(poisson.ppf(1 - tol, lt)) + 5
        self.w = poisson.pmf(np.arange(kmax + 1), lt)
        tail = 1.0 - np.cumsum(self.w)
        tail[tail < 0] = 0.0
        # r = (1/Lam) sum_k (1 - F(k)) Ubar^k c
        self.reward = self._series(cost, tail / self.Lam)

    def _apply(self, v):
        return self.U @ v + self.stay * v

    def _series(self, v, coeffs):
        out = coeffs[0] * v
        x = v
        for c in coeffs[1:]:
            x = self._apply(x)
            out = out + c * x
        return out

    def expect(self, v):
        return self._series(v, self.w)


def solve(inst, gen):
    K, M = inst["K"], inst["M"]
    actions = [tuple((j >> k) & 1 for k in range(K)) for j in range(2 ** K)]
    ops = [Uniformized(*action_parts(inst, gen, a), inst["tau"]) for a in actions]
    n_states = gen["digits"].shape[0]
    V = np.zeros(n_states)
    table = np.zeros((M, n_states), dtype=np.int8)
    for m in range(M - 1, -1, -1):
        W = np.where(gen["no_infected"], 0.0, V)        # episode ends at epoch m+1 if I = 0
        q = np.stack([op.reward + op.expect(W) for op in ops])  # [actions, states]
        best = q.argmin(axis=0)
        table[m] = best
        V = q[best, np.arange(n_states)]
    return V, table, actions


def fixed_costs(inst, gen):
    """Exact expected cost of each constant action vector held at every epoch: the backward
    recursion of solve() with one action, from the instance's initial distribution."""
    K, M = inst["K"], inst["M"]
    pi0 = initial_distribution(inst, gen)
    out = {}
    for j in range(2 ** K):
        a = tuple((j >> k) & 1 for k in range(K))
        op = Uniformized(*action_parts(inst, gen, a), inst["tau"])
        V = np.zeros(gen["digits"].shape[0])
        for _ in range(M):
            V = op.reward + op.expect(np.where(gen["no_infected"], 0.0, V))  # as in solve()
        out["".join(str(b) for b in a)] = float(pi0 @ V)
    return out


def initial_distribution(inst, gen):
    p = inst["init"]
    return np.prod(p[gen["digits"]], axis=1)


class ExactTablePolicy:
    """The exact optimal policy of a small instance, read from its solved table.

    Used inside the simulator (``evaluate_sets --policy exact_optimal``) to check
    the solver: its simulated mean cost should match the exact expected cost.
    """

    name = "exact_optimal"

    def __init__(self):
        self.table = None
        self.actions = None
        self.pow3 = None

    def set_instance(self, problem):
        z = np.load(OUT_DIR / f"{problem.problem_id}.npz")
        self.table, self.actions = z["table"], z["actions"]
        self.pow3 = None

    def reset(self):
        pass

    def get_action(self, obs, env):
        from params import NUM_COMPARTMENTS
        x = env.sim_env.data.x[:, :NUM_COMPARTMENTS].argmax(dim=1).cpu().numpy()
        if self.pow3 is None:
            self.pow3 = 3 ** np.arange(len(x))
        m = min(env._current_step, self.table.shape[0] - 1)
        return self.actions[self.table[m, int(x @ self.pow3)]].astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--fixed", action="store_true", help="exact cost of every constant action vector")
    args = ap.parse_args()
    if args.build:
        build_small_set()
    if args.solve:
        from rl.evaluation import ProblemSet
        ps = ProblemSet.load(SETS_DIR / f"{SMALL_SET}.pkl")
        for prob in ps:
            out = OUT_DIR / f"{prob.problem_id}.json"
            if out.exists():
                continue
            t0 = time.time()
            inst = instance_arrays(prob)
            gen = build_generators(inst)
            V0, table, actions = solve(inst, gen)
            pi0 = initial_distribution(inst, gen)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = OUT_DIR / f"{prob.problem_id}.tmp.npz"
            np.savez_compressed(tmp, V0=V0, table=table, actions=np.array(actions))
            tmp.replace(OUT_DIR / f"{prob.problem_id}.npz")
            res = dict(instance=prob.problem_id, expected_optimal_cost=float(pi0 @ V0),
                       seconds=time.time() - t0, n_states=int(len(V0)), M=inst["M"])
            atomic_write_text(out, json.dumps(res, indent=2))
            print(res, flush=True)
    if args.fixed:
        from rl.evaluation import ProblemSet
        for prob in ProblemSet.load(SETS_DIR / f"{SMALL_SET}.pkl"):
            out = OUT_DIR / f"fixed_{prob.problem_id}.json"
            if out.exists():
                continue
            t0 = time.time()
            inst = instance_arrays(prob)
            costs = fixed_costs(inst, build_generators(inst))
            res = dict(instance=prob.problem_id, expected_cost=costs, seconds=time.time() - t0, M=inst["M"])
            if not atomic_write_text(out, json.dumps(res, indent=2)):
                raise SystemExit(f"could not write {out}")
            print(res, flush=True)
    print("exact solver done")


if __name__ == "__main__":
    main()
