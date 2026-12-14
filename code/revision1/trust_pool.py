"""
Trust-label pool for trust-gated guidance.

    python -m revision1.trust_pool --chunk K     # K = 0..59: label pool seeds 500K .. 500K+499
    python -m revision1.trust_pool --assemble    # pool.csv and pool_meta.json from the 60 part files

Each pool seed is a training instance (the training env reset with that seed).
For each seed we run one episode of all-free (AF) and one of the network
heuristic with H = 10 and with H = 30, with common random numbers (the same
instance, initial state and simulator seed) and the evaluation's episode
settings (at most 50 epochs, ending at eradication). The label w_T = 1
(trusted) if teacher T is cheaper than AF on the planner's net cost AND under
the provision view (net cost + c_V x paid doses); ties are untrusted. Each row
also holds features of the initial state (FEATURES); their INSTANCE_VECTOR part
checks that no test instance repeats a pool instance.

Inside a chunk, the rows done so far are rewritten atomically after every seed
(inprogress_KKK.csv) and a restart resumes from them. The part file
part_KKK.csv appears atomically when the chunk is done; a rerun of a finished
chunk exits at once.

--assemble also runs the build check of Section 11.4 that no parameter vector
of U9 repeats the label pool. It refuses (and writes nothing) unless the 8 U9
sets exist in SETS_DIR, and it compares the realized instance vector
(INSTANCE_VECTOR) of each U9 instance with that of every pool row, after
rounding to 12 significant digits.
"""

import argparse
import hashlib
import json
import os
from datetime import datetime

if __name__ == "__main__":   # the simulator's random numbers depend on the device: CPU only (set before torch loads)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch

from params import (COMPARTMENT_I, COMPARTMENT_S, COMPARTMENT_V, GROUP_PARAM_BETA, GROUP_PARAM_D,
                    GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA)
from rl.evaluation import Evaluator, ProblemSet, episode_seed_for
from rl.gym_env import VaccineAllocationGymEnv
from rl.policies import AllFreePolicy, MultiStepNetworkHeuristicPolicy
from rl.theorem_analysis import compute_theorem_quantities
from revision1.settings import PROJECT_DIR, RUNS_ROOT, SETS_DIR, atomic_write_text

POOL_DIR = RUNS_ROOT / "trust" / "pool"
POOL_FILE = POOL_DIR / "pool.csv"
META_FILE = POOL_DIR / "pool_meta.json"
PUBLISHED_SETS_DIR = PROJECT_DIR / "outputs" / "eval" / "problem_sets"   # Sets A-E of the submitted paper

N_POOL, CHUNK, N_CHUNKS = 30_000, 500, 60
POOL_SEED, RG_SEED = 20261209, 20261210
TEACHERS = {"H10": 10, "H30": 30}

FEATURES = ["beta_mean", "delta_mean", "gamma_beta_ratio", "eta", "d_mean", "d_std", "p_paid", "c_I", "c_V",
            "avg_degree", "rho_unvax", "S0", "I0", "V0", "paid_uptake_mean", "m_net_H30", "m_prov_H30",
            "nfree_H30_s0"]
INSTANCE_VECTOR = ["beta_mean", "delta_mean", "gamma_beta_ratio", "d_mean", "d_std", "eta", "p_paid", "c_I", "c_V"]


def pool_seeds():
    """The 30,000 pool seeds: SeedSequence(20261209) words >= 10^7, first occurrence of each, in order."""
    words = np.random.SeedSequence(POOL_SEED).generate_state(40_000, dtype=np.uint32)
    seeds = list(dict.fromkeys(int(w) for w in words if w >= 10**7))
    assert len(seeds) >= N_POOL
    return seeds[:N_POOL]


def set_seeds():
    """Instance seeds of every problem set: the revision's sets (SETS_DIR and bench/) and the published Sets A-E."""
    runs = [*SETS_DIR.glob("*.pkl"), *(SETS_DIR / "bench").glob("*.pkl")]
    published = list(PUBLISHED_SETS_DIR.glob("*.pkl"))
    assert runs and published, f"problem sets missing under {SETS_DIR} or {PUBLISHED_SETS_DIR}"
    return {int(p.seed) for f in runs + published for p in ProblemSet.load(f).problems}


def label_env():
    """The training instance distribution (randomize=True, default ranges, decision interval 100) with the
    evaluation's episode settings (at most 50 epochs, ending at eradication), on the CPU."""
    return VaccineAllocationGymEnv(randomize=True, decision_interval=100, max_episode_steps=50,
                                   terminate_on_eradication=True, device=torch.device("cpu"))


def plan_costs(h, gym_env):
    """Mean-field discounted cost of each of the 2^K constant plans of heuristic h at the env's state: net
    view, and provision view (the cost line's price is p - c_V; the dynamics keep p)."""
    sim = gym_env.sim_env
    gp, K, dev = sim.group_params, sim.K, sim.device
    params = dict(beta_g=gp[:, GROUP_PARAM_BETA], delta_g=gp[:, GROUP_PARAM_DELTA], gamma_g=gp[:, GROUP_PARAM_GAMMA],
                  E_free=torch.full((K,), sim.e, device=dev), E_paid_g=sim.e * torch.exp(-gp[:, GROUP_PARAM_D] * sim.p_paid),
                  c_I=sim.C_illness, c_V=sim.C_free_vax, p_paid=sim.p_paid)
    tau = gym_env.decision_interval * sim.dt
    S, I, V, n_g = h._get_group_state(gym_env)
    B = h._compute_group_mixing_matrix(gym_env)
    acts = h._enumerate_actions(K, dev)
    net = h._rollout_cost_batched(S, I, V, n_g, acts, B, params, tau)
    prov = h._rollout_cost_batched(S, I, V, n_g, acts, B, dict(params, p_paid=sim.p_paid - sim.C_free_vax), tau)
    return acts.cpu().numpy(), net.cpu().double().numpy(), prov.cpu().double().numpy()


def features_at_s0(gym_env):
    """FEATURES at the env's current state; call right after env.reset(seed=...), before any step.

    Group quantities are unweighted means (and the population std) over the K groups. rho_unvax is kept to
    10 significant digits: ARPACK's random start vector depends on earlier calls in the process, which moves
    the last few bits."""
    sim = gym_env.sim_env
    gp = sim.group_params.cpu().double().numpy()
    beta, delta, gamma, d = gp[:, GROUP_PARAM_BETA], gp[:, GROUP_PARAM_DELTA], gp[:, GROUP_PARAM_GAMMA], gp[:, GROUP_PARAM_D]
    x = sim.data.x.cpu().double().numpy()
    acts, net, prov = plan_costs(MultiStepNetworkHeuristicPolicy(horizon=30, discount=0.99), gym_env)
    af, best = int(acts.sum(1).argmax()), int(net.argmin())
    rho = compute_theorem_quantities(gym_env)["rho_unvax"]
    return dict(
        beta_mean=float(beta.mean()), delta_mean=float(delta.mean()), gamma_beta_ratio=float((gamma / beta).mean()),
        eta=float(sim.e), d_mean=float(d.mean()), d_std=float(d.std()), p_paid=float(sim.p_paid),
        c_I=float(sim.C_illness), c_V=float(sim.C_free_vax), avg_degree=sim.data.edge_index.shape[1] / sim.N,
        rho_unvax=float(f"{rho:.10g}"), S0=float(x[:, COMPARTMENT_S].mean()), I0=float(x[:, COMPARTMENT_I].mean()),
        V0=float(x[:, COMPARTMENT_V].mean()), paid_uptake_mean=float(np.exp(-d * sim.p_paid).mean()),
        m_net_H30=float((net[af] - net[best]) / abs(net[af])), m_prov_H30=float((prov[af] - prov.min()) / abs(prov[af])),
        nfree_H30_s0=int(acts[best].sum()),
    )


def run_episode(policy, env, seed):
    """One episode as revision1.evaluate_sets runs it (Evaluator.evaluate_episode); returns the episode
    result and the per-policy values of a pool row."""
    e = Evaluator(None, device=torch.device("cpu"), verbose=False).evaluate_episode(
        policy, env, seed=seed, store_actions=True)
    return e, dict(
        net=e.total_cost, prov=e.total_cost + env.sim_env.C_free_vax * e.total_vaccinations_paid,
        illness_cost=e.illness_cost, free_vax_cost=e.free_vax_cost, paid_vax_revenue=e.paid_vax_revenue,
        vax_free=e.total_vaccinations_free, vax_paid=e.total_vaccinations_paid, episode_length=e.episode_length,
        free_share=float(np.asarray(e.actions, dtype=int).mean()),
    )


def label_seed(env, seed):
    """One pool row: the features at s_0, the paired AF, H10 and H30 episodes, and the trust labels."""
    env.reset(seed=seed)
    feats = features_at_s0(env)
    res = {"AF": run_episode(AllFreePolicy(), env, seed)[1]}
    for T, H in TEACHERS.items():   # a fresh teacher per episode
        res[T] = run_episode(MultiStepNetworkHeuristicPolicy(horizon=H, discount=0.99), env, seed)[1]
    row = dict(seed=seed)
    for T in TEACHERS:
        row[f"w_{T}"] = int(res[T]["net"] < res["AF"]["net"] and res[T]["prov"] < res["AF"]["prov"])
    row.update(feats)
    for p, r in res.items():
        row.update({f"{k}_{p}": v for k, v in r.items()})
    return row


def _rounded(values):
    return tuple(float(f"{v:.12g}") for v in values)


def u9_vectors(names):
    """(problem_id, INSTANCE_VECTOR part of features_at_s0 at episode 0, rounded) of every instance of the
    U9 sets `names`. The vector depends on the instance alone, not on the episode seed: the group parameters
    come from the structure seed (Problem.seed) and the scalars from the Problem; the episode seed sets only
    the initial state and the transitions (checked on 3 instances of each U9 set over 5 episode seeds)."""
    out = []
    for name in names:
        for prob in ProblemSet.load(SETS_DIR / f"{name}.pkl").problems:
            env = prob.create_env(torch.device("cpu"))
            env.reset(seed=episode_seed_for(prob.seed, 0))
            f = features_at_s0(env)
            out.append((prob.problem_id, _rounded(f[c] for c in INSTANCE_VECTOR)))
    return out


def _write(path, rows):
    if not atomic_write_text(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {path}")


def run_chunk(k):
    out, inprog = POOL_DIR / f"part_{k:03d}.csv", POOL_DIR / f"inprogress_{k:03d}.csv"
    if out.exists():
        inprog.unlink(missing_ok=True)
        print(f"chunk {k} is done")
        return
    seeds = pool_seeds()
    assert min(seeds) >= 10**7 and not set_seeds().intersection(seeds), "a pool seed is an instance seed of a set"
    seeds = seeds[CHUNK * k: CHUNK * (k + 1)]
    rows = pd.read_csv(inprog, float_precision="round_trip").to_dict("records") if inprog.exists() else []
    assert [r["seed"] for r in rows] == seeds[:len(rows)]
    env = label_env()
    for s in seeds[len(rows):]:
        rows.append(label_seed(env, s))
        _write(inprog, rows)
        print(f"chunk {k}: {len(rows)}/{len(seeds)} seeds", flush=True)
    _write(out, rows)
    inprog.unlink()
    print(f"chunk {k} complete")


def assemble():
    if META_FILE.exists():
        print(f"pool already assembled: {META_FILE.read_text(encoding='utf-8')}")
        return
    from revision1.make_sets import U9_SIZES   # here, not at the top: make_sets imports this module
    missing = [n for n in U9_SIZES if not (SETS_DIR / f"{n}.pkl").exists()]
    if missing:
        raise SystemExit(f"U9 sets missing in {SETS_DIR}: {missing}; the pool is checked against U9")
    parts = [POOL_DIR / f"part_{k:03d}.csv" for k in range(N_CHUNKS)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {N_CHUNKS} part files missing, e.g. {missing[:5]}")
    dfs = [pd.read_csv(p, float_precision="round_trip") for p in parts]
    assert all(len(df) == CHUNK for df in dfs)
    pool = pd.concat(dfs, ignore_index=True)
    assert pool["seed"].tolist() == pool_seeds()
    u9 = u9_vectors(U9_SIZES)
    pool_vectors = {_rounded(r) for r in pool[INSTANCE_VECTOR].itertuples(index=False)}
    hits = [(pid, v) for pid, v in u9 if v in pool_vectors]
    if hits:
        raise SystemExit(f"{len(hits)} U9 instance vector(s) repeat a pool row, e.g. {hits[0]}")
    n = len(pool)
    pi = {T: float(pool[f"w_{T}"].mean()) for T in TEACHERS}
    q = {T: float(pool.loc[pool[f"w_{T}"] == 1, f"free_share_{T}"].mean()) for T in TEACHERS}
    pool.insert(0, "idx", np.arange(n))
    pool.insert(pool.columns.get_loc("w_H30") + 1, "w_RG",
                (np.random.default_rng(RG_SEED).random(n) < pi["H10"]).astype(int))
    if not atomic_write_text(POOL_FILE, pool.to_csv(index=False, lineterminator="\n")):
        raise SystemExit(f"could not write {POOL_FILE}")
    meta = dict(n=n, pi_H10=pi["H10"], pi_H30=pi["H30"], q_H10=q["H10"], q_H30=q["H30"],
                n_trusted_H10=int(pool["w_H10"].sum()), n_trusted_H30=int(pool["w_H30"].sum()),
                pool_sha256=hashlib.sha256(POOL_FILE.read_bytes()).hexdigest(),
                created=datetime.now().isoformat(timespec="seconds"))
    if not atomic_write_text(META_FILE, json.dumps(meta, indent=2)):
        raise SystemExit(f"could not write {META_FILE}")
    print(f"pool of {n} seeds: pi_H10 = {pi['H10']:.4f}, pi_H30 = {pi['H30']:.4f}, "
          f"q_H10 = {q['H10']:.4f}, q_H30 = {q['H30']:.4f}; no parameter vector of the {len(u9)} U9 "
          f"instances repeats a pool row")


def main():
    ap = argparse.ArgumentParser(description="Trust-label pool for trust-gated guidance.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--chunk", type=int, choices=range(N_CHUNKS), metavar="K", help="label chunk K (0..59)")
    g.add_argument("--assemble", action="store_true", help="pool.csv and pool_meta.json from the part files")
    args = ap.parse_args()
    if args.assemble:
        assemble()
    else:
        torch.set_num_threads(1)
        run_chunk(args.chunk)


if __name__ == "__main__":
    main()
