#!/usr/bin/env python3
"""
Generate the manuscript evaluation problem sets and save them to disk.

Produces five sets in ``../outputs/eval/problem_sets/``:

  - set_A_main           : 100 random problems, R0 in [0.5, 3.0], mixed nets
  - set_B_stable         :  30 problems, unvaccinated R0 in [0.3, 0.9]
  - set_B_borderline     :  30 problems, post-vax spectral radius near 1
  - set_B_high_r0        :  30 problems, unvaccinated R0 in [2.0, 3.0]
  - set_C_threshold_grid :  36 problems, 6x6 grid over (d_mean, p_paid)
  - set_D_topology_grid  :  54 problems, (network_type x avg_deg) x 6 reps
  - set_E_scale_N300/500/1000/2000 : 4 x 20 = 80 problems

Each problem carries spectral and threshold quantities in ``Problem.metadata``
so downstream scripts can stratify by stability regime or by whether the
Theorem-2 price threshold is binding.

Run from ``code/``:

    python generate_problem_sets.py
    python generate_problem_sets.py --out-dir <dir> --c-blocks 5   # revision-1 sets

With the seeded instance structure (2026-11-30), every instance is fully
determined by its parameters and seed, so the theorem quantities stored here
describe exactly the instance that is evaluated. ``--c-blocks B`` builds Set C
as B replicated blocks of the 6 x 6 grid (block b uses base seed SEEDS['C'] + b).
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from rl.evaluation import Problem, ProblemSet
from rl.theorem_analysis import compute_theorem_quantities


OUT_DIR = Path("../outputs/eval/problem_sets")

# Generation seeds. Instance seeds are base + 1000 i, so sets whose bases share
# a residue mod 1000 share instance seeds. The published layout ("legacy")
# had such collisions; --unique-seeds gives every set its own residue.
SEEDS = {"B_stable": 1000, "B_borderline": 2000, "B_unstable": 3000,
         "C": 4000, "D": lambda rep: 5000 + rep * 100, "E": lambda j, N: 6000 + N}
UNIQUE_SEEDS = {"B_stable": 1011, "B_borderline": 2012, "B_unstable": 3013,
                "C": 4020, "D": lambda rep: 5030 + rep, "E": lambda j, N: 6050 + j}


def attach_quantities(problem_set, verbose=True):
    """Build each problem's env, compute theorem quantities, store in metadata."""
    if verbose:
        print(f"  Computing theorem quantities for {len(problem_set)} problems...")
    t0 = perf_counter()
    for i, problem in enumerate(problem_set.problems):
        env = problem.create_env()
        env.reset()
        q = compute_theorem_quantities(env)
        problem.metadata.update(q)
        del env
    if verbose:
        print(f"  done in {perf_counter()-t0:.1f}s")


def regime_summary(problem_set):
    """Return a short string summarizing regime labels across the set."""
    n = len(problem_set)
    n_erad = sum(1 for p in problem_set.problems
                 if p.metadata.get("eradication_guaranteed", False))
    n_stable = sum(1 for p in problem_set.problems
                   if p.metadata.get("dfe_locally_stable", False))
    n_threshold = sum(1 for p in problem_set.problems
                      if p.metadata.get("threshold_exists", False))
    rho_unvax = [p.metadata.get("rho_unvax", float("nan")) for p in problem_set.problems]
    rho_vax = [p.metadata.get("rho_vax", float("nan")) for p in problem_set.problems]
    mu = [p.metadata.get("mu", float("nan")) for p in problem_set.problems]
    return (
        f"  N={n}  eradication={n_erad}/{n}  DFE_stable={n_stable}/{n}  "
        f"threshold_binding={n_threshold}/{n}\n"
        f"  rho_unvax: min={np.nanmin(rho_unvax):.2f} med={np.nanmedian(rho_unvax):.2f} "
        f"max={np.nanmax(rho_unvax):.2f}\n"
        f"  rho_vax:   min={np.nanmin(rho_vax):.2f} med={np.nanmedian(rho_vax):.2f} "
        f"max={np.nanmax(rho_vax):.2f}\n"
        f"  mu:        min={np.nanmin(mu):.3f} med={np.nanmedian(mu):.3f} "
        f"max={np.nanmax(mu):.3f}"
    )


def build_set_A():
    print("\n[Set A] main benchmark: 100 problems, R0 in [0.5, 3.0], N=1000, K=5, mixed networks")
    s = ProblemSet.generate_random(
        n_problems=100,
        seed=42,
        name="set_A_main",
        r0_range=(0.5, 3.0),
        N=(1000, 1000),
        K=(5, 5),
    )
    attach_quantities(s)
    print(regime_summary(s))
    s.save(OUT_DIR / "set_A_main")
    return s


def build_set_B_stable():
    print("\n[Set B-stable] eradication regime by Theorem 1 (3): oversample, keep rho_unvax < 1")
    candidates = ProblemSet.generate_random(
        n_problems=600,
        seed=SEEDS["B_stable"],
        name="set_B_stable_raw",
        r0_range=(0.1, 1.2),
        N=(1000, 1000),
        K=(5, 5),
    )
    attach_quantities(candidates, verbose=True)
    keep = [p for p in candidates.problems
            if p.metadata.get("eradication_guaranteed", False)]
    keep = keep[:30]
    if len(keep) < 30:
        print(f"  WARNING: only {len(keep)} problems satisfied rho_unvax < 1")
    for i, p in enumerate(keep):
        p.problem_id = f"stable_{i:04d}"
    s = ProblemSet(problems=keep, name="set_B_stable",
                   description="Eradication regime (Theorem 1 part 3): rho(beta' A delta'^{-1}) < 1")
    print(regime_summary(s))
    s.save(OUT_DIR / "set_B_stable")
    return s


def build_set_B_borderline():
    print("\n[Set B-borderline] post-vax rho near 1: oversample then keep rho_vax in [0.7, 1.3]")
    candidates = ProblemSet.generate_random(
        n_problems=400,
        seed=SEEDS["B_borderline"],
        name="set_B_borderline_raw",
        r0_range=(0.8, 2.5),
        N=(1000, 1000),
        K=(5, 5),
    )
    attach_quantities(candidates, verbose=True)
    keep = [p for p in candidates.problems
            if 0.7 <= p.metadata.get("rho_vax", 0.0) <= 1.3]
    keep = keep[:30]
    if len(keep) < 30:
        print(f"  WARNING: only {len(keep)} problems matched rho_vax in [0.7, 1.3]")
    for i, p in enumerate(keep):
        p.problem_id = f"borderline_{i:04d}"
    s = ProblemSet(problems=keep, name="set_B_borderline",
                   description="Borderline-stability stratum: rho_vax in [0.7, 1.3]")
    print(regime_summary(s))
    s.save(OUT_DIR / "set_B_borderline")
    return s


def build_set_B_high_r0():
    print("\n[Set B-unstable] DFE-unstable regime by Theorem 1 (2): oversample, keep rho_vax > 1.3")
    candidates = ProblemSet.generate_random(
        n_problems=300,
        seed=SEEDS["B_unstable"],
        name="set_B_unstable_raw",
        r0_range=(1.5, 3.0),
        N=(1000, 1000),
        K=(5, 5),
    )
    attach_quantities(candidates, verbose=True)
    keep = [p for p in candidates.problems
            if p.metadata.get("rho_vax", 0.0) > 1.3]
    keep = keep[:30]
    if len(keep) < 30:
        print(f"  WARNING: only {len(keep)} problems satisfied rho_vax > 1.3")
    for i, p in enumerate(keep):
        p.problem_id = f"unstable_{i:04d}"
    s = ProblemSet(problems=keep, name="set_B_unstable",
                   description="DFE-unstable regime (Theorem 1 part 2 violated): rho(gamma' A delta'^{-1}) > 1.3")
    print(regime_summary(s))
    s.save(OUT_DIR / "set_B_unstable")
    return s


def build_set_C(blocks=1):
    # Calibrated to push rho_vax = gamma * lambda_max(A) / delta < 1 in most cells while
    # keeping rho_unvax > 1 (so the disease spreads without vaccination but the DFE is
    # locally stable, i.e., Theorem 2's threshold is well-defined). Reduces beta and
    # gamma_beta_ratio, raises delta, and uses a sparser average degree.
    print("\n[Set C] price-threshold grid: 6 x 6 over (d_mean, p_paid), N=1000, K=5, calibrated for DFE-stable cells")
    d_values = [0.2, 0.6, 1.0, 1.4, 1.8, 2.0]
    p_values = [1.0, 1.6, 2.2, 2.8, 3.4, 4.0]
    all_problems = []
    for b in range(blocks):
        sub = ProblemSet.generate_grid(
            param_grid={"d_mean": d_values, "p_paid": p_values},
            base_seed=SEEDS["C"] + b,
            name="set_C_threshold_grid",
            N=1000,
            K=5,
            d_std=0.5,
            beta_mean=0.04,
            beta_std=0.015,
            delta_mean=0.15,
            delta_std=0.03,
            gamma_beta_ratio=0.2,
            avg_deg=5.0,
            max_steps=50,
        )
        for i, p in enumerate(sub.problems):
            p.metadata["grid_d_mean"] = p.d_mean
            p.metadata["grid_p_paid"] = p.p_paid
            p.metadata["grid_block"] = b
            suffix = f"_b{b}" if blocks > 1 else ""
            p.problem_id = f"C_d{p.d_mean:.2f}_p{p.p_paid:.2f}_{i:03d}{suffix}"
            all_problems.append(p)
    s = ProblemSet(problems=all_problems, name="set_C_threshold_grid",
                   description=f"6 x 6 grid over (d_mean, p_paid), {blocks} block(s)")
    attach_quantities(s)
    print(regime_summary(s))
    s.save(OUT_DIR / "set_C_threshold_grid")
    return s


def build_set_D():
    print("\n[Set D] network topology x density: 3 x 3 grid x 6 replicate seeds = 54 problems")
    all_problems = []
    for rep in range(6):
        sub = ProblemSet.generate_grid(
            param_grid={
                "network_type": ["renyi", "barabasi", "expo"],
                "avg_deg": [4.0, 7.0, 10.0],
            },
            base_seed=SEEDS["D"](rep),
            name=f"set_D_rep{rep}",
            N=1000,
            K=5,
            d_std=0.5,
            max_steps=50,
        )
        for p in sub.problems:
            p.metadata["grid_network_type"] = p.network_type
            p.metadata["grid_avg_deg"] = p.avg_deg
            p.metadata["grid_rep"] = rep
            p.problem_id = f"D_{p.network_type}_deg{int(p.avg_deg)}_rep{rep}"
            all_problems.append(p)
    s = ProblemSet(problems=all_problems, name="set_D_topology_grid",
                   description="3 network types x 3 densities x 6 replicates")
    attach_quantities(s)
    print(regime_summary(s))
    s.save(OUT_DIR / "set_D_topology_grid")
    return s


def build_set_E():
    print("\n[Set E] scale generalization: 4 N values x 20 problems each (K=5)")
    all_sets = {}
    for j, N_val in enumerate([300, 500, 1000, 2000]):
        s = ProblemSet.generate_random(
            n_problems=20,
            seed=SEEDS["E"](j, N_val),
            name=f"set_E_scale_N{N_val}",
            r0_range=(0.5, 3.0),
            N=(N_val, N_val),
            K=(5, 5),
        )
        for p in s.problems:
            p.metadata["grid_N"] = N_val
        attach_quantities(s)
        print(f"  N={N_val}:")
        print(regime_summary(s))
        s.save(OUT_DIR / f"set_E_scale_N{N_val}")
        all_sets[N_val] = s
    return all_sets


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="where to write the sets")
    ap.add_argument("--c-blocks", type=int, default=1, help="replicated blocks of the Set C grid")
    ap.add_argument("--unique-seeds", action="store_true",
                    help="give every set its own seed residue (revision 1); Set A is unchanged")
    args = ap.parse_args()
    if args.unique_seeds:
        SEEDS.update(UNIQUE_SEEDS)
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_start = perf_counter()
    print(f"Output directory: {OUT_DIR.resolve()}")

    sets = {}
    sets["A"] = build_set_A()
    sets["B_stable"] = build_set_B_stable()
    sets["B_borderline"] = build_set_B_borderline()
    sets["B_high_r0"] = build_set_B_high_r0()
    sets["C"] = build_set_C(blocks=args.c_blocks)
    sets["D"] = build_set_D()
    sets["E"] = build_set_E()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total = 0
    for key, s in sets.items():
        if key == "E":
            for N_val, ssub in s.items():
                print(f"  {ssub.name:30s}  {len(ssub):4d} problems")
                total += len(ssub)
        else:
            print(f"  {s.name:30s}  {len(s):4d} problems")
            total += len(s)
    print(f"\n  TOTAL: {total} problems across all sets")
    print(f"  Wall-clock: {perf_counter() - t_start:.1f}s")
    print(f"  Files written under: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
