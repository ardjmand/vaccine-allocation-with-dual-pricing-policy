"""
Build the problem sets used by the revision-1 experiments.

Validation set V: 30 instances from the training distribution (R0 filter
[0.3, 3], N = 1000, G = 5), with instance seeds 777001 + 1000 i, disjoint
from the seeds of Sets A-E and from training. Checkpoint selection and the
training curves use V only; the benchmark sets are used for testing only.

Extra sets (built with --extra; each seed base has its own residue mod 1000, so no
instance seed is shared with Sets A-E or V):
- set_F_lowprev: 60 instances, initial infected share 0.5%, 2% or 5% (20 each),
  initial vaccinated share uniform on [0, 0.4], R0 filter [1.2, 3];
- set_G_K10, set_G_K15, set_G_K20: 20 instances each with G = 10, 15, 20 groups,
  N = 1000 (the network heuristic switches to greedy search for G > 6);
- set_E_scale_N5000, set_E_scale_N10000: 10 instances each.

Fresh test set U9: 704 instances that mirror U8
(set_A_prime, the three B strata, set_C_threshold_grid with 5 blocks, set_D_topology_grid,
set_E_scale_N1000, set_F_lowprev) with the same generators and arguments and new seed bases
3000401-3700418, whose residues mod 1000 (401-418) no earlier set uses. Sets X_A, X_B_stable,
X_B_borderline, X_B_unstable, X_C, X_D, X_E1000, X_F; instance IDs carry the prefix X.

Idempotent: an existing set is left unchanged.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.evaluation import ProblemSet  # noqa: E402
from revision1.settings import PROJECT_DIR, SETS_DIR  # noqa: E402

VAL_NAME = "val_V"
VAL_SEED = 777001
VAL_SIZE = 30


def build_validation_set():
    target = SETS_DIR / f"{VAL_NAME}.pkl"
    if target.exists():
        print(f"{target} exists; nothing to do.")
        return
    ps = ProblemSet.generate_random(
        n_problems=VAL_SIZE, seed=VAL_SEED, name=VAL_NAME, r0_range=(0.3, 3.0),
        N=(1000, 1000), K=(5, 5),
    )
    # Write into a temporary folder, then move the finished files into place
    tmp_dir = SETS_DIR / "_tmp_val"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    ps.save(tmp_dir / VAL_NAME)
    SETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_dir / f"{VAL_NAME}.json"), str(SETS_DIR / f"{VAL_NAME}.json"))
    shutil.move(str(tmp_dir / f"{VAL_NAME}.pkl"), str(target))  # the .pkl marks completion
    shutil.rmtree(tmp_dir)
    print(f"Built {VAL_NAME}: {len(ps)} instances, R0 stats {ps.metadata['r0_stats']}")


def _save(ps, name, folder=SETS_DIR):
    tmp_dir = folder / f"_tmp_{name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    ps.save(tmp_dir / name)
    shutil.move(str(tmp_dir / f"{name}.json"), str(folder / f"{name}.json"))
    shutil.move(str(tmp_dir / f"{name}.pkl"), str(folder / f"{name}.pkl"))
    shutil.rmtree(tmp_dir)
    print(f"Built {name}: {len(ps)} instances")


def build_extra_sets():
    import numpy as np
    SETS_DIR.mkdir(parents=True, exist_ok=True)
    if not (SETS_DIR / "set_F_lowprev.pkl").exists():
        ps = ProblemSet.generate_random(n_problems=60, seed=7070, name="set_F_lowprev", r0_range=(1.2, 3.0),
                                        N=(1000, 1000), K=(5, 5))
        rng = np.random.default_rng(7071)
        for i, prob in enumerate(ps.problems):
            i0 = [0.005, 0.02, 0.05][i // 20]
            v0 = float(rng.uniform(0.0, 0.4))
            prob.init_I, prob.init_V, prob.init_S = i0, v0, 1.0 - i0 - v0
            prob.metadata["init_I_level"] = i0
            prob.problem_id = f"F_I{i0:.3f}_{i:03d}"
        _save(ps, "set_F_lowprev")
    for K in (10, 15, 20):
        name = f"set_G_K{K}"
        if not (SETS_DIR / f"{name}.pkl").exists():
            ps = ProblemSet.generate_random(n_problems=20, seed=8000 + 5 * K, name=name, r0_range=(0.5, 3.0),
                                            N=(1000, 1000), K=(K, K))
            _save(ps, name)
    for j, N in enumerate((5000, 10000)):
        name = f"set_E_scale_N{N}"
        if not (SETS_DIR / f"{name}.pkl").exists():
            ps = ProblemSet.generate_random(n_problems=10, seed=9060 + j, name=name, r0_range=(0.5, 3.0),
                                            N=(N, N), K=(5, 5))
            _save(ps, name)


def build_a_prime():
    """Replication set A-prime (guidance tests): 300 new instances from the Set A
    generator (R0 filter [0.5, 3], N = 1000, G = 5), seed base 10143 (residue 143, unused by
    every other set), instance IDs Ap_0000-Ap_0299."""
    from generate_problem_sets import attach_quantities
    if (SETS_DIR / "set_A_prime.pkl").exists():
        print("set_A_prime exists; nothing to do.")
        return
    SETS_DIR.mkdir(parents=True, exist_ok=True)
    ps = ProblemSet.generate_random(n_problems=300, seed=10143, name="set_A_prime",
                                    r0_range=(0.5, 3.0), N=(1000, 1000), K=(5, 5))
    attach_quantities(ps)
    for i, p in enumerate(ps.problems):
        p.problem_id = f"Ap_{i:04d}"
    _save(ps, "set_A_prime")


# Fresh test set U9
U9_SIZES = {"X_A": 300, "X_B_stable": 30, "X_B_borderline": 30, "X_B_unstable": 30,
            "X_C": 180, "X_D": 54, "X_E1000": 20, "X_F": 60}
U9_SEEDS = {"A": 3000401, "B_stable": 3100402, "B_borderline": 3200403, "B_unstable": 3300404,
            "C": 3400405, "D": lambda rep: 3500410 + rep, "E": 3600416, "F": 3700417, "F_init_V": 3700418}
PUBLISHED_DIR = PROJECT_DIR / "outputs" / "eval" / "problem_sets"  # the published Sets A-E


def _generate_u9(name, scratch):
    """One U9 set, in memory, from the generator and arguments of its U8 twin with the U9 seed
    base. The generate_problem_sets builders also save their own copy, into `scratch`."""
    import numpy as np
    import generate_problem_sets as gps
    gps.OUT_DIR = scratch
    if name == "X_A":  # as build_a_prime
        ps = ProblemSet.generate_random(n_problems=300, seed=U9_SEEDS["A"], name=name,
                                        r0_range=(0.5, 3.0), N=(1000, 1000), K=(5, 5))
        gps.attach_quantities(ps)
        for i, p in enumerate(ps.problems):
            p.problem_id = f"Ap_{i:04d}"
    elif name.startswith("X_B_"):  # as generate_problem_sets --unique-seeds
        key = name[2:]
        gps.SEEDS[key] = U9_SEEDS[key]
        ps = {"B_stable": gps.build_set_B_stable, "B_borderline": gps.build_set_B_borderline,
              "B_unstable": gps.build_set_B_high_r0}[key]()
    elif name == "X_C":  # as generate_problem_sets --c-blocks 5
        gps.SEEDS["C"] = U9_SEEDS["C"]
        ps = gps.build_set_C(blocks=5)
    elif name == "X_D":
        gps.SEEDS["D"] = U9_SEEDS["D"]
        ps = gps.build_set_D()
    elif name == "X_E1000":  # as build_set_E, for N = 1000 only
        ps = ProblemSet.generate_random(n_problems=20, seed=U9_SEEDS["E"], name=name,
                                        r0_range=(0.5, 3.0), N=(1000, 1000), K=(5, 5))
        for i, p in enumerate(ps.problems):
            p.metadata["grid_N"] = 1000
            p.problem_id = f"E1000_{i:03d}"
        gps.attach_quantities(ps)
    else:  # X_F, as set_F_lowprev in build_extra_sets
        ps = ProblemSet.generate_random(n_problems=60, seed=U9_SEEDS["F"], name=name,
                                        r0_range=(1.2, 3.0), N=(1000, 1000), K=(5, 5))
        rng = np.random.default_rng(U9_SEEDS["F_init_V"])
        for i, prob in enumerate(ps.problems):
            i0 = [0.005, 0.02, 0.05][i // 20]
            v0 = float(rng.uniform(0.0, 0.4))
            prob.init_I, prob.init_V, prob.init_S = i0, v0, 1.0 - i0 - v0
            prob.metadata["init_I_level"] = i0
            prob.problem_id = f"F_I{i0:.3f}_{i:03d}"
    ps.name = name
    for p in ps.problems:
        p.problem_id = "X" + p.problem_id
    assert len(ps) == U9_SIZES[name], (name, len(ps))
    return ps


def instance_vector(p):
    """The realized instance of Problem p: N, K, the group parameters, p_paid, eta, C_illness,
    C_free_vax, the initial S/I/V shares and the number of edges, rounded to 12 significant digits.
    create_env draws the graph and the group parameters from the instance seed when it builds the
    env (a reset changes only the initial states), so no reset is needed."""
    import torch
    sim = p.create_env(torch.device("cpu")).sim_env
    values = [sim.N, sim.K, *sim.group_params.flatten().tolist(), sim.p_paid, sim.e, sim.C_illness,
              sim.C_free_vax, *(sim.init_compartments[c] for c in ("S", "I", "V")),
              sim.data.edge_index.shape[1] // 2]
    return tuple(float(f"{float(v):.12g}") for v in values)


def check_u9(u9, existing, pool):
    """Raise ValueError unless (1) every U9 instance seed is below 10**7 (label-pool seeds are at
    least 10**7) and none is a pool seed; (2) the U9 instance seeds are distinct and none is an
    instance seed of an existing set; (3) no realized instance (instance_vector) repeats within U9
    or matches one of an existing set (only existing instances with the N and K of a U9 instance
    can match, so only their envs are built); (4) no existing set uses a residue mod 1000 of a U9
    instance seed or of the init_V seed. The label pool is checked here by seed only, in (1). u9 and
    existing map names to ProblemSets; pool is a seed list."""
    from collections import Counter

    new = [p for ps in u9.values() for p in ps.problems]
    old = [p for ps in existing.values() for p in ps.problems]
    seeds = [int(p.seed) for p in new]
    old_seeds = {int(p.seed) for p in old}
    pool = set(pool)
    errors = []
    bad = sorted(s for s in seeds if s >= 10**7 or s in pool)
    if bad:
        errors.append(f"(1) U9 seeds at or above 10**7 or in the label pool: {bad[:10]}")
    bad = sorted(s for s, c in Counter(seeds).items() if c > 1 or s in old_seeds)
    if bad:
        errors.append(f"(2) U9 seeds repeated or used by an existing set: {bad[:10]}")
    shapes = {(p.N, p.K) for p in new}
    old_vectors = {instance_vector(p) for p in old if (p.N, p.K) in shapes}
    bad = [v for v, c in Counter(instance_vector(p) for p in new).items() if c > 1 or v in old_vectors]
    if bad:
        errors.append(f"(3) {len(bad)} realized instance(s) repeated or used by an existing set, e.g. {bad[0]}")
    used = {s % 1000 for s in old_seeds} & ({s % 1000 for s in seeds} | {U9_SEEDS["F_init_V"] % 1000})
    if used:
        errors.append(f"(4) residues mod 1000 used by an existing set: {sorted(used)}")
    if errors:
        raise ValueError("U9 checks failed:\n" + "\n".join(errors))


def build_u9():
    """Build U9. Each finished set is staged at once (a restart skips it); check_u9 runs on all
    eight sets before any of them is placed in SETS_DIR. A restart after a stop at any point of the
    placement finishes it."""
    from revision1.trust_pool import pool_seeds
    todo = [n for n in U9_SIZES if not (SETS_DIR / f"{n}.pkl").exists()]
    stage = SETS_DIR / "_u9_stage"
    if not todo:
        if stage.exists():  # left by a stop after the last move
            shutil.rmtree(stage)
        print("U9 exists; nothing to do.")
        return
    for name in todo:
        if not (stage / f"{name}.pkl").exists():
            _save(_generate_u9(name, stage / "_scratch"), name, stage)
    u9 = {n: ProblemSet.load((stage if n in todo else SETS_DIR) / f"{n}.pkl") for n in U9_SIZES}
    existing = {}
    for d in (SETS_DIR, SETS_DIR / "bench", PUBLISHED_DIR):
        if not d.is_dir():
            raise SystemExit(f"{d} not found")
        existing.update({str(p): ProblemSet.load(p) for p in sorted(d.glob("*.pkl")) if p.stem not in U9_SIZES})
    pool = pool_seeds()
    check_u9(u9, existing, pool)
    print(f"U9 checks passed against {len(existing)} existing sets and {len(pool)} label-pool seeds")
    for name in todo:  # the .pkl marks completion
        if (stage / f"{name}.json").exists():  # else a stop after this move placed it already
            shutil.move(str(stage / f"{name}.json"), str(SETS_DIR / f"{name}.json"))
        shutil.move(str(stage / f"{name}.pkl"), str(SETS_DIR / f"{name}.pkl"))
    shutil.rmtree(stage)
    print("Built U9: " + ", ".join(f"{n} {len(ps)}" for n, ps in u9.items())
          + f"; {sum(len(ps) for ps in u9.values())} instances")


if __name__ == "__main__":
    if "--aprime" in sys.argv:
        build_a_prime()
    elif "--extra" in sys.argv:
        build_extra_sets()
    elif "--u9" in sys.argv:
        build_u9()
    else:
        build_validation_set()
