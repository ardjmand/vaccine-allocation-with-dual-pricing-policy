"""
Evaluation framework for vaccine allocation policies.

This module provides:
- Problem: A reproducible test scenario (network + parameters + seed)
- ProblemSet: Collection of problems for systematic evaluation
- Evaluator: Run policies on problems and collect metrics

Usage:
    from rl.evaluation import Problem, ProblemSet, Evaluator
    from rl.policies import get_policy, TrainedPolicy

    # Generate random problems
    problems = ProblemSet.generate_random(n_problems=30, seed=42)
    problems.save("test_problems.pkl")

    # Create evaluator
    evaluator = Evaluator(problems)

    # Evaluate policies
    policies = [
        get_policy("all_free"),
        get_policy("all_paid"),
        get_policy("high_risk_free", fraction_free=0.5),
        TrainedPolicy.from_checkpoint("checkpoint.pt"),
    ]

    results = evaluator.evaluate_all(policies, episodes_per_problem=5)
    results.save("evaluation_results")

    # Analyze results
    df = results.to_dataframe()
    print(df.groupby("policy")["total_cost"].mean())
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import numpy as np
import torch
import json
import pickle
from datetime import datetime
from tqdm import tqdm
import pandas as pd


def episode_seed_for(instance_seed: int, episode: int) -> int:
    """Episode seed from (instance seed, episode index); identical for every policy."""
    return int(np.random.SeedSequence([int(instance_seed), int(episode)]).generate_state(1)[0])


@dataclass
class Problem:
    """
    A reproducible test problem for policy evaluation.

    Contains all information needed to create an identical environment:
    - Network structure (type, size, connectivity)
    - Epidemic parameters (rates, costs)
    - Random seed for reproducibility

    The actual network is generated lazily when create_env() is called.
    """
    problem_id: str
    seed: int

    # Network parameters
    N: int = 100
    K: int = 5
    avg_deg: float = 7.0
    network_type: str = "renyi"

    # Epidemic parameters
    beta_mean: float = 0.05
    beta_std: float = 0.02
    delta_mean: float = 0.1
    delta_std: float = 0.03
    gamma_beta_ratio: float = 0.3
    d_mean: float = 0.4
    d_std: float = 0.1

    # Vaccination parameters
    e: float = 0.5
    p_paid: float = 2.0

    # Cost parameters
    C_illness: float = 10.0
    C_free_vax: float = 1.0

    # Simulation parameters
    dt: float = 0.01
    decision_interval: int = 100
    max_steps: int = 50

    # Initial compartment distribution (must sum to 1.0)
    init_S: float = 0.80
    init_I: float = 0.15
    init_V: float = 0.05

    # Optional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_env_params(self) -> Dict[str, Any]:
        """Convert to env_params dict for VaccineAllocationEnvironment."""
        return {
            "N": self.N,
            "K": self.K,
            "avg_deg": self.avg_deg,
            "network_type": self.network_type,
            "beta_mean": self.beta_mean,
            "beta_std": self.beta_std,
            "delta_mean": self.delta_mean,
            "delta_std": self.delta_std,
            "gamma_beta_ratio": self.gamma_beta_ratio,
            "d_mean": self.d_mean,
            "d_std": self.d_std,
            "e": self.e,
            "p_paid": self.p_paid,
            "C_illness": self.C_illness,
            "C_free_vax": self.C_free_vax,
            "dt": self.dt,
            "decision_interval": self.decision_interval,
            "init_compartments": {"S": self.init_S, "I": self.init_I, "V": self.init_V},
        }

    def create_env(self, device: Optional[torch.device] = None):
        """
        Create a VaccineAllocationGymEnv from this problem.

        Args:
            device: Torch device (defaults to params.device)

        Returns:
            VaccineAllocationGymEnv instance
        """
        from rl.gym_env import VaccineAllocationGymEnv
        from params import device as default_device

        if device is None:
            device = default_device

        # Set seed for reproducibility
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        env = VaccineAllocationGymEnv(
            env_params=self.to_env_params(),
            randomize=False,  # Use exact params, don't randomize
            max_episode_steps=self.max_steps,
            decision_interval=self.decision_interval,
            device=device,
            structure_seed=self.seed,  # one fixed graph, grouping and group parameters per instance
        )

        return env

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Problem':
        """Create Problem from dictionary."""
        return cls(**d)

    @property
    def R0(self) -> float:
        """Approximate basic reproduction number."""
        return self.beta_mean * self.avg_deg / self.delta_mean

    def summary_dict(self) -> Dict[str, Any]:
        """Get key parameters as a summary dict."""
        return {
            "problem_id": self.problem_id,
            "N": self.N,
            "K": self.K,
            "network_type": self.network_type,
            "avg_deg": self.avg_deg,
            "beta_mean": self.beta_mean,
            "delta_mean": self.delta_mean,
            "d_mean": self.d_mean,
            "e": self.e,
            "p_paid": self.p_paid,
            "C_illness": self.C_illness,
            "C_free_vax": self.C_free_vax,
            "R0": round(self.R0, 2),
            "max_steps": self.max_steps,
            "seed": self.seed,
        }

    def __repr__(self) -> str:
        return (f"Problem(id='{self.problem_id}', N={self.N}, K={self.K}, "
                f"beta={self.beta_mean:.3f}, R0~{self.R0:.1f})")


@dataclass
class ProblemSet:
    """
    Collection of problems for systematic evaluation.

    Provides methods to:
    - Generate random problems with domain randomization
    - Generate structured problems (grid over parameter space)
    - Save/load problem sets for reproducibility
    """
    problems: List[Problem]
    name: str = "unnamed"
    description: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.problems)

    def __iter__(self):
        return iter(self.problems)

    def __getitem__(self, idx) -> Problem:
        return self.problems[idx]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert problem specifications to DataFrame."""
        return pd.DataFrame([p.summary_dict() for p in self.problems])

    def print_summary(self, show_individual: bool = True, show_group_params: bool = False) -> None:
        """Print a summary of problem specifications.

        Args:
            show_individual: If True, print each problem's specs in a table.
            show_group_params: If True, create environments and show per-group parameters.
        """
        df = self.to_dataframe()
        print(f"\nProblem Set: {self.name}")
        print(f"  {len(self.problems)} problems")
        print(f"\nParameter ranges:")
        for col in ["N", "K", "beta_mean", "delta_mean", "d_mean", "R0", "p_paid", "C_illness", "C_free_vax", "e"]:
            if col in df.columns:
                print(f"  {col}: {df[col].min():.3g} - {df[col].max():.3g}")
        print(f"\nNetwork types: {df['network_type'].unique().tolist()}")

        if show_individual and len(self.problems) > 0:
            print(f"\nIndividual problems:")
            print("-" * 120)
            # Select key columns for display
            display_cols = ["problem_id", "N", "K", "network_type", "beta_mean", "d_mean", "R0", "p_paid", "C_illness", "C_free_vax", "max_steps"]
            display_cols = [c for c in display_cols if c in df.columns]

            # Print header
            header = f"{'ID':>12} {'N':>5} {'K':>3} {'Network':>10} {'beta':>7} {'d':>6} {'R0':>5} {'p_paid':>7} {'c_I':>6} {'c_V':>6} {'Steps':>5}"
            print(header)
            print("-" * 120)

            # Print each problem
            for _, row in df.iterrows():
                line = f"{row['problem_id']:>12} {row['N']:>5} {row['K']:>3} {row['network_type']:>10} " \
                       f"{row['beta_mean']:>7.4f} {row['d_mean']:>6.3f} {row['R0']:>5.2f} " \
                       f"{row['p_paid']:>7.2f} {row['C_illness']:>6.1f} {row['C_free_vax']:>6.2f} {row['max_steps']:>5}"
                print(line)
            print("-" * 120)

        if show_group_params and len(self.problems) > 0:
            self._print_group_params()

    def _print_group_params(self) -> None:
        """Print per-group parameters for each problem (creates environments)."""
        from params import GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D

        print(f"\nGroup-level parameters (per problem):")
        print("=" * 100)

        for problem in self.problems:
            env = problem.create_env()
            env.reset()
            sim_env = env.sim_env
            K = sim_env.K

            group_params = sim_env.group_params.cpu().numpy()
            beta_g = group_params[:, GROUP_PARAM_BETA]
            delta_g = group_params[:, GROUP_PARAM_DELTA]
            gamma_g = group_params[:, GROUP_PARAM_GAMMA]
            d_g = group_params[:, GROUP_PARAM_D]

            # Compute E_paid for each group
            eta = sim_env.e
            p_paid = sim_env.p_paid
            E_paid_g = eta * np.exp(-d_g * p_paid)

            print(f"\n{problem.problem_id} (K={K}):")
            print(f"  {'Group':>6} {'beta':>8} {'delta':>8} {'gamma':>8} {'d':>8} {'E_paid':>8} {'E_paid/E_free':>13}")
            print(f"  {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*13}")

            for g in range(K):
                ratio = E_paid_g[g] / eta
                print(f"  {g:>6} {beta_g[g]:>8.4f} {delta_g[g]:>8.4f} {gamma_g[g]:>8.4f} "
                      f"{d_g[g]:>8.3f} {E_paid_g[g]:>8.4f} {ratio:>12.1%}")

        print("\n" + "=" * 100)

    @classmethod
    def generate_random(
        cls,
        n_problems: int = 30,
        seed: int = 42,
        name: Optional[str] = None,
        r0_range: Optional[Tuple[float, float]] = None,
        max_attempts: int = 1000,
        **param_ranges,
    ) -> 'ProblemSet':
        """
        Generate random problems using domain randomization.

        Args:
            n_problems: Number of problems to generate
            seed: Base random seed
            name: Name for this problem set
            r0_range: Optional (min, max) tuple to filter R0 values.
                R0 ≈ beta_mean * avg_deg / delta_mean
                Use (0.5, 1.5) for mix of die-out and mild epidemic
                Use (0.3, 0.9) for mostly die-out scenarios
                Use (1.5, 4.0) for persistent but manageable epidemics
            max_attempts: Max sampling attempts per problem when r0_range is set
            **param_ranges: Override default parameter ranges
                Each should be a tuple (min, max) or a list of values

        Returns:
            ProblemSet with generated problems

        Example:
            >>> # Problems with R0 between 0.5 and 2.0 (mix of outcomes)
            >>> problems = ProblemSet.generate_random(
            ...     n_problems=30,
            ...     seed=42,
            ...     r0_range=(0.5, 2.0),
            ... )
        """
        from params import env_params_range, init_compartments_alpha

        # Use training ranges as base, add evaluation-specific defaults
        ranges = env_params_range.copy()
        ranges["max_steps"] = 50  # Fixed for consistent evaluation

        # Apply user overrides
        ranges.update(param_ranges)

        rng = np.random.default_rng(seed)
        problems = []

        def sample_params():
            """Sample a single set of parameters."""
            params = {}
            for key, value in ranges.items():
                if isinstance(value, list):
                    params[key] = rng.choice(value)
                elif isinstance(value, tuple) and len(value) == 2:
                    if isinstance(value[0], int) and isinstance(value[1], int):
                        params[key] = int(rng.integers(value[0], value[1] + 1))
                    else:
                        params[key] = float(rng.uniform(value[0], value[1]))
                else:
                    params[key] = value
            return params

        def compute_r0(params):
            """Compute approximate R0 from parameters."""
            beta = params.get("beta_mean", 0.05)
            avg_deg = params.get("avg_deg", 7.0)
            delta = params.get("delta_mean", 0.1)
            return beta * avg_deg / delta

        for i in range(n_problems):
            problem_seed = seed + i * 1000  # Offset seeds

            # Sample parameters (with R0 filtering if specified)
            if r0_range is not None:
                r0_min, r0_max = r0_range
                for attempt in range(max_attempts):
                    params = sample_params()
                    r0 = compute_r0(params)
                    if r0_min <= r0 <= r0_max:
                        break
                else:
                    # If we couldn't find a valid R0, use last sample anyway
                    print(f"Warning: Could not find R0 in range {r0_range} after {max_attempts} attempts for problem {i}")
            else:
                params = sample_params()

            # Sample initial compartments from Dirichlet for variety
            compartment_probs = rng.dirichlet(init_compartments_alpha)
            params["init_S"] = float(compartment_probs[0])
            params["init_I"] = float(compartment_probs[1])
            params["init_V"] = float(compartment_probs[2])

            problem = Problem(
                problem_id=f"random_{i:04d}",
                seed=problem_seed,
                **params,
            )
            problems.append(problem)

        if name is None:
            name = f"random_{n_problems}_seed{seed}"

        # Add R0 stats to metadata
        r0_values = [compute_r0(asdict(p)) for p in problems]
        metadata = {
            "generation_seed": seed,
            "ranges": ranges,
            "r0_range_filter": r0_range,
            "r0_stats": {
                "min": float(np.min(r0_values)),
                "max": float(np.max(r0_values)),
                "mean": float(np.mean(r0_values)),
                "median": float(np.median(r0_values)),
            }
        }

        return cls(
            problems=problems,
            name=name,
            description=f"Randomly generated {n_problems} problems with seed {seed}",
            metadata=metadata,
        )

    @classmethod
    def generate_grid(
        cls,
        param_grid: Dict[str, List[Any]],
        base_seed: int = 42,
        name: Optional[str] = None,
        **fixed_params,
    ) -> 'ProblemSet':
        """
        Generate problems on a grid over parameter space.

        Args:
            param_grid: Dict mapping parameter names to lists of values
            base_seed: Base random seed
            name: Name for this problem set
            **fixed_params: Fixed parameter values

        Returns:
            ProblemSet with grid of problems

        Example:
            >>> problems = ProblemSet.generate_grid(
            ...     param_grid={
            ...         "beta_mean": [0.03, 0.05, 0.07],
            ...         "d_mean": [0.3, 0.5],
            ...     },
            ...     base_seed=42,
            ...     N=200,  # Fixed N
            ... )
        """
        import itertools

        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combinations = list(itertools.product(*values))

        problems = []
        for i, combo in enumerate(combinations):
            params = dict(zip(keys, combo))
            params.update(fixed_params)

            problem = Problem(
                problem_id=f"grid_{i:04d}",
                seed=base_seed + i * 1000,
                **params,
            )
            problems.append(problem)

        if name is None:
            name = f"grid_{len(combinations)}_problems"

        return cls(
            problems=problems,
            name=name,
            description=f"Grid search over {keys}",
            metadata={"param_grid": param_grid, "fixed_params": fixed_params},
        )

    def save(self, path: Union[str, Path]) -> None:
        """
        Save problem set to file.

        Args:
            path: Path to save (with or without extension)
                  Saves both .pkl (full data) and .json (human-readable summary)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Remove extension if provided
        base_path = path.with_suffix('')

        # Save full data as pickle
        with open(f"{base_path}.pkl", 'wb') as f:
            pickle.dump(self, f)

        # Save human-readable summary as JSON
        summary = {
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "n_problems": len(self.problems),
            "metadata": self.metadata,
            "problems": [p.to_dict() for p in self.problems],
        }
        with open(f"{base_path}.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"Saved problem set to {base_path}.pkl and {base_path}.json")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'ProblemSet':
        """
        Load problem set from file.

        Args:
            path: Path to .pkl file

        Returns:
            ProblemSet instance
        """
        path = Path(path)
        if path.suffix != '.pkl':
            path = path.with_suffix('.pkl')

        with open(path, 'rb') as f:
            return pickle.load(f)


@dataclass
class EpisodeResult:
    """
    Results from running a single episode.

    Contains comprehensive metrics for analysis.
    """
    # Core metrics
    total_reward: float
    total_cost: float
    episode_length: int

    # Cost breakdown
    illness_cost: float
    free_vax_cost: float
    paid_vax_revenue: float

    # Epidemic outcomes
    total_infections: int
    total_vaccinations_free: int
    total_vaccinations_paid: int
    final_susceptible_frac: float
    final_infected_frac: float
    final_vaccinated_frac: float
    peak_infected_frac: float

    # Optional: action history (can be large)
    actions: Optional[List[np.ndarray]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (excludes actions to save space)."""
        d = asdict(self)
        d.pop('actions', None)  # Remove actions to reduce size
        return d


@dataclass
class PolicyEvaluation:
    """
    Results of evaluating one policy on one problem.

    Contains results from multiple episodes for statistical analysis.
    """
    policy_name: str
    problem_id: str
    episodes: List[EpisodeResult]

    # Computed on demand
    @property
    def n_episodes(self) -> int:
        return len(self.episodes)

    @property
    def mean_reward(self) -> float:
        return float(np.mean([e.total_reward for e in self.episodes]))

    @property
    def std_reward(self) -> float:
        return float(np.std([e.total_reward for e in self.episodes]))

    @property
    def mean_cost(self) -> float:
        return float(np.mean([e.total_cost for e in self.episodes]))

    @property
    def std_cost(self) -> float:
        return float(np.std([e.total_cost for e in self.episodes]))

    @property
    def mean_illness_cost(self) -> float:
        return float(np.mean([e.illness_cost for e in self.episodes]))

    @property
    def mean_free_vax_cost(self) -> float:
        return float(np.mean([e.free_vax_cost for e in self.episodes]))

    @property
    def mean_paid_vax_revenue(self) -> float:
        return float(np.mean([e.paid_vax_revenue for e in self.episodes]))

    @property
    def mean_total_infections(self) -> float:
        return float(np.mean([e.total_infections for e in self.episodes]))

    @property
    def mean_peak_infected(self) -> float:
        return float(np.mean([e.peak_infected_frac for e in self.episodes]))

    @property
    def mean_final_vaccinated(self) -> float:
        return float(np.mean([e.final_vaccinated_frac for e in self.episodes]))

    def summary(self) -> Dict[str, float]:
        """Get summary statistics."""
        return {
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "mean_cost": self.mean_cost,
            "std_cost": self.std_cost,
            "mean_illness_cost": self.mean_illness_cost,
            "mean_free_vax_cost": self.mean_free_vax_cost,
            "mean_paid_vax_revenue": self.mean_paid_vax_revenue,
            "mean_total_infections": self.mean_total_infections,
            "mean_peak_infected": self.mean_peak_infected,
            "mean_final_vaccinated": self.mean_final_vaccinated,
        }


@dataclass
class EvaluationResults:
    """
    Complete evaluation results for all policies on all problems.

    Provides methods for:
    - Saving/loading results
    - Converting to pandas DataFrame for analysis
    - Computing aggregate statistics
    """
    results: Dict[Tuple[str, str], PolicyEvaluation]  # (policy_name, problem_id) -> results
    policies: List[str]
    problems: List[str]
    problem_set_name: str
    problem_specs: Optional[pd.DataFrame] = None  # Problem specifications
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: Tuple[str, str]) -> PolicyEvaluation:
        return self.results[key]

    def get(self, policy_name: str, problem_id: str) -> Optional[PolicyEvaluation]:
        return self.results.get((policy_name, problem_id))

    def to_dataframe(self, include_episodes: bool = False) -> pd.DataFrame:
        """
        Convert results to pandas DataFrame for analysis.

        Args:
            include_episodes: If True, include one row per episode.
                             If False, include one row per (policy, problem) with summary stats.

        Returns:
            DataFrame with evaluation results
        """
        rows = []

        for (policy_name, problem_id), eval_result in self.results.items():
            if include_episodes:
                # One row per episode
                for ep_idx, episode in enumerate(eval_result.episodes):
                    row = {
                        "policy": policy_name,
                        "problem_id": problem_id,
                        "episode": ep_idx,
                        **episode.to_dict(),
                    }
                    rows.append(row)
            else:
                # One row per (policy, problem) with summary stats
                row = {
                    "policy": policy_name,
                    "problem_id": problem_id,
                    "n_episodes": eval_result.n_episodes,
                    **eval_result.summary(),
                }
                rows.append(row)

        return pd.DataFrame(rows)

    def to_pivot_table(self, metric: str = "mean_cost") -> pd.DataFrame:
        """
        Create pivot table with policies as columns and problems as rows.

        Args:
            metric: Metric to use for values (e.g., "mean_cost", "mean_reward")

        Returns:
            DataFrame pivot table
        """
        df = self.to_dataframe(include_episodes=False)
        return df.pivot(index="problem_id", columns="policy", values=metric)

    def summary_by_policy(self) -> pd.DataFrame:
        """
        Get summary statistics aggregated by policy (episode-level).

        Returns:
            DataFrame with one row per policy, std computed across all episodes
        """
        # Use episode-level data for proper std calculation
        df = self.to_dataframe(include_episodes=True)
        return df.groupby("policy").agg({
            "total_cost": ["mean", "std"],
            "illness_cost": ["mean", "std"],
            "free_vax_cost": ["mean", "std"],
            "total_infections": ["mean", "std"],
            "peak_infected_frac": ["mean", "std"],
            "final_vaccinated_frac": ["mean", "std"],
        }).round(4)

    def save(self, path: Union[str, Path]) -> None:
        """
        Save evaluation results to files.

        Creates:
        - {path}.pkl: Full results (pickle)
        - {path}.json: Human-readable summary
        - {path}_summary.csv: Summary statistics CSV
        - {path}_full.csv: Full results CSV
        - {path}_problems.csv: Problem specifications CSV
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        base_path = path.with_suffix('')

        # Save full results as pickle
        with open(f"{base_path}.pkl", 'wb') as f:
            pickle.dump(self, f)

        # Save summary as JSON
        # Flatten MultiIndex columns for JSON serialization
        summary_df = self.summary_by_policy()
        summary_df.columns = ['_'.join(col).strip() for col in summary_df.columns.values]

        summary = {
            "timestamp": self.timestamp,
            "problem_set_name": self.problem_set_name,
            "n_policies": len(self.policies),
            "n_problems": len(self.problems),
            "policies": self.policies,
            "metadata": self.metadata,
            "summary_by_policy": summary_df.to_dict(),
        }
        # Add problem specs to JSON if available
        if self.problem_specs is not None:
            summary["problem_specs"] = self.problem_specs.to_dict(orient="records")

        with open(f"{base_path}.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        # Save CSVs
        df_summary = self.to_dataframe(include_episodes=False)
        df_summary.to_csv(f"{base_path}_summary.csv", index=False)

        df_full = self.to_dataframe(include_episodes=True)
        df_full.to_csv(f"{base_path}_full.csv", index=False)

        # Save problem specifications
        if self.problem_specs is not None:
            self.problem_specs.to_csv(f"{base_path}_problems.csv", index=False)

        print(f"Saved evaluation results to:")
        print(f"  - {base_path}.pkl (full results)")
        print(f"  - {base_path}.json (summary)")
        print(f"  - {base_path}_summary.csv")
        print(f"  - {base_path}_full.csv")
        if self.problem_specs is not None:
            print(f"  - {base_path}_problems.csv")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'EvaluationResults':
        """Load evaluation results from pickle file."""
        path = Path(path)
        if path.suffix != '.pkl':
            path = path.with_suffix('.pkl')

        with open(path, 'rb') as f:
            return pickle.load(f)


class Evaluator:
    """
    Main evaluation class that runs policies on problems.

    Handles:
    - Running episodes with proper seeding
    - Collecting comprehensive metrics
    - Progress tracking
    - Parallel evaluation (optional)
    """

    def __init__(
        self,
        problem_set: ProblemSet,
        device: Optional[torch.device] = None,
        verbose: bool = True,
    ):
        """
        Args:
            problem_set: Set of problems to evaluate on
            device: Torch device for computation
            verbose: Whether to print progress
        """
        from params import device as default_device

        self.problem_set = problem_set
        self.device = device or default_device
        self.verbose = verbose

    def evaluate_episode(
        self,
        policy,
        env,
        seed: Optional[int] = None,
        store_actions: bool = False,
    ) -> EpisodeResult:
        """
        Run a single episode and collect metrics.

        Args:
            policy: Policy to evaluate
            env: VaccineAllocationGymEnv instance
            seed: Random seed for this episode
            store_actions: Whether to store action history

        Returns:
            EpisodeResult with collected metrics
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        policy.reset()
        # The episode seed fixes the initial state and the transition stream, so
        # every policy sees the same random numbers (common random numbers).
        obs, info = env.reset(seed=seed)

        # Tracking variables
        total_reward = 0.0
        total_illness_cost = 0.0
        total_free_vax_cost = 0.0
        total_paid_vax_revenue = 0.0
        total_infections = 0
        total_vax_free = 0
        total_vax_paid = 0
        peak_infected_frac = 0.0
        actions_history = [] if store_actions else None

        done = False
        step = 0

        while not done:
            # Get action from policy
            action = policy.get_action(obs, env)

            if store_actions:
                actions_history.append(action.copy())

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Accumulate metrics
            total_reward += reward

            # Metrics are directly in info dict (not nested)
            total_illness_cost += info.get('illness_cost', 0)
            total_free_vax_cost += info.get('free_vax_cost', 0)
            total_paid_vax_revenue += info.get('paid_vax_revenue', 0)
            total_infections += info.get('new_infections', 0)
            total_vax_free += info.get('new_vaccinations_free', 0)
            total_vax_paid += info.get('new_vaccinations_paid', 0)

            current_infected_frac = info.get('current_infected', 0) / env.sim_env.N
            peak_infected_frac = max(peak_infected_frac, current_infected_frac)

            step += 1

        # Get final state
        sim_env = env.sim_env
        final_stats = sim_env.get_summary_stats()
        N = sim_env.N

        return EpisodeResult(
            total_reward=total_reward,
            total_cost=-total_reward * N,  # Undo normalization
            episode_length=step,
            illness_cost=total_illness_cost,
            free_vax_cost=total_free_vax_cost,
            paid_vax_revenue=total_paid_vax_revenue,
            total_infections=total_infections,
            total_vaccinations_free=total_vax_free,
            total_vaccinations_paid=total_vax_paid,
            final_susceptible_frac=final_stats['n_susceptible'] / N,
            final_infected_frac=final_stats['n_infected'] / N,
            final_vaccinated_frac=final_stats['n_vaccinated'] / N,
            peak_infected_frac=peak_infected_frac,
            actions=actions_history,
        )

    def evaluate_policy_on_problem(
        self,
        policy,
        problem: Problem,
        n_episodes: int = 5,
        store_actions: bool = False,
    ) -> PolicyEvaluation:
        """
        Evaluate a policy on a single problem over multiple episodes.

        Args:
            policy: Policy to evaluate
            problem: Problem to evaluate on
            n_episodes: Number of episodes to run
            store_actions: Whether to store action histories

        Returns:
            PolicyEvaluation with results
        """
        episodes = []

        for ep in range(n_episodes):
            # Create fresh environment for each episode
            env = problem.create_env(device=self.device)

            # Use different seed for each episode (shared by all policies)
            episode_seed = episode_seed_for(problem.seed, ep)

            result = self.evaluate_episode(
                policy, env, seed=episode_seed, store_actions=store_actions
            )
            episodes.append(result)

        return PolicyEvaluation(
            policy_name=policy.name,
            problem_id=problem.problem_id,
            episodes=episodes,
        )

    def evaluate_all(
        self,
        policies: List,
        episodes_per_problem: int = 5,
        store_actions: bool = False,
        show_progress: bool = True,
    ) -> EvaluationResults:
        """
        Evaluate all policies on all problems in the problem set.

        Args:
            policies: List of policies to evaluate
            episodes_per_problem: Number of episodes per (policy, problem) pair
            store_actions: Whether to store action histories
            show_progress: Whether to show progress bar

        Returns:
            EvaluationResults with complete results
        """
        results = {}
        policy_names = [p.name for p in policies]
        problem_ids = [p.problem_id for p in self.problem_set]

        total_evaluations = len(policies) * len(self.problem_set)

        if self.verbose:
            print(f"Evaluating {len(policies)} policies on {len(self.problem_set)} problems")
            print(f"  Episodes per problem: {episodes_per_problem}")
            print(f"  Total episodes: {total_evaluations * episodes_per_problem}")

        iterator = tqdm(
            [(p, prob) for p in policies for prob in self.problem_set],
            desc="Evaluating",
            disable=not show_progress,
        )

        for policy, problem in iterator:
            iterator.set_postfix(policy=policy.name[:15], problem=problem.problem_id[:10])

            eval_result = self.evaluate_policy_on_problem(
                policy, problem, n_episodes=episodes_per_problem, store_actions=store_actions
            )
            results[(policy.name, problem.problem_id)] = eval_result

        return EvaluationResults(
            results=results,
            policies=policy_names,
            problems=problem_ids,
            problem_set_name=self.problem_set.name,
            problem_specs=self.problem_set.to_dataframe(),
            metadata={
                "episodes_per_problem": episodes_per_problem,
                "device": str(self.device),
            },
        )

    def quick_evaluate(
        self,
        policies: List,
        n_problems: int = 5,
        episodes_per_problem: int = 3,
    ) -> pd.DataFrame:
        """
        Quick evaluation on a subset of problems.

        Useful for rapid testing and debugging.

        Args:
            policies: List of policies to evaluate
            n_problems: Number of problems to sample
            episodes_per_problem: Episodes per problem

        Returns:
            Summary DataFrame
        """
        # Sample subset of problems
        if n_problems < len(self.problem_set):
            indices = np.random.choice(len(self.problem_set), n_problems, replace=False)
            problems = [self.problem_set[i] for i in indices]
        else:
            problems = list(self.problem_set)

        # Create temporary problem set
        temp_set = ProblemSet(problems=problems, name="quick_eval")
        temp_evaluator = Evaluator(temp_set, device=self.device, verbose=False)

        results = temp_evaluator.evaluate_all(
            policies, episodes_per_problem=episodes_per_problem, show_progress=False
        )

        return results.summary_by_policy()
