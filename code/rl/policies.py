"""
Policy implementations for vaccine allocation evaluation.

This module provides a unified interface for both static (heuristic) policies
and trained (learned) policies, enabling fair comparison across different
decision strategies.

Policy Types:
- Static policies: Rule-based decisions (all-free, all-paid, random, etc.)
- Heuristic policies: Use environment state to make informed decisions
- Trained policies: Use learned GNN models

Usage:
    from rl.policies import AllFreePolicy, TrainedPolicy, get_policy

    # Create a static policy
    policy = AllFreePolicy()

    # Create a trained policy from checkpoint
    policy = TrainedPolicy.from_checkpoint("path/to/checkpoint.pt")

    # Get policy by name
    policy = get_policy("high_risk_free")
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import numpy as np
import torch

# Import will be done lazily to avoid circular imports
_GymEnv = None
_GNNActorCritic = None


def _get_gym_env():
    global _GymEnv
    if _GymEnv is None:
        from rl.gym_env import VaccineAllocationGymEnv
        _GymEnv = VaccineAllocationGymEnv
    return _GymEnv


def _get_actor_critic():
    global _GNNActorCritic
    if _GNNActorCritic is None:
        from rl.gnn_networks import GNNActorCritic
        _GNNActorCritic = GNNActorCritic
    return _GNNActorCritic


class BasePolicy(ABC):
    """
    Abstract base class for all policies.

    All policies must implement:
    - name: A unique identifier for the policy
    - get_action: Given observation and environment, return an action

    Optionally override:
    - reset: Called at the start of each episode
    - description: Human-readable description of the policy
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique policy identifier."""
        pass

    @property
    def description(self) -> str:
        """Human-readable description of the policy."""
        return self.name

    @abstractmethod
    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        """
        Get action given observation and environment.

        Args:
            obs: Observation dictionary from gym environment
            env: The VaccineAllocationGymEnv instance (for accessing sim_env)

        Returns:
            Binary numpy array of shape [K] where 1 = free, 0 = paid
        """
        pass

    def reset(self) -> None:
        """Reset any internal state. Called at episode start."""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"


# =============================================================================
# STATIC POLICIES - Fixed decisions regardless of state
# =============================================================================

class AllFreePolicy(BasePolicy):
    """All groups receive free vaccination."""

    @property
    def name(self) -> str:
        return "all_free"

    @property
    def description(self) -> str:
        return "All groups receive free vaccination (maximizes vaccination rate)"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        K = env.sim_env.K
        return np.ones(K, dtype=np.int32)


class AllPaidPolicy(BasePolicy):
    """All groups have paid vaccination."""

    @property
    def name(self) -> str:
        return "all_paid"

    @property
    def description(self) -> str:
        return "All groups have paid vaccination (minimizes free vaccination cost)"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        K = env.sim_env.K
        return np.zeros(K, dtype=np.int32)


class RandomPolicy(BasePolicy):
    """Random binary decisions for each group."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self._seed = seed

    @property
    def name(self) -> str:
        return "random"

    @property
    def description(self) -> str:
        return "Random free/paid decisions for each group at each step"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        K = env.sim_env.K
        return self.rng.integers(0, 2, size=K, dtype=np.int32)

    def reset(self) -> None:
        if self._seed is not None:
            self.rng = np.random.default_rng(self._seed)


class HalfFreePolicy(BasePolicy):
    """First half of groups get free vaccination."""

    @property
    def name(self) -> str:
        return "half_free"

    @property
    def description(self) -> str:
        return "First half of groups get free vaccination"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        K = env.sim_env.K
        action = np.zeros(K, dtype=np.int32)
        action[:K // 2] = 1
        return action


# =============================================================================
# HEURISTIC POLICIES - Use environment state to make decisions
# =============================================================================

class HighRiskFreePolicy(BasePolicy):
    """
    Free vaccination for groups with highest transmission rate (beta).

    Prioritizes groups that spread disease fastest when infected.
    """

    def __init__(self, fraction_free: float = 0.5):
        """
        Args:
            fraction_free: Fraction of groups to give free vaccination (0-1)
        """
        self.fraction_free = fraction_free

    @property
    def name(self) -> str:
        return f"high_risk_free_{int(self.fraction_free * 100)}"

    @property
    def description(self) -> str:
        return f"Free vaccination for top {int(self.fraction_free * 100)}% highest-beta groups"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        from params import GROUP_PARAM_BETA

        sim_env = env.sim_env
        K = sim_env.K

        # Get beta values for each group
        betas = sim_env.group_params[:, GROUP_PARAM_BETA].cpu().numpy()

        # Number of groups to make free
        n_free = max(1, int(K * self.fraction_free))

        # Get indices of top-beta groups
        top_indices = np.argsort(betas)[-n_free:]

        action = np.zeros(K, dtype=np.int32)
        action[top_indices] = 1
        return action


class PriceSensitiveFreePolicy(BasePolicy):
    """
    Free vaccination for groups with highest price sensitivity (d).

    Prioritizes groups that are least likely to pay for vaccination.
    """

    def __init__(self, fraction_free: float = 0.5):
        """
        Args:
            fraction_free: Fraction of groups to give free vaccination (0-1)
        """
        self.fraction_free = fraction_free

    @property
    def name(self) -> str:
        return f"price_sensitive_free_{int(self.fraction_free * 100)}"

    @property
    def description(self) -> str:
        return f"Free vaccination for top {int(self.fraction_free * 100)}% most price-sensitive groups"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        from params import GROUP_PARAM_D

        sim_env = env.sim_env
        K = sim_env.K

        # Get price sensitivity for each group
        d_values = sim_env.group_params[:, GROUP_PARAM_D].cpu().numpy()

        # Number of groups to make free
        n_free = max(1, int(K * self.fraction_free))

        # Get indices of highest-d groups (most price sensitive)
        top_indices = np.argsort(d_values)[-n_free:]

        action = np.zeros(K, dtype=np.int32)
        action[top_indices] = 1
        return action


class LargestGroupsFreePolicy(BasePolicy):
    """
    Free vaccination for groups with most susceptible individuals.

    Prioritizes groups where free vaccination can have the largest impact.
    """

    def __init__(self, fraction_free: float = 0.5):
        """
        Args:
            fraction_free: Fraction of groups to give free vaccination (0-1)
        """
        self.fraction_free = fraction_free

    @property
    def name(self) -> str:
        return f"largest_groups_free_{int(self.fraction_free * 100)}"

    @property
    def description(self) -> str:
        return f"Free vaccination for top {int(self.fraction_free * 100)}% largest susceptible groups"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        from params import COMPARTMENT_S

        sim_env = env.sim_env
        K = sim_env.K

        # Count susceptibles in each group
        states = sim_env.data.x[:, :3].cpu().numpy()  # [N, 3] one-hot
        is_susceptible = states[:, COMPARTMENT_S]  # [N]
        group_assignment = sim_env.group_assignment.cpu().numpy()  # [N]

        susceptible_counts = np.zeros(K)
        for k in range(K):
            susceptible_counts[k] = np.sum(is_susceptible[group_assignment == k])

        # Number of groups to make free
        n_free = max(1, int(K * self.fraction_free))

        # Get indices of largest groups
        top_indices = np.argsort(susceptible_counts)[-n_free:]

        action = np.zeros(K, dtype=np.int32)
        action[top_indices] = 1
        return action


class MostInfectedFreePolicy(BasePolicy):
    """
    Free vaccination for groups with most infected individuals.

    Reactive policy that prioritizes outbreak containment.
    """

    def __init__(self, fraction_free: float = 0.5):
        """
        Args:
            fraction_free: Fraction of groups to give free vaccination (0-1)
        """
        self.fraction_free = fraction_free

    @property
    def name(self) -> str:
        return f"most_infected_free_{int(self.fraction_free * 100)}"

    @property
    def description(self) -> str:
        return f"Free vaccination for top {int(self.fraction_free * 100)}% groups with most infections"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        from params import COMPARTMENT_I

        sim_env = env.sim_env
        K = sim_env.K

        # Count infected in each group
        states = sim_env.data.x[:, :3].cpu().numpy()  # [N, 3] one-hot
        is_infected = states[:, COMPARTMENT_I]  # [N]
        group_assignment = sim_env.group_assignment.cpu().numpy()  # [N]

        infected_counts = np.zeros(K)
        for k in range(K):
            infected_counts[k] = np.sum(is_infected[group_assignment == k])

        # Number of groups to make free
        n_free = max(1, int(K * self.fraction_free))

        # Get indices of most infected groups
        top_indices = np.argsort(infected_counts)[-n_free:]

        action = np.zeros(K, dtype=np.int32)
        action[top_indices] = 1
        return action


class CompositeScorePolicy(BasePolicy):
    """
    Free vaccination based on composite risk score.

    Combines multiple factors: transmission rate, price sensitivity,
    and current susceptible count.
    """

    def __init__(
        self,
        fraction_free: float = 0.5,
        beta_weight: float = 1.0,
        d_weight: float = 1.0,
        susceptible_weight: float = 1.0,
    ):
        """
        Args:
            fraction_free: Fraction of groups to give free vaccination
            beta_weight: Weight for transmission rate in score
            d_weight: Weight for price sensitivity in score
            susceptible_weight: Weight for susceptible count in score
        """
        self.fraction_free = fraction_free
        self.beta_weight = beta_weight
        self.d_weight = d_weight
        self.susceptible_weight = susceptible_weight

    @property
    def name(self) -> str:
        return f"composite_score_{int(self.fraction_free * 100)}"

    @property
    def description(self) -> str:
        return (f"Free vaccination for top {int(self.fraction_free * 100)}% groups by composite score "
                f"(beta={self.beta_weight}, d={self.d_weight}, S={self.susceptible_weight})")

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        from params import GROUP_PARAM_BETA, GROUP_PARAM_D, COMPARTMENT_S

        sim_env = env.sim_env
        K = sim_env.K

        # Get group parameters
        betas = sim_env.group_params[:, GROUP_PARAM_BETA].cpu().numpy()
        d_values = sim_env.group_params[:, GROUP_PARAM_D].cpu().numpy()

        # Count susceptibles per group
        states = sim_env.data.x[:, :3].cpu().numpy()
        is_susceptible = states[:, COMPARTMENT_S]
        group_assignment = sim_env.group_assignment.cpu().numpy()

        susceptible_counts = np.zeros(K)
        for k in range(K):
            susceptible_counts[k] = np.sum(is_susceptible[group_assignment == k])

        # Normalize each factor to [0, 1]
        def normalize(x):
            if x.max() - x.min() > 1e-8:
                return (x - x.min()) / (x.max() - x.min())
            return np.ones_like(x) * 0.5

        beta_norm = normalize(betas)
        d_norm = normalize(d_values)
        susceptible_norm = normalize(susceptible_counts)

        # Compute composite score
        scores = (
            self.beta_weight * beta_norm +
            self.d_weight * d_norm +
            self.susceptible_weight * susceptible_norm
        )

        # Number of groups to make free
        n_free = max(1, int(K * self.fraction_free))

        # Get indices of highest-scoring groups
        top_indices = np.argsort(scores)[-n_free:]

        action = np.zeros(K, dtype=np.int32)
        action[top_indices] = 1
        return action


class MultiStepNetworkHeuristicPolicy(BasePolicy):
    """
    Multi-step lookahead network heuristic using mean-field rollout.

    Evaluates pricing decisions by simulating epidemic dynamics forward over H
    decision intervals using a group-level mean-field approximation. This captures
    the long-term compounding effects of vaccination decisions.

    Algorithm:
    1. Compute group-level state fractions (S_g, I_g, V_g)
    2. Compute group mixing matrix B_gh (average inter-group connectivity)
    3. For each candidate action (exhaustive for K <= max_enumerate, greedy otherwise):
       - Simulate H steps using mean-field dynamics
       - Accumulate discounted costs
    4. Select action with lowest cumulative cost

    GPU-optimized: All rollouts computed in parallel on GPU.
    """

    def __init__(
        self,
        horizon: int = 10,
        discount: float = 0.99,
        max_enumerate: int = 6,
        use_rk4: bool = False,
        epsilon: float = 1e-8,
        substeps: int = 1,
    ):
        """
        Args:
            horizon: Number of decision intervals to simulate forward
            discount: Discount factor for future costs (gamma)
            max_enumerate: Max K for exhaustive action enumeration (2^K actions).
                          For K > max_enumerate, uses greedy selection.
            use_rk4: Use RK4 integration instead of Euler (more accurate, slower)
            epsilon: Small value for numerical stability
            substeps: Integration steps per decision interval. With 1 (default,
                the published teacher) the infections of an interval use the
                state at its start, so a 1-interval lookahead cannot see the
                effect of the action on infections; more substeps let it.
        """
        self.horizon = horizon
        self.substeps = int(substeps)
        self.discount = discount
        self.max_enumerate = max_enumerate
        self.use_rk4 = use_rk4
        self.epsilon = epsilon

        # Cache for group mixing matrix (recomputed on reset)
        self._B_cache = None
        self._last_env_id = None

    @property
    def name(self) -> str:
        suffix = f"_sub{self.substeps}" if self.substeps > 1 else ""
        return f"network_heuristic_H{self.horizon}{suffix}"

    @property
    def description(self) -> str:
        return f"Multi-step network heuristic with {self.horizon}-step mean-field lookahead"

    def reset(self) -> None:
        """Reset cached data for new episode."""
        self._B_cache = None
        self._last_env_id = None

    def _compute_group_mixing_matrix(self, env) -> torch.Tensor:
        """
        Compute group mixing matrix B_gh.

        B_gh = average number of edges from group h to nodes in group g
             = (1/N_g) * Σ_{i∈g, j∈h} A_ij

        Returns:
            B: [K, K] tensor where B[g,h] = avg connections from h to g
        """
        sim_env = env.sim_env
        device = sim_env.device
        K = sim_env.K
        N = sim_env.N

        edge_index = sim_env.data.edge_index  # [2, E]
        group_idx = sim_env.group_assignment  # [N]

        # Count nodes per group
        N_g = torch.zeros(K, device=device)
        N_g.scatter_add_(0, group_idx, torch.ones(N, device=device))
        N_g = N_g.clamp(min=1)  # Avoid division by zero

        # For each edge (j -> i), accumulate into B[group[i], group[j]]
        if edge_index.size(1) > 0:
            src, dst = edge_index  # src=j, dst=i
            src_groups = group_idx[src]  # [E]
            dst_groups = group_idx[dst]  # [E]

            # Create flattened index: dst_group * K + src_group
            flat_idx = dst_groups * K + src_groups  # [E]

            B_flat = torch.zeros(K * K, device=device)
            B_flat.scatter_add_(0, flat_idx, torch.ones(edge_index.size(1), device=device))
            B = B_flat.view(K, K)

            # Normalize by destination group size
            B = B / N_g.unsqueeze(1)
        else:
            B = torch.zeros(K, K, device=device)

        return B

    def _get_group_state(self, env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract group-level state fractions.

        Returns:
            S_g: [K] susceptible fraction per group
            I_g: [K] infected fraction per group
            V_g: [K] vaccinated fraction per group
            N_g: [K] total nodes per group
        """
        from params import COMPARTMENT_S, COMPARTMENT_I, COMPARTMENT_V, NUM_COMPARTMENTS

        sim_env = env.sim_env
        device = sim_env.device
        K = sim_env.K
        N = sim_env.N

        states = sim_env.data.x[:, :NUM_COMPARTMENTS]  # [N, 3]
        group_idx = sim_env.group_assignment  # [N]

        # Count per group
        N_g = torch.zeros(K, device=device)
        S_count = torch.zeros(K, device=device)
        I_count = torch.zeros(K, device=device)
        V_count = torch.zeros(K, device=device)

        ones = torch.ones(N, device=device)
        N_g.scatter_add_(0, group_idx, ones)
        S_count.scatter_add_(0, group_idx, states[:, COMPARTMENT_S])
        I_count.scatter_add_(0, group_idx, states[:, COMPARTMENT_I])
        V_count.scatter_add_(0, group_idx, states[:, COMPARTMENT_V])

        # Convert to fractions
        N_g_safe = N_g.clamp(min=1)
        S_g = S_count / N_g_safe
        I_g = I_count / N_g_safe
        V_g = V_count / N_g_safe

        return S_g, I_g, V_g, N_g

    def _mean_field_step(
        self,
        S_g: torch.Tensor,
        I_g: torch.Tensor,
        V_g: torch.Tensor,
        action: torch.Tensor,
        B: torch.Tensor,
        params: Dict[str, torch.Tensor],
        tau: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One step of mean-field dynamics with cost computation.

        Mean-field ODE (per group g):
            dS_g/dt = -β_g * S_g * Λ_g - E_g * S_g + δ_g * I_g
            dI_g/dt = β_g * S_g * Λ_g + γ_g * V_g * Λ_g - δ_g * I_g
            dV_g/dt = E_g * S_g - γ_g * V_g * Λ_g

        Where Λ_g = Σ_h B_gh * I_h (infection pressure on group g)

        Returns:
            S_g_new, I_g_new, V_g_new: Updated state fractions
            U_g: Expected vaccinations per group
            H_g: Expected new infections per group
        """
        eps = self.epsilon
        beta_g = params['beta_g']
        delta_g = params['delta_g']
        gamma_g = params['gamma_g']
        E_free = params['E_free']
        E_paid_g = params['E_paid_g']

        # Vaccination rate depends on action
        E_g = torch.where(action == 1, E_free, E_paid_g)

        # Infection pressure: Λ_g = Σ_h B_gh * I_h
        Lambda_g = B @ I_g  # [K]

        # Rates
        infection_rate_S = beta_g * Lambda_g  # S -> I rate
        infection_rate_V = gamma_g * Lambda_g  # V -> I rate (breakthrough)
        vax_rate = E_g  # S -> V rate
        recovery_rate = delta_g  # I -> S rate

        if self.use_rk4:
            # RK4 integration (more accurate)
            def derivatives(S, I, V):
                L = B @ I
                dS = -beta_g * S * L - E_g * S + delta_g * I
                dI = beta_g * S * L + gamma_g * V * L - delta_g * I
                dV = E_g * S - gamma_g * V * L
                return dS, dI, dV

            k1_S, k1_I, k1_V = derivatives(S_g, I_g, V_g)
            k2_S, k2_I, k2_V = derivatives(S_g + 0.5*tau*k1_S, I_g + 0.5*tau*k1_I, V_g + 0.5*tau*k1_V)
            k3_S, k3_I, k3_V = derivatives(S_g + 0.5*tau*k2_S, I_g + 0.5*tau*k2_I, V_g + 0.5*tau*k2_V)
            k4_S, k4_I, k4_V = derivatives(S_g + tau*k3_S, I_g + tau*k3_I, V_g + tau*k3_V)

            S_g_new = S_g + (tau/6) * (k1_S + 2*k2_S + 2*k3_S + k4_S)
            I_g_new = I_g + (tau/6) * (k1_I + 2*k2_I + 2*k3_I + k4_I)
            V_g_new = V_g + (tau/6) * (k1_V + 2*k2_V + 2*k3_V + k4_V)
        else:
            # Euler integration (faster)
            dS = -beta_g * S_g * Lambda_g - E_g * S_g + delta_g * I_g
            dI = beta_g * S_g * Lambda_g + gamma_g * V_g * Lambda_g - delta_g * I_g
            dV = E_g * S_g - gamma_g * V_g * Lambda_g

            S_g_new = S_g + tau * dS
            I_g_new = I_g + tau * dI
            V_g_new = V_g + tau * dV

        # Clamp to valid range
        S_g_new = S_g_new.clamp(0, 1)
        I_g_new = I_g_new.clamp(0, 1)
        V_g_new = V_g_new.clamp(0, 1)

        # Normalize to ensure S + I + V = 1
        total = S_g_new + I_g_new + V_g_new + eps
        S_g_new = S_g_new / total
        I_g_new = I_g_new / total
        V_g_new = V_g_new / total

        # Expected events for cost calculation (using transition probabilities)
        # Approximate: events ≈ rate * population * tau
        U_g = E_g * S_g * tau  # Vaccinations
        H_g = (beta_g * S_g + gamma_g * V_g) * Lambda_g * tau  # New infections

        return S_g_new, I_g_new, V_g_new, U_g, H_g

    def _mean_field_step_batched(
        self,
        S: torch.Tensor,        # [B, K]
        I: torch.Tensor,        # [B, K]
        V: torch.Tensor,        # [B, K]
        actions: torch.Tensor,  # [B, K]
        B_mat: torch.Tensor,    # [K, K]
        params: Dict[str, torch.Tensor],
        tau: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched mean-field step. All state tensors gain a leading batch dim."""
        eps = self.epsilon
        beta_g = params['beta_g']
        delta_g = params['delta_g']
        gamma_g = params['gamma_g']
        E_free = params['E_free']
        E_paid_g = params['E_paid_g']

        E = torch.where(actions == 1, E_free, E_paid_g)  # [B, K]
        Lambda = I @ B_mat.T                             # [B, K]

        if self.use_rk4:
            def derivatives(S_, I_, V_):
                L = I_ @ B_mat.T
                dS = -beta_g * S_ * L - E * S_ + delta_g * I_
                dI = beta_g * S_ * L + gamma_g * V_ * L - delta_g * I_
                dV = E * S_ - gamma_g * V_ * L
                return dS, dI, dV

            k1_S, k1_I, k1_V = derivatives(S, I, V)
            k2_S, k2_I, k2_V = derivatives(S + 0.5*tau*k1_S, I + 0.5*tau*k1_I, V + 0.5*tau*k1_V)
            k3_S, k3_I, k3_V = derivatives(S + 0.5*tau*k2_S, I + 0.5*tau*k2_I, V + 0.5*tau*k2_V)
            k4_S, k4_I, k4_V = derivatives(S + tau*k3_S, I + tau*k3_I, V + tau*k3_V)

            S_new = S + (tau/6) * (k1_S + 2*k2_S + 2*k3_S + k4_S)
            I_new = I + (tau/6) * (k1_I + 2*k2_I + 2*k3_I + k4_I)
            V_new = V + (tau/6) * (k1_V + 2*k2_V + 2*k3_V + k4_V)
        else:
            dS = -beta_g * S * Lambda - E * S + delta_g * I
            dI = beta_g * S * Lambda + gamma_g * V * Lambda - delta_g * I
            dV = E * S - gamma_g * V * Lambda
            S_new = S + tau * dS
            I_new = I + tau * dI
            V_new = V + tau * dV

        S_new = S_new.clamp(0, 1)
        I_new = I_new.clamp(0, 1)
        V_new = V_new.clamp(0, 1)

        total = S_new + I_new + V_new + eps
        S_new = S_new / total
        I_new = I_new / total
        V_new = V_new / total

        U = E * S * tau
        H = (beta_g * S + gamma_g * V) * Lambda * tau
        return S_new, I_new, V_new, U, H

    def _rollout_cost(
        self,
        S_g: torch.Tensor,
        I_g: torch.Tensor,
        V_g: torch.Tensor,
        N_g: torch.Tensor,
        action: torch.Tensor,
        B: torch.Tensor,
        params: Dict[str, torch.Tensor],
        tau: float,
    ) -> torch.Tensor:
        """
        Compute cumulative discounted cost over H-step rollout.

        Args:
            S_g, I_g, V_g: Initial group state fractions [K]
            N_g: Group sizes [K]
            action: Binary action [K] (1=free, 0=paid)
            B: Group mixing matrix [K, K]
            params: Dict of group parameters
            tau: Time step (decision interval * dt)

        Returns:
            Scalar cumulative discounted cost
        """
        c_I = params['c_I']
        c_V = params['c_V']
        p_paid = params['p_paid']

        total_cost = torch.tensor(0.0, device=S_g.device)
        discount = 1.0

        for t in range(self.horizon):
            # One mean-field step (or several substeps within the interval)
            if self.substeps == 1:
                S_g, I_g, V_g, U_g, H_g = self._mean_field_step(
                    S_g, I_g, V_g, action, B, params, tau
                )
            else:
                U_g = torch.zeros_like(S_g)
                H_g = torch.zeros_like(S_g)
                for _ in range(self.substeps):
                    S_g, I_g, V_g, u, h = self._mean_field_step(
                        S_g, I_g, V_g, action, B, params, tau / self.substeps
                    )
                    U_g = U_g + u
                    H_g = H_g + h

            # Scale by group sizes for actual counts
            U_g_count = U_g * N_g
            H_g_count = H_g * N_g

            # Cost for this step
            # Free groups: illness cost + free vax cost
            # Paid groups: illness cost - revenue
            free_mask = (action == 1).float()
            paid_mask = (action == 0).float()

            step_cost = (
                c_I * H_g_count.sum() +
                c_V * (U_g_count * free_mask).sum() -
                p_paid * (U_g_count * paid_mask).sum()
            )

            total_cost = total_cost + discount * step_cost
            discount *= self.discount

        return total_cost

    def _rollout_cost_batched(
        self,
        S_g: torch.Tensor,      # [K]
        I_g: torch.Tensor,      # [K]
        V_g: torch.Tensor,      # [K]
        N_g: torch.Tensor,      # [K]
        actions: torch.Tensor,  # [B, K]
        B_mat: torch.Tensor,    # [K, K]
        params: Dict[str, torch.Tensor],
        tau: float,
    ) -> torch.Tensor:          # [B]
        """Batched H-step discounted cost for B candidate actions."""
        c_I = params['c_I']
        c_V = params['c_V']
        p_paid = params['p_paid']

        B = actions.size(0)
        S = S_g.unsqueeze(0).expand(B, -1).contiguous()
        I = I_g.unsqueeze(0).expand(B, -1).contiguous()
        V = V_g.unsqueeze(0).expand(B, -1).contiguous()

        total_cost = torch.zeros(B, device=S_g.device)
        discount = 1.0

        for t in range(self.horizon):
            if self.substeps == 1:
                S, I, V, U, H = self._mean_field_step_batched(S, I, V, actions, B_mat, params, tau)
            else:
                U = torch.zeros_like(S)
                H = torch.zeros_like(S)
                for _ in range(self.substeps):
                    S, I, V, u, h = self._mean_field_step_batched(
                        S, I, V, actions, B_mat, params, tau / self.substeps)
                    U = U + u
                    H = H + h

            U_count = U * N_g
            H_count = H * N_g
            free_mask = (actions == 1).float()
            paid_mask = (actions == 0).float()

            step_cost = (
                c_I * H_count.sum(dim=-1)
                + c_V * (U_count * free_mask).sum(dim=-1)
                - p_paid * (U_count * paid_mask).sum(dim=-1)
            )

            total_cost = total_cost + discount * step_cost
            discount *= self.discount

        return total_cost

    def _enumerate_actions(self, K: int, device: torch.device) -> torch.Tensor:
        """Generate all 2^K possible actions."""
        n_actions = 2 ** K
        actions = torch.zeros(n_actions, K, device=device, dtype=torch.long)
        for i in range(n_actions):
            for k in range(K):
                actions[i, k] = (i >> k) & 1
        return actions

    def _greedy_action_search(
        self,
        S_g: torch.Tensor,
        I_g: torch.Tensor,
        V_g: torch.Tensor,
        N_g: torch.Tensor,
        B: torch.Tensor,
        params: Dict[str, torch.Tensor],
        tau: float,
    ) -> torch.Tensor:
        """
        Greedy search for best action when K is too large for enumeration.

        Starts with all-paid and greedily adds groups to free set.
        """
        device = S_g.device
        K = S_g.size(0)

        action = torch.zeros(K, device=device, dtype=torch.long)

        # Compute baseline cost (all paid)
        baseline_cost = self._rollout_cost(S_g, I_g, V_g, N_g, action, B, params, tau)

        for _ in range(K):
            best_gain = 0.0
            best_group = None

            for g in range(K):
                if action[g] == 0:  # Not yet free
                    action[g] = 1
                    new_cost = self._rollout_cost(S_g, I_g, V_g, N_g, action, B, params, tau)
                    gain = baseline_cost - new_cost
                    action[g] = 0

                    if gain > best_gain:
                        best_gain = gain.item()
                        best_group = g

            if best_group is not None and best_gain > 0:
                action[best_group] = 1
                baseline_cost = baseline_cost - best_gain
            else:
                break

        return action

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        from params import (
            GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D
        )

        sim_env = env.sim_env
        device = sim_env.device
        K = sim_env.K

        # Get decision interval τ
        decision_interval = getattr(env, 'decision_interval', 100)
        tau = decision_interval * sim_env.dt

        # Compute or retrieve cached group mixing matrix
        env_id = id(sim_env)
        if self._B_cache is None or self._last_env_id != env_id:
            self._B_cache = self._compute_group_mixing_matrix(env)
            self._last_env_id = env_id
        B = self._B_cache

        # Get group-level state
        S_g, I_g, V_g, N_g = self._get_group_state(env)

        # Extract parameters
        beta_g = sim_env.group_params[:, GROUP_PARAM_BETA]
        delta_g = sim_env.group_params[:, GROUP_PARAM_DELTA]
        gamma_g = sim_env.group_params[:, GROUP_PARAM_GAMMA]
        d_g = sim_env.group_params[:, GROUP_PARAM_D]

        eta = sim_env.e
        p_paid = sim_env.p_paid
        c_I = sim_env.C_illness
        c_V = sim_env.C_free_vax

        E_free = torch.full((K,), eta, device=device)
        E_paid_g = eta * torch.exp(-d_g * p_paid)

        params = {
            'beta_g': beta_g,
            'delta_g': delta_g,
            'gamma_g': gamma_g,
            'E_free': E_free,
            'E_paid_g': E_paid_g,
            'c_I': c_I,
            'c_V': c_V,
            'p_paid': p_paid,
        }

        # Choose action selection method based on K
        if K <= self.max_enumerate:
            # Enumerate all 2^K actions in a single batched rollout
            actions = self._enumerate_actions(K, device)
            costs = self._rollout_cost_batched(S_g, I_g, V_g, N_g, actions, B, params, tau)
            best_idx = torch.argmin(costs)
            best_action = actions[best_idx]
            self.last_min_cost = float(costs[best_idx])  # discounted H-step cost of the chosen plan
            return best_action.cpu().numpy().astype(np.int32)
        else:
            # Greedy search
            action = self._greedy_action_search(S_g, I_g, V_g, N_g, B, params, tau)
            self.last_min_cost = float(self._rollout_cost(S_g, I_g, V_g, N_g, action, B, params, tau))
            return action.cpu().numpy().astype(np.int32)

    def get_soft_action(self, obs: Dict[str, Any], env: Any, temperature: float = 1.0) -> np.ndarray:
        """
        Get soft action probabilities for KL regularization in TD3.

        Converts binary heuristic action to soft probabilities.
        Higher temperature makes the distribution more uniform.

        Args:
            obs: Observation dictionary
            env: Environment instance
            temperature: Temperature for softening (higher = more uniform)

        Returns:
            Soft action probabilities [K] in range (0, 1)
        """
        # Get hard binary action
        hard_action = self.get_action(obs, env)

        # Convert to soft probabilities
        # For binary action: 0 -> low prob, 1 -> high prob
        # Use sigmoid-like transformation with temperature
        soft_action = np.where(
            hard_action == 1,
            1.0 - 0.1 / temperature,  # High prob for free (action=1)
            0.1 / temperature,         # Low prob for free (action=0)
        )

        # Clamp to valid range
        soft_action = np.clip(soft_action, 0.01, 0.99)

        return soft_action.astype(np.float32)


class ThresholdRulePolicy(BasePolicy):
    """
    Static rule from the Theorem-2 price threshold.

    Group g is designated free when the posted price is at or above its
    threshold p*_g = ln(eta / mu) / d_g, i.e. when paid uptake
    eta * exp(-d_g * p) does not exceed the decay rate mu of infections near
    the fully vaccinated state; otherwise it is paid. When no threshold
    exists (mu <= 0 or eta <= mu), every group gets the fallback status.
    The decision is computed once per episode from the instance parameters.
    """

    def __init__(self, fallback: str = "paid"):
        if fallback not in ("paid", "free"):
            raise ValueError("fallback must be 'paid' or 'free'")
        self.fallback = fallback
        self._action = None

    @property
    def name(self) -> str:
        return f"threshold_rule_{self.fallback}"

    def reset(self) -> None:
        self._action = None

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        if self._action is None:
            from .theorem_analysis import compute_theorem_quantities
            q = compute_theorem_quantities(env)
            K = env.sim_env.K
            if q["threshold_exists"]:
                p_star = np.asarray(q["p_threshold_g"], dtype=float)
                self._action = (q["p_paid_value"] >= p_star).astype(np.int32)
            else:
                self._action = np.full(K, 1 if self.fallback == "free" else 0, dtype=np.int32)
        return self._action.copy()


class ConstantVectorPolicy(BasePolicy):
    """Fixed free/paid vector for every epoch, e.g. bits='10010' (group 0 first)."""

    def __init__(self, bits: str):
        if not bits or any(b not in "01" for b in bits):
            raise ValueError(f"bits must be a 0/1 string, got {bits!r}")
        self.bits = bits
        self._action = np.array([int(b) for b in bits], dtype=np.int32)

    @property
    def name(self) -> str:
        return f"const_{self.bits}"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        if env.sim_env.K != len(self.bits):
            raise ValueError(f"{self.name} needs K={len(self.bits)}, got K={env.sim_env.K}")
        return self._action.copy()


# =============================================================================
# TRAINED POLICY - Wraps learned GNN model
# =============================================================================

class TrainedPolicy(BasePolicy):
    """
    Policy using a trained model (PPO or TD3).

    Loads a checkpoint and uses the learned policy for decision making.
    Automatically detects algorithm type from checkpoint metadata.
    """

    def __init__(
        self,
        model: Any,
        device: torch.device,
        deterministic: bool = True,
        policy_name: Optional[str] = None,
        algorithm: str = 'ppo',
    ):
        """
        Args:
            model: Trained model (GNNActorCritic for PPO, TD3Actor for TD3)
            device: Device to run inference on
            deterministic: If True, use mode of action distribution
            policy_name: Optional custom name for the policy
            algorithm: Algorithm type ('ppo' or 'td3')
        """
        self.model = model
        self.device = device
        self.deterministic = deterministic
        self._policy_name = policy_name
        self.algorithm = algorithm
        self.model.eval()

    @property
    def name(self) -> str:
        if self._policy_name:
            return self._policy_name
        return "trained"

    @property
    def description(self) -> str:
        det_str = "deterministic" if self.deterministic else "stochastic"
        return f"Trained {self.algorithm.upper()} policy ({det_str})"

    def get_action(self, obs: Dict[str, Any], env: Any) -> np.ndarray:
        with torch.no_grad():
            if self.algorithm == 'ppo':
                action, _, _, _ = self.model(obs, deterministic=self.deterministic)
            elif self.algorithm == 'td3':
                # TD3 actor outputs continuous probabilities, threshold at 0.5
                probs = self.model.forward_from_obs(obs, self.device)
                if not self.deterministic:
                    # Add small noise for stochastic evaluation
                    noise = torch.randn_like(probs) * 0.1
                    probs = torch.clamp(probs + noise, 0, 1)
                action = (probs > 0.5).float()
            else:
                raise ValueError(f"Unknown algorithm: {self.algorithm}")
        return action.cpu().numpy().astype(np.int32)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        deterministic: bool = True,
        policy_name: Optional[str] = None,
    ) -> 'TrainedPolicy':
        """
        Load a trained policy from a checkpoint file.

        Automatically detects algorithm type (PPO or TD3) from checkpoint.

        Args:
            checkpoint_path: Path to the .pt checkpoint file
            device: Device to load model on (defaults to CUDA if available)
            deterministic: Whether to use deterministic actions
            policy_name: Optional custom name for the policy

        Returns:
            TrainedPolicy instance
        """
        from params import device as default_device

        if device is None:
            device = default_device

        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Detect algorithm type
        algorithm = checkpoint.get('algorithm', 'ppo')  # Default to PPO for old checkpoints

        if algorithm == 'td3':
            return cls._load_td3(checkpoint, checkpoint_path, device, deterministic, policy_name)
        else:
            return cls._load_ppo(checkpoint, checkpoint_path, device, deterministic, policy_name)

    @classmethod
    def _load_ppo(
        cls,
        checkpoint: Dict,
        checkpoint_path: str,
        device: torch.device,
        deterministic: bool,
        policy_name: Optional[str],
    ) -> 'TrainedPolicy':
        """Load PPO checkpoint."""
        config = checkpoint.get('config', {})
        ppo_config = config.get('ppo', {})

        # Get dimensions from config with defaults
        hidden_dim = ppo_config.get('hidden_dim', 128)
        group_param_dim = ppo_config.get('group_param_dim', 5)
        problem_param_dim = ppo_config.get('problem_param_dim', 15)

        # Detect shared_encoder from config or state_dict keys
        state_dict = checkpoint['policy_state_dict']
        if 'shared_encoder' in ppo_config:
            shared_encoder = ppo_config['shared_encoder']
        else:
            shared_encoder = 'encoder.input_proj.weight' in state_dict

        # Infer global_feature_dim from actual weights
        actor_input_dim = state_dict['actor.mlp.0.weight'].shape[1]
        global_feature_dim = actor_input_dim - hidden_dim - group_param_dim - problem_param_dim

        # Create model with same architecture
        GNNActorCritic = _get_actor_critic()
        model = GNNActorCritic(
            in_dim=ppo_config.get('in_dim', 7),
            hidden_dim=hidden_dim,
            num_gnn_layers=ppo_config.get('num_gnn_layers', 2),
            group_param_dim=group_param_dim,
            global_feature_dim=global_feature_dim,
            problem_param_dim=problem_param_dim,
            dropout=ppo_config.get('dropout', 0.1),
            shared_encoder=shared_encoder,
            encoder=ppo_config.get('encoder', 'gcn'),
        ).to(device)

        model.load_state_dict(checkpoint['policy_state_dict'])
        model.eval()

        if policy_name is None:
            policy_name = f"trained_{Path(checkpoint_path).stem}"

        return cls(model, device, deterministic, policy_name, algorithm='ppo')

    @classmethod
    def _load_td3(
        cls,
        checkpoint: Dict,
        checkpoint_path: str,
        device: torch.device,
        deterministic: bool,
        policy_name: Optional[str],
    ) -> 'TrainedPolicy':
        """Load TD3 checkpoint (only actor needed for inference)."""
        from .td3_networks import TD3Actor

        config = checkpoint.get('config', {})
        td3_config = config.get('td3', {})

        # Get dimensions from config
        hidden_dim = td3_config.get('hidden_dim', 128)
        num_gnn_layers = td3_config.get('num_gnn_layers', 2)
        dropout = td3_config.get('dropout', 0.1)

        # Create actor with same architecture
        actor = TD3Actor(
            hidden_dim=hidden_dim,
            num_gnn_layers=num_gnn_layers,
            dropout=dropout,
        ).to(device)

        # Load actor weights
        actor.load_state_dict(checkpoint['model_state_dict']['actor'])
        actor.eval()

        if policy_name is None:
            policy_name = f"trained_{Path(checkpoint_path).stem}"

        return cls(actor, device, deterministic, policy_name, algorithm='td3')


# =============================================================================
# POLICY REGISTRY
# =============================================================================

# Registry of available policies
POLICY_REGISTRY: Dict[str, type] = {
    "all_free": AllFreePolicy,
    "all_paid": AllPaidPolicy,
    "random": RandomPolicy,
    "half_free": HalfFreePolicy,
    "high_risk_free": HighRiskFreePolicy,
    "price_sensitive_free": PriceSensitiveFreePolicy,
    "largest_groups_free": LargestGroupsFreePolicy,
    "most_infected_free": MostInfectedFreePolicy,
    "composite_score": CompositeScorePolicy,
    "network_heuristic": MultiStepNetworkHeuristicPolicy,  # Default H=10
}

# Preset policies with fixed parameters (for CLI convenience)
_POLICY_PRESETS: Dict[str, tuple] = {
    # Multi-step heuristic with common horizon values
    "network_heuristic_H5": (MultiStepNetworkHeuristicPolicy, {"horizon": 5}),
    "network_heuristic_H20": (MultiStepNetworkHeuristicPolicy, {"horizon": 20}),
    "network_heuristic_H30": (MultiStepNetworkHeuristicPolicy, {"horizon": 30}),  # one training episode
    "network_heuristic_H50": (MultiStepNetworkHeuristicPolicy, {"horizon": 50}),
    # Revision 1: shorter horizons and a one-interval lookahead that integrates
    # within the interval (the plain H=1 rule cannot see infections it averts)
    "network_heuristic_H1": (MultiStepNetworkHeuristicPolicy, {"horizon": 1}),
    "network_heuristic_H2": (MultiStepNetworkHeuristicPolicy, {"horizon": 2}),
    "network_heuristic_H1_sub10": (MultiStepNetworkHeuristicPolicy, {"horizon": 1, "substeps": 10}),
    "threshold_rule_paid": (ThresholdRulePolicy, {"fallback": "paid"}),
    "threshold_rule_free": (ThresholdRulePolicy, {"fallback": "free"}),
}


def get_policy(name: str, **kwargs) -> BasePolicy:
    """
    Get a policy instance by name.

    Args:
        name: Policy name (see POLICY_REGISTRY and _POLICY_PRESETS for available policies)
        **kwargs: Additional arguments passed to policy constructor

    Returns:
        Policy instance

    Raises:
        ValueError: If policy name is not recognized

    Example:
        >>> policy = get_policy("high_risk_free", fraction_free=0.3)
        >>> policy = get_policy("network_heuristic_H20")  # Multi-step with H=20
    """
    # Check presets first (policies with preset parameters)
    if name in _POLICY_PRESETS:
        policy_class, preset_kwargs = _POLICY_PRESETS[name]
        merged_kwargs = {**preset_kwargs, **kwargs}  # Allow overrides
        return policy_class(**merged_kwargs)

    # Check main registry
    if name in POLICY_REGISTRY:
        return POLICY_REGISTRY[name](**kwargs)

    # Fixed free/paid vectors: const_<bits>, e.g. const_10010
    if name.startswith("const_"):
        return ConstantVectorPolicy(name[len("const_"):])

    # Not found - show available options
    available = sorted(set(POLICY_REGISTRY.keys()) | set(_POLICY_PRESETS.keys()))
    raise ValueError(f"Unknown policy: '{name}'. Available: {', '.join(available)}")


def list_policies() -> List[str]:
    """Return list of available policy names (including presets)."""
    return sorted(set(POLICY_REGISTRY.keys()) | set(_POLICY_PRESETS.keys()))


def register_policy(name: str, policy_class: type) -> None:
    """
    Register a new policy class.

    Args:
        name: Name to register the policy under
        policy_class: Policy class (must inherit from BasePolicy)

    Example:
        >>> class MyCustomPolicy(BasePolicy):
        ...     @property
        ...     def name(self): return "my_custom"
        ...     def get_action(self, obs, env): return np.ones(env.sim_env.K)
        >>> register_policy("my_custom", MyCustomPolicy)
    """
    if not issubclass(policy_class, BasePolicy):
        raise TypeError(f"Policy class must inherit from BasePolicy, got {type(policy_class)}")
    POLICY_REGISTRY[name] = policy_class
