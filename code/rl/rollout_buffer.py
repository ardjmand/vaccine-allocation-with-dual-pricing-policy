"""
Rollout buffer for PPO training.

Stores trajectories and computes Generalized Advantage Estimation (GAE).
Handles variable-size graph observations.

This module is problem-agnostic and can be reused across different domains.
"""

import torch
import numpy as np
from torch import Tensor
from typing import Dict, List, Iterator, Any, Optional, Union
from dataclasses import dataclass


@dataclass
class Transition:
    """Single transition in rollout buffer."""
    observation: Dict[str, Any]           # Graph observation dictionary
    action: Union[Tensor, np.ndarray]     # Actions (tensor or numpy)
    log_prob: float                       # Sum of action log probabilities
    reward: float                         # Scalar reward
    value: float                          # Value estimate
    done: bool                            # Episode termination flag
    heuristic_action: Optional[Union[Tensor, np.ndarray]] = None  # Heuristic action (for KL reg)


class RolloutBuffer:
    """
    Buffer for storing PPO rollout trajectories.

    Handles variable-size graphs by storing observation dictionaries.
    Computes advantages using Generalized Advantage Estimation (GAE).

    GAE Formula:
        delta_t = r_t + gamma * V(s_{t+1}) * (1 - done) - V(s_t)
        A_t = sum_{l=0}^{T-t} (gamma * lambda)^l * delta_{t+l}
    """

    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        """
        Initialize the rollout buffer.

        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # Storage
        self.observations: List[Dict[str, Any]] = []
        self.actions: List[Union[Tensor, np.ndarray]] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []
        self.heuristic_actions: List[Optional[Union[Tensor, np.ndarray]]] = []  # For KL regularization

        # Computed after rollout
        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None

        # For vectorized environments
        self.env_indices: List[int] = []

    def add(
        self,
        obs: Dict[str, Any],
        action: Union[Tensor, np.ndarray],
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
        env_idx: int = 0,
        heuristic_action: Optional[Union[Tensor, np.ndarray]] = None,
    ) -> None:
        """
        Add a transition to the buffer.

        Args:
            obs: Observation dictionary
            action: Action taken (tensor or numpy array)
            log_prob: Log probability of action
            reward: Reward received
            value: Value estimate V(s)
            done: Episode done flag
            env_idx: Environment index (for vectorized envs)
            heuristic_action: Optional heuristic action for KL regularization
        """
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.env_indices.append(env_idx)
        self.heuristic_actions.append(heuristic_action)

    def compute_returns_and_advantages(
        self,
        last_value: float,
        last_done: bool,
    ) -> None:
        """
        Compute GAE advantages and returns.

        Args:
            last_value: Value estimate for the final state
            last_done: Whether the final state is terminal
        """
        n = len(self.rewards)
        self.advantages = np.zeros(n, dtype=np.float32)
        self.returns = np.zeros(n, dtype=np.float32)

        # Convert to arrays for efficient computation
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        # Append last value for bootstrapping
        values_ext = np.append(values, last_value)
        dones_ext = np.append(dones, float(last_done))

        # Compute GAE backwards
        gae = 0.0
        for t in reversed(range(n)):
            # TD error
            delta = rewards[t] + self.gamma * values_ext[t + 1] * (1 - dones_ext[t]) - values[t]

            # GAE
            gae = delta + self.gamma * self.gae_lambda * (1 - dones_ext[t]) * gae
            self.advantages[t] = gae

        # Returns = advantages + values
        self.returns = self.advantages + values

    def compute_returns_and_advantages_vec(
        self,
        last_values: np.ndarray,
        last_dones: List[bool],
    ) -> None:
        """
        Compute GAE advantages for vectorized environments.

        Args:
            last_values: Value estimates for final states [num_envs]
            last_dones: Whether final states are terminal [num_envs]
        """
        n = len(self.rewards)
        if n == 0:
            self.advantages = np.array([], dtype=np.float32)
            self.returns = np.array([], dtype=np.float32)
            return

        num_envs = len(last_values)

        # Convert to arrays
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        env_indices = np.array(self.env_indices, dtype=np.int32)

        self.advantages = np.zeros(n, dtype=np.float32)

        # Compute GAE backwards, tracking per-env state
        gae = np.zeros(num_envs, dtype=np.float32)

        for env_idx in range(num_envs):
            gae[env_idx] = 0.0

        # Process backwards
        for t in reversed(range(n)):
            env_idx = env_indices[t]

            # Determine next value for bootstrapping
            next_idx = None
            for future_t in range(t + 1, n):
                if env_indices[future_t] == env_idx:
                    next_idx = future_t
                    break

            if next_idx is not None:
                next_value = values[next_idx]
                next_done = dones[t]
            else:
                next_value = last_values[env_idx]
                next_done = float(last_dones[env_idx])

            # TD error
            delta = rewards[t] + self.gamma * next_value * (1 - next_done) - values[t]

            # GAE - reset if done, otherwise propagate
            if dones[t]:
                gae[env_idx] = delta
            else:
                gae[env_idx] = delta + self.gamma * self.gae_lambda * gae[env_idx]

            self.advantages[t] = gae[env_idx]

        # Returns = advantages + values
        self.returns = self.advantages + values

    def get_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """
        Yield mini-batches for PPO updates.

        Args:
            batch_size: Number of transitions per batch
            shuffle: Whether to shuffle indices

        Yields:
            Dictionary with batch data
        """
        n = len(self.rewards)
        indices = np.arange(n)

        if shuffle:
            np.random.shuffle(indices)

        # Generate batches
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_indices = indices[start:end]

            yield {
                'indices': batch_indices,
                'observations': [self.observations[i] for i in batch_indices],
                'actions': [self.actions[i] for i in batch_indices],
                'old_log_probs': np.array([self.log_probs[i] for i in batch_indices]),
                'advantages': self.advantages[batch_indices],
                'returns': self.returns[batch_indices],
                'values': np.array([self.values[i] for i in batch_indices]),
                'heuristic_actions': [self.heuristic_actions[i] for i in batch_indices],
            }

    def get_all(self) -> Dict[str, Any]:
        """Get all data in buffer."""
        return {
            'observations': self.observations,
            'actions': self.actions,
            'old_log_probs': np.array(self.log_probs),
            'rewards': np.array(self.rewards),
            'values': np.array(self.values),
            'dones': np.array(self.dones),
            'advantages': self.advantages,
            'returns': self.returns,
            'heuristic_actions': self.heuristic_actions,
        }

    def clear(self) -> None:
        """Clear buffer for new rollout."""
        self.observations: List[Dict[str, Any]] = []
        self.actions: List[Union[Tensor, np.ndarray]] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []
        self.env_indices: List[int] = []
        self.heuristic_actions: List[Optional[Union[Tensor, np.ndarray]]] = []
        self.advantages = None
        self.returns = None

    def __len__(self) -> int:
        return len(self.rewards)

    @property
    def size(self) -> int:
        return len(self.rewards)


class EpisodeBuffer:
    """Buffer for tracking episode-level statistics."""

    def __init__(self, max_episodes: int = 100):
        self.max_episodes = max_episodes
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_infos: List[Dict] = []

    def add_episode(
        self,
        total_reward: float,
        length: int,
        info: Optional[Dict] = None,
    ) -> None:
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(length)
        self.episode_infos.append(info if info is not None else {})

        if len(self.episode_rewards) > self.max_episodes:
            self.episode_rewards.pop(0)
            self.episode_lengths.pop(0)
            self.episode_infos.pop(0)

    def get_stats(self) -> Dict[str, float]:
        if len(self.episode_rewards) == 0:
            return {
                'mean_reward': 0.0,
                'std_reward': 0.0,
                'min_reward': 0.0,
                'max_reward': 0.0,
                'mean_length': 0.0,
                'num_episodes': 0,
            }

        rewards = np.array(self.episode_rewards)
        lengths = np.array(self.episode_lengths)

        return {
            'mean_reward': float(rewards.mean()),
            'std_reward': float(rewards.std()),
            'min_reward': float(rewards.min()),
            'max_reward': float(rewards.max()),
            'mean_length': float(lengths.mean()),
            'num_episodes': len(rewards),
        }

    def clear(self) -> None:
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_infos = []


class StepMetricsBuffer:
    """
    Buffer for tracking step-level metrics for TensorBoard logging.

    Tracks vaccine allocation specific metrics:
    - Cost components: illness, free vaccination, paid vaccination revenue
    - State fractions: S, I, V
    - Vaccination metrics: free vs paid vaccinations
    - Action metrics: fraction of groups with free vaccination
    """

    def __init__(self, max_steps: int = 10000):
        self.max_steps = max_steps

        # Cost components
        self.illness_costs: List[float] = []
        self.free_vax_costs: List[float] = []
        self.paid_vax_revenues: List[float] = []
        self.total_costs: List[float] = []

        # State fractions
        self.susceptible_fracs: List[float] = []
        self.infected_fracs: List[float] = []
        self.vaccinated_fracs: List[float] = []

        # Vaccination metrics
        self.new_infections: List[int] = []
        self.new_vaccinations_free: List[int] = []
        self.new_vaccinations_paid: List[int] = []

        # Action metrics
        self.free_group_fracs: List[float] = []

    def add_step(
        self,
        info: Dict[str, Any],
        N: int,
        K: int,
    ) -> None:
        """Record step metrics from info dict."""
        # Cost components
        illness_cost = info.get('illness_cost', 0)
        free_vax_cost = info.get('free_vax_cost', 0)
        paid_vax_revenue = info.get('paid_vax_revenue', 0)
        total_cost = illness_cost + free_vax_cost - paid_vax_revenue

        self.illness_costs.append(illness_cost)
        self.free_vax_costs.append(free_vax_cost)
        self.paid_vax_revenues.append(paid_vax_revenue)
        self.total_costs.append(total_cost)

        # State fractions
        current_S = info.get('current_susceptible', 0)
        current_I = info.get('current_infected', 0)
        current_V = info.get('current_vaccinated', 0)

        self.susceptible_fracs.append(current_S / N if N > 0 else 0)
        self.infected_fracs.append(current_I / N if N > 0 else 0)
        self.vaccinated_fracs.append(current_V / N if N > 0 else 0)

        # Vaccination metrics
        self.new_infections.append(info.get('new_infections', 0))
        self.new_vaccinations_free.append(info.get('new_vaccinations_free', 0))
        self.new_vaccinations_paid.append(info.get('new_vaccinations_paid', 0))

        # Action metrics
        free_groups = info.get('free_vaccination_groups', 0)
        self.free_group_fracs.append(free_groups / K if K > 0 else 0)

        if len(self.illness_costs) > self.max_steps:
            self._trim()

    def _trim(self) -> None:
        trim_size = self.max_steps // 2
        self.illness_costs = self.illness_costs[-trim_size:]
        self.free_vax_costs = self.free_vax_costs[-trim_size:]
        self.paid_vax_revenues = self.paid_vax_revenues[-trim_size:]
        self.total_costs = self.total_costs[-trim_size:]
        self.susceptible_fracs = self.susceptible_fracs[-trim_size:]
        self.infected_fracs = self.infected_fracs[-trim_size:]
        self.vaccinated_fracs = self.vaccinated_fracs[-trim_size:]
        self.new_infections = self.new_infections[-trim_size:]
        self.new_vaccinations_free = self.new_vaccinations_free[-trim_size:]
        self.new_vaccinations_paid = self.new_vaccinations_paid[-trim_size:]
        self.free_group_fracs = self.free_group_fracs[-trim_size:]

    def get_stats(self) -> Dict[str, float]:
        if len(self.illness_costs) == 0:
            return {}

        return {
            'mean_illness_cost': float(np.mean(self.illness_costs)),
            'mean_free_vax_cost': float(np.mean(self.free_vax_costs)),
            'mean_paid_vax_revenue': float(np.mean(self.paid_vax_revenues)),
            'mean_total_cost': float(np.mean(self.total_costs)),
            'mean_susceptible_frac': float(np.mean(self.susceptible_fracs)),
            'mean_infected_frac': float(np.mean(self.infected_fracs)),
            'mean_vaccinated_frac': float(np.mean(self.vaccinated_fracs)),
            'mean_new_infections': float(np.mean(self.new_infections)),
            'mean_new_vax_free': float(np.mean(self.new_vaccinations_free)),
            'mean_new_vax_paid': float(np.mean(self.new_vaccinations_paid)),
            'mean_free_group_frac': float(np.mean(self.free_group_fracs)),
        }

    def clear(self) -> None:
        self.illness_costs = []
        self.free_vax_costs = []
        self.paid_vax_revenues = []
        self.total_costs = []
        self.susceptible_fracs = []
        self.infected_fracs = []
        self.vaccinated_fracs = []
        self.new_infections = []
        self.new_vaccinations_free = []
        self.new_vaccinations_paid = []
        self.free_group_fracs = []
