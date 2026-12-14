"""
Gymnasium environment wrapper for VaccineAllocationEnvironment.

This module provides a gym.Env interface for the SIV simulation with
dual pricing policy, enabling RL algorithms to learn optimal pricing strategies.

Action Space:
    MultiBinary(K) - For each group, decide if vaccination is free (1) or paid (0)

Observation Space:
    Dict containing:
    - node_features: [N, INDIVIDUAL_FEATURE_DIM] - individual node features
    - edge_index: [2, E] - contact network edges
    - group_params: [K, GROUP_PARAM_DIM] - group parameters
    - group_assignment: [N] - which group each individual belongs to
    - global_features: [D_g] - normalized global state
    - problem_params: [D_p] - problem parameters

Reward:
    Negative total cost = -(illness_cost + free_vaccination_cost)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional, Any, Union

from params import (
    env_params as default_env_params,
    env_params_range as default_env_params_range,
    device as default_device,
    INDIVIDUAL_FEATURE_DIM,
    GROUP_PARAM_DIM,
    NUM_COMPARTMENTS,
    COMPARTMENT_S,
    COMPARTMENT_I,
    COMPARTMENT_V,
    GROUP_PARAM_BETA,
    GROUP_PARAM_DELTA,
    GROUP_PARAM_GAMMA,
    GROUP_PARAM_D,
    GROUP_PARAM_FREE,
)
from environment import VaccineAllocationEnvironment
from environment_nimf import NIMFVaccineAllocationEnvironment


class VaccineAllocationGymEnv(gym.Env):
    """
    Gymnasium wrapper for VaccineAllocationEnvironment with Dual Pricing Policy.

    The agent decides which groups receive free vaccination at each decision interval.
    The goal is to minimize total cost: illness cost + free vaccination (inequality) cost.

    Observation Space (Dict):
        - node_features: [N, INDIVIDUAL_FEATURE_DIM] - [S, I, V, group_id, x, y]
        - edge_index: [2, E] - contact network edges
        - group_params: [K, GROUP_PARAM_DIM] - [beta_k, delta_k, gamma_k, d_k, free_status]
        - group_assignment: [N] - which group each node belongs to
        - global_features: [D_g] - normalized global state features
        - problem_params: [D_p] - normalized problem parameters
        - num_individuals: int
        - num_groups: int

    Action Space:
        MultiBinary(K) - binary decision for each group (1=free, 0=paid)

    Reward:
        Negative scaled total cost per decision step
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        randomize: bool = True,
        decision_interval: int = 100,
        max_episode_steps: int = 50,
        terminate_on_eradication: bool = True,
        env_params: Optional[Dict] = None,
        env_params_range: Optional[Dict] = None,
        device: Optional[torch.device] = None,
        render_mode: Optional[str] = None,
        use_nimf: bool = False,
        structure_seed: Optional[int] = None,
        auto_seed_base: Optional[int] = None,
        sim_env_cls: Optional[type] = None,
    ):
        """
        Initialize the Gymnasium environment.

        Args:
            randomize: Whether to randomize parameters each episode
            decision_interval: Number of dt timesteps between decisions
            max_episode_steps: Maximum number of decisions per episode
            terminate_on_eradication: End episode when infection is eradicated
            env_params: Base environment parameters
            env_params_range: Ranges for randomization
            device: Torch device for tensors
            render_mode: Rendering mode
            structure_seed: Fixed instance structure (graph, groups, group
                parameters) for every episode; reset(seed) then varies only the
                initial state and the transitions. None rebuilds the structure
                from each episode seed.
            auto_seed_base: If set, reset() without a seed draws its episode seed
                from (auto_seed_base, reset counter), which makes training
                episodes reproducible.
            sim_env_cls: Simulator class to use instead of the default (for
                model variants in robustness checks); set before the first reset.
        """
        super().__init__()
        self.structure_seed = structure_seed
        self.auto_seed_base = auto_seed_base
        self.sim_env_cls = sim_env_cls
        self._reset_count = 0

        self.randomize = randomize
        self.decision_interval = decision_interval
        self.max_episode_steps = max_episode_steps
        self.terminate_on_eradication = terminate_on_eradication
        self.env_params = env_params if env_params is not None else default_env_params.copy()
        self.env_params_range = env_params_range if env_params_range is not None else default_env_params_range.copy()
        self.device = device if device is not None else default_device
        self.render_mode = render_mode
        self.use_nimf = use_nimf

        # Create initial environment
        self._create_env()

        # Define action space: binary decision for each group
        self._K = self.sim_env.K
        self.action_space = spaces.MultiBinary(self._K)

        # Define observation space
        self.observation_space = self._create_observation_space()

        # Episode state
        self._current_step = 0
        self._cumulative_cost = 0.0
        self._episode_info = {}

    def _create_env(self, seed: Optional[int] = None) -> None:
        """Create or recreate the underlying environment."""
        env_cls = self.sim_env_cls or (
            NIMFVaccineAllocationEnvironment if self.use_nimf else VaccineAllocationEnvironment)
        self.sim_env = env_cls(
            randomize=self.randomize,
            env_params=self.env_params,
            env_params_range=self.env_params_range,
            seed=seed,
            structure_seed=self.structure_seed,
        )

    def _create_observation_space(self) -> spaces.Dict:
        """
        Create the observation space dictionary.

        Uses generous bounds to accommodate domain randomization.
        """
        max_N = 10000   # Maximum individuals
        max_K = 100     # Maximum groups
        max_edges = max_N * 50  # Generous edge bound

        # Feature dimensions from params
        individual_feature_dim = INDIVIDUAL_FEATURE_DIM  # 7
        group_param_dim = GROUP_PARAM_DIM  # 5
        global_feature_dim = 12  # Removed time features
        problem_param_dim = 15

        return spaces.Dict({
            "node_features": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(max_N, individual_feature_dim), dtype=np.float32
            ),
            "edge_index": spaces.Box(
                low=0, high=max_N,
                shape=(2, max_edges), dtype=np.int64
            ),
            "group_params": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(max_K, group_param_dim), dtype=np.float32
            ),
            "group_assignment": spaces.Box(
                low=0, high=max_K,
                shape=(max_N,), dtype=np.int64
            ),
            "global_features": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(global_feature_dim,), dtype=np.float32
            ),
            "problem_params": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(problem_param_dim,), dtype=np.float32
            ),
            "num_individuals": spaces.Discrete(max_N + 1),
            "num_groups": spaces.Discrete(max_K + 1),
        })

    def _get_observation(self) -> Dict[str, Any]:
        """
        Extract current state as observation dictionary.

        Returns observation with all features needed for the GNN policy.
        """
        sim_env = self.sim_env
        N = sim_env.N
        K = sim_env.K

        # Node features - keep on GPU. The simulator updates data.x and
        # group_params in place, so the observation holds copies: a stored
        # observation must keep the state at which the decision was made.
        node_features = sim_env.data.x.clone()
        edge_index = sim_env.data.edge_index
        group_params = sim_env.group_params.clone()
        group_assignment = sim_env.group_assignment

        # Compute global features
        states = node_features[:, :NUM_COMPARTMENTS]
        S_count = states[:, COMPARTMENT_S].sum()
        I_count = states[:, COMPARTMENT_I].sum()
        V_count = states[:, COMPARTMENT_V].sum()

        # Group statistics
        free_groups = (group_params[:, GROUP_PARAM_FREE] > 0.5).sum()

        # Count susceptibles in free-vaccination groups
        free_vax_individual = group_params[group_assignment, GROUP_PARAM_FREE]
        total_in_free = (states[:, COMPARTMENT_S] * free_vax_individual).sum()

        # Compute mean parameters (weighted by group size)
        group_sizes = sim_env.group_sizes
        total_size = group_sizes.sum() + 1e-6
        mean_beta = (group_params[:, GROUP_PARAM_BETA] * group_sizes).sum() / total_size
        mean_delta = (group_params[:, GROUP_PARAM_DELTA] * group_sizes).sum() / total_size
        mean_gamma = (group_params[:, GROUP_PARAM_GAMMA] * group_sizes).sum() / total_size
        mean_d = (group_params[:, GROUP_PARAM_D] * group_sizes).sum() / total_size

        global_features = torch.tensor([
            S_count / N,                                   # Susceptible fraction
            I_count / N,                                   # Infected fraction
            V_count / N,                                   # Vaccinated fraction
            free_groups / K,                               # Free vaccination group fraction
            total_in_free / (S_count + 1e-6),             # Fraction of susceptibles in free groups
            N / 1000,                                      # Normalized N
            K / 20,                                        # Normalized K
            mean_beta,                                     # Mean transmission rate
            mean_delta,                                    # Mean recovery rate
            mean_gamma,                                    # Mean breakthrough rate
            mean_d,                                        # Mean price sensitivity
            sim_env.p_paid / 10.0,                         # Normalized paid price
        ], dtype=torch.float32, device=self.device)

        # Problem parameters (normalized)
        problem_params = torch.tensor([
            sim_env.beta_mean,
            sim_env.delta_mean,
            sim_env.gamma_beta_ratio,
            sim_env.e / 2.0,                               # Normalized base vax rate
            sim_env.d_mean,
            sim_env.p_paid / 10.0,                         # Normalized paid price
            sim_env.C_illness / 20.0,                      # Normalized illness cost
            sim_env.C_free_vax / 5.0,                      # Normalized free vax cost
            sim_env.avg_deg / 15.0,                        # Normalized avg degree
            sim_env.dt * 100,                              # Normalized dt
            self.decision_interval / 200.0,                # Normalized decision interval
            self._cumulative_cost / (N * 100),             # Normalized cumulative cost
            S_count / N,                                   # Current S fraction (duplicate for policy)
            I_count / N,                                   # Current I fraction
            V_count / N,                                   # Current V fraction
        ], dtype=torch.float32, device=self.device)

        return {
            "node_features": node_features,
            "edge_index": edge_index,
            "group_params": group_params,
            "group_assignment": group_assignment,
            "global_features": global_features,
            "problem_params": problem_params,
            "num_individuals": N,
            "num_groups": K,
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset the environment for a new episode."""
        if seed is None and self.auto_seed_base is not None:
            seed = int(np.random.SeedSequence([self.auto_seed_base, self._reset_count]).generate_state(1)[0])
            self._reset_count += 1
        super().reset(seed=seed)

        # Create new environment with instance-level seed (no global state modification)
        self._create_env(seed=seed)

        # Update action space if K changed
        new_K = self.sim_env.K
        if new_K != self._K:
            self._K = new_K
            self.action_space = spaces.MultiBinary(self._K)

        # Reset episode state
        self._current_step = 0
        self._cumulative_cost = 0.0
        self._episode_info = {
            "total_infections": 0,
            "total_recoveries": 0,
            "total_vaccinations": 0,
            "total_vaccinations_free": 0,
            "total_vaccinations_paid": 0,
            "total_breakthroughs": 0,
            "total_illness_cost": 0.0,
            "total_free_vax_cost": 0.0,
            "total_paid_vax_revenue": 0.0,
            "N": self.sim_env.N,
            "K": self.sim_env.K,
        }

        obs = self._get_observation()
        info = {"episode_info": self._episode_info.copy()}

        return obs, info

    def step(
        self,
        action: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """
        Execute one decision step in the environment.

        Args:
            action: Binary array [K] where 1=free vaccination, 0=paid

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Convert action to tensor
        if isinstance(action, torch.Tensor):
            action_tensor = action.to(device=self.device, dtype=torch.float32).flatten()
        else:
            action_tensor = torch.tensor(action, dtype=torch.float32, device=self.device).flatten()

        if action_tensor.shape[0] != self._K:
            raise ValueError(f"Action length {action_tensor.shape[0]} != K={self._K}")

        N = self.sim_env.N
        K = self.sim_env.K

        # Set pricing decision
        self.sim_env.set_pricing_decision(action_tensor)

        # Run simulation for decision_interval steps
        _, step_cost, details = self.sim_env.step(
            num_dt=self.decision_interval,
            verbose=False,
            visualize=False,
            return_details=True
        )

        # Extract costs and revenue
        illness_cost = details.get('illness_cost', 0.0)
        free_vax_cost = details.get('free_vax_cost', 0.0)
        paid_vax_revenue = details.get('paid_vax_revenue', 0.0)
        current_I = details.get('current_infected', 0)

        # Update episode tracking
        self._episode_info["total_infections"] += details.get('new_infections', 0)
        self._episode_info["total_recoveries"] += details.get('new_recoveries', 0)
        self._episode_info["total_vaccinations"] += details.get('new_vaccinations', 0)
        self._episode_info["total_vaccinations_free"] += details.get('new_vaccinations_free', 0)
        self._episode_info["total_vaccinations_paid"] += details.get('new_vaccinations_paid', 0)
        self._episode_info["total_breakthroughs"] += details.get('new_breakthroughs', 0)
        self._episode_info["total_illness_cost"] += illness_cost
        self._episode_info["total_free_vax_cost"] += free_vax_cost
        self._episode_info["total_paid_vax_revenue"] += paid_vax_revenue

        # Update cumulative cost
        self._cumulative_cost += step_cost

        # Compute reward with scaling
        # Scale costs by network size for comparable rewards across different N
        # Total cost = illness_cost + free_vax_cost - paid_vax_revenue
        scaled_illness_cost = illness_cost / N
        scaled_free_vax_cost = free_vax_cost / N
        scaled_paid_vax_revenue = paid_vax_revenue / N
        scaled_total_cost = scaled_illness_cost + scaled_free_vax_cost - scaled_paid_vax_revenue
        reward = -scaled_total_cost

        # Check termination conditions
        self._current_step += 1

        # Terminate if infection is eradicated
        terminated = self.terminate_on_eradication and (current_I == 0)
        truncated = self._current_step >= self.max_episode_steps

        # Get observation
        obs = self._get_observation()

        # Build info dict
        info = {
            "episode_info": self._episode_info.copy(),
            "step_cost": step_cost,
            "scaled_step_cost": scaled_total_cost,
            "illness_cost": illness_cost,
            "free_vax_cost": free_vax_cost,
            "paid_vax_revenue": paid_vax_revenue,
            "cumulative_cost": self._cumulative_cost,
            "current_susceptible": details.get('current_susceptible', 0),
            "current_infected": current_I,
            "current_vaccinated": details.get('current_vaccinated', 0),
            "current_step": self._current_step,
            "free_vaccination_groups": int(action_tensor.sum().item()),
            "new_infections": details.get('new_infections', 0),
            "new_vaccinations": details.get('new_vaccinations', 0),
            "new_vaccinations_free": details.get('new_vaccinations_free', 0),
            "new_vaccinations_paid": details.get('new_vaccinations_paid', 0),
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            self.sim_env.visualize_network(legend=True, save=False)

    def close(self):
        """Clean up resources."""
        pass

    def get_sim_env(self) -> VaccineAllocationEnvironment:
        """Get the underlying environment instance."""
        return self.sim_env

    @classmethod
    def from_saved_problem(
        cls,
        filepath: str,
        decision_interval: int = 100,
        max_episode_steps: int = 50,
        terminate_on_eradication: bool = True,
        device: Optional[torch.device] = None,
        **kwargs
    ) -> "VaccineAllocationGymEnv":
        """Create environment from a saved problem file."""
        env = cls(
            randomize=False,
            decision_interval=decision_interval,
            max_episode_steps=max_episode_steps,
            terminate_on_eradication=terminate_on_eradication,
            device=device,
            **kwargs
        )

        env.sim_env = VaccineAllocationEnvironment.load(filepath, device=device)

        env._K = env.sim_env.K
        env.action_space = spaces.MultiBinary(env._K)

        return env
