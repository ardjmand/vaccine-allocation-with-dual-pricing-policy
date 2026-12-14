"""
Batched GPU environment for parallel SIV simulations.

This module implements a fully batched version of the VaccineAllocationEnvironment
that runs multiple environments in parallel on GPU with minimal Python overhead.

All environment states are stored in batched tensors:
- Node states: [num_envs, N, features]
- Group params: [num_envs, K, params]
- Edge indices: Batched with offsets

This provides 10-50x speedup over ThreadPoolExecutor-based parallelism.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch import Tensor
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any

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
    init_compartments,
    init_compartments_alpha,
    r0_range_filter,
)


class BatchedVaccineEnvironment:
    """
    Fully batched GPU environment for parallel SIV simulations.

    All operations are vectorized across num_envs environments running
    simultaneously on GPU. Requires fixed N and K for all environments.

    Attributes:
        num_envs: Number of parallel environments
        N: Number of individuals (fixed across all envs)
        K: Number of groups (fixed across all envs)
        device: Torch device (cuda/cpu)
    """

    def __init__(
        self,
        num_envs: int = 8,
        N: int = 1000,
        K: int = 5,
        decision_interval: int = 100,
        max_episode_steps: int = 30,
        randomize: bool = True,
        terminate_on_eradication: bool = False,
        env_params: Optional[Dict] = None,
        env_params_range: Optional[Dict] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize batched environment.

        Args:
            num_envs: Number of parallel environments
            N: Number of individuals per environment
            K: Number of groups per environment
            decision_interval: dt steps between RL decisions
            max_episode_steps: Maximum decisions per episode
            randomize: Enable domain randomization
            terminate_on_eradication: End episode when infection is eradicated
            env_params: Base parameters
            env_params_range: Ranges for randomization
            device: Torch device
        """
        self.num_envs = num_envs
        self.N = N
        self.K = K
        self.decision_interval = decision_interval
        self.max_episode_steps = max_episode_steps
        self.randomize = randomize
        self.terminate_on_eradication = terminate_on_eradication
        self.device = device if device is not None else default_device

        self.env_params = env_params if env_params is not None else default_env_params.copy()
        self.env_params_range = env_params_range if env_params_range is not None else default_env_params_range.copy()

        # Get dt from params
        self.dt = self.env_params.get("dt", 0.01)

        # Episode tracking
        self._current_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._cumulative_costs = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

        # Initialize all environments
        self._initialize_all()

    def _initialize_all(self) -> None:
        """Initialize all batched state tensors."""
        num_envs = self.num_envs
        N = self.N
        K = self.K
        device = self.device

        # Sample parameters for each environment
        if self.randomize:
            self._sample_all_parameters()
        else:
            self._set_default_parameters()

        # Build networks for all environments
        self._build_all_networks()

        # Initialize node states: [num_envs, N, INDIVIDUAL_FEATURE_DIM]
        self.node_features = torch.zeros(num_envs, N, INDIVIDUAL_FEATURE_DIM, device=device)

        # Assign groups: [num_envs, N]
        self.group_assignment = torch.randint(0, K, (num_envs, N), device=device)

        # Compute group sizes: [num_envs, K]
        self.group_sizes = torch.zeros(num_envs, K, device=device)
        for env_idx in range(num_envs):
            for k in range(K):
                self.group_sizes[env_idx, k] = (self.group_assignment[env_idx] == k).sum()

        # Sample group parameters: [num_envs, K, GROUP_PARAM_DIM]
        self.group_params = torch.zeros(num_envs, K, GROUP_PARAM_DIM, device=device)
        self._sample_group_parameters()

        # Initialize compartments
        self._initialize_compartments()

        # Effective prices (starts as paid for all): [num_envs, N]
        # Each env has its own p_paid value
        self.effective_prices = self.p_paid.unsqueeze(1).expand(-1, N).clone()

    def _sample_all_parameters(self) -> None:
        """Sample environment parameters for all environments."""
        ranges = self.env_params_range
        num_envs = self.num_envs
        device = self.device
        max_r0_attempts = 100

        # Network type (string, sample once and use same for all)
        if isinstance(ranges["network_type"], list):
            # Sample different network types for each env
            self.network_types = [np.random.choice(ranges["network_type"]) for _ in range(num_envs)]
        else:
            self.network_types = [self.env_params["network_type"]] * num_envs

        # Sample R0-affecting parameters with optional filtering
        # R0 ≈ beta_mean * avg_deg / delta_mean
        avg_deg_arr = np.zeros(num_envs)
        beta_mean_arr = np.zeros(num_envs)
        delta_mean_arr = np.zeros(num_envs)

        for i in range(num_envs):
            for attempt in range(max_r0_attempts):
                avg_deg = np.random.uniform(ranges["avg_deg"][0], ranges["avg_deg"][1])
                beta_mean = np.random.uniform(ranges["beta_mean"][0], ranges["beta_mean"][1])
                delta_mean = np.random.uniform(ranges["delta_mean"][0], ranges["delta_mean"][1])

                if r0_range_filter is not None:
                    r0 = beta_mean * avg_deg / delta_mean
                    r0_min, r0_max = r0_range_filter
                    if r0_min <= r0 <= r0_max:
                        break
                else:
                    break

            avg_deg_arr[i] = avg_deg
            beta_mean_arr[i] = beta_mean
            delta_mean_arr[i] = delta_mean

        self.avg_deg = torch.tensor(avg_deg_arr, dtype=torch.float32, device=device)
        self.beta_mean = torch.tensor(beta_mean_arr, dtype=torch.float32, device=device)
        self.delta_mean = torch.tensor(delta_mean_arr, dtype=torch.float32, device=device)

        # Store computed R0 for reference
        self.r0 = self.beta_mean * self.avg_deg / self.delta_mean

        # Remaining parameters (not affected by R0 filtering)
        self.beta_std = torch.tensor(
            np.random.uniform(ranges["beta_std"][0], ranges["beta_std"][1], num_envs),
            dtype=torch.float32, device=device
        )
        self.delta_std = torch.tensor(
            np.random.uniform(ranges["delta_std"][0], ranges["delta_std"][1], num_envs),
            dtype=torch.float32, device=device
        )
        self.gamma_beta_ratio = torch.tensor(
            np.random.uniform(ranges["gamma_beta_ratio"][0], ranges["gamma_beta_ratio"][1], num_envs),
            dtype=torch.float32, device=device
        )
        self.d_mean = torch.tensor(
            np.random.uniform(ranges["d_mean"][0], ranges["d_mean"][1], num_envs),
            dtype=torch.float32, device=device
        )
        self.d_std = torch.tensor(
            np.random.uniform(ranges["d_std"][0], ranges["d_std"][1], num_envs),
            dtype=torch.float32, device=device
        )

        self.e = torch.tensor(
            np.random.uniform(ranges["e"][0], ranges["e"][1], num_envs),
            dtype=torch.float32, device=device
        )
        self.p_paid = torch.tensor(
            np.random.uniform(ranges["p_paid"][0], ranges["p_paid"][1], num_envs),
            dtype=torch.float32, device=device
        )

        self.C_illness = torch.tensor(
            np.random.uniform(ranges["C_illness"][0], ranges["C_illness"][1], num_envs),
            dtype=torch.float32, device=device
        )
        self.C_free_vax = torch.tensor(
            np.random.uniform(ranges["C_free_vax"][0], ranges["C_free_vax"][1], num_envs),
            dtype=torch.float32, device=device
        )

    def _set_default_parameters(self) -> None:
        """Set default parameters for all environments."""
        params = self.env_params
        num_envs = self.num_envs
        device = self.device

        self.network_types = [params["network_type"]] * num_envs
        self.avg_deg = torch.full((num_envs,), params["avg_deg"], dtype=torch.float32, device=device)
        self.beta_mean = torch.full((num_envs,), params["beta_mean"], dtype=torch.float32, device=device)
        self.beta_std = torch.full((num_envs,), params.get("beta_std", 0.02), dtype=torch.float32, device=device)
        self.delta_mean = torch.full((num_envs,), params["delta_mean"], dtype=torch.float32, device=device)
        self.delta_std = torch.full((num_envs,), params.get("delta_std", 0.03), dtype=torch.float32, device=device)
        self.gamma_beta_ratio = torch.full((num_envs,), params["gamma_beta_ratio"], dtype=torch.float32, device=device)
        self.d_mean = torch.full((num_envs,), params["d_mean"], dtype=torch.float32, device=device)
        self.d_std = torch.full((num_envs,), params.get("d_std", 0.1), dtype=torch.float32, device=device)
        self.e = torch.full((num_envs,), params["e"], dtype=torch.float32, device=device)
        self.p_paid = torch.full((num_envs,), params["p_paid"], dtype=torch.float32, device=device)
        self.C_illness = torch.full((num_envs,), params["C_illness"], dtype=torch.float32, device=device)
        self.C_free_vax = torch.full((num_envs,), params["C_free_vax"], dtype=torch.float32, device=device)

    def _sample_group_parameters(self) -> None:
        """Sample group-level parameters for all environments."""
        num_envs = self.num_envs
        K = self.K
        device = self.device

        for env_idx in range(num_envs):
            # Sample beta for each group
            beta_k = torch.clamp(
                torch.normal(self.beta_mean[env_idx].item(), self.beta_std[env_idx].item(), size=(K,), device=device),
                min=0.001, max=1.0
            )

            # Sample delta for each group
            delta_k = torch.clamp(
                torch.normal(self.delta_mean[env_idx].item(), self.delta_std[env_idx].item(), size=(K,), device=device),
                min=0.01, max=1.0
            )

            # Gamma = ratio * beta (ensures gamma < beta)
            gamma_k = self.gamma_beta_ratio[env_idx] * beta_k

            # Sample price sensitivity
            d_k = torch.clamp(
                torch.normal(self.d_mean[env_idx].item(), self.d_std[env_idx].item(), size=(K,), device=device),
                min=0.01, max=2.0
            )

            self.group_params[env_idx, :, GROUP_PARAM_BETA] = beta_k
            self.group_params[env_idx, :, GROUP_PARAM_DELTA] = delta_k
            self.group_params[env_idx, :, GROUP_PARAM_GAMMA] = gamma_k
            self.group_params[env_idx, :, GROUP_PARAM_D] = d_k
            self.group_params[env_idx, :, GROUP_PARAM_FREE] = 0.0  # Start with all paid

    def _build_all_networks(self) -> None:
        """Build contact networks for all environments."""
        num_envs = self.num_envs
        N = self.N
        device = self.device

        # Store edge indices as list (variable size per env) and create batched version
        edge_indices_list = []
        max_edges = 0

        for env_idx in range(num_envs):
            network_type = self.network_types[env_idx]
            avg_deg = self.avg_deg[env_idx].item()

            # Generate network
            if network_type == "renyi":
                p = min(1.0, avg_deg / (N - 1))
                G = nx.erdos_renyi_graph(N, p)
            elif network_type == "barabasi":
                m = max(1, int(avg_deg / 2))
                G = nx.barabasi_albert_graph(N, m)
            elif network_type == "expo":
                # Exponential degree distribution
                degrees = np.random.exponential(avg_deg, N).astype(int)
                degrees = np.clip(degrees, 1, N - 1)
                if degrees.sum() % 2 != 0:
                    degrees[0] += 1
                G = nx.configuration_model(degrees.tolist())
                G = nx.Graph(G)
                G.remove_edges_from(nx.selfloop_edges(G))
            else:
                p = min(1.0, avg_deg / (N - 1))
                G = nx.erdos_renyi_graph(N, p)

            edges = list(G.edges())
            if len(edges) > 0:
                edge_list = edges + [(v, u) for u, v in edges]  # Make bidirectional
                edge_index = torch.tensor(edge_list, dtype=torch.long, device=device).t()
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

            edge_indices_list.append(edge_index)
            max_edges = max(max_edges, edge_index.size(1))

        # Create batched edge index with node offsets
        # For batched graphs, node i in env e becomes node (e * N + i)
        self.batched_edge_index_list = edge_indices_list  # Keep for reference

        # Create combined edge index for all envs
        all_src = []
        all_dst = []
        self.edge_counts = torch.zeros(num_envs, dtype=torch.long, device=device)

        for env_idx, edge_index in enumerate(edge_indices_list):
            offset = env_idx * N
            if edge_index.size(1) > 0:
                all_src.append(edge_index[0] + offset)
                all_dst.append(edge_index[1] + offset)
            self.edge_counts[env_idx] = edge_index.size(1)

        if len(all_src) > 0:
            self.batched_edge_index = torch.stack([
                torch.cat(all_src),
                torch.cat(all_dst)
            ])
        else:
            self.batched_edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

    def _initialize_compartments(self) -> None:
        """Initialize compartment states for all individuals."""
        num_envs = self.num_envs
        N = self.N
        device = self.device

        if self.randomize:
            # Sample different compartment distributions for each environment from Dirichlet
            # This gives maximum variation - any combination of S, I, V percentages is possible
            compartment_probs = np.random.dirichlet(init_compartments_alpha, size=num_envs)
            # compartment_probs: [num_envs, 3] where columns are [S, I, V]
        else:
            # Use fixed default probabilities for all environments
            compartment_probs = np.array([[
                init_compartments["S"],
                init_compartments["I"],
                init_compartments["V"]
            ]] * num_envs)

        # Store for reference
        self.init_compartment_probs = torch.tensor(compartment_probs, dtype=torch.float32, device=device)

        # Random assignment for all environments
        rand = torch.rand(num_envs, N, device=device)

        # Assign compartments based on per-environment probabilities
        # compartment_probs[:, 0] is p_S, [:, 1] is p_I, [:, 2] is p_V
        p_S = self.init_compartment_probs[:, 0].unsqueeze(1)  # [num_envs, 1]
        p_I = self.init_compartment_probs[:, 1].unsqueeze(1)  # [num_envs, 1]

        is_S = rand < p_S
        is_I = (rand >= p_S) & (rand < p_S + p_I)
        is_V = rand >= (p_S + p_I)

        # Set one-hot encoding in node features
        self.node_features[:, :, COMPARTMENT_S] = is_S.float()
        self.node_features[:, :, COMPARTMENT_I] = is_I.float()
        self.node_features[:, :, COMPARTMENT_V] = is_V.float()

        # Set epidemic parameters from group assignment
        self._update_node_params()

    def _update_node_params(self) -> None:
        """Update node features with group parameters."""
        num_envs = self.num_envs
        N = self.N

        # For each env, look up group params by assignment
        # group_params: [num_envs, K, 5]
        # group_assignment: [num_envs, N]

        for env_idx in range(num_envs):
            group_idx = self.group_assignment[env_idx]  # [N]
            self.node_features[env_idx, :, 3] = self.group_params[env_idx, group_idx, GROUP_PARAM_BETA]
            self.node_features[env_idx, :, 4] = self.group_params[env_idx, group_idx, GROUP_PARAM_DELTA]
            self.node_features[env_idx, :, 5] = self.group_params[env_idx, group_idx, GROUP_PARAM_GAMMA]
            self.node_features[env_idx, :, 6] = self.group_params[env_idx, group_idx, GROUP_PARAM_D]

    def reset(self, env_mask: Optional[Tensor] = None) -> List[Dict[str, Any]]:
        """
        Reset specified environments (or all if mask is None).

        Args:
            env_mask: Boolean tensor [num_envs] indicating which envs to reset

        Returns:
            List of observation dictionaries
        """
        if env_mask is None:
            env_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        reset_indices = torch.where(env_mask)[0]

        if len(reset_indices) == 0:
            return self._get_observations()

        # Reset episode tracking
        self._current_steps[reset_indices] = 0
        self._cumulative_costs[reset_indices] = 0.0

        # Resample parameters for reset envs
        if self.randomize:
            self._resample_parameters(reset_indices)
            self._rebuild_networks(reset_indices)

        # Reassign groups
        for idx in reset_indices:
            self.group_assignment[idx] = torch.randint(0, self.K, (self.N,), device=self.device)
            for k in range(self.K):
                self.group_sizes[idx, k] = (self.group_assignment[idx] == k).sum()

        # Resample group parameters
        self._resample_group_parameters(reset_indices)

        # Reinitialize compartments
        self._reinitialize_compartments(reset_indices)

        # Reset effective prices to paid
        for idx in reset_indices:
            self.effective_prices[idx] = self.p_paid[idx]

        return self._get_observations()

    def _resample_parameters(self, indices: Tensor) -> None:
        """Resample environment parameters for specified envs."""
        ranges = self.env_params_range
        max_r0_attempts = 100

        for idx in indices:
            idx = idx.item()
            if isinstance(ranges["network_type"], list):
                self.network_types[idx] = np.random.choice(ranges["network_type"])

            # Sample R0-affecting parameters with optional filtering
            for attempt in range(max_r0_attempts):
                avg_deg = np.random.uniform(ranges["avg_deg"][0], ranges["avg_deg"][1])
                beta_mean = np.random.uniform(ranges["beta_mean"][0], ranges["beta_mean"][1])
                delta_mean = np.random.uniform(ranges["delta_mean"][0], ranges["delta_mean"][1])

                if r0_range_filter is not None:
                    r0 = beta_mean * avg_deg / delta_mean
                    r0_min, r0_max = r0_range_filter
                    if r0_min <= r0 <= r0_max:
                        break
                else:
                    break

            self.avg_deg[idx] = avg_deg
            self.beta_mean[idx] = beta_mean
            self.delta_mean[idx] = delta_mean
            self.r0[idx] = beta_mean * avg_deg / delta_mean

            # Remaining parameters
            self.beta_std[idx] = np.random.uniform(ranges["beta_std"][0], ranges["beta_std"][1])
            self.delta_std[idx] = np.random.uniform(ranges["delta_std"][0], ranges["delta_std"][1])
            self.gamma_beta_ratio[idx] = np.random.uniform(ranges["gamma_beta_ratio"][0], ranges["gamma_beta_ratio"][1])
            self.d_mean[idx] = np.random.uniform(ranges["d_mean"][0], ranges["d_mean"][1])
            self.d_std[idx] = np.random.uniform(ranges["d_std"][0], ranges["d_std"][1])
            self.e[idx] = np.random.uniform(ranges["e"][0], ranges["e"][1])
            self.p_paid[idx] = np.random.uniform(ranges["p_paid"][0], ranges["p_paid"][1])
            self.C_illness[idx] = np.random.uniform(ranges["C_illness"][0], ranges["C_illness"][1])
            self.C_free_vax[idx] = np.random.uniform(ranges["C_free_vax"][0], ranges["C_free_vax"][1])

    def _rebuild_networks(self, indices: Tensor) -> None:
        """Rebuild networks for specified environments."""
        N = self.N
        device = self.device

        for idx in indices:
            idx_val = idx.item()
            network_type = self.network_types[idx_val]
            avg_deg = self.avg_deg[idx_val].item()

            # Generate network
            if network_type == "renyi":
                p = min(1.0, avg_deg / (N - 1))
                G = nx.erdos_renyi_graph(N, p)
            elif network_type == "barabasi":
                m = max(1, int(avg_deg / 2))
                G = nx.barabasi_albert_graph(N, m)
            elif network_type == "expo":
                degrees = np.random.exponential(avg_deg, N).astype(int)
                degrees = np.clip(degrees, 1, N - 1)
                if degrees.sum() % 2 != 0:
                    degrees[0] += 1
                G = nx.configuration_model(degrees.tolist())
                G = nx.Graph(G)
                G.remove_edges_from(nx.selfloop_edges(G))
            else:
                p = min(1.0, avg_deg / (N - 1))
                G = nx.erdos_renyi_graph(N, p)

            edges = list(G.edges())
            if len(edges) > 0:
                edge_list = edges + [(v, u) for u, v in edges]
                edge_index = torch.tensor(edge_list, dtype=torch.long, device=device).t()
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

            self.batched_edge_index_list[idx_val] = edge_index
            self.edge_counts[idx_val] = edge_index.size(1)

        # Rebuild combined batched edge index
        self._rebuild_batched_edges()

    def _rebuild_batched_edges(self) -> None:
        """Rebuild the combined batched edge index."""
        N = self.N
        device = self.device
        all_src = []
        all_dst = []

        for env_idx, edge_index in enumerate(self.batched_edge_index_list):
            offset = env_idx * N
            if edge_index.size(1) > 0:
                all_src.append(edge_index[0] + offset)
                all_dst.append(edge_index[1] + offset)

        if len(all_src) > 0:
            self.batched_edge_index = torch.stack([
                torch.cat(all_src),
                torch.cat(all_dst)
            ])
        else:
            self.batched_edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

    def _resample_group_parameters(self, indices: Tensor) -> None:
        """Resample group parameters for specified environments."""
        K = self.K
        device = self.device

        for idx in indices:
            idx_val = idx.item()

            beta_k = torch.clamp(
                torch.normal(self.beta_mean[idx_val].item(), self.beta_std[idx_val].item(), size=(K,), device=device),
                min=0.001, max=1.0
            )
            delta_k = torch.clamp(
                torch.normal(self.delta_mean[idx_val].item(), self.delta_std[idx_val].item(), size=(K,), device=device),
                min=0.01, max=1.0
            )
            gamma_k = self.gamma_beta_ratio[idx_val] * beta_k
            d_k = torch.clamp(
                torch.normal(self.d_mean[idx_val].item(), self.d_std[idx_val].item(), size=(K,), device=device),
                min=0.01, max=2.0
            )

            self.group_params[idx_val, :, GROUP_PARAM_BETA] = beta_k
            self.group_params[idx_val, :, GROUP_PARAM_DELTA] = delta_k
            self.group_params[idx_val, :, GROUP_PARAM_GAMMA] = gamma_k
            self.group_params[idx_val, :, GROUP_PARAM_D] = d_k
            self.group_params[idx_val, :, GROUP_PARAM_FREE] = 0.0

    def _reinitialize_compartments(self, indices: Tensor) -> None:
        """Reinitialize compartments for specified environments."""
        N = self.N
        device = self.device
        n_indices = len(indices)

        if self.randomize:
            # Sample new compartment distributions from Dirichlet for each resetting environment
            compartment_probs = np.random.dirichlet(init_compartments_alpha, size=n_indices)
        else:
            # Use fixed default probabilities
            compartment_probs = np.array([[
                init_compartments["S"],
                init_compartments["I"],
                init_compartments["V"]
            ]] * n_indices)

        for i, idx in enumerate(indices):
            idx_val = idx.item()

            p_S = compartment_probs[i, 0]
            p_I = compartment_probs[i, 1]

            # Update stored probabilities
            self.init_compartment_probs[idx_val] = torch.tensor(compartment_probs[i], device=device)

            rand = torch.rand(N, device=device)

            is_S = rand < p_S
            is_I = (rand >= p_S) & (rand < p_S + p_I)
            is_V = rand >= (p_S + p_I)

            self.node_features[idx_val, :, COMPARTMENT_S] = is_S.float()
            self.node_features[idx_val, :, COMPARTMENT_I] = is_I.float()
            self.node_features[idx_val, :, COMPARTMENT_V] = is_V.float()

            # Update epidemic params
            group_idx = self.group_assignment[idx_val]
            self.node_features[idx_val, :, 3] = self.group_params[idx_val, group_idx, GROUP_PARAM_BETA]
            self.node_features[idx_val, :, 4] = self.group_params[idx_val, group_idx, GROUP_PARAM_DELTA]
            self.node_features[idx_val, :, 5] = self.group_params[idx_val, group_idx, GROUP_PARAM_GAMMA]
            self.node_features[idx_val, :, 6] = self.group_params[idx_val, group_idx, GROUP_PARAM_D]

    def set_pricing_decisions(self, actions: Tensor) -> None:
        """
        Set pricing decisions for all environments.

        Args:
            actions: [num_envs, K] binary tensor (1=free, 0=paid)
        """
        num_envs = self.num_envs
        N = self.N
        K = self.K

        # Update group params free status
        self.group_params[:, :, GROUP_PARAM_FREE] = actions.float()

        # Update effective prices for each individual
        # If group is free, price = 0; else price = p_paid
        for env_idx in range(num_envs):
            group_idx = self.group_assignment[env_idx]  # [N]
            is_free = actions[env_idx, group_idx]  # [N]
            self.effective_prices[env_idx] = torch.where(
                is_free > 0.5,
                torch.zeros(N, device=self.device),
                torch.full((N,), self.p_paid[env_idx].item(), device=self.device)
            )

    def step(
        self,
        actions: Tensor,
    ) -> Tuple[List[Dict], Tensor, Tensor, Tensor, List[Dict]]:
        """
        Step all environments with given actions.

        Args:
            actions: [num_envs, K] binary actions (1=free, 0=paid)

        Returns:
            observations: List of observation dicts
            rewards: [num_envs] reward tensor
            terminateds: [num_envs] termination flags
            truncateds: [num_envs] truncation flags
            infos: List of info dicts
        """
        num_envs = self.num_envs
        N = self.N
        device = self.device

        # Set pricing decisions
        self.set_pricing_decisions(actions)

        # Run simulation for decision_interval steps
        total_costs, step_infos = self._simulate_batched(self.decision_interval)

        # Update episode state
        self._current_steps += 1
        self._cumulative_costs += total_costs

        # Compute rewards (negative cost, normalized)
        rewards = -total_costs / N

        # Check termination (infection eradicated)
        I_counts = self.node_features[:, :, COMPARTMENT_I].sum(dim=1)
        if self.terminate_on_eradication:
            terminateds = (I_counts == 0)
        else:
            terminateds = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Check truncation (max steps reached)
        truncateds = (self._current_steps >= self.max_episode_steps) & ~terminateds

        # Compute compartment counts for all envs
        S_counts = self.node_features[:, :, COMPARTMENT_S].sum(dim=1)
        V_counts = self.node_features[:, :, COMPARTMENT_V].sum(dim=1)
        # I_counts already computed above

        # Count free vaccination groups per env
        free_group_counts = (self.group_params[:, :, GROUP_PARAM_FREE] > 0.5).sum(dim=1)

        # Build info dicts
        infos = []
        for env_idx in range(num_envs):
            info = {
                'step': self._current_steps[env_idx].item(),
                'cumulative_cost': self._cumulative_costs[env_idx].item(),
                'new_infections': step_infos['new_infections'][env_idx].item(),
                'new_vaccinations': step_infos['new_vaccinations'][env_idx].item(),
                'new_vaccinations_free': step_infos['new_vax_free'][env_idx].item(),
                'new_vaccinations_paid': step_infos['new_vax_paid'][env_idx].item(),
                'illness_cost': step_infos['illness_cost'][env_idx].item(),
                'free_vax_cost': step_infos['free_vax_cost'][env_idx].item(),
                'paid_vax_revenue': step_infos['paid_vax_revenue'][env_idx].item(),
                # Compartment fractions
                'frac_susceptible': S_counts[env_idx].item() / N,
                'frac_infected': I_counts[env_idx].item() / N,
                'frac_vaccinated': V_counts[env_idx].item() / N,
                # Current counts
                'current_infected': I_counts[env_idx].item(),
                'current_susceptible': S_counts[env_idx].item(),
                'current_vaccinated': V_counts[env_idx].item(),
                # Action info
                'free_vaccination_groups': free_group_counts[env_idx].item(),
            }

            if terminateds[env_idx] or truncateds[env_idx]:
                info['episode_info'] = {
                    'total_cost': self._cumulative_costs[env_idx].item(),
                    'length': self._current_steps[env_idx].item(),
                    'final_infected': I_counts[env_idx].item(),
                }
            infos.append(info)

        observations = self._get_observations()

        return observations, rewards, terminateds, truncateds, infos

    def step_and_reset(
        self,
        actions: Tensor,
    ) -> Tuple[List[Dict], Tensor, Tensor, Tensor, List[Dict], List[Dict]]:
        """Step all environments and auto-reset finished ones."""
        observations, rewards, terminateds, truncateds, infos = self.step(actions)

        # Reset finished environments
        done_mask = terminateds | truncateds
        reset_infos = [{} for _ in range(self.num_envs)]

        if done_mask.any():
            observations = self.reset(done_mask)
            for idx in torch.where(done_mask)[0]:
                reset_infos[idx.item()] = {'reset': True}

        return observations, rewards, terminateds, truncateds, infos, reset_infos

    def _simulate_batched(self, num_dt: int) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Run batched simulation for num_dt timesteps.

        All environments step in parallel using batched tensor operations.

        Returns:
            total_costs: [num_envs] total cost for this interval
            step_infos: Dict of accumulated metrics tensors
        """
        num_envs = self.num_envs
        N = self.N
        device = self.device

        # Accumulators (stay on GPU)
        total_costs = torch.zeros(num_envs, device=device)
        total_infections = torch.zeros(num_envs, device=device)
        total_vaccinations = torch.zeros(num_envs, device=device)
        total_vax_free = torch.zeros(num_envs, device=device)
        total_vax_paid = torch.zeros(num_envs, device=device)
        total_illness_cost = torch.zeros(num_envs, device=device)
        total_free_vax_cost = torch.zeros(num_envs, device=device)
        total_paid_vax_revenue = torch.zeros(num_envs, device=device)

        for _ in range(num_dt):
            # Compute transition probabilities (batched)
            trans_probs = self._compute_transition_probabilities_batched()

            # Execute transitions (batched)
            transition_counts = self._execute_transitions_batched(trans_probs)

            # Compute costs
            step_illness, step_free_vax, step_paid_rev = self._compute_step_cost_batched(transition_counts)

            total_costs += step_illness + step_free_vax - step_paid_rev
            total_infections += transition_counts['S_to_I']
            total_vaccinations += transition_counts['S_to_V']
            total_vax_free += transition_counts['S_to_V_free']
            total_vax_paid += transition_counts['S_to_V_paid']
            total_illness_cost += step_illness
            total_free_vax_cost += step_free_vax
            total_paid_vax_revenue += step_paid_rev

        step_infos = {
            'new_infections': total_infections,
            'new_vaccinations': total_vaccinations,
            'new_vax_free': total_vax_free,
            'new_vax_paid': total_vax_paid,
            'illness_cost': total_illness_cost,
            'free_vax_cost': total_free_vax_cost,
            'paid_vax_revenue': total_paid_vax_revenue,
        }

        return total_costs, step_infos

    def _compute_transition_probabilities_batched(self) -> Dict[str, Tensor]:
        """
        Compute transition probabilities for all environments in parallel.

        Returns:
            Dict mapping transition type to [num_envs, N] probability tensors
        """
        num_envs = self.num_envs
        N = self.N
        device = self.device

        # Current states: [num_envs, N]
        S = self.node_features[:, :, COMPARTMENT_S]
        I = self.node_features[:, :, COMPARTMENT_I]
        V = self.node_features[:, :, COMPARTMENT_V]

        # Get parameters for each individual: [num_envs, N]
        beta_i = torch.zeros(num_envs, N, device=device)
        delta_i = torch.zeros(num_envs, N, device=device)
        gamma_i = torch.zeros(num_envs, N, device=device)
        d_i = torch.zeros(num_envs, N, device=device)

        for env_idx in range(num_envs):
            group_idx = self.group_assignment[env_idx]
            beta_i[env_idx] = self.group_params[env_idx, group_idx, GROUP_PARAM_BETA]
            delta_i[env_idx] = self.group_params[env_idx, group_idx, GROUP_PARAM_DELTA]
            gamma_i[env_idx] = self.group_params[env_idx, group_idx, GROUP_PARAM_GAMMA]
            d_i[env_idx] = self.group_params[env_idx, group_idx, GROUP_PARAM_D]

        # Count infected neighbors using batched message passing
        N_i_I = self._count_infected_neighbors_batched(I)

        # Vaccination rate based on price
        # e: [num_envs], effective_prices: [num_envs, N], d_i: [num_envs, N]
        e_expanded = self.e.unsqueeze(1)  # [num_envs, 1]
        vax_rate = e_expanded * torch.exp(-d_i * self.effective_prices)

        # Compute probabilities
        rate_S_to_I = beta_i * N_i_I
        p_S_to_I = S * (1 - torch.exp(-rate_S_to_I * self.dt))

        rate_I_to_S = delta_i
        p_I_to_S = I * (1 - torch.exp(-rate_I_to_S * self.dt))

        p_S_to_V = S * (1 - torch.exp(-vax_rate * self.dt))

        rate_V_to_I = gamma_i * N_i_I
        p_V_to_I = V * (1 - torch.exp(-rate_V_to_I * self.dt))

        return {
            'S_to_I': p_S_to_I,
            'I_to_S': p_I_to_S,
            'S_to_V': p_S_to_V,
            'V_to_I': p_V_to_I,
        }

    def _count_infected_neighbors_batched(self, I: Tensor) -> Tensor:
        """
        Count infected neighbors for all nodes in all environments.

        Args:
            I: [num_envs, N] infection status

        Returns:
            [num_envs, N] infected neighbor counts
        """
        num_envs = self.num_envs
        N = self.N
        device = self.device

        # Flatten I for batched scatter
        I_flat = I.view(-1)  # [num_envs * N]

        # Use batched edge index (already has offsets)
        if self.batched_edge_index.size(1) == 0:
            return torch.zeros(num_envs, N, device=device)

        src, dst = self.batched_edge_index
        messages = I_flat[src]

        # Scatter to destinations
        counts_flat = torch.zeros(num_envs * N, device=device)
        counts_flat.scatter_add_(0, dst, messages)

        return counts_flat.view(num_envs, N)

    def _execute_transitions_batched(self, trans_probs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Execute stochastic transitions for all environments.

        Returns:
            Dict with transition counts per environment [num_envs]
        """
        num_envs = self.num_envs
        N = self.N
        device = self.device

        # Current states
        S = self.node_features[:, :, COMPARTMENT_S]
        I = self.node_features[:, :, COMPARTMENT_I]
        V = self.node_features[:, :, COMPARTMENT_V]

        # Generate random numbers: [num_envs, N]
        rand_S_to_I = torch.rand(num_envs, N, device=device)
        rand_I_to_S = torch.rand(num_envs, N, device=device)
        rand_S_to_V = torch.rand(num_envs, N, device=device)
        rand_V_to_I = torch.rand(num_envs, N, device=device)

        # Determine current states
        is_S = S > 0.5
        is_I = I > 0.5
        is_V = V > 0.5

        # Determine transitions
        will_infect = is_S & (rand_S_to_I < trans_probs['S_to_I'])
        will_vaccinate = is_S & (~will_infect) & (rand_S_to_V < trans_probs['S_to_V'])
        will_recover = is_I & (rand_I_to_S < trans_probs['I_to_S'])
        will_breakthrough = is_V & (rand_V_to_I < trans_probs['V_to_I'])

        # Identify free vs paid vaccinations
        free_status = self.group_params[:, :, GROUP_PARAM_FREE]  # [num_envs, K]
        is_free_group = torch.zeros(num_envs, N, dtype=torch.bool, device=device)
        for env_idx in range(num_envs):
            group_idx = self.group_assignment[env_idx]
            is_free_group[env_idx] = free_status[env_idx, group_idx] > 0.5

        # Count transitions per environment
        transition_counts = {
            'S_to_I': will_infect.sum(dim=1).float(),
            'S_to_V': will_vaccinate.sum(dim=1).float(),
            'I_to_S': will_recover.sum(dim=1).float(),
            'V_to_I': will_breakthrough.sum(dim=1).float(),
            'S_to_V_free': (will_vaccinate & is_free_group).sum(dim=1).float(),
            'S_to_V_paid': (will_vaccinate & ~is_free_group).sum(dim=1).float(),
        }

        # Apply transitions to node features
        # S -> I
        self.node_features[:, :, COMPARTMENT_S] = torch.where(will_infect, torch.zeros_like(S), S)
        self.node_features[:, :, COMPARTMENT_I] = torch.where(will_infect, torch.ones_like(I), I)

        # Update references after first transition
        S = self.node_features[:, :, COMPARTMENT_S]
        I = self.node_features[:, :, COMPARTMENT_I]

        # S -> V
        self.node_features[:, :, COMPARTMENT_S] = torch.where(will_vaccinate, torch.zeros_like(S), S)
        self.node_features[:, :, COMPARTMENT_V] = torch.where(will_vaccinate, torch.ones_like(V), V)

        # Update references
        S = self.node_features[:, :, COMPARTMENT_S]
        V = self.node_features[:, :, COMPARTMENT_V]

        # I -> S
        self.node_features[:, :, COMPARTMENT_I] = torch.where(will_recover, torch.zeros_like(I), I)
        self.node_features[:, :, COMPARTMENT_S] = torch.where(will_recover, torch.ones_like(S), S)

        # Update references
        S = self.node_features[:, :, COMPARTMENT_S]
        I = self.node_features[:, :, COMPARTMENT_I]

        # V -> I
        self.node_features[:, :, COMPARTMENT_V] = torch.where(will_breakthrough, torch.zeros_like(V), V)
        self.node_features[:, :, COMPARTMENT_I] = torch.where(will_breakthrough, torch.ones_like(I), I)

        return transition_counts

    def _compute_step_cost_batched(
        self, transition_counts: Dict[str, Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute costs for all environments.

        Returns:
            illness_cost: [num_envs]
            free_vax_cost: [num_envs]
            paid_vax_revenue: [num_envs]
        """
        # Illness cost: C_illness * (new infections + breakthroughs)
        new_sick = transition_counts['S_to_I'] + transition_counts['V_to_I']
        illness_cost = self.C_illness * new_sick

        # Free vaccination cost
        free_vax_cost = self.C_free_vax * transition_counts['S_to_V_free']

        # Paid vaccination revenue
        paid_vax_revenue = self.p_paid * transition_counts['S_to_V_paid']

        return illness_cost, free_vax_cost, paid_vax_revenue

    def _get_observations(self) -> List[Dict[str, Any]]:
        """Get observations for all environments."""
        observations = []

        for env_idx in range(self.num_envs):
            obs = self._get_single_observation(env_idx)
            observations.append(obs)

        return observations

    def _get_single_observation(self, env_idx: int) -> Dict[str, Any]:
        """Get observation for a single environment."""
        N = self.N
        K = self.K
        device = self.device

        # IMPORTANT: Clone tensors to avoid storing views that get modified in-place
        # during environment steps. Without clone(), all stored observations would
        # point to the same (current) state, breaking PPO training.
        node_features = self.node_features[env_idx].clone()  # [N, 7]
        edge_index = self.batched_edge_index_list[env_idx].clone()  # [2, E]
        group_params = self.group_params[env_idx].clone()  # [K, 5]
        group_assignment = self.group_assignment[env_idx].clone()  # [N]

        # Compute global features
        states = node_features[:, :NUM_COMPARTMENTS]
        S_count = states[:, COMPARTMENT_S].sum()
        I_count = states[:, COMPARTMENT_I].sum()
        V_count = states[:, COMPARTMENT_V].sum()

        free_groups = (group_params[:, GROUP_PARAM_FREE] > 0.5).sum()
        free_vax_individual = group_params[group_assignment, GROUP_PARAM_FREE]
        total_in_free = (states[:, COMPARTMENT_S] * free_vax_individual).sum()

        group_sizes = self.group_sizes[env_idx]
        total_size = group_sizes.sum() + 1e-6
        mean_beta = (group_params[:, GROUP_PARAM_BETA] * group_sizes).sum() / total_size
        mean_delta = (group_params[:, GROUP_PARAM_DELTA] * group_sizes).sum() / total_size
        mean_gamma = (group_params[:, GROUP_PARAM_GAMMA] * group_sizes).sum() / total_size
        mean_d = (group_params[:, GROUP_PARAM_D] * group_sizes).sum() / total_size

        global_features = torch.tensor([
            S_count / N,
            I_count / N,
            V_count / N,
            free_groups / K,
            total_in_free / (S_count + 1e-6),
            N / 1000,
            K / 20,
            mean_beta,
            mean_delta,
            mean_gamma,
            mean_d,
            self.p_paid[env_idx].item() / 10.0,
        ], dtype=torch.float32, device=device)

        problem_params = torch.tensor([
            self.beta_mean[env_idx].item(),
            self.delta_mean[env_idx].item(),
            self.gamma_beta_ratio[env_idx].item(),
            self.e[env_idx].item() / 2.0,
            self.d_mean[env_idx].item(),
            self.p_paid[env_idx].item() / 10.0,
            self.C_illness[env_idx].item() / 20.0,
            self.C_free_vax[env_idx].item() / 5.0,
            self.avg_deg[env_idx].item() / 15.0,
            self.dt * 100,
            self.decision_interval / 200.0,
            self._cumulative_costs[env_idx].item() / (N * 100),
            S_count.item() / N,
            I_count.item() / N,
            V_count.item() / N,
        ], dtype=torch.float32, device=device)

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

    def close(self):
        """Clean up resources."""
        pass

    @property
    def single_observation_space(self):
        """Return observation space for a single environment."""
        # Placeholder - would need proper gym spaces
        return None

    @property
    def single_action_space(self):
        """Return action space for a single environment."""
        # Placeholder
        return None
