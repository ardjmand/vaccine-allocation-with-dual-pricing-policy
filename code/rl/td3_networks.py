"""
TD3 (Twin Delayed DDPG) networks for Vaccine Allocation with Dual Pricing.

This module provides:
- TD3Actor: Deterministic policy with continuous outputs in (0,1)
- TD3Critic: Q-network that takes state-action pairs
- TD3ActorCritic: Combined networks with target networks for TD3

The actor outputs "soft" actions in (0,1) representing probability of free vaccination.
At deployment, these are thresholded at 0.5 to get discrete decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data, Batch
from torch_scatter import scatter_mean
from typing import Dict, Tuple, Optional, Any, List
import copy

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from params import INDIVIDUAL_FEATURE_DIM, GROUP_PARAM_DIM
from rl.gnn_networks import GNNEncoder


class TD3Actor(nn.Module):
    """
    TD3 Actor network (deterministic policy).

    Outputs continuous values in (0,1) for each group via sigmoid.
    These represent P(free vaccination) and are thresholded at 0.5 for deployment.
    """

    def __init__(
        self,
        in_dim: int = INDIVIDUAL_FEATURE_DIM,
        hidden_dim: int = 128,
        num_gnn_layers: int = 2,
        group_param_dim: int = GROUP_PARAM_DIM,
        global_feature_dim: int = 12,
        problem_param_dim: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.group_param_dim = group_param_dim
        self.global_feature_dim = global_feature_dim
        self.problem_param_dim = problem_param_dim

        # GNN encoder
        self.encoder = GNNEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gnn_layers,
            dropout=dropout,
        )

        # MLP head for per-group outputs
        # Input: aggregated node embeddings + group params + global features + problem params
        input_dim = hidden_dim + group_param_dim + global_feature_dim + problem_param_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Initialize for outputs near 0.5 initially
        final_layer = self.mlp[-1]
        nn.init.orthogonal_(final_layer.weight, gain=0.01)
        nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        group_assignment: Tensor,
        group_params: Tensor,
        global_features: Tensor,
        problem_params: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass to get continuous action values.

        Args:
            node_features: [N, F] individual node features
            edge_index: [2, E] edge indices
            group_assignment: [N] group index for each individual
            group_params: [K, GROUP_PARAM_DIM] group parameters
            global_features: [D_g] global state features
            problem_params: [D_p] problem parameters (optional)

        Returns:
            actions: [K] continuous values in (0, 1) for each group
        """
        K = group_params.size(0)
        device = node_features.device

        # Encode nodes through GNN
        node_embeddings = self.encoder(node_features, edge_index)

        # Aggregate node embeddings per group
        group_embeddings = scatter_mean(node_embeddings, group_assignment, dim=0, dim_size=K)

        # Expand global features to K groups
        if global_features.dim() == 1:
            global_features = global_features.unsqueeze(0)
        global_features = global_features.expand(K, -1)

        # Handle problem params
        if problem_params is not None:
            if problem_params.dim() == 1:
                problem_params = problem_params.unsqueeze(0)
            problem_params = problem_params.expand(K, -1)
        else:
            problem_params = torch.zeros(K, self.problem_param_dim, device=device)

        # Concatenate all features
        combined = torch.cat([
            group_embeddings,
            group_params,
            global_features,
            problem_params
        ], dim=-1)

        # Get continuous outputs via sigmoid
        logits = self.mlp(combined).squeeze(-1)
        actions = torch.sigmoid(logits)

        return actions

    def forward_from_obs(self, obs: Dict[str, Any], device: torch.device) -> Tensor:
        """Convenience method to get actions directly from observation dict."""
        tensors = self._obs_to_tensors(obs, device)
        return self.forward(*tensors)

    def _obs_to_tensors(
        self,
        obs: Dict[str, Any],
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Convert observation dictionary to tensors."""
        N = obs['num_individuals']
        K = obs['num_groups']

        # Node features
        node_feat = obs['node_features']
        if isinstance(node_feat, Tensor):
            node_features = node_feat[:N].to(device=device, dtype=torch.float32)
        else:
            node_features = torch.tensor(node_feat[:N], dtype=torch.float32, device=device)

        # Edge index
        edge_idx = obs['edge_index']
        if isinstance(edge_idx, Tensor):
            edge_index = edge_idx.to(device=device, dtype=torch.long)
        else:
            edge_index = torch.tensor(edge_idx, dtype=torch.long, device=device)

        # Group parameters
        grp_params = obs['group_params']
        if isinstance(grp_params, Tensor):
            group_params = grp_params[:K].to(device=device, dtype=torch.float32)
        else:
            group_params = torch.tensor(grp_params[:K], dtype=torch.float32, device=device)

        # Group assignment
        grp_assign = obs['group_assignment']
        if isinstance(grp_assign, Tensor):
            group_assignment = grp_assign[:N].to(device=device, dtype=torch.long)
        else:
            group_assignment = torch.tensor(grp_assign[:N], dtype=torch.long, device=device)

        # Global features
        glob_feat = obs['global_features']
        if isinstance(glob_feat, Tensor):
            global_features = glob_feat.to(device=device, dtype=torch.float32)
        else:
            global_features = torch.tensor(glob_feat, dtype=torch.float32, device=device)

        # Problem parameters
        problem_params = None
        if 'problem_params' in obs:
            prob_params = obs['problem_params']
            if isinstance(prob_params, Tensor):
                problem_params = prob_params.to(device=device, dtype=torch.float32)
            else:
                problem_params = torch.tensor(prob_params, dtype=torch.float32, device=device)

        return node_features, edge_index, group_assignment, group_params, global_features, problem_params


class TD3Critic(nn.Module):
    """
    TD3 Critic network (Q-function).

    Takes state and action as input, outputs scalar Q-value.
    The action is concatenated with the global state representation.
    """

    def __init__(
        self,
        in_dim: int = INDIVIDUAL_FEATURE_DIM,
        hidden_dim: int = 128,
        num_gnn_layers: int = 2,
        group_param_dim: int = GROUP_PARAM_DIM,
        global_feature_dim: int = 12,
        problem_param_dim: int = 15,
        max_action_dim: int = 20,  # Maximum K (number of groups)
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.group_param_dim = group_param_dim
        self.global_feature_dim = global_feature_dim
        self.problem_param_dim = problem_param_dim
        self.max_action_dim = max_action_dim

        # GNN encoder
        self.encoder = GNNEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gnn_layers,
            dropout=dropout,
        )

        # MLP head for Q-value
        # Input: pooled node embeddings + pooled group params + global features + problem params + action
        input_dim = hidden_dim + group_param_dim + global_feature_dim + problem_param_dim + max_action_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        group_params: Tensor,
        global_features: Tensor,
        action: Tensor,
        problem_params: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass to get Q-value for state-action pair.

        Args:
            node_features: [N, F] individual node features
            edge_index: [2, E] edge indices
            group_params: [K, GROUP_PARAM_DIM] group parameters
            global_features: [D_g] global state features
            action: [K] continuous action values in (0, 1)
            problem_params: [D_p] problem parameters (optional)

        Returns:
            q_value: Scalar Q-value
        """
        device = node_features.device
        K = group_params.size(0)

        # Encode nodes through GNN
        node_embeddings = self.encoder(node_features, edge_index)

        # Pool node embeddings (global mean)
        node_pool = node_embeddings.mean(dim=0)

        # Pool group parameters
        group_pool = group_params.mean(dim=0)

        # Handle dimensions
        if global_features.dim() == 2:
            global_features = global_features.squeeze(0)

        if problem_params is not None:
            if problem_params.dim() == 2:
                problem_params = problem_params.squeeze(0)
        else:
            problem_params = torch.zeros(self.problem_param_dim, device=device)

        # Pad action to max_action_dim
        action_padded = torch.zeros(self.max_action_dim, device=device)
        action_padded[:K] = action

        # Concatenate all features including action
        combined = torch.cat([
            node_pool,
            group_pool,
            global_features,
            problem_params,
            action_padded,
        ], dim=-1)

        q_value = self.mlp(combined).squeeze(-1)

        return q_value

    def _obs_to_tensors(
        self,
        obs: Dict[str, Any],
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Convert observation dictionary to tensors (without group_assignment)."""
        N = obs['num_individuals']
        K = obs['num_groups']

        node_feat = obs['node_features']
        if isinstance(node_feat, Tensor):
            node_features = node_feat[:N].to(device=device, dtype=torch.float32)
        else:
            node_features = torch.tensor(node_feat[:N], dtype=torch.float32, device=device)

        edge_idx = obs['edge_index']
        if isinstance(edge_idx, Tensor):
            edge_index = edge_idx.to(device=device, dtype=torch.long)
        else:
            edge_index = torch.tensor(edge_idx, dtype=torch.long, device=device)

        grp_params = obs['group_params']
        if isinstance(grp_params, Tensor):
            group_params = grp_params[:K].to(device=device, dtype=torch.float32)
        else:
            group_params = torch.tensor(grp_params[:K], dtype=torch.float32, device=device)

        glob_feat = obs['global_features']
        if isinstance(glob_feat, Tensor):
            global_features = glob_feat.to(device=device, dtype=torch.float32)
        else:
            global_features = torch.tensor(glob_feat, dtype=torch.float32, device=device)

        problem_params = None
        if 'problem_params' in obs:
            prob_params = obs['problem_params']
            if isinstance(prob_params, Tensor):
                problem_params = prob_params.to(device=device, dtype=torch.float32)
            else:
                problem_params = torch.tensor(prob_params, dtype=torch.float32, device=device)

        return node_features, edge_index, group_params, global_features, problem_params


class TD3ActorCritic(nn.Module):
    """
    Combined TD3 Actor-Critic with target networks.

    Contains:
    - actor: Main actor network
    - critic1, critic2: Twin Q-networks
    - actor_target, critic1_target, critic2_target: Target networks
    """

    def __init__(
        self,
        in_dim: int = INDIVIDUAL_FEATURE_DIM,
        hidden_dim: int = 128,
        num_gnn_layers: int = 2,
        group_param_dim: int = GROUP_PARAM_DIM,
        global_feature_dim: int = 12,
        problem_param_dim: int = 15,
        max_action_dim: int = 20,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.max_action_dim = max_action_dim

        # Actor
        self.actor = TD3Actor(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_gnn_layers=num_gnn_layers,
            group_param_dim=group_param_dim,
            global_feature_dim=global_feature_dim,
            problem_param_dim=problem_param_dim,
            dropout=dropout,
        )

        # Twin critics
        critic_kwargs = dict(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_gnn_layers=num_gnn_layers,
            group_param_dim=group_param_dim,
            global_feature_dim=global_feature_dim,
            problem_param_dim=problem_param_dim,
            max_action_dim=max_action_dim,
            dropout=dropout,
        )
        self.critic1 = TD3Critic(**critic_kwargs)
        self.critic2 = TD3Critic(**critic_kwargs)

        # Target networks (initialized as copies)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        # Freeze target networks (they are updated via soft update)
        for param in self.actor_target.parameters():
            param.requires_grad = False
        for param in self.critic1_target.parameters():
            param.requires_grad = False
        for param in self.critic2_target.parameters():
            param.requires_grad = False

    def select_action(
        self,
        obs: Dict[str, Any],
        device: torch.device,
        add_noise: bool = True,
        noise_std: float = 0.1,
    ) -> Tuple[Tensor, Tensor]:
        """
        Select action using actor network.

        Args:
            obs: Observation dictionary
            device: Torch device
            add_noise: Whether to add exploration noise
            noise_std: Standard deviation of Gaussian noise

        Returns:
            continuous_action: [K] continuous values in (0, 1)
            discrete_action: [K] binary values (thresholded at 0.5)
        """
        with torch.no_grad():
            continuous_action = self.actor.forward_from_obs(obs, device)

            if add_noise:
                noise = torch.randn_like(continuous_action) * noise_std
                continuous_action = torch.clamp(continuous_action + noise, 0, 1)

            discrete_action = (continuous_action > 0.5).float()

        return continuous_action, discrete_action

    def soft_update(self, tau: float = 0.005):
        """
        Soft update target networks.

        target = tau * main + (1 - tau) * target
        """
        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

        for param, target_param in zip(self.critic1.parameters(), self.critic1_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

        for param, target_param in zip(self.critic2.parameters(), self.critic2_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def get_critic_params(self):
        """Get parameters for both critics (for optimizer)."""
        return list(self.critic1.parameters()) + list(self.critic2.parameters())

    def get_actor_params(self):
        """Get actor parameters (for optimizer)."""
        return list(self.actor.parameters())
