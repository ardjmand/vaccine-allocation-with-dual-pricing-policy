"""
GNN-based Actor-Critic networks for Vaccine Allocation with Dual Pricing.

This module provides:
- GNNEncoder: GCN-based encoder for contact networks
- ActorHead: Per-group action logits for pricing decisions
- CriticHead: Global state value estimation
- GNNActorCritic: Combined actor-critic with shared backbone

Graph Structure:
- Single node type: individuals
- Single edge type: contact network (individual-to-individual)
- Group membership stored as node attribute
- Group parameters stored separately
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Bernoulli
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data, Batch
from torch_scatter import scatter_mean, scatter_add
from typing import Dict, Tuple, Optional, Any, List
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from params import INDIVIDUAL_FEATURE_DIM, GROUP_PARAM_DIM


class GNNEncoder(nn.Module):
    """
    Homogeneous GNN encoder for individual contact networks.

    Processes node features through GCNConv layers.
    """

    def __init__(
        self,
        in_dim: int = INDIVIDUAL_FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_graph: bool = True,
        conv_type: Optional[str] = None,
        degree_feature: bool = False,
        gat_heads: int = 4,
    ):
        """
        Initialize the GNN encoder.

        Args:
            in_dim: Input dimension for nodes (default: INDIVIDUAL_FEATURE_DIM)
            hidden_dim: Hidden dimension for GNN layers
            num_layers: Number of GNN layers (default: 2)
            dropout: Dropout probability
            use_graph: If False, each GCNConv is replaced by a Linear layer with
                the same parameter count, so no information flows along edges
                (the no-edge ablation).
            conv_type: "gcn", "linear" (no edges) or "gat" (graph attention,
                gat_heads heads of size hidden_dim / gat_heads, concatenated).
                Default: "gcn" if use_graph else "linear".
            degree_feature: Append log(1 + node degree) to the node features
                (a structural statistic for the edge-free encoder).
        """
        super().__init__()

        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.conv_type = conv_type or ("gcn" if use_graph else "linear")
        if self.conv_type not in ("gcn", "linear", "gat"):
            raise ValueError(f"Unknown conv_type: {self.conv_type}")
        self.use_graph = self.conv_type != "linear"
        self.degree_feature = degree_feature

        # Input projection
        self.input_proj = nn.Linear(in_dim + (1 if degree_feature else 0), hidden_dim)

        # Build GCNConv layers (or edge-free Linear layers, or attention layers)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if self.conv_type == "gcn":
                self.convs.append(GCNConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    add_self_loops=True,
                ))
            elif self.conv_type == "gat":
                self.convs.append(GATConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // gat_heads,
                    heads=gat_heads,
                    concat=True,
                    add_self_loops=True,
                ))
            else:
                self.convs.append(nn.Linear(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        """
        Forward pass through GNN layers.

        Args:
            x: Node features [N, in_dim]
            edge_index: Edge indices [2, E]

        Returns:
            Node embeddings [N, hidden_dim]
        """
        # Project inputs (optionally with the node degree as an extra feature)
        if self.degree_feature:
            deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            if edge_index.numel() > 0:
                deg.scatter_add_(0, edge_index[1], torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype))
            x = torch.cat([x, torch.log1p(deg).unsqueeze(1)], dim=1)
        h = self.input_proj(x)

        # Apply GNN layers with residual connections
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index) if self.use_graph else conv(h)
            h_new = norm(h_new)
            h = F.relu(h + h_new)
            h = self.dropout_layer(h)

        return h


class ActorHead(nn.Module):
    """
    Actor head that outputs per-group action logits.

    Aggregates individual embeddings per group and combines with
    group parameters to produce Bernoulli logits for free/paid decisions.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        group_param_dim: int = GROUP_PARAM_DIM,
        global_feature_dim: int = 12,
        problem_param_dim: int = 15,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.group_param_dim = group_param_dim
        self.global_feature_dim = global_feature_dim
        self.problem_param_dim = problem_param_dim

        # MLP for logits
        # Input: aggregated individual embeddings + group params + global features + problem params
        input_dim = hidden_dim + group_param_dim + global_feature_dim + problem_param_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Initialize final layer for balanced initial probabilities (~0.5)
        # Small weights + zero bias ensures logits near 0, so sigmoid(0) = 0.5
        final_layer = self.mlp[-1]
        nn.init.orthogonal_(final_layer.weight, gain=0.01)
        nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        node_embeddings: Tensor,
        group_assignment: Tensor,
        group_params: Tensor,
        global_features: Tensor,
        problem_params: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute per-group logits for free vaccination decision.

        Args:
            node_embeddings: [N, H] individual node embeddings
            group_assignment: [N] group index for each individual
            group_params: [K, GROUP_PARAM_DIM] group parameters
            global_features: [D_g] global state features
            problem_params: [D_p] problem parameters (optional)

        Returns:
            logits: [K] per-group decision logits (positive = free, negative = paid)
        """
        K = group_params.size(0)
        device = node_embeddings.device

        # Aggregate individual embeddings per group
        group_embeddings = scatter_mean(node_embeddings, group_assignment, dim=0, dim_size=K)

        # Expand global features and problem params to K groups
        if global_features.dim() == 1:
            global_features = global_features.unsqueeze(0)
        global_features = global_features.expand(K, -1)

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

        logits = self.mlp(combined).squeeze(-1)

        return logits

    def forward_batched(
        self,
        node_embeddings: Tensor,
        group_assignment: Tensor,
        group_params: Tensor,
        global_features: Tensor,
        problem_params: Optional[Tensor] = None,
        N: int = None,
        K: int = None,
    ) -> Tensor:
        """
        Batched forward pass for fixed N and K.

        Args:
            node_embeddings: [batch_size * N, H] all node embeddings concatenated
            group_assignment: [batch_size * N] group indices for all nodes
            group_params: [batch_size, K, GROUP_PARAM_DIM] group parameters
            global_features: [batch_size, D_g] global state features
            problem_params: [batch_size, D_p] problem parameters (optional)
            N: Number of individuals per observation (fixed)
            K: Number of groups per observation (fixed)

        Returns:
            logits: [batch_size, K] per-group decision logits
        """
        device = node_embeddings.device
        batch_size = group_params.size(0)

        # Reshape node embeddings: [batch_size * N, H] -> [batch_size, N, H]
        node_emb = node_embeddings.view(batch_size, N, -1)

        # Reshape group assignment: [batch_size * N] -> [batch_size, N]
        group_assign = group_assignment.view(batch_size, N)

        # Batched scatter_mean: aggregate nodes to groups
        # Create batch-aware indices for scatter
        # Offset group indices by batch_idx * K to make them unique across batch
        batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, N)
        flat_group_idx = (batch_idx * K + group_assign).view(-1)  # [batch_size * N]

        # Scatter mean across all batches at once
        flat_node_emb = node_emb.view(batch_size * N, -1)  # [batch_size * N, H]
        group_embeddings = scatter_mean(
            flat_node_emb, flat_group_idx, dim=0, dim_size=batch_size * K
        )  # [batch_size * K, H]
        group_embeddings = group_embeddings.view(batch_size, K, -1)  # [batch_size, K, H]

        # Expand global features to K groups: [batch_size, D_g] -> [batch_size, K, D_g]
        global_expanded = global_features.unsqueeze(1).expand(-1, K, -1)

        # Handle problem params
        if problem_params is not None:
            prob_expanded = problem_params.unsqueeze(1).expand(-1, K, -1)
        else:
            prob_expanded = torch.zeros(batch_size, K, self.problem_param_dim, device=device)

        # Concatenate all features: [batch_size, K, combined_dim]
        combined = torch.cat([
            group_embeddings,
            group_params,
            global_expanded,
            prob_expanded
        ], dim=-1)

        # Apply MLP: [batch_size, K, combined_dim] -> [batch_size, K, 1] -> [batch_size, K]
        logits = self.mlp(combined).squeeze(-1)

        return logits


class CriticHead(nn.Module):
    """
    Critic head that outputs scalar state value.

    Uses global pooling over node embeddings combined with
    global features and problem parameters.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        group_param_dim: int = GROUP_PARAM_DIM,
        global_feature_dim: int = 12,
        problem_param_dim: int = 15,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.group_param_dim = group_param_dim
        self.global_feature_dim = global_feature_dim
        self.problem_param_dim = problem_param_dim

        # Input: pooled individual + pooled group params + global features + problem params
        input_dim = hidden_dim + group_param_dim + global_feature_dim + problem_param_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        node_embeddings: Tensor,
        group_params: Tensor,
        global_features: Tensor,
        problem_params: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute state value estimate.

        Args:
            node_embeddings: [N, H] individual node embeddings
            group_params: [K, GROUP_PARAM_DIM] group parameters
            global_features: [D_g] global state features
            problem_params: [D_p] problem parameters (optional)

        Returns:
            value: Scalar state value
        """
        device = node_embeddings.device

        # Pool individual embeddings
        node_pool = node_embeddings.mean(dim=0)

        # Pool group parameters
        group_pool = group_params.mean(dim=0)

        if global_features.dim() == 2:
            global_features = global_features.squeeze(0)

        if problem_params is not None:
            if problem_params.dim() == 2:
                problem_params = problem_params.squeeze(0)
        else:
            problem_params = torch.zeros(self.problem_param_dim, device=device)

        combined = torch.cat([
            node_pool,
            group_pool,
            global_features,
            problem_params
        ], dim=-1)

        value = self.mlp(combined).squeeze(-1)

        return value

    def forward_batched(
        self,
        node_embeddings: Tensor,
        group_params: Tensor,
        global_features: Tensor,
        problem_params: Optional[Tensor] = None,
        N: int = None,
    ) -> Tensor:
        """
        Batched forward pass for fixed N.

        Args:
            node_embeddings: [batch_size * N, H] all node embeddings concatenated
            group_params: [batch_size, K, GROUP_PARAM_DIM] group parameters
            global_features: [batch_size, D_g] global state features
            problem_params: [batch_size, D_p] problem parameters (optional)
            N: Number of individuals per observation (fixed)

        Returns:
            values: [batch_size] state values
        """
        device = node_embeddings.device
        batch_size = group_params.size(0)

        # Reshape and pool node embeddings: [batch_size * N, H] -> [batch_size, H]
        node_emb = node_embeddings.view(batch_size, N, -1)  # [batch_size, N, H]
        node_pool = node_emb.mean(dim=1)  # [batch_size, H]

        # Pool group parameters: [batch_size, K, D] -> [batch_size, D]
        group_pool = group_params.mean(dim=1)

        # Handle problem params
        if problem_params is None:
            problem_params = torch.zeros(batch_size, self.problem_param_dim, device=device)

        # Concatenate: [batch_size, combined_dim]
        combined = torch.cat([
            node_pool,
            group_pool,
            global_features,
            problem_params
        ], dim=-1)

        # Apply MLP: [batch_size, combined_dim] -> [batch_size, 1] -> [batch_size]
        values = self.mlp(combined).squeeze(-1)

        return values


class GNNActorCritic(nn.Module):
    """
    Combined Actor-Critic network with GNN backbone.

    Supports two modes:
    - Shared encoder (shared_encoder=True): Single GNN encoder for both actor and critic
    - Separate encoders (shared_encoder=False): Independent GNN encoders for actor and critic

    Architecture (separate, default):
        Observation -> ActorEncoder  -> ActorHead  -> logits
        Observation -> CriticEncoder -> CriticHead -> value

    Architecture (shared):
        Observation -> GNNEncoder (shared)
                            |
              +-------------+-------------+
              |                           |
         ActorHead                   CriticHead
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
        shared_encoder: bool = False,
        encoder: str = "gcn",
        **kwargs,  # Accept but ignore legacy params like num_attention_heads
    ):
        """
        Initialize the actor-critic network.

        Args:
            in_dim: Input dim for individual nodes
            hidden_dim: Hidden dimension
            num_gnn_layers: Number of GNN layers (default: 2)
            group_param_dim: Dimension of group parameters
            global_feature_dim: Dimension of global features
            problem_param_dim: Dimension of problem parameters
            dropout: Dropout probability
            shared_encoder: If True, use single shared encoder; if False, use separate encoders
            encoder: "gcn" (graph convolutions), "mlp" (no edges, same parameter count),
                "mlp_deg" (no edges, node degree as an extra input) or "gat" (graph attention)
        """
        super().__init__()
        if encoder not in ("gcn", "mlp", "mlp_deg", "gat"):
            raise ValueError(f"Unknown encoder: {encoder}")

        self.hidden_dim = hidden_dim
        self.group_param_dim = group_param_dim
        self.global_feature_dim = global_feature_dim
        self.problem_param_dim = problem_param_dim
        self.shared_encoder = shared_encoder

        # GNN encoder(s) with GCNConv
        encoder_kwargs = dict(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gnn_layers,
            dropout=dropout,
            conv_type={"gcn": "gcn", "mlp": "linear", "mlp_deg": "linear", "gat": "gat"}[encoder],
            degree_feature=(encoder == "mlp_deg"),
        )

        if shared_encoder:
            # Single shared encoder for both actor and critic
            self.encoder = GNNEncoder(**encoder_kwargs)
        else:
            # Separate encoders for actor and critic (cleaner gradient flow)
            self.actor_encoder = GNNEncoder(**encoder_kwargs)
            self.critic_encoder = GNNEncoder(**encoder_kwargs)

        # Actor head
        self.actor = ActorHead(
            hidden_dim=hidden_dim,
            group_param_dim=group_param_dim,
            global_feature_dim=global_feature_dim,
            problem_param_dim=problem_param_dim,
        )

        # Critic head
        self.critic = CriticHead(
            hidden_dim=hidden_dim,
            group_param_dim=group_param_dim,
            global_feature_dim=global_feature_dim,
            problem_param_dim=problem_param_dim,
        )

    def _obs_to_tensors(
        self,
        obs: Dict[str, Any],
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """
        Convert observation dictionary to tensors.

        Args:
            obs: Observation from gym environment
            device: Target device

        Returns:
            Tuple of (node_features, edge_index, group_params, group_assignment,
                      global_features, problem_params)
        """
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

        return node_features, edge_index, group_params, group_assignment, global_features, problem_params

    def forward(
        self,
        obs: Dict[str, Any],
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Forward pass producing actions and values.

        Args:
            obs: Observation dictionary from environment
            deterministic: If True, return argmax actions

        Returns:
            Tuple of (actions, log_probs, entropy, value)
        """
        device = next(self.parameters()).device

        node_features, edge_index, group_params, group_assignment, global_features, problem_params = \
            self._obs_to_tensors(obs, device)

        # Encode nodes (separate or shared)
        if self.shared_encoder:
            node_embeddings = self.encoder(node_features, edge_index)
            actor_embeddings = node_embeddings
            critic_embeddings = node_embeddings
        else:
            actor_embeddings = self.actor_encoder(node_features, edge_index)
            critic_embeddings = self.critic_encoder(node_features, edge_index)

        # Actor: get per-group logits
        logits = self.actor(actor_embeddings, group_assignment, group_params,
                           global_features, problem_params)

        # Critic: get value
        value = self.critic(critic_embeddings, group_params, global_features, problem_params)

        # Sample actions
        probs = torch.sigmoid(logits)
        dist = Bernoulli(probs=probs)

        if deterministic:
            actions = (probs > 0.5).float()
        else:
            actions = dist.sample()

        log_probs = dist.log_prob(actions).sum()
        entropy = dist.entropy().mean()

        return actions, log_probs, entropy, value

    def get_value(self, obs: Dict[str, Any]) -> Tensor:
        """Get state value estimate only."""
        device = next(self.parameters()).device

        node_features, edge_index, group_params, group_assignment, global_features, problem_params = \
            self._obs_to_tensors(obs, device)

        encoder = self.encoder if self.shared_encoder else self.critic_encoder
        node_embeddings = encoder(node_features, edge_index)
        value = self.critic(node_embeddings, group_params, global_features, problem_params)

        return value

    def evaluate_actions(
        self,
        obs: Dict[str, Any],
        actions: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate given actions for PPO update."""
        device = next(self.parameters()).device

        node_features, edge_index, group_params, group_assignment, global_features, problem_params = \
            self._obs_to_tensors(obs, device)

        # Encode nodes (separate or shared)
        if self.shared_encoder:
            node_embeddings = self.encoder(node_features, edge_index)
            actor_embeddings = node_embeddings
            critic_embeddings = node_embeddings
        else:
            actor_embeddings = self.actor_encoder(node_features, edge_index)
            critic_embeddings = self.critic_encoder(node_features, edge_index)

        logits = self.actor(actor_embeddings, group_assignment, group_params,
                           global_features, problem_params)
        value = self.critic(critic_embeddings, group_params, global_features, problem_params)

        probs = torch.sigmoid(logits)
        dist = Bernoulli(probs=probs)

        if not isinstance(actions, Tensor):
            actions = torch.tensor(actions, dtype=torch.float32, device=device)
        else:
            actions = actions.to(device)

        log_probs = dist.log_prob(actions).sum()
        entropy = dist.entropy().mean()

        return log_probs, entropy, value

    def get_action_probs(self, obs: Dict[str, Any]) -> Tensor:
        """Get action probabilities without sampling."""
        device = next(self.parameters()).device

        node_features, edge_index, group_params, group_assignment, global_features, problem_params = \
            self._obs_to_tensors(obs, device)

        encoder = self.encoder if self.shared_encoder else self.actor_encoder
        node_embeddings = encoder(node_features, edge_index)
        logits = self.actor(node_embeddings, group_assignment, group_params,
                           global_features, problem_params)

        return torch.sigmoid(logits)

    def _obs_to_data(
        self,
        obs: Dict[str, Any],
        device: torch.device,
    ) -> Tuple[Data, Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Convert observation to Data object for batching."""
        N = obs['num_individuals']
        K = obs['num_groups']

        data = Data()

        node_feat = obs['node_features']
        if isinstance(node_feat, Tensor):
            data.x = node_feat[:N].to(device=device, dtype=torch.float32)
        else:
            data.x = torch.tensor(node_feat[:N], dtype=torch.float32, device=device)

        edge_idx = obs['edge_index']
        if isinstance(edge_idx, Tensor):
            data.edge_index = edge_idx.to(device=device, dtype=torch.long)
        else:
            data.edge_index = torch.tensor(edge_idx, dtype=torch.long, device=device)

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

        return data, group_params, group_assignment, global_features, problem_params, K

    def _batch_observations(
        self,
        observations: List[Dict[str, Any]],
        device: torch.device,
    ) -> Tuple[Batch, List[Tensor], List[Tensor], Tensor, Optional[Tensor], List[int], List[int]]:
        """Batch multiple observations."""
        data_list = []
        group_params_list = []
        group_assignment_list = []
        global_features_list = []
        problem_params_list = []
        num_individuals = []
        num_groups = []

        for obs in observations:
            data, group_params, group_assignment, glob_feat, prob_params, K = self._obs_to_data(obs, device)
            data_list.append(data)
            group_params_list.append(group_params)
            group_assignment_list.append(group_assignment)
            global_features_list.append(glob_feat)
            if prob_params is not None:
                problem_params_list.append(prob_params)
            num_individuals.append(obs['num_individuals'])
            num_groups.append(K)

        batch = Batch.from_data_list(data_list)

        global_features = torch.stack(global_features_list, dim=0)
        if problem_params_list:
            problem_params = torch.stack(problem_params_list, dim=0)
        else:
            problem_params = None

        return batch, group_params_list, group_assignment_list, global_features, problem_params, num_individuals, num_groups

    def evaluate_actions_batched(
        self,
        observations: List[Dict[str, Any]],
        actions: List[Tensor],
        return_probs: bool = False,
    ):
        """Evaluate actions for a batch of observations in parallel.

        Returns (log_probs, entropies, values), plus a list of per-group
        P(free) tensors (one [K] tensor per observation) if return_probs is True.
        """
        device = next(self.parameters()).device
        batch_size = len(observations)

        batch, group_params_list, group_assignment_list, global_features, problem_params, num_individuals, num_groups = \
            self._batch_observations(observations, device)

        # Encode all nodes (separate or shared)
        if self.shared_encoder:
            node_embeddings = self.encoder(batch.x, batch.edge_index)
            actor_embeddings = node_embeddings
            critic_embeddings = node_embeddings
        else:
            actor_embeddings = self.actor_encoder(batch.x, batch.edge_index)
            critic_embeddings = self.critic_encoder(batch.x, batch.edge_index)

        # Check if all N and K are the same (enables vectorized path)
        all_same_size = (len(set(num_individuals)) == 1 and len(set(num_groups)) == 1)

        if all_same_size:
            # VECTORIZED PATH: All observations have same N and K
            N = num_individuals[0]
            K = num_groups[0]

            # Stack group params and assignments: [batch_size, K, D] and [batch_size * N]
            group_params_stacked = torch.stack(group_params_list, dim=0)
            group_assignment_cat = torch.cat(group_assignment_list, dim=0)

            # Batched actor forward
            logits = self.actor.forward_batched(
                actor_embeddings, group_assignment_cat, group_params_stacked,
                global_features, problem_params, N=N, K=K
            )  # [batch_size, K]

            # Batched critic forward
            values = self.critic.forward_batched(
                critic_embeddings, group_params_stacked, global_features, problem_params, N=N
            )  # [batch_size]

            # Compute log probs and entropy for all actions
            probs = torch.sigmoid(logits)  # [batch_size, K]
            dist = Bernoulli(probs=probs)

            # Stack actions: [batch_size, K]
            actions_stacked = torch.stack([a.to(device) for a in actions], dim=0)

            log_probs = dist.log_prob(actions_stacked).sum(dim=-1)  # [batch_size]
            entropies = dist.entropy().mean(dim=-1)  # [batch_size]
            probs_list = list(probs)

        else:
            # SEQUENTIAL PATH: Variable N and K (fallback)
            log_probs_list = []
            entropies_list = []
            values_list = []
            probs_list = []

            node_offset = 0
            for i, (N, K) in enumerate(zip(num_individuals, num_groups)):
                # Get this observation's embeddings
                obs_actor_emb = actor_embeddings[node_offset:node_offset + N]
                obs_critic_emb = critic_embeddings[node_offset:node_offset + N]
                obs_group_params = group_params_list[i]
                obs_group_assign = group_assignment_list[i]
                obs_global_feat = global_features[i]
                obs_problem_params = problem_params[i] if problem_params is not None else None

                # Actor
                logits = self.actor(obs_actor_emb, obs_group_assign, obs_group_params,
                                   obs_global_feat, obs_problem_params)
                probs = torch.sigmoid(logits)
                dist = Bernoulli(probs=probs)

                obs_actions = actions[i].to(device)
                log_probs_list.append(dist.log_prob(obs_actions).sum())
                entropies_list.append(dist.entropy().mean())
                probs_list.append(probs)

                # Critic
                value = self.critic(obs_critic_emb, obs_group_params, obs_global_feat, obs_problem_params)
                values_list.append(value)

                node_offset += N

            log_probs = torch.stack(log_probs_list)
            entropies = torch.stack(entropies_list)
            values = torch.stack(values_list)

        if return_probs:
            return log_probs, entropies, values, probs_list
        return log_probs, entropies, values

    def forward_batched(
        self,
        observations: List[Dict[str, Any]],
        deterministic: bool = False,
    ) -> Tuple[List[Tensor], Tensor, Tensor, Tensor]:
        """Batched forward pass for parallel action selection."""
        device = next(self.parameters()).device
        batch_size = len(observations)

        batch, group_params_list, group_assignment_list, global_features, problem_params, num_individuals, num_groups = \
            self._batch_observations(observations, device)

        # Encode all nodes (separate or shared)
        if self.shared_encoder:
            node_embeddings = self.encoder(batch.x, batch.edge_index)
            actor_embeddings = node_embeddings
            critic_embeddings = node_embeddings
        else:
            actor_embeddings = self.actor_encoder(batch.x, batch.edge_index)
            critic_embeddings = self.critic_encoder(batch.x, batch.edge_index)

        # Check if all N and K are the same (enables vectorized path)
        all_same_size = (len(set(num_individuals)) == 1 and len(set(num_groups)) == 1)

        if all_same_size:
            # VECTORIZED PATH: All observations have same N and K
            N = num_individuals[0]
            K = num_groups[0]

            # Stack group params and assignments
            group_params_stacked = torch.stack(group_params_list, dim=0)
            group_assignment_cat = torch.cat(group_assignment_list, dim=0)

            # Batched actor forward
            logits = self.actor.forward_batched(
                actor_embeddings, group_assignment_cat, group_params_stacked,
                global_features, problem_params, N=N, K=K
            )  # [batch_size, K]

            # Batched critic forward
            values = self.critic.forward_batched(
                critic_embeddings, group_params_stacked, global_features, problem_params, N=N
            )  # [batch_size]

            # Sample actions
            probs = torch.sigmoid(logits)  # [batch_size, K]
            dist = Bernoulli(probs=probs)

            if deterministic:
                actions = (probs > 0.5).float()  # [batch_size, K]
            else:
                actions = dist.sample()  # [batch_size, K]

            log_probs = dist.log_prob(actions).sum(dim=-1)  # [batch_size]
            entropies = dist.entropy().mean(dim=-1)  # [batch_size]

            # Convert to list for compatibility
            actions_list = [actions[i] for i in range(batch_size)]

        else:
            # SEQUENTIAL PATH: Variable N and K (fallback)
            actions_list = []
            log_probs_list = []
            entropies_list = []
            values_list = []

            node_offset = 0
            for i, (N, K) in enumerate(zip(num_individuals, num_groups)):
                obs_actor_emb = actor_embeddings[node_offset:node_offset + N]
                obs_critic_emb = critic_embeddings[node_offset:node_offset + N]
                obs_group_params = group_params_list[i]
                obs_group_assign = group_assignment_list[i]
                obs_global_feat = global_features[i]
                obs_problem_params = problem_params[i] if problem_params is not None else None

                # Actor
                logits = self.actor(obs_actor_emb, obs_group_assign, obs_group_params,
                                   obs_global_feat, obs_problem_params)
                probs = torch.sigmoid(logits)
                dist = Bernoulli(probs=probs)

                if deterministic:
                    obs_actions = (probs > 0.5).float()
                else:
                    obs_actions = dist.sample()

                actions_list.append(obs_actions)
                log_probs_list.append(dist.log_prob(obs_actions).sum())
                entropies_list.append(dist.entropy().mean())

                # Critic
                value = self.critic(obs_critic_emb, obs_group_params, obs_global_feat, obs_problem_params)
                values_list.append(value)

                node_offset += N

            log_probs = torch.stack(log_probs_list)
            entropies = torch.stack(entropies_list)
            values = torch.stack(values_list)

        return actions_list, log_probs, entropies, values

    def get_value_batched(
        self,
        observations: List[Dict[str, Any]],
    ) -> Tensor:
        """Batched value estimation."""
        device = next(self.parameters()).device

        batch, group_params_list, group_assignment_list, global_features, problem_params, num_individuals, num_groups = \
            self._batch_observations(observations, device)

        # Encode all nodes (use critic encoder)
        encoder = self.encoder if self.shared_encoder else self.critic_encoder
        node_embeddings = encoder(batch.x, batch.edge_index)

        # Check if all N and K are the same (enables vectorized path)
        all_same_size = (len(set(num_individuals)) == 1 and len(set(num_groups)) == 1)

        if all_same_size:
            # VECTORIZED PATH: All observations have same N and K
            N = num_individuals[0]

            # Stack group params
            group_params_stacked = torch.stack(group_params_list, dim=0)

            # Batched critic forward
            values = self.critic.forward_batched(
                node_embeddings, group_params_stacked, global_features, problem_params, N=N
            )  # [batch_size]

        else:
            # SEQUENTIAL PATH: Variable N and K (fallback)
            values_list = []
            node_offset = 0
            for i, (N, K) in enumerate(zip(num_individuals, num_groups)):
                obs_node_emb = node_embeddings[node_offset:node_offset + N]
                obs_group_params = group_params_list[i]
                obs_global_feat = global_features[i]
                obs_problem_params = problem_params[i] if problem_params is not None else None

                value = self.critic(obs_node_emb, obs_group_params, obs_global_feat, obs_problem_params)
                values_list.append(value)

                node_offset += N

            values = torch.stack(values_list)

        return values
