"""
CaseStudyEnvironment: a thin subclass of VaccineAllocationEnvironment that
swaps the random graph construction for a calibrated stochastic block model
and uses prescribed per-group parameters instead of normal-sampled ones.

The calibrated Calibration object is passed in via ``env_params["case_study"]``;
nothing else about the parent's __init__ flow changes (parameter setting still
happens, _initialize_states still runs, _precompute still runs).
"""

from typing import Dict, Any, Optional
import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data

from environment import VaccineAllocationEnvironment
from params import (
    INDIVIDUAL_FEATURE_DIM, GROUP_PARAM_DIM,
    GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA,
    GROUP_PARAM_D, GROUP_PARAM_FREE,
    FEAT_BETA, FEAT_DELTA, FEAT_GAMMA, FEAT_D,
)


def contact_matrix_to_sbm_probs(
    contact_matrix: np.ndarray,
    group_sizes: np.ndarray,
) -> np.ndarray:
    """
    Convert an asymmetric per-capita contact matrix C_gh (mean contacts a
    group-g individual has with group h) into a symmetric SBM edge-probability
    matrix p_gh.

    For g != h:
        expected total edges between groups g and h
            = (N_g * C_gh + N_h * C_hg) / 2
        p_gh = expected edges / (N_g * N_h)
             = (C_gh / N_h + C_hg / N_g) / 2

    For g == g (within-group):
        expected edges within group g = N_g * C_gg / 2
        p_gg = expected edges / C(N_g, 2)
             = C_gg / (N_g - 1)
    """
    K = len(group_sizes)
    P = np.zeros((K, K), dtype=np.float64)
    for g in range(K):
        Ng = group_sizes[g]
        if Ng <= 1:
            continue
        P[g, g] = min(1.0, contact_matrix[g, g] / (Ng - 1))
        for h in range(g + 1, K):
            Nh = group_sizes[h]
            if Nh < 1:
                continue
            p = (contact_matrix[g, h] / Nh + contact_matrix[h, g] / Ng) / 2.0
            P[g, h] = P[h, g] = min(1.0, p)
    return P


class CaseStudyEnvironment(VaccineAllocationEnvironment):
    """
    Drop-in environment subclass for the case study.

    Reads ``self.env_params["case_study"]`` (a Calibration-like dict) and
    overrides _build_graph to construct:
      - A stochastic block model from the calibrated contact matrix and group
        sizes
      - A deterministic group assignment (first N_0 nodes in group 0, etc.)
      - Group parameters set exactly to the calibrated per-group values
    """

    def _build_graph(self) -> None:
        cs = self.env_params["case_study"]

        # Pull calibrated arrays
        sizes = np.asarray(cs["group_sizes"], dtype=np.int64)
        beta_g = np.asarray(cs["beta"], dtype=np.float64)
        delta_g = np.asarray(cs["delta"], dtype=np.float64)
        gamma_g = np.asarray(cs["gamma"], dtype=np.float64)
        d_g = np.asarray(cs["d"], dtype=np.float64)
        contact_matrix = np.asarray(cs["contact_matrix"], dtype=np.float64)

        assert sizes.sum() == self.N, (
            f"Calibration group sizes sum to {sizes.sum()} but env N={self.N}"
        )
        assert len(sizes) == self.K, (
            f"Calibration has {len(sizes)} groups but env K={self.K}"
        )

        # --- 1. Build SBM graph ---
        # With "graph_seed" (revision 1) every episode gets the same graph and the
        # episode RNG is left for the initial state; without it, a new graph per episode.
        P = contact_matrix_to_sbm_probs(contact_matrix, sizes)
        graph_rng = (np.random.default_rng([int(cs["graph_seed"]), 1])
                     if cs.get("graph_seed") is not None else self.np_rng)
        seed_for_nx = int(graph_rng.integers(0, 2**31 - 1))
        G = nx.stochastic_block_model(sizes.tolist(), P.tolist(), seed=seed_for_nx)

        edge_list = list(G.edges())
        if len(edge_list) > 0:
            edge_index = torch.tensor(edge_list, dtype=torch.long, device=self.device).t()
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=self.device)

        # --- 2. Deterministic group assignment (block-ordered nodes) ---
        # nx.stochastic_block_model orders nodes 0..N-1 by block, so we mirror that.
        group_assignment = np.zeros(self.N, dtype=np.int64)
        start = 0
        for g, size_g in enumerate(sizes):
            group_assignment[start:start + size_g] = g
            start += size_g
        self.group_assignment = torch.tensor(
            group_assignment, dtype=torch.long, device=self.device
        )

        # --- 3. Calibrated per-group parameters ---
        beta_k = torch.tensor(beta_g, dtype=torch.float32, device=self.device)
        delta_k = torch.tensor(delta_g, dtype=torch.float32, device=self.device)
        gamma_k = torch.tensor(gamma_g, dtype=torch.float32, device=self.device)
        d_k = torch.tensor(d_g, dtype=torch.float32, device=self.device)

        self.group_params = torch.zeros(self.K, GROUP_PARAM_DIM, device=self.device)
        self.group_params[:, GROUP_PARAM_BETA] = beta_k
        self.group_params[:, GROUP_PARAM_DELTA] = delta_k
        self.group_params[:, GROUP_PARAM_GAMMA] = gamma_k
        self.group_params[:, GROUP_PARAM_D] = d_k
        self.group_params[:, GROUP_PARAM_FREE] = 0.0

        # --- 4. Build Data + node features ---
        self.data = Data()
        node_features = torch.zeros(self.N, INDIVIDUAL_FEATURE_DIM, device=self.device)
        node_features[:, FEAT_BETA] = beta_k[self.group_assignment]
        node_features[:, FEAT_DELTA] = delta_k[self.group_assignment]
        node_features[:, FEAT_GAMMA] = gamma_k[self.group_assignment]
        node_features[:, FEAT_D] = d_k[self.group_assignment]
        self.data.x = node_features
        self.data.edge_index = edge_index

        # Group sizes tensor (for downstream observation features)
        self.group_sizes = torch.zeros(self.K, device=self.device)
        for k in range(self.K):
            self.group_sizes[k] = (self.group_assignment == k).sum().float()

        # --- 5. Refresh aggregate parameter attrs used by gym_env observation ---
        size_weights = sizes / sizes.sum()
        self.beta_mean = float((beta_g * size_weights).sum())
        self.delta_mean = float((delta_g * size_weights).sum())
        self.d_mean = float((d_g * size_weights).sum())
        # gamma_beta_ratio at the population level
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(beta_g > 0, gamma_g / beta_g, 0.0)
        self.gamma_beta_ratio = float((ratio * size_weights).sum())
        # Empirical avg_deg from the realized graph
        if edge_index.shape[1] > 0:
            self.avg_deg = float(edge_index.shape[1] / self.N)
        else:
            self.avg_deg = 0.0

    def _initialize_states(self, init_compartments: Dict[str, float]) -> None:
        """
        Revision 1: with "init_counts_by_group" = {"V": [V_g(0)], "I": I(0)}, exactly
        V_g(0) persons of group g start vaccinated (chosen at random within the group)
        and I(0) persons start infected (chosen at random among all unvaccinated
        persons); everyone else is susceptible. All draws use the episode RNG. Without
        the key, the parent's per-person draw from init_compartments is kept.
        """
        counts = self.env_params["case_study"].get("init_counts_by_group")
        if counts is None:
            super()._initialize_states(init_compartments)
            return
        from params import COMPARTMENT_S, COMPARTMENT_I, COMPARTMENT_V, NUM_COMPARTMENTS
        groups = self.group_assignment.cpu().numpy()
        state = np.full(self.N, COMPARTMENT_S, dtype=np.int64)
        for g, n_vax in enumerate(counts["V"]):
            members = np.flatnonzero(groups == g)
            state[self.np_rng.choice(members, size=int(n_vax), replace=False)] = COMPARTMENT_V
        unvaccinated = np.flatnonzero(state == COMPARTMENT_S)
        state[self.np_rng.choice(unvaccinated, size=int(counts["I"]), replace=False)] = COMPARTMENT_I
        state_idx = torch.as_tensor(state, dtype=torch.long, device=self.device)
        self.data.x[:, :NUM_COMPARTMENTS] = 0
        self.data.x[torch.arange(self.N, device=self.device), state_idx] = 1
