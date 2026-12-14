"""
Global parameters, imports, and configuration for Vaccine Allocation with Dual Pricing Policy.

Model Description:
- SIV (Susceptible-Infected-Vaccinated) Markov chain on contact network
- Individuals are partitioned into K groups, each group has its own parameters
- Transitions (for individual i in group k):
  * S -> I: rate = beta_k * N_i^I (infection from infected neighbors)
  * I -> S: rate = delta_k (recovery)
  * S -> V: rate = e * exp(-d_k * p_k) (vaccination, price-dependent)
  * V -> I: rate = gamma_k * N_i^I (breakthrough infection, gamma_k < beta_k)
  * V -> S: No transition (long-term immunity)

- Decision: At each interval, decide which groups get free vaccination (p=0) vs paid (p=p_paid)
- Costs: illness cost (per infection) + free vaccination cost (inequality cost)

All imports are centralized here. Other modules use `from params import *`.
"""

# Standard library
import numpy as np
import pandas as pd
import csv
import networkx as nx
from math import log
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib import animation, cm
import matplotlib as mpl
from matplotlib.animation import FuncAnimation
plt.rcParams['text.usetex'] = True
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
plt.rcParams['font.family'] = 'serif'
import seaborn as sns
from scipy.sparse import *
from scipy import *
from scipy.sparse import coo_matrix, bmat
from scipy.integrate import odeint
from scipy.optimize import fsolve
from scipy.stats import ttest_rel, wilcoxon, friedmanchisquare, mannwhitneyu
import itertools
from typing import List, Dict, Tuple, Optional, Any, Union
import os
import pickle
import time
import math
from sklearn.preprocessing import normalize
import random
import copy
import glob as glob_module
from collections import deque
import datetime
from concurrent.futures import ProcessPoolExecutor
import concurrent
from multiprocessing import Pool
from tqdm import tqdm
import statistics

# PyTorch
import torch
# Anomaly detection adds ~35% overhead — enable only when debugging NaN/grad issues.
torch.autograd.set_detect_anomaly(False)
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import random_split
from torch_geometric.data import Data, HeteroData
from torch_geometric.visualization import visualize_graph
from torch_geometric.loader import DataLoader
from torch_geometric.utils import from_networkx, to_networkx, degree, remove_self_loops, to_undirected, to_scipy_sparse_matrix
from torch_geometric.utils.convert import from_networkx
from torch_geometric.nn import SAGEConv, GCNConv, GATConv, GAE, InnerProductDecoder, global_mean_pool, global_add_pool, MessagePassing
from torch_geometric.explain import Explainer, GNNExplainer

# Gymnasium
import gymnasium as gym

from scipy.sparse.linalg import eigsh

# ==============================================================================
# ENVIRONMENT PARAMETERS - SIV MODEL WITH DUAL PRICING
# ==============================================================================

# Default parameters for a single environment instance
env_params = {
    # Network structure
    "N": 100,                  # Number of individuals/nodes
    "K": 5,                    # Number of groups for pricing decisions

    # Group-level Markov chain parameters (sampled per group)
    # Each group k will have its own beta_k, delta_k, gamma_k, d_k
    "beta_mean": 0.05,         # Mean transmission rate S->I across groups
    "beta_std": 0.02,          # Std of transmission rate across groups
    "delta_mean": 0.1,         # Mean recovery rate I->S across groups
    "delta_std": 0.03,         # Std of recovery rate across groups
    "gamma_beta_ratio": 0.3,   # gamma_k = ratio * beta_k (ensures gamma < beta)
    "d_mean": 0.4,             # Mean price sensitivity across groups
    "d_std": 0.1,              # Std of price sensitivity across groups

    # Vaccination parameters
    "e": 0.5,                  # Base vaccination rate (global)
    "p_paid": 2.0,             # Price for paid vaccination

    # Cost parameters
    "C_illness": 10.0,         # Cost per new infection
    "C_free_vax": 1.0,         # Cost per susceptible in free-vaccination group (inequality cost)

    # Network configuration
    "network_type": "renyi",   # Network type: "renyi", "expo", "barabasi"
    "avg_deg": 7,              # Average degree

    # Simulation settings
    "dt": 0.01,                # Time step for continuous dynamics
    "decision_interval": 100,  # Number of dt steps between decisions
}

# Ranges for domain randomization during training (min, max) tuples
# R0 = beta × avg_deg / delta ranges from ~0.4 (dies out) to ~16 (severe epidemic)
# Optional: Filter R0 during domain randomization (None = no filtering)
# Set to (min, max) tuple to ensure R0 falls within range during training
# Examples: (0.5, 2.0) for mixed outcomes, (0.3, 1.0) for mostly die-out
r0_range_filter = (0.3, 3)  # Default: no filtering (use full parameter space)

env_params_range = {
    # Network structure (N and K fixed for vectorized training)
    "N": (1000, 1000),
    "K": (5, 5),
    "avg_deg": (4.0, 10.0),
    "network_type": ["expo", "renyi", "barabasi"],

    # Group-level Markov chain parameters
    "beta_mean": (0.02, 0.08),    # Reduced for realistic R0 (was 0.1-0.5)
    "beta_std": (0.01, 0.04),     # Reduced proportionally (was 0.05-0.15)
    "delta_mean": (0.05, 0.2),
    "delta_std": (0.01, 0.05),
    "gamma_beta_ratio": (0.1, 0.5),
    "d_mean": (0.2, 2.0),         # Price sensitivity mean
    "d_std": (0.3, 0.8),          # High variance for heterogeneous groups (enables mixed free/paid solutions)

    # Vaccination parameters
    "e": (0.2, 1.0),
    "p_paid": (1.0, 4.0),         # Reduced range (was 2.0-10.0)

    # Cost parameters
    "C_illness": (5.0, 20.0),
    "C_free_vax": (0.5, 3.0),
}

# ==============================================================================
# COMPARTMENT DEFINITIONS - SIV MODEL
# ==============================================================================

# State compartments for SIV model
compartments = {
    "S": np.array([1, 0, 0]),    # Susceptible
    "I": np.array([0, 1, 0]),    # Infected
    "V": np.array([0, 0, 1]),    # Vaccinated
}

NUM_COMPARTMENTS = 3  # S, I, V

# Compartment indices for convenience
COMPARTMENT_S = 0
COMPARTMENT_I = 1
COMPARTMENT_V = 2

# Visualization colors for each compartment
compartments_colors = {
    "S": (51/255, 150/255, 1),      # blue - susceptible
    "I": (1, 51/255, 51/255),       # red - infected
    "V": (51/255, 204/255, 51/255)  # green - vaccinated
}

# Full names for compartments
compartments_abbr = {
    "S": "Susceptible",
    "I": "Infected",
    "V": "Vaccinated"
}

# Initial distribution across compartments (default when not randomizing)
init_compartments = {"S": 0.80, "I": 0.15, "V": 0.05}

# Dirichlet alpha parameters for randomizing initial compartments
# Lower alpha = more variation (more extreme distributions)
# Higher alpha = more concentrated around uniform
# Alpha of 1.0 gives uniform distribution over simplex (any combination equally likely)
# Order: [S, I, V]
init_compartments_alpha = [1.0, 1.0, 1.0]  # Uniform over simplex - maximum variation

# ==============================================================================
# INDIVIDUAL FEATURE DEFINITIONS
# ==============================================================================

# Individual node features:
# [S, I, V, beta, delta, gamma, d]
# - S, I, V: one-hot compartment encoding (3 dims)
# - beta, delta, gamma, d: epidemic parameters from individual's group (4 dims)
INDIVIDUAL_FEATURE_DIM = 7

# Feature indices in individual feature vector
FEAT_S = 0
FEAT_I = 1
FEAT_V = 2
FEAT_BETA = 3
FEAT_DELTA = 4
FEAT_GAMMA = 5
FEAT_D = 6

# ==============================================================================
# GROUP PARAMETER DEFINITIONS
# ==============================================================================

# Group parameters (stored as separate tensor, not as graph nodes):
# [beta_k, delta_k, gamma_k, d_k, free_vax_status]
# - beta_k: group transmission rate (1 dim)
# - delta_k: group recovery rate (1 dim)
# - gamma_k: group breakthrough rate (1 dim)
# - d_k: group price sensitivity (1 dim)
# - free_vax_status: 1 if free vaccination, 0 if paid (1 dim)
GROUP_PARAM_DIM = 5

# Parameter indices in group parameter vector
GROUP_PARAM_BETA = 0
GROUP_PARAM_DELTA = 1
GROUP_PARAM_GAMMA = 2
GROUP_PARAM_D = 3
GROUP_PARAM_FREE = 4

# ==============================================================================
# DEVICE CONFIGURATION
# ==============================================================================

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# Version for save/load compatibility
ENVIRONMENT_SAVE_VERSION = "2.1"
