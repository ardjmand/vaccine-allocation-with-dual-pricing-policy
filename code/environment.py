"""
Environment class for Vaccine Allocation with Dual Pricing Policy.

This module implements an SIV (Susceptible-Infected-Vaccinated) Markov chain
on a contact network with GROUP-LEVEL parameters.

Each group k has its own parameters: beta_k, delta_k, gamma_k, d_k
All individuals in group k share these parameters.

Transitions (for individual i in group k):
- S -> I: rate = beta_k * N_i^I (infection from infected neighbors)
- I -> S: rate = delta_k (recovery)
- S -> V: rate = e * exp(-d_k * p_k) (vaccination, price-dependent)
- V -> I: rate = gamma_k * N_i^I (breakthrough infection, gamma_k < beta_k)
- V -> S: No transition (long-term vaccine immunity)

Decision Structure:
- At each decision interval, decide which groups get free vaccination (p=0) vs paid (p=p_paid)

Costs:
- Illness cost: C_illness * (number of new infections)
- Free vaccination cost (inequality): C_free_vax * (number of susceptibles in free-vax groups)

Graph Structure:
- Single node type: individuals
- Single edge type: contact network (individual-to-individual)
- Group membership stored as node attribute (group_assignment)
- Group parameters stored in separate tensor (group_params)
"""

from params import *


class VaccineAllocationEnvironment(MessagePassing):
    """
    Vaccine Allocation Environment with Dual Pricing on Contact Networks.

    This class implements an SIV Markov chain model on a homogeneous graph.
    Each GROUP has its own parameters (beta_k, delta_k, gamma_k, d_k) that
    apply to all individuals in that group.

    Graph Structure:
    - Node type: individuals only
    - Edge type: contact network (individual-to-individual)
    - Group membership: stored in self.group_assignment tensor
    - Group parameters: stored in self.group_params tensor [K, GROUP_PARAM_DIM]
    """

    def __init__(
        self,
        randomize: bool = True,
        env_params: Optional[Dict] = None,
        env_params_range: Optional[Dict] = None,
        seed: Optional[int] = None,
        structure_seed: Optional[int] = None,
    ):
        """
        Initialize the environment.

        Args:
            randomize: If True, sample parameters from ranges; else use defaults
            env_params: Base environment parameters
            env_params_range: Ranges for domain randomization
            seed: Random seed for reproducibility (creates instance-level RNGs)
            structure_seed: Seed for the instance structure (contact graph, group
                assignment, group parameters). Defaults to `seed`. The structure
                is drawn on the CPU, so it is identical on every device. Initial
                states and transitions still come from `seed`, so evaluation can
                hold the structure fixed and vary only the episode seed.
                With neither seed set, the legacy unseeded behaviour is kept.
        """
        super().__init__(aggr='add')

        # Import default parameters
        from params import (
            env_params as default_env_params,
            env_params_range as default_env_params_range,
            init_compartments as default_init_compartments,
            init_compartments_alpha,
            r0_range_filter,
            device,
            INDIVIDUAL_FEATURE_DIM,
            GROUP_PARAM_DIM,
        )

        self.device = device

        # Create instance-level random generators to avoid interference between environments
        self.np_rng = np.random.default_rng(seed)
        self.torch_generator = torch.Generator(device=device)
        if seed is not None:
            self.torch_generator.manual_seed(seed)
        else:
            # Use a random seed from numpy rng
            self.torch_generator.manual_seed(int(self.np_rng.integers(0, 2**31)))

        # Structure RNGs (CPU). None keeps the legacy unseeded structure.
        if structure_seed is None:
            structure_seed = seed
        self.structure_seed = structure_seed
        if structure_seed is not None:
            self.struct_rng = np.random.default_rng([int(structure_seed), 1])
            self.struct_torch_generator = torch.Generator(device="cpu")
            self.struct_torch_generator.manual_seed(int(self.struct_rng.integers(0, 2**31)))
        else:
            self.struct_rng = None
            self.struct_torch_generator = None
        self.env_params = env_params if env_params is not None else default_env_params.copy()
        self.env_params_range = env_params_range if env_params_range is not None else default_env_params_range.copy()
        self.randomize = randomize
        self.init_compartments_alpha = init_compartments_alpha
        self.r0_range_filter = r0_range_filter

        # Sample or use default parameters
        if randomize:
            self._sample_parameters()
        else:
            self._set_default_parameters()
            # Use init_compartments from env_params if provided, otherwise use default
            if "init_compartments" in self.env_params:
                self.init_compartments = self.env_params["init_compartments"].copy()
            else:
                self.init_compartments = default_init_compartments.copy()

        # Build the graph structure
        self._build_graph()

        # Initialize node states
        self._initialize_states(self.init_compartments)

        # Precompute derived quantities
        self._precompute()

    def _sample_parameters(self) -> None:
        """Sample parameters from ranges for domain randomization."""
        ranges = self.env_params_range
        params = self.env_params
        max_r0_attempts = 100  # Max rejection sampling attempts

        # Sample network size (fixed, not affected by R0)
        self.N = int(self.np_rng.integers(ranges["N"][0], ranges["N"][1] + 1))
        self.K = int(self.np_rng.integers(ranges["K"][0], ranges["K"][1] + 1))

        # Sample network type
        if isinstance(ranges["network_type"], list):
            self.network_type = self.np_rng.choice(ranges["network_type"])
        else:
            self.network_type = params["network_type"]

        # Sample R0-affecting parameters with optional filtering
        # R0 ≈ beta_mean * avg_deg / delta_mean
        for attempt in range(max_r0_attempts):
            self.avg_deg = self.np_rng.uniform(ranges["avg_deg"][0], ranges["avg_deg"][1])
            self.beta_mean = self.np_rng.uniform(ranges["beta_mean"][0], ranges["beta_mean"][1])
            self.delta_mean = self.np_rng.uniform(ranges["delta_mean"][0], ranges["delta_mean"][1])

            # Check R0 constraint if filtering is enabled
            if self.r0_range_filter is not None:
                r0 = self.beta_mean * self.avg_deg / self.delta_mean
                r0_min, r0_max = self.r0_range_filter
                if r0_min <= r0 <= r0_max:
                    break
            else:
                break

        # Store computed R0 for reference
        self.r0 = self.beta_mean * self.avg_deg / self.delta_mean

        # Sample remaining parameters (not affected by R0 filtering)
        self.beta_std = self.np_rng.uniform(ranges["beta_std"][0], ranges["beta_std"][1])
        self.delta_std = self.np_rng.uniform(ranges["delta_std"][0], ranges["delta_std"][1])
        self.gamma_beta_ratio = self.np_rng.uniform(ranges["gamma_beta_ratio"][0], ranges["gamma_beta_ratio"][1])
        self.d_mean = self.np_rng.uniform(ranges["d_mean"][0], ranges["d_mean"][1])
        self.d_std = self.np_rng.uniform(ranges["d_std"][0], ranges["d_std"][1])

        # Sample vaccination parameters
        self.e = self.np_rng.uniform(ranges["e"][0], ranges["e"][1])
        self.p_paid = self.np_rng.uniform(ranges["p_paid"][0], ranges["p_paid"][1])

        # Sample cost parameters
        self.C_illness = self.np_rng.uniform(ranges["C_illness"][0], ranges["C_illness"][1])
        self.C_free_vax = self.np_rng.uniform(ranges["C_free_vax"][0], ranges["C_free_vax"][1])

        self.dt = params.get("dt", 0.01)

        # Sample initial compartment distribution from Dirichlet
        # Alpha of [1,1,1] gives uniform distribution over simplex (maximum variation)
        compartment_probs = self.np_rng.dirichlet(self.init_compartments_alpha)
        self.init_compartments = {
            "S": compartment_probs[0],
            "I": compartment_probs[1],
            "V": compartment_probs[2],
        }

    def _set_default_parameters(self) -> None:
        """Set parameters from default values."""
        params = self.env_params

        self.N = params["N"]
        self.K = params["K"]
        self.network_type = params["network_type"]
        self.avg_deg = params["avg_deg"]

        # Population-level parameters
        self.beta_mean = params["beta_mean"]
        self.beta_std = params.get("beta_std", 0.1)
        self.delta_mean = params["delta_mean"]
        self.delta_std = params.get("delta_std", 0.03)
        self.gamma_beta_ratio = params["gamma_beta_ratio"]
        self.d_mean = params["d_mean"]
        self.d_std = params.get("d_std", 0.3)

        # Vaccination parameters
        self.e = params["e"]
        self.p_paid = params["p_paid"]

        # Cost parameters
        self.C_illness = params["C_illness"]
        self.C_free_vax = params["C_free_vax"]

        self.dt = params.get("dt", 0.01)

    def _build_graph(self) -> None:
        """
        Build the graph structure.

        Creates a Data object with:
        - Node features: [S, I, V, beta, delta, gamma, d] for each individual
        - Edge index: contact network edges

        Group parameters stored separately in self.group_params [K, GROUP_PARAM_DIM]
        Group membership stored in self.group_assignment [N]
        """
        from params import INDIVIDUAL_FEATURE_DIM, GROUP_PARAM_DIM
        from params import GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D, GROUP_PARAM_FREE
        from params import FEAT_BETA, FEAT_DELTA, FEAT_GAMMA, FEAT_D

        # Generate contact network among individuals
        seeded = self.struct_rng is not None
        nx_seed = int(self.struct_rng.integers(0, 2**31)) if seeded else None
        if self.network_type == "renyi":
            p = self.avg_deg / (self.N - 1)
            if seeded:
                # Sparse G(n, p) generator: same distribution, O(n + m) instead of O(n^2)
                G = nx.fast_gnp_random_graph(self.N, p, seed=nx_seed)
            else:
                G = nx.erdos_renyi_graph(self.N, p)
        elif self.network_type == "expo":
            # Exponential degree distribution
            degree_rng = self.struct_rng if seeded else self.np_rng
            degrees = degree_rng.exponential(self.avg_deg, self.N).astype(int)
            degrees = np.clip(degrees, 1, self.N - 1)
            # Ensure sum is even for configuration model
            if degrees.sum() % 2 == 1:
                degrees[0] += 1
            G = nx.configuration_model(degrees.tolist(), seed=nx_seed)
            G = nx.Graph(G)  # Remove multi-edges
            G.remove_edges_from(nx.selfloop_edges(G))
        elif self.network_type == "barabasi":
            m = max(1, int(self.avg_deg / 2))
            G = nx.barabasi_albert_graph(self.N, m, seed=nx_seed)
        else:
            raise ValueError(f"Unknown network type: {self.network_type}")

        # Convert to edge_index
        edge_list = list(G.edges())
        if len(edge_list) > 0:
            edge_index = torch.tensor(edge_list, dtype=torch.long, device=self.device).t()
            # Make undirected (add reverse edges)
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=self.device)

        # Assign individuals to groups (random partition)
        # Each individual belongs to exactly one group
        if seeded:
            g = self.struct_torch_generator
            self.group_assignment = torch.randint(0, self.K, (self.N,), generator=g).to(self.device)
        else:
            self.group_assignment = torch.randint(0, self.K, (self.N,), device=self.device, generator=self.torch_generator)

        def _group_normal(mean, std):
            if seeded:
                return torch.normal(float(mean), float(std), size=(self.K,), generator=g).to(self.device)
            return torch.normal(mean, std, size=(self.K,), device=self.device)

        # Sample GROUP-LEVEL parameters
        # Each group k has: beta_k, delta_k, gamma_k, d_k
        beta_k = torch.clamp(_group_normal(self.beta_mean, self.beta_std), min=0.01)
        delta_k = torch.clamp(_group_normal(self.delta_mean, self.delta_std), min=0.01)
        # gamma_k = ratio * beta_k to ensure gamma < beta
        gamma_k = self.gamma_beta_ratio * beta_k
        d_k = torch.clamp(_group_normal(self.d_mean, self.d_std), min=0.01)

        # Group parameters tensor: [K, GROUP_PARAM_DIM]
        # [beta_k, delta_k, gamma_k, d_k, free_vax_status]
        self.group_params = torch.zeros(self.K, GROUP_PARAM_DIM, device=self.device)
        self.group_params[:, GROUP_PARAM_BETA] = beta_k
        self.group_params[:, GROUP_PARAM_DELTA] = delta_k
        self.group_params[:, GROUP_PARAM_GAMMA] = gamma_k
        self.group_params[:, GROUP_PARAM_D] = d_k
        self.group_params[:, GROUP_PARAM_FREE] = 0.0  # Initialize with no free vaccination

        # Create Data object (homogeneous graph)
        self.data = Data()

        # Individual nodes: [S, I, V, beta, delta, gamma, d]
        # Epidemic parameters are copied from group to each individual
        node_features = torch.zeros(self.N, INDIVIDUAL_FEATURE_DIM, device=self.device)
        node_features[:, FEAT_BETA] = beta_k[self.group_assignment]
        node_features[:, FEAT_DELTA] = delta_k[self.group_assignment]
        node_features[:, FEAT_GAMMA] = gamma_k[self.group_assignment]
        node_features[:, FEAT_D] = d_k[self.group_assignment]

        self.data.x = node_features
        self.data.edge_index = edge_index

        # Compute group sizes for reference
        self.group_sizes = torch.zeros(self.K, device=self.device)
        for k in range(self.K):
            self.group_sizes[k] = (self.group_assignment == k).sum().float()

    def _initialize_states(self, init_compartments: Dict[str, float]) -> None:
        """
        Initialize node states according to compartment distribution.

        Args:
            init_compartments: Dict mapping compartment name to initial fraction
        """
        from params import compartments, NUM_COMPARTMENTS

        # Get compartment probabilities
        compartment_names = list(init_compartments.keys())
        probs = [init_compartments[name] for name in compartment_names]

        # Sample initial states
        initial_states = self.np_rng.choice(
            len(compartment_names),
            size=self.N,
            p=probs
        )

        # Set individual features (one-hot compartment encoding), vectorized
        state_idx = torch.as_tensor(initial_states, dtype=torch.long, device=self.device)
        self.data.x[:, :NUM_COMPARTMENTS] = 0
        self.data.x[torch.arange(self.N, device=self.device), state_idx] = 1

    def _get_group_state_counts(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get state counts per group.

        Returns:
            Tuple of (S_counts, I_counts, V_counts) each of shape [K]
        """
        S_counts = torch.zeros(self.K, device=self.device)
        I_counts = torch.zeros(self.K, device=self.device)
        V_counts = torch.zeros(self.K, device=self.device)

        states = self.data.x[:, :NUM_COMPARTMENTS]
        for k in range(self.K):
            mask = (self.group_assignment == k)
            if mask.sum() > 0:
                S_counts[k] = states[mask, COMPARTMENT_S].sum()
                I_counts[k] = states[mask, COMPARTMENT_I].sum()
                V_counts[k] = states[mask, COMPARTMENT_V].sum()

        return S_counts, I_counts, V_counts

    def _precompute(self) -> None:
        """Precompute derived quantities for efficiency."""
        from params import GROUP_PARAM_FREE
        self._update_effective_prices()

    def _update_effective_prices(self) -> None:
        """
        Update effective vaccination prices based on group free_vax status.

        For each individual in group k:
        - If group k has free vaccination: p_k = 0
        - If group k has paid vaccination: p_k = p_paid
        """
        from params import GROUP_PARAM_FREE

        # Get free vaccination status for each group
        free_vax = self.group_params[:, GROUP_PARAM_FREE]  # [K]

        # Map to individuals
        group_idx = self.group_assignment  # [N]
        free_vax_individual = free_vax[group_idx]  # [N]

        # Effective price: 0 if free vaccination, p_paid otherwise
        self.effective_prices = self.p_paid * (1.0 - free_vax_individual)  # [N]

    def set_pricing_decision(self, free_vax_groups: torch.Tensor) -> None:
        """
        Set which groups receive free vaccination.

        Args:
            free_vax_groups: Binary tensor [K] where 1 = free vaccination, 0 = paid
        """
        from params import GROUP_PARAM_FREE
        self.group_params[:, GROUP_PARAM_FREE] = free_vax_groups.to(self.device)
        self._update_effective_prices()

    def step(
        self,
        num_dt: int = 1,
        verbose: bool = False,
        visualize: bool = False,
        fit_mean_field: bool = False,
        save_visualization: bool = False,
        return_details: bool = False,
    ) -> Tuple[torch.Tensor, float, Dict[str, Any]]:
        """
        Execute simulation steps.

        GPU-optimized: all computations stay on GPU, only syncs at the end.

        Args:
            num_dt: Number of time steps to simulate
            verbose: Print progress information
            visualize: Plot compartment fractions over time
            fit_mean_field: Overlay mean-field ODE approximation on plot
            save_visualization: Save plot to file
            return_details: Return detailed cost breakdown

        Returns:
            Tuple of (state_tensor, total_cost, details_dict)
        """
        from params import compartments_colors

        # If fitting mean-field, create a copy for ODE computation
        if fit_mean_field:
            import copy
            self_copy = copy.deepcopy(self)

        # GPU tensor accumulators (no .item() calls in loop)
        total_cost_gpu = torch.tensor(0.0, device=self.device)
        total_infections_gpu = torch.tensor(0, dtype=torch.long, device=self.device)
        total_recoveries_gpu = torch.tensor(0, dtype=torch.long, device=self.device)
        total_vaccinations_gpu = torch.tensor(0, dtype=torch.long, device=self.device)
        total_vax_free_gpu = torch.tensor(0, dtype=torch.long, device=self.device)
        total_vax_paid_gpu = torch.tensor(0, dtype=torch.long, device=self.device)
        total_breakthroughs_gpu = torch.tensor(0, dtype=torch.long, device=self.device)
        total_illness_cost_gpu = torch.tensor(0.0, device=self.device)
        total_free_vax_cost_gpu = torch.tensor(0.0, device=self.device)
        total_paid_vax_revenue_gpu = torch.tensor(0.0, device=self.device)

        # Track compartment history only if visualizing or verbose
        comp_history = []
        if visualize or verbose:
            states = self.data.x[:, :NUM_COMPARTMENTS]
            comp_distribution = states.mean(dim=0).cpu().detach().numpy()
            comp_history.append(comp_distribution)

            if verbose:
                print(f"{'Initial':<15} S={comp_distribution[0]:.3f}, "
                      f"I={comp_distribution[1]:.3f}, V={comp_distribution[2]:.3f}")

        for t in range(num_dt):
            # Compute transition probabilities
            trans_probs = self._compute_transition_probabilities()

            # Execute stochastic transitions (returns GPU tensors)
            transition_counts = self._execute_transitions(trans_probs)

            # Compute costs and revenue for this timestep (GPU tensors)
            step_illness_cost, step_free_vax_cost, step_paid_vax_revenue = self._compute_step_cost(transition_counts)
            total_cost_gpu += step_illness_cost + step_free_vax_cost - step_paid_vax_revenue

            # Accumulate on GPU (no sync)
            total_infections_gpu += transition_counts['S_to_I']
            total_recoveries_gpu += transition_counts['I_to_S']
            total_vaccinations_gpu += transition_counts['S_to_V']
            total_vax_free_gpu += transition_counts['S_to_V_free']
            total_vax_paid_gpu += transition_counts['S_to_V_paid']
            total_breakthroughs_gpu += transition_counts['V_to_I']
            total_illness_cost_gpu += step_illness_cost
            total_free_vax_cost_gpu += step_free_vax_cost
            total_paid_vax_revenue_gpu += step_paid_vax_revenue

            # Store compartment distribution only if needed
            if visualize or verbose:
                states = self.data.x[:, :NUM_COMPARTMENTS]
                comp_distribution = states.mean(dim=0).cpu().detach().numpy()
                comp_history.append(comp_distribution)

                if verbose and (t + 1) % 100 == 0:
                    print(f"{'dt=' + str(t + 1):<15} S={comp_distribution[0]:.3f}, "
                          f"I={comp_distribution[1]:.3f}, V={comp_distribution[2]:.3f}")

        # Single GPU->CPU sync at the end: stack all return scalars and transfer once
        states = self.data.x[:, :NUM_COMPARTMENTS]
        state_sums_gpu = states.sum(dim=0)  # [NUM_COMPARTMENTS]
        combined_gpu = torch.stack([
            total_cost_gpu,
            total_illness_cost_gpu,
            total_free_vax_cost_gpu,
            total_paid_vax_revenue_gpu,
            total_infections_gpu.float(),
            total_recoveries_gpu.float(),
            total_vaccinations_gpu.float(),
            total_vax_free_gpu.float(),
            total_vax_paid_gpu.float(),
            total_breakthroughs_gpu.float(),
            state_sums_gpu[COMPARTMENT_S],
            state_sums_gpu[COMPARTMENT_I],
            state_sums_gpu[COMPARTMENT_V],
        ])
        v = combined_gpu.tolist()
        total_cost = v[0]

        details = {
            'illness_cost': v[1],
            'free_vax_cost': v[2],
            'paid_vax_revenue': v[3],
            'new_infections': int(v[4]),
            'new_recoveries': int(v[5]),
            'new_vaccinations': int(v[6]),
            'new_vaccinations_free': int(v[7]),
            'new_vaccinations_paid': int(v[8]),
            'new_breakthroughs': int(v[9]),
            'current_susceptible': int(v[10]),
            'current_infected': int(v[11]),
            'current_vaccinated': int(v[12]),
        }

        if verbose:
            comp_distribution = states.mean(dim=0).cpu().detach().numpy()
            print(f"{'Final':<15} S={comp_distribution[0]:.3f}, "
                  f"I={comp_distribution[1]:.3f}, V={comp_distribution[2]:.3f}")

        # Visualization
        if visualize:
            fig, ax = plt.subplots(figsize=(10, 6))
            t_axis = [i * self.dt for i in range(num_dt + 1)]

            # Plot stochastic trajectories
            ax.plot(t_axis, [s[0] for s in comp_history], linewidth=2,
                   color=compartments_colors["S"], label="Susceptible (S)", alpha=0.7)
            ax.plot(t_axis, [s[1] for s in comp_history], linewidth=2,
                   color=compartments_colors["I"], label="Infected (I)", alpha=0.7)
            ax.plot(t_axis, [s[2] for s in comp_history], linewidth=2,
                   color=compartments_colors["V"], label="Vaccinated (V)", alpha=0.7)

            # Overlay mean-field approximation
            if fit_mean_field:
                S_mf, I_mf, V_mf, t_mf = self_copy.mean_field(num_dt=num_dt, visualize=False)
                ax.plot(t_mf, S_mf.mean(axis=1), linewidth=1.5, linestyle="--",
                       color="black", label="Mean-Field")
                ax.plot(t_mf, I_mf.mean(axis=1), linewidth=1.5, linestyle="--", color="black")
                ax.plot(t_mf, V_mf.mean(axis=1), linewidth=1.5, linestyle="--", color="black")

            ax.set_xlabel("Time", fontsize=12)
            ax.set_ylabel("Fraction of Population", fontsize=12)
            ax.set_title(f"SIV Dynamics (N={self.N}, K={self.K})")
            ax.grid(linestyle="--", linewidth=1, alpha=0.5)
            ax.legend(loc="upper right")
            ax.set_ylim(0, 1)
            plt.tight_layout()

            if save_visualization:
                import os
                os.makedirs("../outputs/figures", exist_ok=True)
                plt.savefig("../outputs/figures/siv_trajectory.pdf")
                print("Saved to ../outputs/figures/siv_trajectory.pdf")

            plt.show()

        if return_details:
            return self.data.x, total_cost, details
        return self.data.x, total_cost, {}

    def _compute_transition_probabilities(self) -> Dict[str, torch.Tensor]:
        """
        Compute transition probabilities for the Markov chain.

        For individual i in group k:
        - S -> I: P = 1 - exp(-beta_k * N_i^I * dt)
        - I -> S: P = 1 - exp(-delta_k * dt)
        - S -> V: P = 1 - exp(-e * exp(-d_k * p_k) * dt)
        - V -> I: P = 1 - exp(-gamma_k * N_i^I * dt)

        Returns:
            Dictionary mapping transition type to probability tensor [N]
        """
        from params import GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D

        node_x = self.data.x

        # Get current states
        S = node_x[:, COMPARTMENT_S]  # [N]
        I = node_x[:, COMPARTMENT_I]  # [N]
        V = node_x[:, COMPARTMENT_V]  # [N]

        # Get GROUP parameters for each individual
        group_idx = self.group_assignment  # [N]
        beta_i = self.group_params[group_idx, GROUP_PARAM_BETA]   # [N] - beta for each individual's group
        delta_i = self.group_params[group_idx, GROUP_PARAM_DELTA] # [N]
        gamma_i = self.group_params[group_idx, GROUP_PARAM_GAMMA] # [N]
        d_i = self.group_params[group_idx, GROUP_PARAM_D]         # [N]

        # Get edge indices for contact network
        edge_index = self.data.edge_index

        # Count infected neighbors for each node
        N_i_I = self._count_infected_neighbors(I, edge_index)

        # Effective vaccination rate based on price
        # rate = e * exp(-d_k * p_k) where p_k is effective price for individual's group
        vax_rate = self.e * torch.exp(-d_i * self.effective_prices)

        # Compute transition probabilities
        # P(S -> I) = 1 - exp(-beta_k * N_i^I * dt), only for susceptible nodes
        rate_S_to_I = beta_i * N_i_I
        p_S_to_I = S * (1 - torch.exp(-rate_S_to_I * self.dt))

        # P(I -> S) = 1 - exp(-delta_k * dt), only for infected nodes
        rate_I_to_S = delta_i
        p_I_to_S = I * (1 - torch.exp(-rate_I_to_S * self.dt))

        # P(S -> V) = 1 - exp(-vax_rate * dt), only for susceptible nodes
        p_S_to_V = S * (1 - torch.exp(-vax_rate * self.dt))

        # P(V -> I) = 1 - exp(-gamma_k * N_i^I * dt), only for vaccinated nodes
        rate_V_to_I = gamma_i * N_i_I
        p_V_to_I = V * (1 - torch.exp(-rate_V_to_I * self.dt))

        return {
            'S_to_I': p_S_to_I,
            'I_to_S': p_I_to_S,
            'S_to_V': p_S_to_V,
            'V_to_I': p_V_to_I,
        }

    def _count_infected_neighbors(
        self,
        infected: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Count infected neighbors for each node using message passing.

        Args:
            infected: Binary tensor [N] indicating infected nodes
            edge_index: Edge indices [2, E]

        Returns:
            Tensor [N] with count of infected neighbors
        """
        if edge_index.size(1) == 0:
            return torch.zeros(self.N, device=self.device)

        src, dst = edge_index
        # Each edge sends the infection status of the source
        messages = infected[src]

        # Aggregate at destination nodes
        counts = torch.zeros(self.N, device=self.device)
        counts.scatter_add_(0, dst, messages)

        return counts

    def _execute_transitions(self, trans_probs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Execute stochastic transitions based on computed probabilities.

        Args:
            trans_probs: Dictionary of transition probabilities

        Returns:
            Dictionary with counts of each transition type (as GPU tensors, no sync)
        """
        from params import GROUP_PARAM_FREE

        node_x = self.data.x

        # Current states
        S = node_x[:, COMPARTMENT_S]
        I = node_x[:, COMPARTMENT_I]
        V = node_x[:, COMPARTMENT_V]

        # Generate random numbers for each transition
        rand_S_to_I = torch.rand(self.N, device=self.device, generator=self.torch_generator)
        rand_I_to_S = torch.rand(self.N, device=self.device, generator=self.torch_generator)
        rand_S_to_V = torch.rand(self.N, device=self.device, generator=self.torch_generator)
        rand_V_to_I = torch.rand(self.N, device=self.device, generator=self.torch_generator)

        # Determine which nodes transition
        is_S = S > 0.5
        is_I = I > 0.5
        is_V = V > 0.5

        # S -> I: susceptible nodes that get infected
        will_infect = is_S & (rand_S_to_I < trans_probs['S_to_I'])

        # S -> V: susceptible nodes that get vaccinated (and didn't get infected)
        will_vaccinate = is_S & (~will_infect) & (rand_S_to_V < trans_probs['S_to_V'])

        # I -> S: infected nodes that recover
        will_recover = is_I & (rand_I_to_S < trans_probs['I_to_S'])

        # V -> I: vaccinated nodes with breakthrough infection
        will_breakthrough = is_V & (rand_V_to_I < trans_probs['V_to_I'])

        # Count vaccinations in free vs paid groups
        free_vax_status = self.group_params[:, GROUP_PARAM_FREE]  # [K]
        is_free_group = free_vax_status[self.group_assignment] > 0.5  # [N]

        # Count transitions (stay on GPU - no .item() calls)
        transition_counts = {
            'S_to_I': will_infect.sum(),
            'S_to_V': will_vaccinate.sum(),
            'I_to_S': will_recover.sum(),
            'V_to_I': will_breakthrough.sum(),
            'S_to_V_free': (will_vaccinate & is_free_group).sum(),
            'S_to_V_paid': (will_vaccinate & ~is_free_group).sum(),
        }

        # Apply S -> I transitions
        node_x[will_infect, COMPARTMENT_S] = 0
        node_x[will_infect, COMPARTMENT_I] = 1

        # Apply S -> V transitions
        node_x[will_vaccinate, COMPARTMENT_S] = 0
        node_x[will_vaccinate, COMPARTMENT_V] = 1

        # Apply I -> S transitions
        node_x[will_recover, COMPARTMENT_I] = 0
        node_x[will_recover, COMPARTMENT_S] = 1

        # Apply V -> I transitions (breakthrough)
        node_x[will_breakthrough, COMPARTMENT_V] = 0
        node_x[will_breakthrough, COMPARTMENT_I] = 1

        return transition_counts

    def _compute_step_cost(self, transition_counts: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute costs and revenue for a single timestep.

        Components:
        - Illness cost: C_illness * (number of new infections)
        - Free vaccination cost: C_free_vax * (number of vaccinations in free-vax groups)
        - Paid vaccination revenue: p_paid * (number of vaccinations in paid groups)

        Total cost = illness_cost + free_vax_cost - paid_vax_revenue

        Args:
            transition_counts: Dictionary with transition counts (GPU tensors)

        Returns:
            Tuple of (illness_cost, free_vax_cost, paid_vax_revenue) as GPU tensors
        """
        # Illness cost: based on new infections (S->I and V->I)
        new_infections = transition_counts['S_to_I'] + transition_counts['V_to_I']
        illness_cost = self.C_illness * new_infections

        # Free vaccination cost: based on actual vaccinations in free-vax groups
        free_vaccinations = transition_counts['S_to_V_free']
        free_vax_cost = self.C_free_vax * free_vaccinations

        # Revenue from paid vaccinations
        paid_vaccinations = transition_counts['S_to_V_paid']
        paid_vax_revenue = self.p_paid * paid_vaccinations

        return illness_cost, free_vax_cost, paid_vax_revenue

    def get_group_params(self) -> Dict[str, torch.Tensor]:
        """Get the parameters for each group."""
        from params import GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D, GROUP_PARAM_FREE
        return {
            'beta': self.group_params[:, GROUP_PARAM_BETA].clone(),
            'delta': self.group_params[:, GROUP_PARAM_DELTA].clone(),
            'gamma': self.group_params[:, GROUP_PARAM_GAMMA].clone(),
            'd': self.group_params[:, GROUP_PARAM_D].clone(),
            'free_vax': self.group_params[:, GROUP_PARAM_FREE].clone(),
        }

    def get_state_dict(self) -> Dict[str, Any]:
        """Get lightweight state dictionary for checkpointing."""
        return {
            'node_x': self.data.x.clone(),
            'edge_index': self.data.edge_index.clone(),
            'group_params': self.group_params.clone(),
            'group_assignment': self.group_assignment.clone(),
            'group_sizes': self.group_sizes.clone(),
            'effective_prices': self.effective_prices.clone(),
        }

    def set_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore state from dictionary."""
        self.data.x = state_dict['node_x'].to(self.device)
        self.data.edge_index = state_dict['edge_index'].to(self.device)
        self.group_params = state_dict['group_params'].to(self.device)
        self.group_assignment = state_dict['group_assignment'].to(self.device)
        self.group_sizes = state_dict['group_sizes'].to(self.device)
        self.effective_prices = state_dict['effective_prices'].to(self.device)
        self._precompute()

    def save(self, filepath: str) -> None:
        """Save complete environment to file."""
        save_dict = {
            'version': ENVIRONMENT_SAVE_VERSION,
            'N': self.N,
            'K': self.K,
            'network_type': self.network_type,
            'avg_deg': self.avg_deg,
            'dt': self.dt,
            'beta_mean': self.beta_mean,
            'beta_std': self.beta_std,
            'delta_mean': self.delta_mean,
            'delta_std': self.delta_std,
            'gamma_beta_ratio': self.gamma_beta_ratio,
            'd_mean': self.d_mean,
            'd_std': self.d_std,
            'e': self.e,
            'p_paid': self.p_paid,
            'C_illness': self.C_illness,
            'C_free_vax': self.C_free_vax,
            'data': self.data.to('cpu'),
            'group_params': self.group_params.cpu(),
            'group_assignment': self.group_assignment.cpu(),
            'group_sizes': self.group_sizes.cpu(),
            'effective_prices': self.effective_prices.cpu(),
        }
        torch.save(save_dict, filepath)

    @classmethod
    def load(cls, filepath: str, device: Optional[torch.device] = None) -> 'VaccineAllocationEnvironment':
        """Load environment from file."""
        if device is None:
            from params import device
        save_dict = torch.load(filepath, map_location=device)

        # Create instance without initialization
        env = cls.__new__(cls)
        MessagePassing.__init__(env, aggr='add')

        env.device = device
        env.N = save_dict['N']
        env.K = save_dict['K']
        env.network_type = save_dict['network_type']
        env.avg_deg = save_dict['avg_deg']
        env.dt = save_dict['dt']
        env.beta_mean = save_dict['beta_mean']
        env.beta_std = save_dict['beta_std']
        env.delta_mean = save_dict['delta_mean']
        env.delta_std = save_dict['delta_std']
        env.gamma_beta_ratio = save_dict['gamma_beta_ratio']
        env.d_mean = save_dict['d_mean']
        env.d_std = save_dict['d_std']
        env.e = save_dict['e']
        env.p_paid = save_dict['p_paid']
        env.C_illness = save_dict['C_illness']
        env.C_free_vax = save_dict['C_free_vax']
        env.data = save_dict['data'].to(device)
        env.group_params = save_dict['group_params'].to(device)
        env.group_assignment = save_dict['group_assignment'].to(device)
        env.group_sizes = save_dict['group_sizes'].to(device)
        env.effective_prices = save_dict['effective_prices'].to(device)
        env.randomize = False

        env._precompute()
        return env

    def visualize_network(self, legend: bool = True, save: bool = False) -> None:
        """Visualize the network state with compartment colors and group info."""
        from params import compartments_colors, GROUP_PARAM_FREE

        fig, ax = plt.subplots(figsize=(12, 10))

        # Get states
        node_x = self.data.x
        states = node_x[:, :NUM_COMPARTMENTS].cpu().numpy()

        # Use spring layout for positioning
        G = nx.Graph()
        G.add_nodes_from(range(self.N))
        edge_index = self.data.edge_index.cpu().numpy()
        edges = [(edge_index[0, i], edge_index[1, i]) for i in range(edge_index.shape[1]) if edge_index[0, i] < edge_index[1, i]]
        G.add_edges_from(edges)
        pos_dict = nx.spring_layout(G, seed=42)
        pos = np.array([pos_dict[i] for i in range(self.N)])

        # Color nodes by state
        colors = []
        for i in range(self.N):
            if states[i, COMPARTMENT_S] > 0.5:
                colors.append(compartments_colors['S'])
            elif states[i, COMPARTMENT_I] > 0.5:
                colors.append(compartments_colors['I'])
            else:
                colors.append(compartments_colors['V'])

        # Plot edges
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i], edge_index[1, i]
            if src < dst:  # Plot each edge once
                ax.plot([pos[src, 0], pos[dst, 0]], [pos[src, 1], pos[dst, 1]],
                       'gray', alpha=0.1, linewidth=0.5)

        # Plot individual nodes
        ax.scatter(pos[:, 0], pos[:, 1], c=colors, s=50, alpha=0.7, zorder=2)

        # Compute and plot group centroids
        free_status = self.group_params[:, GROUP_PARAM_FREE].cpu().numpy()

        for k in range(self.K):
            mask = (self.group_assignment == k).cpu().numpy()
            if mask.sum() > 0:
                centroid = pos[mask].mean(axis=0)
                color = 'green' if free_status[k] > 0.5 else 'red'
                ax.scatter(centroid[0], centroid[1], c=color, s=300, marker='s',
                          alpha=0.8, edgecolors='black', linewidth=2, zorder=3)
                ax.annotate(f'G{k}', (centroid[0], centroid[1]),
                           fontsize=10, ha='center', va='center', color='white', fontweight='bold')

        if legend:
            legend_elements = [
                Patch(facecolor=compartments_colors['S'], label='Susceptible'),
                Patch(facecolor=compartments_colors['I'], label='Infected'),
                Patch(facecolor=compartments_colors['V'], label='Vaccinated'),
                Patch(facecolor='green', label='Free Vaccination Group'),
                Patch(facecolor='red', label='Paid Vaccination Group'),
            ]
            ax.legend(handles=legend_elements, loc='upper right')

        ax.set_aspect('equal')
        ax.set_title(f'Network State (N={self.N}, K={self.K})')

        if save:
            import os
            os.makedirs('../outputs/figures', exist_ok=True)
            plt.savefig('../outputs/figures/network_visualization.pdf', bbox_inches='tight')
            print('Saved to ../outputs/figures/network_visualization.pdf')
        else:
            plt.show()

        plt.close()

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics of current state."""
        from params import GROUP_PARAM_FREE

        node_x = self.data.x

        states = node_x[:, :NUM_COMPARTMENTS]
        n_S = states[:, COMPARTMENT_S].sum().item()
        n_I = states[:, COMPARTMENT_I].sum().item()
        n_V = states[:, COMPARTMENT_V].sum().item()

        free_groups = (self.group_params[:, GROUP_PARAM_FREE] > 0.5).sum().item()

        return {
            'N': self.N,
            'K': self.K,
            'n_susceptible': int(n_S),
            'n_infected': int(n_I),
            'n_vaccinated': int(n_V),
            'frac_susceptible': n_S / self.N,
            'frac_infected': n_I / self.N,
            'frac_vaccinated': n_V / self.N,
            'free_vaccination_groups': int(free_groups),
            'paid_vaccination_groups': self.K - int(free_groups),
        }

    def print_group_info(self) -> None:
        """Print detailed information about each group."""
        from params import GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D, GROUP_PARAM_FREE

        # Get state counts per group
        S_counts, I_counts, V_counts = self._get_group_state_counts()

        print(f"\nGroup Information (K={self.K} groups):")
        print("-" * 80)
        print(f"{'Group':>6} | {'Size':>6} | {'S':>4} | {'I':>4} | {'V':>4} | "
              f"{'beta':>6} | {'delta':>6} | {'gamma':>6} | {'d':>6} | {'Price':>8}")
        print("-" * 80)

        for k in range(self.K):
            size = int(self.group_sizes[k].item())
            n_S = int(S_counts[k].item())
            n_I = int(I_counts[k].item())
            n_V = int(V_counts[k].item())
            beta = self.group_params[k, GROUP_PARAM_BETA].item()
            delta = self.group_params[k, GROUP_PARAM_DELTA].item()
            gamma = self.group_params[k, GROUP_PARAM_GAMMA].item()
            d = self.group_params[k, GROUP_PARAM_D].item()
            free = self.group_params[k, GROUP_PARAM_FREE].item() > 0.5

            price_str = "FREE" if free else f"${self.p_paid:.2f}"

            print(f"{k:>6} | {size:>6} | {n_S:>4} | {n_I:>4} | {n_V:>4} | "
                  f"{beta:>6.3f} | {delta:>6.3f} | {gamma:>6.3f} | {d:>6.3f} | {price_str:>8}")

        print("-" * 80)

    def mean_field(
        self,
        num_dt: int,
        visualize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute mean-field ODE approximation for the SIV model.

        The mean-field equations for individual i in group k are:
            dS_i/dt = -beta_k * S_i * sum_j(A_ij * I_j) - nu_i * S_i + delta_k * I_i
            dI_i/dt = beta_k * S_i * sum_j(A_ij * I_j) + gamma_k * V_i * sum_j(A_ij * I_j) - delta_k * I_i
            dV_i/dt = nu_i * S_i - gamma_k * V_i * sum_j(A_ij * I_j)

        where nu_i = e * exp(-d_k * p_k) is the vaccination rate.

        Args:
            num_dt: Number of timesteps (used to compute total time)
            visualize: Whether to plot the mean-field trajectories

        Returns:
            Tuple of (S, I, V, t) where each is [num_timepoints, N] or [num_timepoints]
        """
        from params import compartments_colors, GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA, GROUP_PARAM_D
        from scipy.integrate import odeint

        def edge_index_to_adj_matrix(edge_index, num_nodes):
            """Convert edge_index to dense adjacency matrix."""
            adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
            src, dst = edge_index.cpu().numpy()
            for i, j in zip(src.tolist(), dst.tolist()):
                adj[i, j] = 1
            return adj

        def get_X0():
            """Get initial conditions from current state."""
            x = self.data.x[:, :NUM_COMPARTMENTS].cpu()
            S_mask = x[:, COMPARTMENT_S] == 1
            I_mask = x[:, COMPARTMENT_I] == 1
            V_mask = x[:, COMPARTMENT_V] == 1
            X0 = np.zeros(3 * self.N)
            X0[S_mask.nonzero(as_tuple=True)[0].numpy()] = 1  # S compartment
            X0[I_mask.nonzero(as_tuple=True)[0].numpy() + self.N] = 1  # I compartment
            X0[V_mask.nonzero(as_tuple=True)[0].numpy() + 2 * self.N] = 1  # V compartment
            return X0

        def deriv(X, t, adj_matrix, beta_vec, delta_vec, gamma_vec, nu_vec):
            """ODE system for mean-field approximation."""
            N = self.N

            # Split compartments: [S_0..S_{N-1}, I_0..I_{N-1}, V_0..V_{N-1}]
            S = X[0:N]
            I = X[N:2*N]
            V = X[2*N:3*N]

            # Infection pressure: sum_j A_ij * I_j for each node i
            sum_I_neighbors = adj_matrix @ I  # [N]

            # Vectorized derivatives
            # dS/dt = -beta * S * (infected neighbors) - nu * S + delta * I
            dS = -beta_vec * S * sum_I_neighbors - nu_vec * S + delta_vec * I

            # dI/dt = beta * S * (infected neighbors) + gamma * V * (infected neighbors) - delta * I
            dI = beta_vec * S * sum_I_neighbors + gamma_vec * V * sum_I_neighbors - delta_vec * I

            # dV/dt = nu * S - gamma * V * (infected neighbors)
            dV = nu_vec * S - gamma_vec * V * sum_I_neighbors

            return np.concatenate([dS, dI, dV])

        # Build adjacency matrix
        adj_matrix = edge_index_to_adj_matrix(self.data.edge_index, self.N)

        # Get per-individual parameters based on group assignment
        group_idx = self.group_assignment.cpu().numpy()
        beta_vec = self.group_params[self.group_assignment, GROUP_PARAM_BETA].cpu().numpy()
        delta_vec = self.group_params[self.group_assignment, GROUP_PARAM_DELTA].cpu().numpy()
        gamma_vec = self.group_params[self.group_assignment, GROUP_PARAM_GAMMA].cpu().numpy()
        d_vec = self.group_params[self.group_assignment, GROUP_PARAM_D].cpu().numpy()

        # Compute vaccination rates: nu_i = e * exp(-d_k * p_k)
        effective_prices = self.effective_prices.cpu().numpy()
        nu_vec = self.e * np.exp(-d_vec * effective_prices)

        # Initial conditions
        X0 = get_X0()

        # Time points
        t = np.linspace(0, num_dt * self.dt, 1000)

        # Solve ODE
        y = odeint(deriv, y0=X0, t=t, args=(adj_matrix, beta_vec, delta_vec, gamma_vec, nu_vec))

        # Extract compartments
        S = y[:, 0:self.N]
        I = y[:, self.N:2*self.N]
        V = y[:, 2*self.N:3*self.N]

        if visualize:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(t, S.mean(axis=1), linewidth=2, linestyle="--",
                   color=compartments_colors["S"], label="Susceptible (Mean-Field)")
            ax.plot(t, I.mean(axis=1), linewidth=2, linestyle="--",
                   color=compartments_colors["I"], label="Infected (Mean-Field)")
            ax.plot(t, V.mean(axis=1), linewidth=2, linestyle="--",
                   color=compartments_colors["V"], label="Vaccinated (Mean-Field)")
            ax.set_xlabel("Time", fontsize=12)
            ax.set_ylabel("Fraction of Population", fontsize=12)
            ax.set_title("Mean-Field Approximation")
            ax.grid(linestyle="--", linewidth=1, alpha=0.5)
            ax.legend(loc="upper right")
            ax.set_ylim(0, 1)
            plt.tight_layout()
            plt.show()

        return S, I, V, t
