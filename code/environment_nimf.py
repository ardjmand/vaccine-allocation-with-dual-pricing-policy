"""
Deterministic NIMF (N-intertwined mean-field) surrogate environment.

Used as a training-only surrogate to denoise the PPO/TD3 reward signal.
Evaluation still uses the stochastic VaccineAllocationEnvironment.

Dynamics implemented (paper's eq_SIV_complete, per-node Euler discretization):
    q_i = P(S),  k_i = P(I),  b_i = P(V),  with q_i + k_i + b_i = 1
    Lambda_i = sum_j A_ij * k_j

    k_dot_i = q_i * beta_i * Lambda_i + b_i * gamma_i * Lambda_i - delta_i * k_i
    q_dot_i = delta_i * k_i - q_i * beta_i * Lambda_i - E_i * q_i
    b_dot_i = E_i * q_i - b_i * gamma_i * Lambda_i

Expected per-dt flows used for cost accumulation:
    new infections    = (q*beta*Lambda + b*gamma*Lambda) * dt   (summed over nodes)
    new vaccinations  = E * q * dt                              (split by free/paid mask)
"""

from params import *
from environment import VaccineAllocationEnvironment


class NIMFVaccineAllocationEnvironment(VaccineAllocationEnvironment):
    """
    Deterministic mean-field variant of VaccineAllocationEnvironment.

    Inherits graph construction, parameter sampling, initial conditions, and
    set_pricing_decision from the stochastic env. Only step() is overridden:
    instead of Bernoulli transitions, we Euler-integrate the paper's
    N-intertwined ODE system at the node level.
    """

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
        Run num_dt deterministic NIMF steps. Same return contract as the
        stochastic env so the gym wrapper is agnostic to which is underneath.
        """
        from params import (
            GROUP_PARAM_BETA, GROUP_PARAM_DELTA, GROUP_PARAM_GAMMA,
            GROUP_PARAM_D, GROUP_PARAM_FREE,
        )

        group_idx = self.group_assignment
        beta_i = self.group_params[group_idx, GROUP_PARAM_BETA]
        delta_i = self.group_params[group_idx, GROUP_PARAM_DELTA]
        gamma_i = self.group_params[group_idx, GROUP_PARAM_GAMMA]
        d_i = self.group_params[group_idx, GROUP_PARAM_D]

        # E_i = eta * exp(-d_i * p_i), where p_i in {0, p_paid} from action
        E_i = self.e * torch.exp(-d_i * self.effective_prices)

        # Per-node free-vax mask (1.0 for free groups, 0.0 for paid)
        is_free_i = self.group_params[group_idx, GROUP_PARAM_FREE]

        edge_index = self.data.edge_index
        src, dst = edge_index[0], edge_index[1]

        dt = self.dt

        total_illness_cost_gpu = torch.tensor(0.0, device=self.device)
        total_free_vax_cost_gpu = torch.tensor(0.0, device=self.device)
        total_paid_vax_revenue_gpu = torch.tensor(0.0, device=self.device)
        total_infections_gpu = torch.tensor(0.0, device=self.device)
        total_recoveries_gpu = torch.tensor(0.0, device=self.device)
        total_vax_free_gpu = torch.tensor(0.0, device=self.device)
        total_vax_paid_gpu = torch.tensor(0.0, device=self.device)
        total_breakthroughs_gpu = torch.tensor(0.0, device=self.device)

        for _ in range(num_dt):
            node_x = self.data.x
            q = node_x[:, COMPARTMENT_S]
            k = node_x[:, COMPARTMENT_I]
            b = node_x[:, COMPARTMENT_V]

            # Lambda_i = sum_j A_ij * k_j  (one sparse matvec via scatter_add)
            Lambda = torch.zeros(self.N, device=self.device)
            Lambda.scatter_add_(0, dst, k[src])

            # Flow rates (per-node), in units of probability mass per unit time
            flow_S_to_I = q * beta_i * Lambda       # new infection (susceptible)
            flow_V_to_I = b * gamma_i * Lambda      # breakthrough infection
            flow_I_to_S = delta_i * k               # recovery
            flow_S_to_V = E_i * q                   # vaccination

            # Per-node Euler update on the simplex (eq_SIV_complete)
            q_new = q + dt * (flow_I_to_S - flow_S_to_I - flow_S_to_V)
            k_new = k + dt * (flow_S_to_I + flow_V_to_I - flow_I_to_S)
            b_new = b + dt * (flow_S_to_V - flow_V_to_I)

            node_x[:, COMPARTMENT_S] = q_new
            node_x[:, COMPARTMENT_I] = k_new
            node_x[:, COMPARTMENT_V] = b_new

            # Expected counts over this dt (probability flow * dt, summed over nodes)
            new_infections_dt = (flow_S_to_I + flow_V_to_I).sum() * dt
            new_breakthroughs_dt = flow_V_to_I.sum() * dt
            new_recoveries_dt = flow_I_to_S.sum() * dt
            new_vax_dt = flow_S_to_V * dt  # per-node, for free/paid split
            new_vax_free_dt = (new_vax_dt * is_free_i).sum()
            new_vax_paid_dt = (new_vax_dt * (1.0 - is_free_i)).sum()

            total_infections_gpu = total_infections_gpu + new_infections_dt
            total_breakthroughs_gpu = total_breakthroughs_gpu + new_breakthroughs_dt
            total_recoveries_gpu = total_recoveries_gpu + new_recoveries_dt
            total_vax_free_gpu = total_vax_free_gpu + new_vax_free_dt
            total_vax_paid_gpu = total_vax_paid_gpu + new_vax_paid_dt

            total_illness_cost_gpu = total_illness_cost_gpu + self.C_illness * new_infections_dt
            total_free_vax_cost_gpu = total_free_vax_cost_gpu + self.C_free_vax * new_vax_free_dt
            total_paid_vax_revenue_gpu = total_paid_vax_revenue_gpu + self.p_paid * new_vax_paid_dt

        total_cost_gpu = (
            total_illness_cost_gpu + total_free_vax_cost_gpu - total_paid_vax_revenue_gpu
        )
        total_vaccinations_gpu = total_vax_free_gpu + total_vax_paid_gpu

        # Single GPU->CPU sync at the end
        states = self.data.x[:, :NUM_COMPARTMENTS]
        state_sums_gpu = states.sum(dim=0)
        combined_gpu = torch.stack([
            total_cost_gpu,
            total_illness_cost_gpu,
            total_free_vax_cost_gpu,
            total_paid_vax_revenue_gpu,
            total_infections_gpu,
            total_recoveries_gpu,
            total_vaccinations_gpu,
            total_vax_free_gpu,
            total_vax_paid_gpu,
            total_breakthroughs_gpu,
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
            'new_infections': int(round(v[4])),
            'new_recoveries': int(round(v[5])),
            'new_vaccinations': int(round(v[6])),
            'new_vaccinations_free': int(round(v[7])),
            'new_vaccinations_paid': int(round(v[8])),
            'new_breakthroughs': int(round(v[9])),
            'current_susceptible': int(round(v[10])),
            'current_infected': int(round(v[11])),
            'current_vaccinated': int(round(v[12])),
        }

        if return_details:
            return self.data.x, total_cost, details
        return self.data.x, total_cost, {}
