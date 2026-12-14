"""
Calibration of model parameters for the US seasonal flu 2022-23 case study.

Converts the published point estimates in data_sources.py into the model's
internal parameter conventions:

  * Monetary scaling.  Real-world flu costs span ~$35-$260, which is 10-30x
    outside the training distribution (C_illness in [5,20], C_free_vax in
    [0.5,3], p_paid in [1,4]).  We normalize by $20 = 1 monetary unit so
    relative magnitudes are preserved while values land inside the training
    envelope.  The cost ranking across policies is invariant under this
    rescaling because every component scales by the same factor.

  * Time scaling.  Time unit = 1 day.  This puts delta close to the upper
    edge of the training range (1/4-day infectious period -> delta = 0.25).

  * Transmission rate calibration.  We pick beta per group so the network
    spectral quantity rho(beta' A delta'^-1) matches the target R0 = 1.30
    for seasonal flu (Biggerstaff et al. 2014).  An age-susceptibility
    multiplier (children > adults > elderly) is layered on top.

  * Demand calibration.  d_g is derived from per-group willingness-to-pay
    by d_g = 1 / (WTP_g in monetary units), which is the natural exponential
    decay rate of vaccine demand at the mean WTP.

  * Vaccination intensity eta.  Two settings are supported:
      'training_compatible' - eta = 0.5 (mid-training-range); produces fast
                              uptake comparable to the synthetic distribution
                              the policies were trained on.
      'empirical'           - eta ~ 0.03/day; reproduces the slow uptake
                              actually observed for flu; OOD for the trained
                              policies and used as a stress test.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np

from . import data_sources as ds


MONETARY_UNIT_DOLLARS = 20.0   # 1 monetary unit = $20

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def normalize_dollars(amount_dollars: float) -> float:
    """Convert a dollar amount into model monetary units."""
    return amount_dollars / MONETARY_UNIT_DOLLARS


def age_susceptibility_ratio() -> np.ndarray:
    """
    Per-contact susceptibility multiplier by age group, normalized so the
    population-weighted mean equals 1.

    Source: Worby CJ, Chaves SS, Wallinga J, Lipsitch M, Finelli L, Goldstein
    E. On the relative role of different age groups in influenza epidemics.
    Epidemics 13: 10-16 (2015). Children are ~1.5-2x more susceptible per
    contact than adults; elderly are ~0.7-0.9x.

    The factors were set by hand: the source check of 2026-12-04 did not
    find them in Worby et al. (2015), so that paper is not their source.
    """
    raw = np.array([1.6, 1.5, 1.0, 0.85, 0.75], dtype=np.float64)
    weights = ds.age_group_fractions()
    return raw / (raw * weights).sum()


def calibrate_beta_per_group(
    target_R0: float = None,
    avg_contacts_per_day: float = 13.0,
) -> np.ndarray:
    """
    Per-group transmission rate beta_g calibrated to hit target R0.

    Uses R0 ~ <beta_g * delta_g^-1> * avg_contacts, applied with per-group
    susceptibility ratios.

    Args:
        target_R0: Target basic reproduction number (default: 1.30 per
                   Biggerstaff et al. 2014)
        avg_contacts_per_day: Mean per-person daily contacts (default: 13,
                              consistent with the row sums of the Prem 2021
                              5x5 collapse and POLYMOD-style measurements).

    Returns:
        beta array of shape (K,) in per-contact per-day units.
    """
    if target_R0 is None:
        target_R0 = ds.basic_R0_target()
    delta = ds.recovery_rates_per_day()
    weights = ds.age_group_fractions()
    susc = age_susceptibility_ratio()
    # Average delta^-1 weighted by population: mean infectious period in days
    mean_inv_delta = float((weights / delta).sum() / weights.sum())
    # Solve: R0 = beta_base * mean_inv_delta * avg_contacts (with susc applied)
    beta_base = target_R0 / (mean_inv_delta * avg_contacts_per_day)
    beta = beta_base * susc
    return beta


def calibrate_gamma_per_group(beta: np.ndarray) -> np.ndarray:
    """
    Per-group breakthrough rate gamma_g = (1 - VE_g) * beta_g.

    Vaccinated individuals retain their underlying contact pattern but
    transmission per contact is reduced by the vaccine efficacy.
    """
    VE = ds.vaccine_efficacy()
    return (1.0 - VE) * beta


def calibrate_d_per_group() -> np.ndarray:
    """
    Per-group price sensitivity d_g, derived from WTP.

    The model's demand is E_g(p) = eta * exp(-d_g * p).  If WTP follows
    Exponential(d), the mean WTP equals 1/d.  Hence d_g = 1 / WTP_g (in
    monetary units).  Groups with high WTP (e.g. seniors) have low d
    (price-insensitive); groups with low WTP have high d (price-sensitive).
    """
    WTP_dollars = ds.willingness_to_pay_dollars()
    WTP_units = WTP_dollars / MONETARY_UNIT_DOLLARS
    d = 1.0 / WTP_units
    return d


def calibrate_eta(mode: str = "training_compatible") -> float:
    """
    Baseline vaccination intensity eta (per day, at p=0).

    Two modes:
      'training_compatible' - 0.5; falls in mid-training-range (training
                              eta in [0.2, 1.0]).  At free price this gives
                              near-saturation uptake within the 50-day
                              horizon, matching the speed assumption baked
                              into the training distribution.
      'empirical'           - 0.05; reproduces the slow uptake actually
                              observed for flu (CDC FluVaxView end-of-
                              season ~50% paid-channel coverage in 50 days).
                              Below the training range of [0.2, 1.0], so
                              trained policies operate OOD.

    Returns the chosen eta value as a float.
    """
    if mode == "training_compatible":
        return 0.5
    elif mode == "empirical":
        return 0.05
    else:
        raise ValueError(f"Unknown eta mode: {mode!r}")


def calibrate_costs(
    cost_ratio_multiplier: float = 1.0,
    include_mortality: bool = False,
    vsly_dollars: Optional[float] = None,
) -> Dict[str, float]:
    """
    Cost coefficients in normalized monetary units.

    cost_ratio_multiplier allows sensitivity sweeps on the relative weight
    of illness vs. free-vaccination cost; 1.0 is the central calibration.

    include_mortality: if True, use the population-weighted
    mortality-augmented illness cost (~$5,938/case at default VSLY of
    $200k) instead of the base direct medical cost ($260/case).
    """
    if include_mortality:
        C_illness_dollars = (
            ds.illness_cost_per_case_dollars_mortality_augmented(
                vsly_dollars=vsly_dollars
            ) * cost_ratio_multiplier
        )
    else:
        C_illness_dollars = ds.illness_cost_per_case_dollars() * cost_ratio_multiplier
    C_free_dollars = ds.free_vaccine_cost_per_dose_dollars()
    p_paid_dollars = ds.retail_paid_price_dollars()

    return {
        "C_illness": normalize_dollars(C_illness_dollars),     # base ~13, mortality ~297
        "C_free_vax": normalize_dollars(C_free_dollars),       # ~1.75
        "p_paid": normalize_dollars(p_paid_dollars),           # ~2.25
    }


def calibrate_initial_compartments(
    initial_infected_fraction: float = 0.005,
) -> Dict[str, float]:
    """
    Initial population-level fractions in S/I/V.

    Uses CDC FluVaxView early-season cumulative coverage for V (averaged
    across age groups, weighted by population) and a low-but-nonzero
    initial infected fraction reflecting week-40 ILI activity.

    Note: per-group initial V differs by age but the framework currently
    accepts only global initial fractions; the per-group V is approximated
    by uniform sampling and the bias toward seniors will be small at the
    start of the decision horizon.
    """
    V_per_group = ds.initial_vaccinated_fraction_at_week_40()
    weights = ds.age_group_fractions()
    V_init = float((V_per_group * weights).sum())
    I_init = initial_infected_fraction
    S_init = 1.0 - V_init - I_init
    return {"S": S_init, "I": I_init, "V": V_init}


# ------------------------------------------------------------------
# Container for a single calibrated parameter set
# ------------------------------------------------------------------

@dataclass
class Calibration:
    """All calibrated quantities needed to instantiate a CaseStudyProblem."""
    # Per-group arrays
    group_sizes: np.ndarray       # (K,) integer
    beta: np.ndarray              # (K,) per-contact-per-day
    delta: np.ndarray             # (K,) per-day
    gamma: np.ndarray             # (K,) per-contact-per-day
    d: np.ndarray                 # (K,) per monetary unit
    # Mixing matrix
    contact_matrix: np.ndarray    # (K, K) average daily contacts row->col
    # Scalars
    eta: float
    p_paid: float
    C_illness: float
    C_free_vax: float
    avg_deg: float
    # Initial compartments
    init_compartments: Dict[str, float]
    # Metadata for reporting
    label: str = ""
    eta_mode: str = ""
    notes: str = ""
    # Revision 1 only (None keeps the submitted behavior)
    graph_seed: Optional[int] = None                       # one fixed contact graph
    init_counts_by_group: Optional[Dict[str, Any]] = None  # {"V": [V_g(0)], "I": I(0) total}
    C_illness_by_group: Optional[np.ndarray] = None        # c_I,g in units (age-specific accounting)

    def summary(self) -> str:
        return (
            f"Calibration: {self.label}\n"
            f"  eta_mode = {self.eta_mode}\n"
            f"  K = {len(self.group_sizes)}, N = {int(self.group_sizes.sum())}\n"
            f"  avg_deg = {self.avg_deg:.2f}\n"
            f"  beta per group       = {np.array2string(self.beta, precision=4)}\n"
            f"  delta per group      = {np.array2string(self.delta, precision=4)}\n"
            f"  gamma per group      = {np.array2string(self.gamma, precision=4)}\n"
            f"  d per group          = {np.array2string(self.d, precision=4)}\n"
            f"  eta = {self.eta:.4f}, p_paid = {self.p_paid:.3f}\n"
            f"  C_illness = {self.C_illness:.2f}, C_free_vax = {self.C_free_vax:.2f}\n"
            f"  init = {self.init_compartments}\n"
            f"  group sizes = {self.group_sizes.tolist()}\n"
        )


def build_calibration(
    N: int = 1000,
    eta_mode: str = "training_compatible",
    cost_ratio_multiplier: float = 1.0,
    target_R0: Optional[float] = None,
    time_scale_days: float = 1.0,
    include_mortality: bool = False,
    vsly_dollars: Optional[float] = None,
    label: str = "headline",
) -> Calibration:
    """
    One-stop call that returns a fully populated Calibration.

    time_scale_days: number of physical days that one model time unit
    represents. 1.0 => per-day rates (default). 7.0 => per-week rates.
    Only the kinetic rates (beta, delta, gamma, eta) are rescaled; prices,
    sensitivities, and costs are time-independent.
    """
    beta = calibrate_beta_per_group(target_R0=target_R0)
    delta = ds.recovery_rates_per_day()
    gamma = calibrate_gamma_per_group(beta)
    d = calibrate_d_per_group()
    sizes = ds.group_sizes(N)
    contact_matrix = ds.contact_matrix_per_day()
    eta = calibrate_eta(mode=eta_mode)
    costs = calibrate_costs(
        cost_ratio_multiplier=cost_ratio_multiplier,
        include_mortality=include_mortality,
        vsly_dollars=vsly_dollars,
    )
    init = calibrate_initial_compartments()

    # Apply time scaling to all kinetic rates
    if time_scale_days != 1.0:
        beta = beta * time_scale_days
        delta = delta * time_scale_days
        gamma = gamma * time_scale_days
        eta = eta * time_scale_days

    avg_deg = float(contact_matrix.sum(axis=1).mean())

    return Calibration(
        group_sizes=sizes,
        beta=beta,
        delta=delta,
        gamma=gamma,
        d=d,
        contact_matrix=contact_matrix,
        eta=eta,
        p_paid=costs["p_paid"],
        C_illness=costs["C_illness"],
        C_free_vax=costs["C_free_vax"],
        avg_deg=avg_deg,
        init_compartments=init,
        label=label,
        eta_mode=eta_mode,
        notes=(
            "Costs normalized by $20/monetary unit. R0 calibrated to "
            "Biggerstaff et al. 2014 median of 1.30. Per-group beta/gamma "
            "encode age-specific susceptibility and vaccine efficacy."
        ),
    )


# ------------------------------------------------------------------
# Revision 1
# ------------------------------------------------------------------

def age_susceptibility_ratio_r1() -> np.ndarray:
    """Hand-set susceptibility factors, normalized so that their population-weighted
    mean is 1 (weights from the CDC burden file)."""
    raw = np.array(ds.SUSCEPTIBILITY_FACTORS_R1, dtype=np.float64)
    return raw / (raw * ds.group_shares_r1()).sum()


def calibrate_beta_per_group_r1(target_R0: Optional[float] = None) -> np.ndarray:
    """beta_g as in calibrate_beta_per_group, with the burden-file population
    weights and the hand-set 13 contacts per day."""
    if target_R0 is None:
        target_R0 = ds.basic_R0_target()
    mean_inv_delta = float((ds.group_shares_r1() / ds.recovery_rates_per_day()).sum())
    beta_base = target_R0 / (mean_inv_delta * ds.CONTACTS_PER_DAY_R1)
    return beta_base * age_susceptibility_ratio_r1()


# Simulated sensitivity variants. The two eta readings need no
# entry here: they only change eta. Every other input stays at the main instance.
SIM_VARIANTS_R1 = {
    "d_x0.5": {"d": 0.5}, "d_x1.5": {"d": 1.5},              # price sensitivity, all groups
    "ve_x0.75": {"ve": 0.75}, "ve_x1.25": {"ve": 1.25},      # vaccine efficacy
    "beta_x0.8": {"beta": 0.8}, "beta_x1.2": {"beta": 1.2},  # beta and gamma, same graph
    "i0_2": {"i0": 2}, "i0_10": {"i0": 10},                  # initial infections
    "graph_redraw": {"graph_seed": None},                    # new graph in every episode
}


def build_calibration_r1(eta: float, variant: Optional[str] = None, N: int = 1000) -> Calibration:
    """
    The revision-1 case instance with an explicit eta (fitted by the eta grid,
    Section 3.3). Corrected inputs from data_sources (_r1); the illness cost
    C_illness is the single cost weighted by the CDC 2022-23 case shares, and
    C_illness_by_group holds c_I,g for the age-specific accounting (both in
    units of $20). V(0) is given as exact counts by group and I(0) as a total
    placed at random among the unvaccinated; the contact graph is fixed by
    graph_seed = 42. `variant` is a key of SIM_VARIANTS_R1.
    """
    change = SIM_VARIANTS_R1[variant] if variant is not None else {}
    beta = calibrate_beta_per_group_r1() * change.get("beta", 1.0)
    ve = ds.vaccine_efficacy_r1() * change.get("ve", 1.0)
    assert ve.max() < 1.0
    gamma = (1.0 - ve) * beta
    d = calibrate_d_per_group() * change.get("d", 1.0)
    sizes = ds.group_sizes_r1(N)
    v0 = ds.initial_vaccinated_counts_r1(N)
    i0 = int(change.get("i0", ds.INITIAL_INFECTIONS_R1))
    contact_matrix = ds.contact_matrix_per_day()
    return Calibration(
        group_sizes=sizes,
        beta=beta,
        delta=ds.recovery_rates_per_day(),
        gamma=gamma,
        d=d,
        contact_matrix=contact_matrix,
        eta=float(eta),
        p_paid=normalize_dollars(ds.retail_paid_price_dollars()),
        C_illness=normalize_dollars(ds.illness_cost_single_dollars_r1("cases")),
        C_free_vax=normalize_dollars(ds.free_vaccine_cost_per_dose_dollars()),
        avg_deg=float(contact_matrix.sum(axis=1).mean()),
        init_compartments={"S": (N - int(v0.sum()) - i0) / N, "I": i0 / N, "V": int(v0.sum()) / N},
        label="r1" if variant is None else f"r1_{variant}",
        eta_mode="fitted_r1",
        notes=("Revision 1: inputs from data_sources (_r1); eta fitted to October 2022 "
               "coverage of the free groups; costs in units of $20."),
        graph_seed=change.get("graph_seed", ds.GRAPH_SEED_R1),
        init_counts_by_group={"V": v0.tolist(), "I": i0},
        C_illness_by_group=ds.illness_cost_by_group_dollars_r1() / MONETARY_UNIT_DOLLARS,
    )


# --- eta fit ---
ETA_GRID_R1 = np.round(0.0040 + 0.0005 * np.arange(33), 4)   # 0.0040 ... 0.0200 per day
ETA_FIT_GROUPS_R1 = (0, 1, 4)   # 0-4, 5-17, 65+: free in practice under every reading
ETA_FIT_DAY_R1 = 31             # end of October


def coverage_target_r1(day: float) -> np.ndarray:
    """Observed coverage by group `day` days after 1 October 2022: the end-of-month
    values at days 0, 31 and 61, linear in between (day 50 serves the
    information-only fit)."""
    cov = ds.coverage_end_of_month_r1()
    months = sorted(cov, key=ds.COVERAGE_DAY_R1.get)
    days = [ds.COVERAGE_DAY_R1[m] for m in months]
    if not days[0] <= day <= days[-1]:
        raise ValueError(f"day {day} is outside [{days[0]}, {days[-1]}]")
    est = np.array([cov[m][0] for m in months])   # (3, K)
    return np.array([np.interp(day, days, est[:, g]) for g in range(est.shape[1])])


def eta_loss_r1(sim_coverage, day: float = ETA_FIT_DAY_R1, groups=ETA_FIT_GROUPS_R1) -> float:
    """
    L = sum over g in `groups` of w_g (simulated coverage_g(day) - observed_g(day))^2,
    with w_g the population shares within `groups`. `sim_coverage` is the mean over
    the coverage episodes of the share of each group vaccinated at least once (K values).
    The main fit uses the defaults; the two reading fits use groups=range(5).
    """
    g = list(groups)
    w = ds.group_shares_r1()[g]
    w = w / w.sum()
    err = np.asarray(sim_coverage, dtype=np.float64)[g] - coverage_target_r1(day)[g]
    return float((w * err ** 2).sum())


def select_eta_r1(etas, losses) -> Dict[str, Any]:
    """Grid minimum of the loss, ties to the smaller eta. `on_edge` is True when the
    minimum falls on the first or last grid value (then no calibration is written)."""
    etas = np.asarray(etas, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    order = np.argsort(etas, kind="stable")
    etas, losses = etas[order], losses[order]
    i = int(np.flatnonzero(losses == losses.min())[0])
    return {"eta": float(etas[i]), "loss": float(losses[i]),
            "weighted_rmse_pp": 100.0 * float(np.sqrt(losses[i])),
            "index": i, "on_edge": i in (0, len(etas) - 1)}


def implied_d_r1(eta: float) -> np.ndarray:
    """d_g at which a paid group's model rate eta * exp(-d_g p) equals its observed
    October rate among the unvaccinated (Table S8.1; read it for the adult groups)."""
    cov = ds.coverage_end_of_month_r1()
    rate_oct = -np.log((1.0 - cov[10][0]) / (1.0 - cov[9][0])) / ds.COVERAGE_DAY_R1[10]
    return np.log(eta / rate_oct) / normalize_dollars(ds.retail_paid_price_dollars())
