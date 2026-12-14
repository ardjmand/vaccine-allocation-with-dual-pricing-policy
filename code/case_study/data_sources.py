"""
Hard-coded calibrated point estimates for the US seasonal influenza
2022-23 case study, with per-value citations.

Five age groups are used to match the K=5 training distribution:
    0: 0-4    (young children)
    1: 5-17   (school-age)
    2: 18-49  (working-age adults)
    3: 50-64  (older adults)
    4: 65+    (seniors, Medicare-covered)

The functions without a suffix hold the values of the submitted case
study. A source check on 2026-12-04 found that several cited sources do not
support these values; each docstring says so.

The _r1 functions hold the corrected inputs of revision 1. Their values
come from the raw files in data/case_study/raw/ (case_study/
extract_cdc_data.py rebuilds them and checks the values here), or they
are marked as set by hand. Every source named in an _r1 docstring was
checked online on 2026-12-04. No function reads a file at run time, so
the case study runs without the raw files.
"""

import numpy as np
from typing import Dict, Any

# ------------------------------------------------------------------
# Population structure
# ------------------------------------------------------------------

AGE_GROUP_LABELS = ["0-4", "5-17", "18-49", "50-64", "65+"]
K = 5


def age_group_fractions() -> np.ndarray:
    """
    Fraction of US population in each age group.

    Source: US Census Bureau, ACS 2022 5-year estimates, Table S0101.
    Approximate fractions:
        0-4:    5.7%
        5-17:   16.2%
        18-49:  41.5%
        50-64:  19.5%
        65+:    17.1%

    Values as submitted. The 18-49/50-64 split could not be verified
    against Table S0101. Revision 1 uses group_shares_r1() (CDC burden file).
    """
    fractions = np.array([0.057, 0.162, 0.415, 0.195, 0.171], dtype=np.float64)
    return fractions / fractions.sum()


def group_sizes(N: int) -> np.ndarray:
    """Per-group integer population at total size N, preserving sum."""
    fractions = age_group_fractions()
    sizes = np.floor(fractions * N).astype(int)
    # Distribute the remainder to the largest groups
    remainder = N - sizes.sum()
    order = np.argsort(-fractions)
    for i in range(remainder):
        sizes[order[i % K]] += 1
    assert sizes.sum() == N
    return sizes


# ------------------------------------------------------------------
# Contact mixing matrix
# ------------------------------------------------------------------

def contact_matrix_per_day() -> np.ndarray:
    """
    Average number of daily contacts a person in row group has with
    members of column group, on a 5x5 collapse of the Prem et al.
    (2021) US all-location matrix.

    Source: Prem K, Zandvoort K, Klepac P, et al. Projecting contact
    matrices in 177 geographical regions: an update and comparison
    with empirical data for the COVID-19 era.
    PLoS Comput Biol 17(7): e1009098 (2021).
    https://doi.org/10.1371/journal.pcbi.1009098

    The 16x16 5-year-bin matrix has been aggregated to the K=5
    age groups above by averaging within bins, weighted by population.
    Total daily contacts per row are ~12-18, consistent with the
    POLYMOD-style range reported in Mossong et al. (2008).

    Collapsed by hand: no raw file or script for the collapse survives,
    so the 5x5 values cannot be checked against Prem et al. (2021). The
    comparison with Mossong et al. (2008) was not verified. Revision 1
    keeps the matrix and calls it "collapsed by hand".
    """
    # Aggregated 5x5 matrix (rows = age of focal individual,
    # cols = age of contacts). Off-diagonal asymmetry is expected
    # because the matrix is per-capita, not symmetric in raw counts.
    C = np.array([
        # 0-4   5-17   18-49  50-64  65+
        [2.1,   1.5,   3.8,   1.2,   0.8],   # 0-4
        [0.8,   6.2,   3.6,   1.1,   0.6],   # 5-17
        [0.6,   1.6,   8.1,   2.4,   1.2],   # 18-49
        [0.4,   0.8,   4.5,   3.2,   1.4],   # 50-64
        [0.3,   0.5,   2.6,   1.8,   2.7],   # 65+
    ], dtype=np.float64)
    return C


# ------------------------------------------------------------------
# Epidemic parameters per group
# ------------------------------------------------------------------

def recovery_rates_per_day() -> np.ndarray:
    """
    Recovery rate delta_g (per day) per age group.

    Mean infectious period ~ 4 days for symptomatic seasonal flu,
    weakly age-dependent (longer in elderly, slightly shorter in
    children due to high viral shedding but rapid clearance).

    Set by hand. Carrat et al. (2008, Am J Epidemiol 167(7): 775-785)
    review volunteer challenge studies and report no data for children or
    older adults, so they do not support the age pattern. Revision 1
    keeps these values as hand-set inputs.
    """
    delta = np.array([
        1.0 / 3.5,   # 0-4   (3.5-day infectious period)
        1.0 / 4.0,   # 5-17
        1.0 / 4.0,   # 18-49
        1.0 / 4.5,   # 50-64
        1.0 / 5.5,   # 65+   (longer in elderly)
    ], dtype=np.float64)
    return delta


def vaccine_efficacy() -> np.ndarray:
    """
    Vaccine efficacy (VE) against confirmed influenza illness by age,
    2022-23 US season.

    Values as submitted; set by hand; no source supports them. The MMWR
    report cited for them in the submission does not exist as cited. The
    corrected values, from the CDC page "Flu Vaccine Effectiveness (VE)
    Data for 2022-2023", are in vaccine_efficacy_r1().
    """
    VE = np.array([
        0.62,   # 0-4    (children typically benefit most)
        0.54,   # 5-17
        0.45,   # 18-49
        0.40,   # 50-64
        0.35,   # 65+    (immunosenescence reduces VE)
    ], dtype=np.float64)
    return VE


def attack_rate_target() -> np.ndarray:
    """
    Final symptomatic attack rate by age group used as a calibration
    target for beta_g (per-contact transmission probability).

    Source: CDC, 2022-23 Flu Burden Estimates.
    https://www.cdc.gov/flu/about/burden/2022-2023.htm
    Estimated 31 million symptomatic illnesses out of ~330M people
    (~9% overall). Age-stratified pattern follows historical seasons
    with children highest and 50-64 lowest.

    Set by hand. The URL above is dead (404), and the CDC burden
    estimates do not report these attack rates by age. Revision 1 uses
    illnesses_per_person_r1() (CDC burden file) for comparison only.
    """
    AR = np.array([
        0.13,   # 0-4
        0.16,   # 5-17    (highest, school-driven mixing)
        0.09,   # 18-49
        0.06,   # 50-64
        0.07,   # 65+
    ], dtype=np.float64)
    return AR


def basic_R0_target() -> float:
    """
    Target basic reproduction number for seasonal influenza.

    Source: Biggerstaff M, Cauchemez S, Reed C, Gambhir M, Finelli L.
    Estimates of the reproduction number for seasonal, pandemic, and
    zoonotic influenza: a systematic review of the literature.
    BMC Infect Dis 14:480 (2014). Median R0 = 1.28, IQR [1.19, 1.37].
    """
    return 1.30


# ------------------------------------------------------------------
# Behavioral parameters (price response)
# ------------------------------------------------------------------

def willingness_to_pay_dollars() -> np.ndarray:
    """
    Mean willingness-to-pay (USD) for one dose of seasonal flu
    vaccine, by age group of the recipient (or parent for children).

    Source: Maurer J. Who has a clue to preventing the flu?
    Unravelling supply and demand effects on the take-up of influenza
    vaccinations. J Health Econ 28(3): 704-717 (2009).
    Johnston SS, Rousculp MD, Palmer LA, Chu BC, Mahadevia PJ, Nichol KL.
    Employees' willingness to pay to prevent influenza. Am J Manag Care
    16(8): e205-e214 (2010).
    Values reflect the upper-tail WTP that informs the demand slope
    rather than mean WTP, because the price response in the model is
    exponential in price.

    Set by hand. Neither source reports a WTP per dose: Maurer (2009)
    gives no WTP in dollars, and Johnston et al. (2010) report a WTP to
    prevent influenza (self: mean $72, median $25), which is context
    only. Revision 1 keeps these values as hand-set inputs.
    """
    WTP = np.array([
        65.0,   # 0-4    (parents willing to pay for young children)
        45.0,   # 5-17
        38.0,   # 18-49
        55.0,   # 50-64
        72.0,   # 65+    (high health-investment value, lower deductible)
    ], dtype=np.float64)
    return WTP


def baseline_uptake_at_retail() -> np.ndarray:
    """
    Vaccination coverage by age group, end of 2022-23 season.

    Source: CDC FluVaxView, 2022-23 season final estimates.
    https://www.cdc.gov/flu/fluvaxview/coverage-2223estimates.htm
    These coverage fractions reflect a mix of free (school programs,
    Medicare) and paid (retail) channels and are used here to
    calibrate the baseline vaccination intensity eta.

    Values as submitted. They differ from the published end-of-season
    estimates (65.6, 55.2 for 5-17 by Census weighting, 35.2, 50.1 and
    69.7%). Revision 1 uses coverage_end_of_month_r1().
    """
    coverage = np.array([
        0.69,   # 0-4    (well-child visits, free)
        0.56,   # 5-17   (school-based, free)
        0.36,   # 18-49  (retail, paid)
        0.48,   # 50-64  (mix)
        0.70,   # 65+    (Medicare, free)
    ], dtype=np.float64)
    return coverage


def initial_vaccinated_fraction_at_week_40() -> np.ndarray:
    """
    Fraction of each age group already vaccinated by the start of the
    decision horizon (week 40, early October).

    Source: CDC FluVaxView weekly cumulative coverage estimates.
    Early-season uptake is typically 25-35% of end-of-season totals.

    Set by hand; no source supports the 30% factor. Revision 1 uses the
    observed end-of-September coverage (initial_vaccinated_counts_r1()).
    """
    coverage_end = baseline_uptake_at_retail()
    return 0.30 * coverage_end


# ------------------------------------------------------------------
# Cost parameters
# ------------------------------------------------------------------

def illness_cost_per_case_dollars() -> float:
    """
    Mean direct medical + indirect cost of one symptomatic
    influenza case in the US, averaged across age groups by case
    weighting.

    Source: Molinari N-AM, Ortega-Sanchez IR, Messonnier ML, et al.
    The annual impact of seasonal influenza in the US: Measuring
    disease burden and costs. Vaccine 25(27): 5086-5096 (2007).
    Inflation-adjusted to 2022 USD (~80% inflation from 2007 base).
    Per-case cost ranges from ~$50 (uncomplicated outpatient) to
    ~$5000 (hospitalization); case-weighted average is used.

    Set by hand: the $260 value cannot be traced to Molinari et al.
    (2007). Revision 1 does not use it.
    """
    return 260.0


def free_vaccine_cost_per_dose_dollars() -> float:
    """
    Public-program acquisition + administration cost per dose,
    representing the planner's cost of supplying a 'free' dose.

    Source: CDC Vaccines for Children (VFC) Program contract prices
    for influenza vaccine plus administration overhead estimated by
    the Advisory Committee on Immunization Practices (ACIP).
    Standard-dose IIV4 contract price ~$16-22, plus admin ~$15-25.

    The vaccine price is consistent with the CDC VFC price list of
    1 February 2023 (pediatric CDC price $14.25-19.92); the
    administration fee was set by hand (the ACIP estimate was not
    verified). Revision 1 keeps $35.
    """
    return 35.0


def retail_paid_price_dollars() -> float:
    """
    Out-of-pocket retail pharmacy price for a flu vaccine.

    Source: Survey of major US pharmacy chains (CVS, Walgreens,
    Rite Aid) for 2022-23 standard-dose IIV4. Range $35-65 depending
    on chain and zip code; representative value used here.

    Set by hand; the survey was not verified and is not cited.
    Revision 1 keeps $45.
    """
    return 45.0


# ------------------------------------------------------------------
# Per-group mortality parameters (for mortality-augmented illness cost)
# ------------------------------------------------------------------

def case_fatality_rate_per_group() -> np.ndarray:
    """
    Per-group case-fatality rate (deaths per symptomatic case) for
    seasonal influenza, 2022-23 season.

    Source: Derived from CDC 2022-23 Flu Burden estimates
    (https://www.cdc.gov/flu/about/burden/2022-2023.htm), which report
    ~21,000 deaths from ~31 million symptomatic cases (overall CFR ~0.07%),
    with the 65+ group accounting for approximately 70-75% of all deaths.
    Per-group estimates are consistent with historical seasonal-flu
    CFR ratios reported in Reed et al. (2015) and CDC FluView weekly
    surveillance.

    Values as submitted; set by hand. The URL above is dead (404), and
    the comparison with Reed et al. (2015) was not verified. Revision 1
    uses case_fatality_rate_r1() (CDC burden file).
    """
    cfr = np.array([
        1.0e-4,   # 0-4     children, low mortality despite high attack rate
        2.0e-5,   # 5-17    school-age, very low
        1.0e-4,   # 18-49   healthy adults
        1.0e-3,   # 50-64   intermediate
        1.0e-2,   # 65+     dominant share of mortality
    ], dtype=np.float64)
    return cfr


def remaining_life_expectancy_per_group() -> np.ndarray:
    """
    Mean remaining life expectancy (years) at the mid-point of each age group.

    Source: US Centers for Disease Control and Prevention, National Vital
    Statistics Reports, Life Tables 2021. Mid-point values:
        0-4   -> age ~2,  LE ~78
        5-17  -> age ~11, LE ~70
        18-49 -> age ~34, LE ~48
        50-64 -> age ~57, LE ~26
        65+   -> age ~75, LE ~12

    Values as submitted; they differ from the cited life table (Table 1
    gives 74.8, 65.9, 44.2, 24.4, 11.6). Revision 1 uses
    remaining_life_expectancy_r1().
    """
    return np.array([78.0, 70.0, 48.0, 26.0, 12.0], dtype=np.float64)


def value_of_statistical_life_year_dollars() -> float:
    """
    Mid-range value of statistical life-year (VSLY) used in US health-economic
    evaluations.

    Source: US Environmental Protection Agency and US Department of
    Transportation guidance documents place the value of statistical life
    (VSL) at $11-13 million (2022 dollars); dividing by mean remaining
    life expectancy of ~40 years gives VSLY ~ $250-325k. We use $200k as a
    conservative mid-range estimate consistent with WHO-CHOICE
    cost-effectiveness thresholds and Robinson & Hammitt (2016).

    Set by hand. The EPA page "Mortality Risk Valuation" gives a VSL of
    $7.4 million (2006 dollars), not $11-13 million; the DOT guidance,
    the WHO-CHOICE thresholds and Robinson & Hammitt (2016) were not
    verified. Revision 1 keeps $200,000 as a hand-set input.
    """
    return 200_000.0


def per_group_illness_cost_dollars(vsly_dollars: float = None) -> np.ndarray:
    """
    Mortality-augmented illness cost per case, by age group.

    c_I,g = direct_medical + VSLY * remaining_LE_g * CFR_g
    """
    if vsly_dollars is None:
        vsly_dollars = value_of_statistical_life_year_dollars()
    # Direct medical/productivity costs, set by hand (not traceable to Molinari et al. 2007)
    direct = np.array([200.0, 80.0, 120.0, 300.0, 900.0], dtype=np.float64)
    cfr = case_fatality_rate_per_group()
    le = remaining_life_expectancy_per_group()
    mortality = cfr * vsly_dollars * le
    return direct + mortality


def illness_cost_per_case_dollars_mortality_augmented(
    vsly_dollars: float = None,
) -> float:
    """
    Population-weighted illness cost per case, including mortality.

    Returned as a single scalar (the per-case cost averaged over the
    population age distribution), so it can substitute directly for the
    base scalar c_I used by the model. The per-group structure is captured
    only through this weighted average; per-group c_I,g would require an
    env modification (noted as a limitation in the manuscript).
    """
    pop_frac = age_group_fractions()
    c_g = per_group_illness_cost_dollars(vsly_dollars=vsly_dollars)
    return float((pop_frac * c_g).sum())


# ==================================================================
# Revision 1: corrected inputs
# ==================================================================
#
# Sources, each checked online on 2026-12-04 (local copies and SHA-256
# hashes in data/case_study/raw/PROVENANCE.md):
#   [burden]   CDC, NCIRD. Past-season burden estimates file
#              https://www.cdc.gov/flu-burden/media/files/flu-disease-burden-past-season-estimates.csv
#              (linked from "Flu Disease Burden: Past Seasons", archived page dated
#              14 Jan 2025: https://archive.cdc.gov/www_cdc_gov/flu-burden/php/data-vis/past-seasons.html),
#              rows "2022-2023".
#   [coverage] CDC, NCIRD. "Influenza Vaccination Coverage for All Ages (6+ Months)",
#              data.cdc.gov dataset vh55-3he6, United States, season 2022-23.
#   [census]   U.S. Census Bureau. NC-EST2023-AGESEX-RES, resident population on 1 July 2022.
#   [ve]       CDC, NCIRD. "Flu Vaccine Effectiveness (VE) Data for 2022-2023" (page dated
#              14 Aug 2024), https://www.cdc.gov/flu-vaccines-work/php/effectiveness-studies/2022-2023.html
#   [nvsr]     Arias E, Xu J, Kochanek K. United States Life Tables, 2021. National Vital
#              Statistics Reports 72(12). NCHS, 7 Nov 2023. DOI 10.15620/cdc:132418.

# Inputs set by hand. The other hand-set inputs keep the
# submitted values and come from the functions above: infectious periods
# (recovery_rates_per_day), WTP with d = 1/WTP (willingness_to_pay_dollars),
# the provision cost c_V (free_vaccine_cost_per_dose_dollars), the posted price
# (retail_paid_price_dollars), the value of a life-year
# (value_of_statistical_life_year_dollars), the 5x5 contact matrix collapsed by
# hand (contact_matrix_per_day), and the $20 unit (calibration.py).
INITIAL_INFECTIONS_R1 = 5          # I(0), placed at random among the unvaccinated (D4)
CONTACTS_PER_DAY_R1 = 13.0         # contacts per day in the beta calibration
SUSCEPTIBILITY_FACTORS_R1 = (1.6, 1.5, 1.0, 0.85, 0.75)
START_DATE_R1 = "2022-10-01"       # day 0; one epoch = one day (D3)
HORIZON_DAYS_R1 = 50               # cost runs: 50 epochs, stop at the first epoch with no one infected
COVERAGE_RUN_DAYS_R1 = 61          # coverage runs: to 30 November, no stop at eradication
GRAPH_SEED_R1 = 42                 # one fixed contact graph (D5)

CENSUS_W_5_12_IN_5_17_R1 = 0.598524    # weight of ages 5-12 inside 5-17 [census]

_BURDEN_2022_23 = {                    # [burden], groups 0-4, 5-17, 18-49, 50-64, 65+
    "population": (18538353, 53912474, 140148894, 62892984, 57794852),
    "illnesses": (2619030, 7326572, 10918603, 5987192, 1932667),
    "deaths": (151, 325, 1266, 4093, 19185),
}

# [coverage] cumulative % vaccinated from 1 July 2022 to the end of the month:
# (estimate, 95% CI lower, upper). Month 9 is the end of September (day 0).
_COVERAGE_PUBLISHED = {
    "6 Months - 4 Years": {9: (19.8, 19.1, 20.5), 10: (39.3, 38.4, 40.2), 11: (51.7, 50.7, 52.7)},
    "5-12 Years": {9: (16.1, 15.6, 16.6), 10: (37.3, 36.6, 38.0), 11: (48.0, 47.3, 48.7)},
    "13-17 Years": {9: (13.1, 12.5, 13.7), 10: (31.3, 30.5, 32.1), 11: (40.9, 40.0, 41.8)},
    "18-49 Years": {9: (6.4, 6.2, 6.6), 10: (18.0, 17.6, 18.4), 11: (25.4, 24.8, 26.0)},
    "50-64 Years": {9: (9.4, 9.0, 9.8), 10: (28.6, 28.0, 29.2), 11: (39.0, 38.2, 39.8)},
    ">=65 Years": {9: (16.6, 16.2, 17.0), 10: (43.8, 43.2, 44.4), 11: (56.4, 55.8, 57.0)},
}
COVERAGE_DAY_R1 = {9: 0, 10: 31, 11: 61}   # month end -> days since 1 October 2022


def burden_2022_23_r1() -> Dict[str, np.ndarray]:
    """Population, symptomatic illnesses and deaths by group, 2022-2023 [burden]."""
    return {k: np.array(v, dtype=np.int64) for k, v in _BURDEN_2022_23.items()}


def group_shares_r1() -> np.ndarray:
    """Population share of each group [burden]: 5.56, 16.18, 42.05, 18.87, 17.34%."""
    pop = burden_2022_23_r1()["population"]
    return pop / pop.sum()


def group_sizes_r1(N: int = 1000) -> np.ndarray:
    """Group sizes at total N by the largest-remainder rule (N = 1000: 56/162/420/189/173)."""
    quota = group_shares_r1() * N
    sizes = np.floor(quota).astype(int)
    order = np.argsort(-(quota - sizes), kind="stable")
    sizes[order[:N - sizes.sum()]] += 1
    return sizes


def case_shares_r1() -> np.ndarray:
    """Share of 2022-2023 symptomatic illnesses in each group [burden]: 9.1/25.5/37.9/20.8/6.7%."""
    ill = burden_2022_23_r1()["illnesses"]
    return ill / ill.sum()


def illnesses_per_person_r1() -> np.ndarray:
    """Symptomatic illnesses per person over the whole 2022-2023 season [burden]."""
    b = burden_2022_23_r1()
    return b["illnesses"] / b["population"]


def case_fatality_rate_r1() -> np.ndarray:
    """Deaths per symptomatic illness, 2022-2023 [burden]: 5.77e-5 ... 9.93e-3."""
    b = burden_2022_23_r1()
    return b["deaths"] / b["illnesses"]


def vaccine_efficacy_r1() -> np.ndarray:
    """
    VE by group [ve]: VISION network, outpatient (urgent care and emergency
    department), any influenza A: 6 months-17 years 48% (44-52), 18-64 years
    45% (41-48), 65+ years 41% (36-46). The page calls its data preliminary.
    These are test-negative estimates against medically attended illness;
    the model uses them as VE against infection. The choice of this estimate
    among those on the page was made by hand.
    """
    return np.array([0.48, 0.48, 0.45, 0.45, 0.41], dtype=np.float64)


def remaining_life_expectancy_r1() -> np.ndarray:
    """Expectation of life e(x) at the group midpoints 2, 11, 34, 57 and 75 years
    [nvsr, Table 1]. The midpoints were set by hand."""
    return np.array([74.8, 65.9, 44.2, 24.4, 11.6], dtype=np.float64)


def direct_cost_per_case_dollars_r1() -> np.ndarray:
    """Direct cost per case by group, set by hand (the submitted values, unchanged)."""
    return np.array([200.0, 80.0, 120.0, 300.0, 900.0], dtype=np.float64)


def illness_cost_by_group_dollars_r1(vsly_dollars: float = None) -> np.ndarray:
    """
    Age-specific illness cost per infection, c_I,g = direct_g + VSLY * LE_g * CFR_g.
    At VSLY = $200,000: $1,063, 665, 1,145, 3,636 and 23,930 (65+ mortality term $23,030).
    """
    if vsly_dollars is None:
        vsly_dollars = value_of_statistical_life_year_dollars()
    return (direct_cost_per_case_dollars_r1()
            + vsly_dollars * remaining_life_expectancy_r1() * case_fatality_rate_r1())


def illness_cost_single_dollars_r1(weights: str = "cases", vsly_dollars: float = None) -> float:
    """
    The single ("population-average") illness cost: c_I,g averaged over the age
    mix of CDC's 2022-23 cases (weights="cases", the main value: $3,063 = 153.2
    units), or over the population (weights="population", S8 only: $5,484 =
    274.2 units).
    """
    w = {"cases": case_shares_r1, "population": group_shares_r1}[weights]()
    return float((w * illness_cost_by_group_dollars_r1(vsly_dollars)).sum())


def coverage_end_of_month_r1() -> Dict[int, np.ndarray]:
    """
    Observed coverage (share vaccinated at least once since 1 July 2022) at the
    end of September, October and November 2022 [coverage], as {month: array
    of shape (3, K)} with rows estimate, 95% CI lower, 95% CI upper (fractions).
    5-17 is the Census-weighted mean of 5-12 and 13-17 [census]; its interval
    combines the two half-widths as independent errors, sqrt((w h_a)^2 + ((1-w) h_b)^2).
    """
    w = CENSUS_W_5_12_IN_5_17_R1
    rows = ["6 Months - 4 Years", None, "18-49 Years", "50-64 Years", ">=65 Years"]
    out = {}
    for m in COVERAGE_DAY_R1:
        cols = []
        for r in rows:
            if r is None:
                (ca, la, ua) = _COVERAGE_PUBLISHED["5-12 Years"][m]
                (cb, lb, ub) = _COVERAGE_PUBLISHED["13-17 Years"][m]
                c = w * ca + (1 - w) * cb
                cols.append((c, c - np.hypot(w * (ca - la), (1 - w) * (cb - lb)),
                             c + np.hypot(w * (ua - ca), (1 - w) * (ub - cb))))
            else:
                cols.append(_COVERAGE_PUBLISHED[r][m])
        out[m] = np.array(cols, dtype=np.float64).T / 100.0
    return out


def initial_vaccinated_counts_r1(N: int = 1000) -> np.ndarray:
    """V_g(0) = round(end-of-September coverage x N_g); N = 1000: 11/24/27/18/29 persons.
    0-4 uses the coverage of eligible children (6 months-4 years), D4."""
    return np.rint(coverage_end_of_month_r1()[9][0] * group_sizes_r1(N)).astype(int)
