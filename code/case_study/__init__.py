"""
Case study package: US seasonal influenza, 2022-23 season.

Builds a calibrated Problem instance from published epidemiological,
behavioral, and economic parameters, runs it through the standard
policy evaluation pipeline, and produces a comparison against the
synthetic Set A baseline.

Modules:
    data_sources   : hard-coded point estimates + raw CSV loaders
    calibration    : WTP -> d_g, uptake -> eta, beta calibration
    case_study_env : VaccineAllocationEnvironment subclass with SBM + prescribed params
    case_study_problem : Problem subclass that injects calibrated arrays
    recorder       : revision-1 per-group event recorder, env builder, dry-run checks
    extract_cdc_data : rebuilds the revision-1 targets from data/case_study/raw/
"""
