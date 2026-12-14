# Manifest

This file lists the contents of the repository and maps every figure and table of the article to the script that makes it. `README.md` explains how to run the code. Paths in the run root are relative to `runs/` (or to the folder that `VAXREV_RUNS_ROOT` names). Exhibit numbers are those of the article and its supplement.

## 1. Code (`code/`)

| Path | Content |
|---|---|
| `params.py` | simulation settings, the ranges of the training distribution, and the shared imports |
| `environment.py` | the SIV simulator on a contact network (graph message passing; fixed time step) |
| `environment_nimf.py` | the deterministic mean-field surrogate of the simulator |
| `train.py` | training by PPO, with the options of the decaying-weight design and of trust-gated guidance |
| `generate_problem_sets.py` | the generator of the benchmark sets A to E |
| `rl/` | Gymnasium wrapper, graph encoder and actor-critic networks, PPO trainer (and the TD3 trainer that the package imports), fixed policies including the network heuristic, evaluation tools, spectral quantities of the theorems |
| `case_study/` | the calibrated influenza instance: data sources, calibration, environment and problem classes, event recorder, and the script that rebuilds `data/case_study/derived/` |
| `revision1/settings.py`, `jobs.py`, `launcher.py`, `start_detached.py`, `power.py` | the run root, the definition of every run, and the launcher that runs and resumes the queue (Windows only) |
| `revision1/run_tg_parity.py`, `run_u9_rules.py` | the evaluations after the queue |
| `revision1/make_sets.py` | the validation set V and the other problem sets of the article |
| `revision1/validate.py`, `analysis.py` | validation curves, the choice of each run's checkpoint on V, panel tests |
| `revision1/evaluate_sets.py`, `eval_selected.py` | paired evaluation of one policy on one problem set |
| `revision1/obs_wrappers.py`, `variants.py` | degraded information, misspecified price sensitivity, rewired edges, and the model variants |
| `revision1/exact_small.py` | the exact optimum on small instances |
| `revision1/meanfield_validation.py`, `meanfield_summary.py` | the mean-field approximation against the simulator |
| `revision1/trust_pool.py`, `trust_train.py` | the label episodes and the training term of trust-gated guidance |
| `revision1/choose_teacher.py` | the choice of the better teacher (H = 30) on V |
| `revision1/guidance_tests.py`, `trust_tests.py`, `amendment_tests.py`, `regime_tests.py`, `threshold_analysis.py` | the statistical tests |
| `revision1/results_tables.py`, `by_set.py`, `behavior.py`, `repeat_doses.py`, `horizon_identity.py`, `guidance_export.py`, `descriptive.py`, `curves_r1.py`, `trust_extra.py`, `trust_explore.py`, `encoder_tests.py`, `robustness.py` | summaries of the per-episode results |
| `revision1/r53_analyses.py`, `r2p_setA.py`, `r2p_sets.py`, `r2p_first.py`, `r2p_robust.py`, `r2p_behavior.py` | summaries of the second test set and of Trust-gated PPO in every experiment; each first recomputes stored numbers through the code path that made them, and stops if one differs |
| `revision1/case_eval.py`, `case_analysis.py`, `case_claims.py` | the case study: calibration, paired episodes, report and claim checks |
| `revision1/timing.py` | the time and memory measurements (Windows only) |
| `figures/figure_utils.py`, `table_utils_r1.py`, `supp_tex_r1.py` | the shared style of the figures (fonts, colors, markers, display names) and the table writers |
| `figures/fig_*.py`, `figures/tab_*.py` | one script per figure or group of tables (section 4) |

## 2. Data (`data/case_study/`)

| Path | Content |
|---|---|
| `raw/cdc_fluvaxview/` | influenza vaccination coverage by month and age, United States, 2022-23 season (CDC) |
| `raw/cdc_burden/` | past-season influenza burden estimates (CDC), and an archived copy of a superseded CDC page, kept as a record |
| `raw/census/` | population by single year of age (US Census Bureau) |
| `raw/PROVENANCE.md` | title, publisher, date, address and SHA-256 checksum of every raw file |
| `derived/` | tables rebuilt from `raw/` by `python -m case_study.extract_cdc_data` |

## 3. Run root (`runs/`)

| Path | Content |
|---|---|
| `problem_sets/`, `problem_sets/bench/` | 28 problem sets, each as `.pkl` (read by the code) and `.json` (readable): Sets A to E (`bench/`), the validation set `val_V`, `set_A_prime`, `set_F_lowprev`, `set_G_K10`, `set_G_K15`, `set_G_K20`, `set_E_scale_N5000`, `set_E_scale_N10000`, the second test set (`X_*`), the small instances of the exact optimum (`small_exact`) and the instances of the mean-field validation (`meanfield_validation`) |
| `weights/ppo_<run>/` | 116 checkpoints: the one chosen on V for each run, and the checkpoints at matched steps (`ppo_G_s1` to `ppo_G_s5`: `checkpoint_100352.pt`; `ppo_P_s5`: `checkpoint_61440.pt`). Each file holds the policy weights and the settings of its run (section 6) |
| `eval/selection/` | `ppo_<run>.json` for the 110 runs: the step, the validation cost and the path (relative to the run root) of the checkpoint chosen on V, and the step and the validation cost of the last checkpoint (`final_path` is null: the last checkpoints are not shipped). The files of `T21a` also give the cost view of the choice (`view`) |
| `eval/summary/` | the summaries that the figure and table scripts read (section 5) |
| `eval/stats/` | the panel tests by set (`<set>_test_vs_G.csv`, `<set>_test_vs_P.csv`, `<set>_panelext.csv`) and the regime tests (`regime_tests.json`) |
| `eval/guidance/` | the test families of the decaying-weight design (Table 8 and Section S14), and two added comparisons: pure PPO trained on the provision-cost reward against all free (`amend_h_T21a.json`) and pure PPO with no edges against pure PPO (`amend_i_PMLP.json`); `S-rule.json` holds the reported test, S-rule4 |
| `eval/trust/` | the tests of trust-gated guidance (`S-TG.json`), its descriptive comparisons (`descriptive.json`) and the exploratory agents (`TGI10x.json`) |
| `eval/case/` | the case study: the fit (`base_a84f52/`), and the calibration, the chosen constant vectors and the report of the evaluated instance (`163f9d/`; the name is the hash of its `calibration.json`, so this file must keep its bytes) |
| `eval/teacher_choice.json`, `deployable_const.json`, `oracle_choice.json` | the teacher horizon chosen on V, the constant vector chosen on V, and the constant vector chosen per instance; `revision1/jobs.py` reads them |
| `train/logs/ppo_G_s*/`, `train/logs/ppo_GN_s*/` | the training logs of Guided PPO (Figure 4, panel (d): the guidance weight) |
| `trust/pool/` | the label episodes of trust-gated guidance (`pool.csv`), their checksum and their label shares (`pool_meta.json`) |

`outputs/checkpoints/` holds the two agents of the submitted version of the article: `ppo_20260519_163244/checkpoint_100352.pt` (the submitted guided agent, label `G_published`) and `ppo_20260521_141528/checkpoint_200064.pt` (the submitted pure-PPO agent, label `P_published`). The response to the reviewers reports them; the article does not. `outputs/eval/problem_sets/` holds Sets A to E as first generated; `revision1.make_sets` and `revision1.trust_pool` read them to check that new seeds do not repeat.

The repository does not hold the per-episode results (`eval/sets/`), the validation results of each saved checkpoint (`eval/val/`), the results of the exact optimum, of the mean-field validation, of the repeat doses and of the timing, the episodes of the case study, the job records (`jobs/`), most training logs, and the checkpoints that were not chosen. The scripts write these again.

## 4. Figures and tables of the article

Run each command from `code/`. A figure script writes `exhibits/figures/<name>.pdf` and its plotted values to `exhibits/figures/data/<name>.csv`; a table script writes `exhibits/tables/<name>.tex`. The column Writes gives `<name>`. The column Reads gives paths relative to the run root. The last column names the per-episode results that a script also needs (section 2 of `README.md`).

| Exhibit | Command | Writes | Reads | Per-episode results needed |
|---|---|---|---|---|
| Figure 3 | `python -B figures/fig_meanfield_r1.py` | meanfield_r1 | eval/summary/mf_fig3.csv, mf_table_S1_2.csv | none |
| Figure 4 | `python -B figures/fig_training_curves_r1.py` | training_curves_r1 | eval/summary/curves_per_run.csv, curves_arm.csv, curves_reference.csv; train/logs/ppo_G_s*, ppo_GN_s* | none |
| Figure 5 | `python -B figures/fig_heldout_gaps_r53.py` | heldout_gaps_r53 | eval/summary/r53_heldout_panel.csv | none |
| Figure 6 | `python -B figures/fig_case_coverage_r1.py` | case_coverage_r1 | eval/case/163f9d/report/full/case_coverage.csv, report.json | none |
| Table 6 | `python -B figures/tab_main_comparison_r53.py` | main_comparison_r53 | eval/summary/r53_heldout_panel.csv, r53_heldout_panel_rules.csv, r53_heldout_contrasts.csv; eval/trust/S-TG.json | none |
| Table 7 | `python -B figures/tab_setA_r1.py` | setA_r1 (and setA_r1_fallback, a shorter form that the article does not use) | eval/summary/setA_policies.csv, setA_gaps_af.csv, setA_summary.json, r2p_setA_policies.csv, r2p_setA_gaps_af.csv | none |
| Table 8 | `python -B figures/tab_guidance_r1.py` | guidance_r1 | eval/guidance/GF.json, S-prov.json, S-chk.json; eval/summary/r2p_first_firsttest_tg.json | none |
| Table 9 and Table S8.11 | `python -B figures/tab_case_policies_r1.py` | case_policies_r1 (Table 9), tab_S8_case_all (Table S8.11) | eval/case/163f9d/report/full/case_comparison.csv, case_stats.csv, report.json; eval/summary/case_claims.json, r53_case4.csv | none |
| Table S1.2 | `python -B figures/tab_S1_meanfield_r1.py` | tab_S1_mf_error | eval/summary/mf_table_S1_2.csv | none |
| Tables S2.1 and S2.2 | `python -B figures/tab_S2_horizon_r1.py` | tab_S2_horizon, tab_S2_horizon_sets | eval/summary/horizon_setA.csv, horizon_sets.csv, breakthroughs_by_set.csv; the problem sets A to F | all_free, network_heuristic, G_s1-G_s5, P_s1-P_s5 and TGI30_s1-TGI30_s10 on set_A_main, the three set_B sets, set_C_threshold_grid, set_D_topology_grid, the four set_E_scale sets with N = 300 to 2000 and set_F_lowprev; GN_s1-GN_s5 and PN_s1-PN_s5 on the same sets except set_E_scale_N300, N500 and N2000 |
| Table S4.3 | `python -B figures/tab_S4_encoder_r1.py` | tab_S4_encoder | eval/summary/encoder.csv, rewiring.csv, r2p_robust_rewiring.csv; eval/selection/ppo_P_s1-ppo_P_s4 | none |
| Figure S4.1 | `python -B figures/fig_S4_rewiring_r1.py` | supp_rewiring | eval/summary/rewiring.csv, r2p_robust_rewiring.csv | none |
| Tables S7.1 to S7.11 | `python -B figures/tab_S7_panels_r1.py` | tab_S7_set_* | eval/stats/<set>_test_vs_G.csv, <set>_test_vs_P.csv, <set>_panelext.csv (11 sets); eval/summary/setA_policies.csv, breakthroughs_by_set.csv, horizon_sets.csv, const_summary.json, r2p_sets_panels.csv, r2p_sets_setA.csv | none |
| Tables S7.12 to S7.15 | `python -B figures/tab_S7_tests_r1.py` | tab_S7_learner_tests, tab_S7_regime_tests, tab_S7_threshold_subset, tab_S7_setC_threshold | eval/stats/regime_tests.json; eval/summary/by_set.csv, learner_tests_by_set.csv, threshold_subset.json, setC_threshold.json, r2p_sets_byset.csv, r2p_sets_panels.csv, r2p_sets_regime.csv, r2p_sets_threshold.csv, r2p_sets_threshold_subset.csv, r53_threshold_ci.csv | none |
| Table S7.16 | `python -B figures/tab_by_set_r1.py` | by_set_r1 | eval/summary/by_set.csv, learner_tests_by_set.csv, breakthroughs_by_set.csv, r2p_sets_byset.csv | none |
| Table S7.17 | `python -B figures/tab_S7_by_set_prov_r1.py` | tab_S7_by_set_prov | eval/summary/by_set.csv, learner_tests_by_set.csv, r2p_sets_byset.csv | none |
| Table S7.18 | `python -B figures/tab_S7_byset10_r53.py` | tab_S7_byset10 | eval/summary/r53_byset10.csv, r2p_sets_byset.csv | none |
| Figures S7.1, S7.2 and S7.3 | `python -B figures/fig_S7_sets_r1.py` | supp_set_B_strata, supp_set_D_heatmap, supp_scale | eval/summary/by_set.csv, r2p_sets_byset.csv; problem set set_D_topology_grid | all_free, G_s1-G_s5, P_s1-P_s5 and TGI30_s1-TGI30_s10 on set_D_topology_grid |
| Figure S7.4 | `python -B figures/fig_setC_threshold_r1.py` | setC_threshold_r1 | eval/summary/setC_threshold.csv, setC_threshold.json, r2p_sets_setC_bins.csv | none |
| Tables S8.1 to S8.10 | `python -B figures/tab_S8_case_r1.py` | tab_S8_1_case_params to tab_S8_10_case_own_tail (and S16_case_r1, which the article does not print) | eval/case/163f9d/calibration.json, fit_report.json, oracle.json, report/full/ (all files); eval/summary/case_claims.json, r53_case_mechanism.csv | none |
| Figure S8.1 | `python -B figures/fig_S8_sensitivity_r1.py` | case_sensitivity_r1 | eval/case/163f9d/calibration.json, report/full/case_sweep.csv | none |
| Tables S11.1, S11.2 and S11.3 | `python -B -m figures.tab_S11_seeds_r1` | tab_S11_seeds_main_r1, tab_S11_seeds_variants_r1, tab_S11_curve_tests_r1 | eval/summary/setA_seeds.csv, r2p_setA_seeds.csv, curve_steps.json, curve_tests.json, descriptive_items.json; eval/selection/ | all_free on set_A_main |
| Figures S11.1, S11.2 and S11.3 | `python -B -m figures.fig_S11_curves_r1` | fig_S11_main_r1, fig_S11_more_r1, fig_S11_variants_r1 | eval/summary/curves_per_run.csv, curves_reference.csv | none |
| Tables S12.1 and S12.2 | `python -B -m figures.tab_S12_exact_r1` | tab_S12_exact_r1, tab_S12_const_r1 | eval/summary/exact_gaps.csv, exact_summary.json, const_summary.json, const_vectors.csv, r2p_setA_exact_gaps.csv, r2p_setA_const_vectors.csv | none |
| Tables S13.1 to S13.4 | `python -B -m figures.tab_S13_behavior_r1` | tab_S13_switching_r1, tab_S13_repeat_r1, tab_S13_agreement_r1, tab_S13_decomposition_r1 | eval/summary/agreement.csv, behavior_arms.csv, decomposition.csv, repeat_doses.json, r2p_behavior_agreement.csv, r2p_behavior_arms.csv, r2p_behavior_decomposition.csv, r53_heldout_decomposition.csv, r53_heldout_panel.csv | none |
| Figure S13.1 | `python -B -m figures.fig_S13_behavior_r1` | fig_S13_share_free_r1 | eval/summary/behavior_arms.csv, behavior_epoch_profile.csv, r2p_behavior_arms.csv, r2p_behavior_epoch_profile.csv | none |
| Tables S14.1 to S14.11 | `python -B -m figures.tab_S14_guidance_r1` | tab_S14_* | eval/guidance/ (all files); eval/summary/descriptive_u8.csv, descriptive_items.json, design_intervals.csv, srule4_ci.json, encoder.csv, rewiring.csv, label_time.json, trust_train_facts.json, r2p_first_firsttest_tg.json, r2p_first_overview.csv | none |
| Figure S14.1 | `python -B -m figures.fig_S14_forest_r1` | fig_S14_forest_r1 | eval/summary/design_intervals.csv | none |
| Figure S14.2 | `python -B figures/fig_pattern_r1.py` | pattern_r1 (and pattern_pooled_r1, a one-panel form that the article does not use) | eval/summary/pattern.csv, pattern_rho.csv, r2p_first_pattern.csv | none |
| Tables S15.1 to S15.4 | `python -B figures/tab_S15_robustness_r1.py` | tab_S15_* | eval/summary/robust.json, robust_change.csv, robust_gap_af.csv, robust_variants.csv, r2p_robust_change.csv, r2p_robust_gap_af.csv, r2p_robust_variants.csv | none |
| Tables S16.1 and S16.2 | `python -B figures/tab_S16_heldout_r53.py` | tab_S16_1_heldout_net, tab_S16_2_heldout_prov | eval/summary/r53_heldout_panel.csv, r53_heldout_panel_rules.csv | none |
| Tables S17.1, S17.2 and S17.3 | `python -B figures/tab_S17_trust_r1.py` | tab_S17_1_trust_tests, tab_S17_3_trust_h10, tab_S17_4_trust_descriptive | eval/trust/S-TG.json, TGI10x.json, descriptive.json; eval/summary/trust_extra.json, trust_train_facts.json, label_time.json | none |
| Figure S17.1 | `python -B figures/fig_S17_trust_curves_r1.py` | fig_S17_trust_curves_r1 | eval/summary/curves_per_run.csv, curves_reference.csv | none |

Figures 1 and 2 are drawings, and Tables 1 to 5, S1.1, S3.1, S3.2, S4.1, S4.2, S5.1, S5.2, S9.1 to S9.5 and S10.1 are typed in the article; no script makes them. `python -B -m revision1.timing` measures the times of Table S10.1, and of Table 5 except its last two rows (Windows only; on an otherwise idle machine). Those two rows sum the job records of our runs, which the repository does not hold.

## 5. Stored summaries and the modules that write them

Run each module from `code/` as `python -B -m revision1.<module>`. The files are in `eval/summary/` unless the row says otherwise. The modules need the per-episode results of their sets and policies. Some also need records that only new training runs make, and the repository does not hold them. `curves_r1` reads the validation results of every saved checkpoint (`eval/val/`) and the training log of every run. `guidance_tests` (families S-rel and S-speed) reads `eval/val/`. `trust_tests --family descriptive` and `trust_extra train-facts` read the training records of the trust-gated runs (`train/checkpoints/ppo_<run>/trust_log.csv` and `trust_config.json`). `trust_extra pool-time` reads the job records of the label episodes (`jobs/`), and `choose_teacher` the results of the network heuristics on V (`eval/val/_reference/`). Modules marked "reads file dates" treat a per-episode file written after a fixed date as missing (section 2 of `README.md`). `r53_analyses` and the `r2p_*` modules first recompute stored numbers through the code path that made them, and stop if one differs.

| Module and subcommands | Writes |
|---|---|
| `analysis stats <set> --reference G (and --reference P); analysis panel-ext --all` | eval/stats/<set>_test_vs_G.csv, <set>_test_vs_P.csv, <set>_panelext.csv |
| `results_tables setA, threshold-subset, per-set, exact, const, horizon` | setA_policies.csv, setA_gaps_af.csv, setA_seeds.csv, setA_summary.json, threshold_subset.json, learner_tests_by_set.csv, breakthroughs_by_set.csv, exact_gaps.csv, exact_summary.json, const_summary.json, const_vectors.csv, horizon_setA.csv, horizon_sets.csv |
| `regime_tests` | eval/stats/regime_tests.json |
| `by_set` | by_set.csv |
| `threshold_analysis (after regime_tests)` | setC_threshold.csv, setC_threshold.json |
| `meanfield_summary` | mf_fig3.csv, mf_table_S1_2.csv |
| `behavior summary, agreement, decomposition` | behavior_arms.csv, behavior_epoch_profile.csv, agreement.csv, decomposition.csv |
| `repeat_doses summary` | repeat_doses.json |
| `guidance_tests --family <name> (reads file dates)` | eval/guidance/<name>.json |
| `amendment_tests` | eval/guidance/amend_h_T21a.json, amend_i_PMLP.json |
| `guidance_export pattern, intervals (reads file dates)` | pattern.csv, pattern_rho.csv, design_intervals.csv, srule4_ci.json |
| `descriptive overview, items` | descriptive_u8.csv, descriptive_items.json |
| `curves_r1 (and curves_r1 mw)` | curves_per_run.csv, curves_arm.csv, curves_reference.csv, curve_steps.json, curve_tests.json |
| `trust_tests --family S-TG, --family descriptive (reads file dates)` | eval/trust/S-TG.json, descriptive.json |
| `trust_explore (reads file dates)` | eval/trust/TGI10x.json |
| `trust_extra pool-time, train-facts, split, intervals (reads file dates)` | label_time.json, trust_train_facts.json, trust_extra.json |
| `encoder_tests` | encoder.csv, rewiring.csv |
| `robustness` | robust.json, robust_change.csv, robust_gap_af.csv, robust_variants.csv |
| `case_analysis report --calib 163f9d (reads file dates)` | eval/case/163f9d/report/ |
| `case_claims` | case_claims.json |
| `r53_analyses heldout, heldout --rules, byset, threshold, case (after the modules above; reads file dates)` | r53_heldout_panel.csv, r53_heldout_contrasts.csv, r53_heldout_decomposition.csv, r53_heldout_panel_rules.csv, r53_byset10.csv, r53_threshold_ci.csv, r53_case4.csv, r53_case_mechanism.csv |
| `r2p_setA setA, exact, const (after r53_analyses)` | r2p_setA_policies.csv, r2p_setA_gaps_af.csv, r2p_setA_seeds.csv, r2p_setA_exact_gaps.csv, r2p_setA_const_vectors.csv |
| `r2p_sets byset, regime, threshold, panels (after r53_analyses)` | r2p_sets_byset.csv, r2p_sets_regime.csv, r2p_sets_threshold.csv, r2p_sets_setC_bins.csv, r2p_sets_panels.csv, r2p_sets_setA.csv, r2p_sets_threshold_subset.csv |
| `r2p_first gf, overview (reads file dates)` | r2p_first_firsttest_tg.json, r2p_first_pattern.csv, r2p_first_overview.csv |
| `r2p_robust (no subcommand)` | r2p_robust_change.csv, r2p_robust_gap_af.csv, r2p_robust_variants.csv, r2p_robust_rewiring.csv |
| `r2p_behavior summary, agreement, decomposition` | r2p_behavior_arms.csv, r2p_behavior_epoch_profile.csv, r2p_behavior_agreement.csv, r2p_behavior_decomposition.csv |

## 6. Trained weights

`weights/ppo_<run>/` holds the checkpoint of each run that was chosen on the validation set V (its lowest mean cost on V: the planner's net cost, or the provision-cost view for `T21a_s1`-`T21a_s3`); `eval/selection/ppo_<run>.json` names it. Every evaluation of the article uses this checkpoint. A checkpoint holds `algorithm`, `policy_state_dict`, `config` (the PPO settings and the training settings, with the seed) and `timesteps_collected`; it loads with `rl.policies.TrainedPolicy.from_checkpoint`. The optimizer state is not kept, so a training run cannot resume from these files. The table gives, per arm, the seeds and the steps of the chosen checkpoints, agent by agent.

| Runs | Name in the article | Seeds | Chosen checkpoints (steps) |
|---|---|---|---|
| `G_s1`-`G_s5` | Guided PPO (decaying-weight design, H = 10 teacher), agents 1-5 | 101, 102, 103, 104, 105 | 120832, 151552, 120832, 141312, 141312 |
| `GN_s1`-`GN_s5` | Guided PPO, agents 6-10 | 106, 107, 108, 109, 110 | 120832, 141312, 131072, 151552, 151552 |
| `P_s1`-`P_s5` | Pure PPO, agents 1-5 | 201, 202, 203, 204, 205 | 61440, 40960, 40960, 10240, 151552 |
| `PN_s1`-`PN_s5` | Pure PPO, agents 6-10 | 206, 207, 208, 209, 210 | 110592, 20480, 51200, 71680, 131072 |
| `GH_s1`-`GH_s5` | Guided PPO (H = 30 teacher) | 621, 622, 623, 624, 625 | 51200, 40960, 51200, 110592, 90112 |
| `TGI30_s1`-`TGI30_s10` | Trust-gated PPO (trust-gated guidance, H = 30 teacher) | 811, 812, 813, 814, 815, 816, 817, 818, 819, 820 | 40960, 151552, 110592, 90112, 40960, 90112, 40960, 100352, 81920, 51200 |
| `TGI10x_s1`-`TGI10x_s10` | Trust-gated PPO (H = 10 teacher), exploratory | 801, 802, 803, 804, 805, 806, 807, 808, 809, 810 | 141312, 100352, 51200, 141312, 81920, 61440, 100352, 100352, 71680, 120832 |
| `SH150_s1`-`SH150_s5` | Potential-guided PPO | 601, 602, 603, 604, 605 | 120832, 51200, 141312, 61440, 141312 |
| `PRIOR150_s1`-`PRIOR150_s5` | No-teacher control | 611, 612, 613, 614, 615 | 151552, 151552, 141312, 110592, 141312 |
| `PENT05_s1`-`PENT05_s3` | Tuned pure PPO (entropy coefficient 0.05) | 500, 503, 504 | 131072, 51200, 10240 |
| `PLR3_s1` | Pure PPO, learning rate 3e-4 | 501 | 141312 |
| `PEP4_s1` | Pure PPO, fewer, larger updates | 502 | 151552 |
| `T21a_s1`-`T21a_s3` | Pure PPO, provision-cost reward | 701, 702, 703 | 110592, 141312, 141312 |
| `KLc_s1`-`KLc_s3` | Constant weight (design comparison) | 301, 302, 303 | 61440, 90112, 10240 |
| `BCT_s1`-`BCT_s3` | Behavior cloning, then PPO (design comparison) | 381, 382, 383 | 40960, 51200, 40960 |
| `DAG_s1`-`DAG_s3` | Imitation only (design comparison) | 321, 322, 323 | 20480, 20480, 20480 |
| `KICK_s1`-`KICK_s3` | Kickstarting form (design comparison) | 391, 392, 393 | 100352, 51200, 30720 |
| `SHAPE_s1`-`SHAPE_s3` | Shaping (design comparison) | 396, 397, 398 | 51200, 30720, 100352 |
| `NOISY_s1`-`NOISY_s3` | Teacher with label errors (design comparison) | 331, 332, 333 | 90112, 71680, 81920 |
| `PRIOR_s1`-`PRIOR_s3` | Fixed prior (design comparison) | 371, 372, 373 | 90112, 100352, 100352 |
| `LAM03_s1`-`LAM03_s2` | Initial weight 0.3 (guidance setting) | 401, 402 | 100352, 100352 |
| `LAM3_s1`-`LAM3_s2` | Initial weight 3 (guidance setting) | 411, 412 | 30720, 100352 |
| `ANN30_s1`-`ANN30_s2` | End of the decay at 30,000 steps (guidance setting) | 421, 422 | 51200, 100352 |
| `ANN80_s1`-`ANN80_s2` | End of the decay at 80,000 steps (guidance setting) | 431, 432 | 61440, 40960 |
| `TEMP05_s1`-`TEMP05_s2` | Temperature 0.5 (guidance setting) | 441, 442 | 71680, 100352 |
| `TEMP2_s1`-`TEMP2_s2` | Temperature 2 (guidance setting) | 451, 452 | 90112, 100352 |
| `MLP_s1`-`MLP_s5` | No edges (encoder comparison) | 341, 342, 343, 344, 345 | 20480, 100352, 90112, 81920, 100352 |
| `MLPDEG_s1`-`MLPDEG_s3` | No edges, node degree (encoder comparison) | 351, 352, 353 | 30720, 100352, 100352 |
| `GAT_s1`-`GAT_s3` | Graph attention (encoder comparison) | 361, 362, 363 | 40960, 100352, 90112 |
| `PMLP_s1`-`PMLP_s3` | Pure PPO, no edges (encoder comparison) | 711, 712, 713 | 100352, 71680, 90112 |

The checkpoints at matched steps of the comparisons at 100,000 steps are `weights/ppo_G_s1/checkpoint_100352.pt` to `weights/ppo_G_s5/checkpoint_100352.pt` (labels `G100_s1` to `G100_s5`: Guided PPO at 100,352 steps) and `weights/ppo_P_s5/checkpoint_61440.pt` (label `P100_s5`: pure-PPO agent 5, chosen under the 100,000-step cap). The two agents of the submitted version are in `outputs/checkpoints/` (section 3).
