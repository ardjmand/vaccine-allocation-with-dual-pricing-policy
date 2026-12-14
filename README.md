# Vaccine allocation with dual pricing on contact networks: code and data

This repository holds the code and the data of the article "Vaccine Allocation with Dual Pricing Policy on Contact
Networks: Mean-Field Analysis and Reinforcement Learning".

In the article, a planner decides at each decision epoch of an epidemic on a contact network which population groups
get the vaccine free and which groups pay a posted price. The planner's net cost is the cost of illness plus the
provision cost of the free doses (the subsidy outlay) minus the receipts from the paid doses. The article analyzes the
problem with a mean-field approximation and trains graph neural network policies with proximal policy optimization
(PPO).

With this repository you can (1) make the figures and tables of the article and its supplement again from the stored
summaries, (2) evaluate the trained agents on the problem sets with paired episodes, and (3) train the agents again.

## Contents

The repository holds:

- the simulator of the susceptible-infected-vaccinated (SIV) model on a contact network, with price-dependent uptake
  and the free or paid designation of each group;
- the mean-field approximation and the network heuristic, which plans with the approximation over a horizon of H
  decision epochs;
- the graph neural network policy and its training: pure PPO, Guided PPO (the decaying-weight design) and
  Trust-gated PPO (trust-gated guidance);
- the instance generator, with the seed of every problem set, and the problem sets;
- the labels and costs of the label episodes of trust-gated guidance, on which Trust-gated PPO trains;
- the weights of the trained agents (118 files): the checkpoint chosen on the validation set for each of the
  110 training runs that the article and its supplement report, the six checkpoints at matched steps of the
  comparisons at 100,000 steps, and the two agents of the submitted version of the article;
- the summaries and the test results that the figure and table scripts read;
- one script for each figure and each generated table of the article and the supplement;
- the public data of the case study.

The repository does not hold:

- the per-episode results (one file per policy, problem set and instance), most training logs, the job records and
  the checkpoints that were not chosen. They take several gigabytes. The evaluation scripts write the per-episode
  results again from the stored weights and problem sets (section 2 below);
- the optimizer state of the checkpoints. The stored weights evaluate as in the article, but a training run cannot
  resume from them;
- code for analyses that the article does not report. Some code files are copies from which such code was removed.
  Some summary files record a hash of the script that wrote them; these hashes refer to the files before the removal.

`manifest.md` lists every folder and maps every figure and table to the script that makes it and the files that the
script reads.

## Layout

Run every command from `code/`.

```
code/                       all Python code
  params.py                 simulation settings and shared imports
  environment.py            the SIV simulator (graph message passing)
  environment_nimf.py       the deterministic mean-field surrogate
  train.py                  training (PPO, with the options of both guidance designs)
  generate_problem_sets.py  the generator of the benchmark sets A to E
  rl/                       Gymnasium wrapper, graph networks, PPO trainer, fixed policies, evaluation tools
  case_study/               the calibrated influenza instance (United States, 2022-23 season)
  revision1/                the experiments of the article: run definitions, problem sets, evaluation, tests,
                            summaries, case study, timing
  figures/                  one script per figure or group of tables, and the shared style
runs/                       the run root (below)
outputs/                    two inputs from the first version of the study
  checkpoints/              the two agents of the submitted version
  eval/problem_sets/        Sets A to E as first generated (read only to check that new seeds do not repeat)
data/case_study/            public data of the case study
exhibits/                   written by the figure and table scripts (not part of the repository)
```

The run root `runs/` holds:

```
problem_sets/               every problem set, as .pkl (read by the code) and .json (readable)
weights/ppo_<run>/          the stored weights of each training run
eval/selection/             ppo_<run>.json: the checkpoint chosen on the validation set V
eval/summary/               the summaries that the figure and table scripts read
eval/stats/                 the panel tests by set and the regime tests
eval/guidance/              the tests of the decaying-weight design
eval/trust/                 the tests and descriptive comparisons of trust-gated guidance
eval/case/                  the case study: calibration and report
train/logs/                 the training logs of Guided PPO that Figure 4 reads
trust/pool/                 the label episodes of trust-gated guidance
```

The code finds the run root through the environment variable `VAXREV_RUNS_ROOT`. Without it, the code uses `runs/`
next to `code/`. If you set it, give an absolute path. Evaluation and training write their outputs into the run root
(`eval/sets/`, `train/`).

## Installation

We ran every experiment with Python 3.10.9 on Windows 11. Each training run used either one NVIDIA GeForce RTX 4090
graphics card or one processor thread. Every evaluation ran on the processor. `requirements.txt` pins the versions that
we used.

1. Install PyTorch 2.7.1 for your system (CPU, or the CUDA version of your graphics card), as the PyTorch website
   describes. We used the build for CUDA 11.8.
2. Install torch-scatter 2.1.2 from the PyTorch Geometric wheel index that matches your PyTorch and CUDA versions (see
   the installation guide of PyTorch Geometric).
3. Install the other packages: `pip install -r requirements.txt`.

The figure scripts typeset their text with LaTeX (Computer Modern), so they need a LaTeX installation on the path.
The job launcher (`revision1.launcher`, with `revision1.start_detached` and `revision1.power`) and the timing module
(`revision1.timing`) use calls that exist only on Windows. The other modules run on any system with these packages.

### Quick checks

Four self-checks run on the processor, on synthetic or small inputs, and take one to two minutes each. Each prints its
checks and ends with exit code 0 when they all pass. Run them from `code/`:

```
python -B -m revision1.guidance_tests --dry-run
python -B -m revision1.repeat_doses dry-run
python -B -m revision1.case_eval dry-run --checkpoint ../outputs/checkpoints/ppo_20260519_163244/checkpoint_100352.pt
python -B -m revision1.meanfield_validation --test --out <new folder for the test output>
```

The first command checks the statistical tests of the decaying-weight design on a synthetic run root with planted
effects. The second checks the count of repeat doses, the third the paired episodes of the case study, and the fourth
the mean-field validation.

## 1. Figures and tables from the stored summaries

Each script in `code/figures/` makes one figure or a group of tables. It reads stored files only and runs no
simulation. Most scripts run as files, and seven scripts run as modules (section 4 of `manifest.md` gives the command
of each):

```
cd code
python -B figures/fig_training_curves_r1.py
python -B figures/tab_main_comparison_r53.py
python -B -m figures.tab_S14_guidance_r1
```

A figure script writes `exhibits/figures/<name>.pdf` and the plotted values to `exhibits/figures/data/<name>.csv`.
A table script writes `exhibits/tables/<name>.tex`.

Thirty of the 33 scripts run from the stored files alone. Three scripts also read per-episode results, which the
repository does not hold: `tab_S2_horizon_r1` (Tables S2.1 and S2.2), `fig_S7_sets_r1` (Figures S7.1 to S7.3; it
computes Figure S7.2 from the episodes of Set D) and `tab_S11_seeds_r1` (Tables S11.1 to S11.3; it needs the all-free
episodes of Set A). Run the evaluations that section 4 of `manifest.md` names for them (section 2 below), then run
these scripts.

We checked the scripts against the files of the article. From the stored files, the 30 scripts write files that are
identical byte for byte to those of the article; with the per-episode results of our runs, so do the other three.

## 2. Evaluate the agents with paired episodes

`revision1.evaluate_sets` evaluates one policy on one problem set. Every policy sees the same instances and, in
episode e, the same initial state and the same random numbers (the seed comes from the instance seed and e). So the
costs of two policies are paired, episode by episode. The evaluation runs on the CPU, because the random numbers of
the simulator depend on the device.

```
cd code
python -B -m revision1.evaluate_sets --set set_A_main --policy all_free
python -B -m revision1.evaluate_sets --set set_A_main --policy network_heuristic_H30
python -B -m revision1.eval_selected --run G_s1 --set set_A_main
python -B -m revision1.eval_selected --run TGI30_s1 --set X_A --episodes 10
python -B -m revision1.evaluate_sets --set set_A_main --checkpoint ../runs/weights/ppo_G_s1/checkpoint_100352.pt --label G100_s1 --episodes 5
python -B -m revision1.evaluate_sets --set set_A_main --checkpoint ../outputs/checkpoints/ppo_20260519_163244/checkpoint_100352.pt --label G_published
```

`eval_selected` takes the checkpoint of a run from `runs/eval/selection/ppo_<run>.json`: the checkpoint chosen on V,
which every evaluation of the article uses. Each command writes one file per instance to
`runs/eval/sets/<set>/test/<label>/<instance>.csv`, with one row per episode, and skips the instances that are done,
so a restart resumes. The number of episodes per instance is the default of the set (`EPISODES` in
`revision1/evaluate_sets.py`). The sets of the second test set (`X_*`) are not in `EPISODES`, so without
`--episodes` the script runs 5 episodes. Give `--episodes` as `U9_EPISODES` in `revision1/jobs.py` sets it (10 for
X_A, the three X_B sets and X_F; 5 for X_C, X_D and X_E1000). Other options: `--episode-offset` (a separate block of
episodes), `--instances` (the first n instances), `--perturb` (rewired edges, degraded information or misspecified
price sensitivity; `revision1/obs_wrappers.py` lists the specifications), `--variant` (a model variant) and `--shadow`
(also record the choice of a fixed policy). `rl/policies.py` registers the fixed policies.

We checked on our machine that these commands give the stored per-episode results exactly, in every column. The check
covered Guided PPO, pure PPO, Trust-gated PPO, the all-free baseline and the network heuristic, on instances of Set A
and of the second test set.

The modules of `code/revision1/` compute the summaries and the tests from the per-episode results; section 5 of
`manifest.md` names the module of each summary. They need every per-episode file of their sets and policies, and some
also need records that only new training runs write (section 5 of `manifest.md` names them).
`revision1/jobs.py` defines every evaluation of the article (sets, policies and episodes), so it is the list of what
to run. In `jobs.py` the six evaluations at matched steps (`G100_s1` to `G100_s5`, `P100_s5`) read their checkpoints
from `train/checkpoints/`, where a new training run writes them; to use the stored weights, give the files in
`runs/weights/`, as in the example above. Two scripts outside the queue ran the last evaluations:
`revision1.run_tg_parity` and `revision1.run_u9_rules` (section 3).

Eight modules check the dates of the per-episode files and treat a file written after a fixed date as missing:

- `revision1.guidance_tests`, `revision1.guidance_export` and `revision1.r2p_first` (`CUTOFF` of `guidance_tests`,
  16 December 2026);
- `revision1.trust_tests`, `revision1.trust_extra`, `revision1.trust_explore` and `revision1.r53_analyses` (`CUTOFF` of
  `trust_tests`, 20 December 2026);
- `revision1.case_analysis` (`FALLBACK`, 9 December 2026, and `T13_CUTOFF`, 18 December 2026).

The dates were fixed before the results were read. To run these modules on new results, change the dates in your copy.

## 3. Train an agent

`code/revision1/jobs.py` defines every training run of the article: the training recipe, the guidance options and the
seed. Supplementary Table S9.2 lists the runs (the exploratory trust-gated agents with the H = 10 teacher, seeds 801
to 810, are in Section S17).

Before you train, copy `runs/` to a new folder and set `VAXREV_RUNS_ROOT` to that folder. A new run writes its log
next to the stored logs that Figure 4 reads (the figure script then stops), and the selection and label-episode
commands below overwrite stored files.

To print the arguments of one run:

```
cd code
python -B -c "from revision1.jobs import build_jobs; print(' '.join(next(j['cmd'][1:] for j in build_jobs() if j['id'] == 'G_s1')))"
```

Run the printed arguments with `python` in front, from `code/`. The run writes the checkpoints to
`train/checkpoints/ppo_<run>/` and the logs to `train/logs/ppo_<run>/` in the run root. Then evaluate every saved
checkpoint on the validation set V, and choose the checkpoint with the lowest mean cost on V (the planner's net cost;
the provision-cost view for the runs trained on the provision-cost reward, `T21a`):

```
python -B -m revision1.validate --run ppo_G_s1
python -B -m revision1.analysis select --run ppo_G_s1
```

The second command writes `eval/selection/ppo_G_s1.json` again, now for your checkpoint. Training uses a graphics card
if one is available. Table 5 of the article gives the training times.

Trust-gated PPO trains on the label episodes in `runs/trust/pool/pool.csv`, and `train.py` checks this file against
the SHA-256 checksum in `pool_meta.json`. The stored file keeps the columns that training reads (the seed and the
labels `w_H10` and `w_H30`) and the costs of the label episodes that define the labels. To build the label episodes
again, run `python -m revision1.trust_pool --chunk K` for K = 0, ..., 59, then `python -m revision1.trust_pool
--assemble` (90,000 episodes on the CPU). The rebuilt file has more columns, so its checksum differs from that of the
stored file.

The benchmark sets A to E come from the generator of the first version, with one seed base per set:

```
python generate_problem_sets.py --out-dir <run root>/problem_sets/bench --c-blocks 5 --unique-seeds
```

`python -m revision1.make_sets` builds the validation set V, and with `--aprime`, `--extra` or `--u9` the other sets
of the article. `python -m revision1.exact_small --build` builds the small instances of the exact optimum, and
`python -m revision1.meanfield_validation --build-set` the instances of the mean-field validation.

The job launcher runs the whole queue of `revision1/jobs.py` and resumes it after an interruption (Windows only).
Start it in a new run root (set `VAXREV_RUNS_ROOT` to an empty folder) after you build the sets that the queue does
not build: the benchmark sets A to E (the generator command above), `python -m revision1.make_sets --extra` and
`python -m revision1.meanfield_validation --build-set`. `jobs.py` adds the jobs with the H = 30 teacher only when
`eval/teacher_choice.json` exists. Write this file with `python -m revision1.choose_teacher` once the three network
heuristics (H = 10, 20 and 30) have their results on V.

```
python -m revision1.launcher            # run the queue
python -m revision1.launcher --status   # print the state of every job
python -m revision1.launcher --stop     # stop the launcher and its jobs
```

Two scripts outside the queue ran the last evaluations: `revision1.run_tg_parity` (the trust-gated agents wherever
Guided PPO and pure PPO were evaluated, and pure PPO under the model variants) and `revision1.run_u9_rules` (the
rule-based policies on the second test set).

We have not checked whether training gives the stored weights bit for bit on other hardware.

## Names in the code and in the article

| In the code | In the article |
|---|---|
| `G_s1`-`G_s5`, `GN_s1`-`GN_s5` | Guided PPO (decaying-weight design; the network heuristic with H = 10 is the teacher) |
| `P_s1`-`P_s5`, `PN_s1`-`PN_s5` | Pure PPO |
| `GH_s1`-`GH_s5` | Guided PPO (H = 30 teacher) |
| `TGI30_s1`-`TGI30_s10` | Trust-gated PPO (trust-gated guidance; the network heuristic with H = 30 is the teacher) |
| `TGI10x_s1`-`TGI10x_s10` | Trust-gated PPO (H = 10 teacher), exploratory |
| `SH150`, `PRIOR150`, `PENT05` | Potential-guided PPO, No-teacher control, Tuned pure PPO |
| `KLc`, `BCT`, `DAG`, `KICK`, `SHAPE`, `NOISY`, `PRIOR` | the design comparisons of the guidance term |
| `LAM03`, `LAM3`, `ANN30`, `ANN80`, `TEMP05`, `TEMP2` | the settings of the guidance term |
| `MLP`, `MLPDEG`, `GAT`, `PMLP` | the encoder comparisons |
| `PLR3`, `PEP4`, `T21a` | other settings of pure PPO, and pure PPO trained on the provision-cost reward |
| `G100_s1`-`G100_s5`, `P100_s5` | the checkpoints at matched steps of the comparisons at 100,000 steps |
| `G_published`, `P_published` | not in the article: the guided agent and the pure-PPO agent of the submitted version, which the response to the reviewers reports |
| `network_heuristic`, `network_heuristic_H30` | Network heuristic (H = 10), Network heuristic (H = 30) |
| `all_free`, `all_paid` | All free, All paid |
| `val_V` | the validation set V |
| `set_A_main` | the benchmark (Set A) |
| `set_A_prime`, `set_B_stable`, `set_B_borderline`, `set_B_unstable`, `set_C_threshold_grid`, `set_D_topology_grid`, `set_E_scale_N1000`, `set_F_lowprev` | together, the first test set |
| `X_A`, `X_B_stable`, `X_B_borderline`, `X_B_unstable`, `X_C`, `X_D`, `X_E1000`, `X_F` | together, the second test set |
| `total_cost` | the planner's net cost |
| `U8` | the first test set (its eight sets, 704 instances) |
| `U9` | the second test set (the sets `X_*`, 704 instances) |
| `GF`, `S-prov`, `S-teach`, `S-chk`, `S-pat`, `S-rule`, `S-set`, `S-des`, `S-tune`, `S-rel`, `S-speed` | the test families of the decaying-weight design (Table 8 and Supplementary Section S14) |
| `S-TG` | the tests of trust-gated guidance (Table 6 and Supplementary Table S17.1) |
| `T+` | the instances where the network heuristic with H = 10 had a lower mean cost than all free on a separate block of episodes (episodes 200 to 209) |
| `amend_h_T21a`, `amend_i_PMLP` | two added comparisons: pure PPO trained on the provision-cost reward against all free, and pure PPO with no edges against pure PPO |
| `r53_*`, `r2p_*` | the summaries of the second test set and of Trust-gated PPO in every experiment |

Run `<arm>_s<k>` is agent k of its arm; `GN_s<k>` and `PN_s<k>` are agents 5 + k of Guided PPO and pure PPO. Section 6
of `manifest.md` gives the seed and the chosen checkpoint of every run.

Comments that cite a section of "the plan" or "the analysis plan", and data labels such as "data seen before the
analysis plan", refer to our dated analysis plan, which is not part of this repository.

## Data

`data/case_study/` holds the public data of the case study: influenza vaccination coverage and burden estimates of the
US Centers for Disease Control and Prevention, and population estimates of the US Census Bureau.
`data/case_study/raw/PROVENANCE.md` gives the source and the checksum of every file. The code generates the problem
sets and the label episodes from fixed seeds. The repository holds no personal data.

## License and citation

The code is under the MIT License (`LICENSE`). If you use the code or the data, please cite the article.
