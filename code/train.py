"""
Training script for RL algorithms (PPO or TD3) with GNN-based policy.

Usage:
    python train.py [options]

Examples:
    # PPO training (default)
    python train.py --total-timesteps 100000 --seed 42

    # TD3 training
    python train.py --algorithm td3 --total-timesteps 100000 --seed 42
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
import random

from params import device as default_device
from rl import (
    PPOConfig,
    TrainingConfig,
    VaccineAllocationGymEnv,
    VecEnv,
    GNNActorCritic,
    PPOTrainer,
)


# CLI dest -> PPOConfig field. Used to (a) build config_overrides on resume
# from only explicitly-passed args and (b) detect which CLI args back which
# algorithm hyperparameters.
_PPO_CLI_MAP = {
    'learning_rate': 'learning_rate',
    'n_steps': 'n_steps',
    'batch_size': 'batch_size',
    'n_epochs': 'n_epochs',
    'gamma': 'gamma',
    'gae_lambda': 'gae_lambda',
    'clip_range': 'clip_range',
    'vf_coef': 'vf_coef',
    'ent_coef': 'ent_coef',
    'hidden_dim': 'hidden_dim',
    'num_gnn_layers': 'num_gnn_layers',
    'dropout': 'dropout',
    'shared_encoder': 'shared_encoder',
    'lr_schedule': 'lr_schedule',
    'lr_end': 'lr_end',
    'kl_regularization': 'use_kl_regularization',
    'kl_coef': 'kl_coef',
    'kl_coef_end': 'kl_coef_end',
    'kl_schedule': 'kl_schedule',
    'kl_anneal_fraction': 'kl_anneal_fraction',
    'heuristic_horizon': 'heuristic_horizon',
    'heuristic_temperature': 'heuristic_temperature',
    'log_gradient_norms': 'log_gradient_norms',
    'encoder': 'encoder',
    'batched_kl_probs': 'batched_kl_probs',
    'graph_batch_size': 'graph_batch_size',
    'guidance_loss': 'guidance_loss',
    'imitation_until': 'imitation_until',
    'teacher_flip_prob': 'teacher_flip_prob',
    'teacher_prior_prob': 'teacher_prior_prob',
    'imitation_teacher_acts': 'imitation_teacher_acts',
    'shaping': 'shaping',
}

# CLI dest -> TD3Config field. Note: --learning-rate maps to both actor_lr and
# critic_lr because the CLI only exposes a single learning rate.
_TD3_CLI_MAP = {
    'learning_rate': ('actor_lr', 'critic_lr'),
    'gamma': 'gamma',
    'tau': 'tau',
    'policy_delay': 'policy_delay',
    'exploration_noise': 'exploration_noise',
    'target_noise': 'target_noise',
    'noise_clip': 'noise_clip',
    'buffer_size': 'buffer_size',
    'batch_size': 'batch_size',
    'learning_starts': 'learning_starts',
    'update_every': 'update_every',
    'hidden_dim': 'hidden_dim',
    'num_gnn_layers': 'num_gnn_layers',
    'dropout': 'dropout',
    'mse_guidance': 'use_mse_guidance',
    'mse_coef': 'mse_coef',
    'mse_coef_end': 'mse_coef_end',
    'mse_schedule': 'mse_schedule',
    'mse_anneal_fraction': 'mse_anneal_fraction',
    'heuristic_horizon': 'heuristic_horizon',
    'heuristic_temperature': 'heuristic_temperature',
    'log_gradient_norms': 'log_gradient_norms',
}

# CLI dest -> TrainingConfig field. Includes env-construction settings so a
# bare --resume reproduces the original run's vectorization and surrogate
# choices (num_envs, batched_gpu, nimf_training, ...).
_TRAINING_CLI_MAP = {
    'total_timesteps': 'total_timesteps',
    'eval_freq': 'eval_freq',
    'checkpoint_freq': 'checkpoint_freq',
    'randomize': 'randomize',
    'decision_interval': 'decision_interval',
    'max_episode_steps': 'max_episode_steps',
    'seed': 'seed',
    'num_envs': 'num_envs',
    'sequential': 'sequential',
    'max_concurrent': 'max_concurrent',
    'batched_gpu': 'batched_gpu',
    'nimf_training': 'nimf_training',
    'save_latest': 'save_latest',
}

# Architecture fields must match the checkpoint's saved weights exactly; they
# are taken from the checkpoint regardless of any CLI value.
_ARCH_FIELDS = {'hidden_dim', 'num_gnn_layers', 'dropout', 'shared_encoder', 'encoder'}


def _find_resume_checkpoint(checkpoint_dir: Path, device):
    """Newest readable checkpoint in checkpoint_dir, or None.

    Candidates are latest.pt and checkpoint_*.pt, ordered by their stored
    step count; a file that cannot be loaded (for example after a crash
    mid-write) is skipped.
    """
    candidates = []
    files = list(checkpoint_dir.glob("checkpoint_*.pt")) + list(checkpoint_dir.glob("latest.pt"))
    for p in files:
        try:
            # Load on the CPU; load_state_dict later moves weights and optimizer state
            ck = torch.load(p, map_location="cpu", weights_only=False)
            candidates.append((int(ck['timesteps_collected']), p.name != "latest.pt", p, ck))
        except Exception as exc:
            print(f"  Skipping unreadable checkpoint {p.name}: {exc}")
    if not candidates:
        if files:
            # Never restart from step 0 next to a run that exists: that would mix two runs
            raise RuntimeError(f"No readable checkpoint among {len(files)} files in {checkpoint_dir}")
        return None, None
    # Highest step wins; on a tie prefer the numbered checkpoint
    candidates.sort(key=lambda c: (c[0], c[1]))
    _, _, path, ck = candidates[-1]
    return str(path), ck


def _wrap_provision_reward(gym_env):
    """Provision-cost reward: also charge c_V (C_free_vax) on each paid dose. The
    episode's c_V and N are read inside the env's own step, before a VecEnv auto-reset."""
    step = gym_env.step

    def provision_step(action):
        sim = gym_env.sim_env
        c_v, n = sim.C_free_vax, sim.N
        obs, reward, terminated, truncated, info = step(action)
        return obs, reward - c_v * info["new_vaccinations_paid"] / n, terminated, truncated, info

    gym_env.step = provision_step


def _explicit_cli_args(argv):
    """Set of argparse dest names that the user explicitly passed on the command line.

    Used to distinguish "user-provided override" from "argparse default" on resume,
    so a bare `--resume` reproduces the original run exactly.
    """
    explicit = set()
    for arg in argv:
        if not arg.startswith('--'):
            continue
        name = arg[2:].split('=', 1)[0]
        dest = name.replace('-', '_')
        if dest == 'no_randomize':
            dest = 'randomize'
        explicit.add(dest)
    return explicit


def _backfill_training_args_from_checkpoint(args, explicit, checkpoint):
    """For TrainingConfig-mapped CLI args not explicitly passed, overwrite
    args.<dest> with the checkpoint value so env construction and the train()
    call use the original run's settings."""
    train_cfg = checkpoint.get('config', {}).get('training', {})
    for cli_dest, cfg_field in _TRAINING_CLI_MAP.items():
        if cli_dest in explicit:
            continue
        if cfg_field in train_cfg:
            setattr(args, cli_dest, train_cfg[cfg_field])


def _build_config_overrides(args, explicit, cli_map, ckpt_algo_cfg):
    """Build a dict of algorithm-config overrides from CLI args the user
    explicitly passed. Architecture fields are silently dropped (the network
    must match the checkpoint weights); a warning is printed if the user
    requested a different value.
    """
    overrides = {}
    for cli_dest, cfg_target in cli_map.items():
        if cli_dest not in explicit:
            continue
        cfg_fields = cfg_target if isinstance(cfg_target, tuple) else (cfg_target,)
        new_val = getattr(args, cli_dest)
        for cfg_field in cfg_fields:
            if cfg_field in _ARCH_FIELDS:
                ckpt_val = ckpt_algo_cfg.get(cfg_field)
                if ckpt_val is not None and ckpt_val != new_val:
                    print(f"  [warn] --{cli_dest.replace('_', '-')}={new_val} "
                          f"ignored: architecture must match checkpoint "
                          f"({cfg_field}={ckpt_val}).")
                continue
            overrides[cfg_field] = new_val
    return overrides


def _sync_trainer_after_resume(trainer, args, log_dir, checkpoint_dir):
    """After PPOTrainer/TD3Trainer.load_checkpoint, point the trainer's logging
    and TrainingConfig at the current run's directories and reflect any
    explicitly-passed CLI overrides for training settings. Without this:
      - new checkpoints get saved to the constructor's default path
        ("../outputs/checkpoints"), not the resumed run's subdirectory;
      - --total-timesteps / --eval-freq / --checkpoint-freq passed on the
        resume command line don't appear in trainer.training_config.
    """
    for cli_dest, cfg_field in _TRAINING_CLI_MAP.items():
        setattr(trainer.training_config, cfg_field, getattr(args, cli_dest))
    trainer.training_config.log_dir = log_dir
    trainer.training_config.checkpoint_dir = checkpoint_dir
    trainer.log_dir = Path(log_dir)
    trainer.checkpoint_dir = Path(checkpoint_dir)
    trainer.log_dir.mkdir(parents=True, exist_ok=True)
    trainer.checkpoint_dir.mkdir(parents=True, exist_ok=True)


def _print_full_config(
    trainer, args, run_name, num_params, checkpoint_dir, log_dir, resumed_from=None,
):
    """Print every CLI / TrainingConfig / algorithm-config field, including defaults.

    Uses the trainer's actual `config` / `training_config` so values reflect
    what training will use (after any checkpoint restore + explicit overrides).
    """
    bar = "=" * 70
    print("\n" + bar)
    print(f"{args.algorithm.upper()} TRAINING CONFIGURATION")
    print(bar)
    print(f"  run_name: {run_name}")
    if resumed_from is not None:
        print(f"  resumed_from: {resumed_from}")
    print(f"  checkpoint_dir: {checkpoint_dir}")
    print(f"  log_dir: {log_dir}")
    print(f"  tb_log_dir: {trainer.tb_log_dir}")
    print(f"  log_file: {trainer.log_file}")
    print(f"  device: {args.device}")
    print(f"  policy_parameters: {num_params:,}")
    if resumed_from is not None:
        tb_exists = trainer.tb_log_dir is not None and Path(trainer.tb_log_dir).exists()
        if tb_exists:
            print(f"  TensorBoard: appending to existing log dir "
                  f"({trainer.tb_log_dir}); plots will be continuous.")
        else:
            print(f"  TensorBoard: original log dir not present on disk; "
                  f"creating fresh event files in {trainer.tb_log_dir}.")

    print("\n  -- TrainingConfig --")
    for name, val in vars(trainer.training_config).items():
        print(f"    {name}: {val}")

    print(f"\n  -- {args.algorithm.upper()}Config --")
    for name, val in vars(trainer.config).items():
        print(f"    {name}: {val}")
    print(bar + "\n")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train RL agent (PPO or TD3) with GNN policy"
    )

    # Algorithm selection
    parser.add_argument(
        "--algorithm", type=str, default="ppo", choices=["ppo", "td3"],
        help="RL algorithm to use (default: ppo)"
    )

    # Training settings
    parser.add_argument(
        "--total-timesteps", type=int, default=1_000_000,
        help="Total timesteps to train (default: 1000000)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )

    # Environment settings
    parser.add_argument(
        "--randomize", action="store_true", default=True,
        help="Use domain randomization (default: True)"
    )
    parser.add_argument(
        "--no-randomize", action="store_false", dest="randomize",
        help="Disable domain randomization"
    )
    parser.add_argument(
        "--decision-interval", type=int, default=100,
        help="Timesteps between RL decisions (default: 100)"
    )
    parser.add_argument(
        "--max-episode-steps", type=int, default=30,
        help="Maximum decisions per episode (default: 30)"
    )
    parser.add_argument(
        "--num-envs", type=int, default=1,
        help="Number of parallel environments (default: 1)"
    )
    parser.add_argument(
        "--sequential", action="store_true", default=False,
        help="Run environments sequentially"
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=None,
        help="Max environments to step concurrently"
    )
    parser.add_argument(
        "--batched-gpu", action="store_true", default=False,
        help="Use fully batched GPU environment for faster training (requires fixed N=1000, K=5)"
    )
    parser.add_argument(
        "--nimf-training", action="store_true", default=False,
        help="Train on a deterministic NIMF surrogate (eq_SIV_complete) to denoise the reward signal. "
             "Evaluation always uses the stochastic env. Not compatible with --batched-gpu."
    )

    # PPO hyperparameters
    parser.add_argument(
        "--learning-rate", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)"
    )
    parser.add_argument(
        "--n-steps", type=int, default=128,
        help="Steps per rollout (default: 128)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Mini-batch size (default: 64)"
    )
    parser.add_argument(
        "--n-epochs", type=int, default=10,
        help="PPO epochs per rollout (default: 10)"
    )
    parser.add_argument(
        "--gamma", type=float, default=0.99,
        help="Discount factor (default: 0.99)"
    )
    parser.add_argument(
        "--gae-lambda", type=float, default=0.95,
        help="GAE lambda (default: 0.95)"
    )
    parser.add_argument(
        "--clip-range", type=float, default=0.2,
        help="PPO clip range (default: 0.2)"
    )
    parser.add_argument(
        "--vf-coef", type=float, default=0.5,
        help="Value function coefficient (default: 0.5)"
    )
    parser.add_argument(
        "--ent-coef", type=float, default=0.01,
        help="Entropy coefficient (default: 0.01)"
    )
    parser.add_argument(
        "--lr-schedule", type=str, default="constant", choices=["constant", "linear"],
        help="Learning rate schedule: 'constant' or 'linear' decay (default: constant)"
    )
    parser.add_argument(
        "--lr-end", type=float, default=0.0,
        help="Final learning rate as fraction of initial (0.0-1.0, default: 0.0). Only used with --lr-schedule linear"
    )

    # KL regularization with heuristic
    parser.add_argument(
        "--kl-regularization", action="store_true", default=False,
        help="Enable KL regularization with multi-step heuristic"
    )
    parser.add_argument(
        "--kl-coef", type=float, default=1.0,
        help="Initial KL coefficient (lambda) for heuristic guidance (default: 1.0)"
    )
    parser.add_argument(
        "--kl-coef-end", type=float, default=0.0,
        help="Final KL coefficient for annealing (default: 0.0)"
    )
    parser.add_argument(
        "--kl-schedule", type=str, default="linear", choices=["constant", "linear", "exponential"],
        help="KL coefficient annealing schedule (default: linear)"
    )
    parser.add_argument(
        "--kl-anneal-fraction", type=float, default=1.0,
        help="Fraction of training over which to anneal KL coef (default: 1.0, use 0.8 to end at 80%%)"
    )
    parser.add_argument(
        "--heuristic-horizon", type=int, default=10,
        help="Horizon for multi-step lookahead heuristic (default: 10)"
    )
    parser.add_argument(
        "--heuristic-temperature", type=float, default=1.0,
        help="Temperature for softening heuristic actions (default: 1.0)"
    )

    # TD3-specific hyperparameters (only used when --algorithm td3)
    parser.add_argument(
        "--tau", type=float, default=0.005,
        help="TD3: Soft update coefficient for target networks (default: 0.005)"
    )
    parser.add_argument(
        "--policy-delay", type=int, default=2,
        help="TD3: Update actor every N critic updates (default: 2)"
    )
    parser.add_argument(
        "--exploration-noise", type=float, default=0.1,
        help="TD3: Gaussian noise std for exploration (default: 0.1)"
    )
    parser.add_argument(
        "--target-noise", type=float, default=0.2,
        help="TD3: Noise added to target actions (default: 0.2)"
    )
    parser.add_argument(
        "--noise-clip", type=float, default=0.5,
        help="TD3: Clip range for target noise (default: 0.5)"
    )
    parser.add_argument(
        "--buffer-size", type=int, default=1_000_000,
        help="TD3: Replay buffer capacity (default: 1000000)"
    )
    parser.add_argument(
        "--learning-starts", type=int, default=10_000,
        help="TD3: Steps before training begins, uses heuristic for warm-up (default: 10000)"
    )
    parser.add_argument(
        "--update-every", type=int, default=4,
        help="TD3: Gradient update every N environment steps (default: 4, higher = faster but less sample efficient)"
    )

    # TD3-specific MSE guidance with heuristic
    parser.add_argument(
        "--mse-guidance", action="store_true", default=False,
        help="TD3: Enable MSE guidance loss with heuristic"
    )
    parser.add_argument(
        "--mse-coef", type=float, default=0.1,
        help="TD3: Initial MSE guidance coefficient (default: 0.1)"
    )
    parser.add_argument(
        "--mse-coef-end", type=float, default=0.0,
        help="TD3: Final MSE guidance coefficient for annealing (default: 0.0)"
    )
    parser.add_argument(
        "--mse-schedule", type=str, default="linear", choices=["constant", "linear", "exponential"],
        help="TD3: MSE guidance coefficient annealing schedule (default: linear)"
    )
    parser.add_argument(
        "--mse-anneal-fraction", type=float, default=1.0,
        help="TD3: Fraction of training over which to anneal MSE coef (default: 1.0, use 0.8 to end at 80%%)"
    )
    parser.add_argument(
        "--log-gradient-norms", action="store_true", default=False,
        help="Log gradient norms for loss components to TensorBoard (slower training). PPO: policy/entropy/KL; TD3: actor/MSE"
    )

    # GNN architecture
    parser.add_argument(
        "--hidden-dim", type=int, default=128,
        help="GNN hidden dimension (default: 128)"
    )
    parser.add_argument(
        "--num-gnn-layers", type=int, default=2,
        help="Number of GCN layers (default: 2)"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1,
        help="Dropout rate (default: 0.1)"
    )
    parser.add_argument(
        "--shared-encoder", action="store_true", default=False,
        help="Use shared GNN encoder for actor and critic (default: separate encoders)"
    )
    parser.add_argument(
        "--encoder", type=str, default="gcn", choices=["gcn", "mlp", "mlp_deg", "gat"],
        help="Node encoder: 'gcn' (graph convolutions), 'mlp' (no edges, same parameter count), "
             "'mlp_deg' (no edges, node degree as input) or 'gat' (graph attention)"
    )

    # Revision-1 options (defaults reproduce the published code path)
    parser.add_argument(
        "--batched-kl-probs", action="store_true", default=False,
        help="Take KL probabilities from the batched forward pass (faster; PPO)"
    )
    parser.add_argument(
        "--graph-batch-size", type=int, default=8,
        help="Graphs per forward pass in the PPO update (speed only; default: 8)"
    )
    parser.add_argument(
        "--guidance-loss", type=str, default="reverse_kl", choices=["reverse_kl", "cross_entropy"],
        help="Guidance loss: published reverse KL to soft teacher labels, or cross-entropy imitation loss"
    )
    parser.add_argument(
        "--imitation-until", type=int, default=0,
        help="Before this many steps, train on the guidance loss and value loss only (no PPO surrogate)"
    )
    parser.add_argument(
        "--teacher-flip-prob", type=float, default=0.0,
        help="Flip each teacher label with this probability (a teacher with errors)"
    )
    parser.add_argument(
        "--teacher-prior-prob", type=float, default=None,
        help="Replace the teacher by a state-independent target P(free)=q (no-teacher control)"
    )
    parser.add_argument(
        "--imitation-teacher-acts", action="store_true", default=False,
        help="In the imitation phase, execute the teacher's action (behaviour cloning on teacher trajectories)"
    )
    parser.add_argument(
        "--shaping", action="store_true", default=False,
        help="Potential-based reward shaping with the network heuristic's lookahead cost as potential"
    )
    parser.add_argument(
        "--reward-view", type=str, default="net", choices=["net", "provision"],
        help="Training reward: planner's net cost, or provision cost (also c_V on each paid dose)"
    )
    parser.add_argument(
        "--trust-pool", type=str, default=None,
        help="Trust-gated guidance (revision1/trust_train.py): label pool pool.csv; episodes draw their seed from it"
    )
    parser.add_argument(
        "--trust-label", type=str, default=None, choices=["H10", "H30"],
        help="Trust labels of the pool: teacher horizon 10 or 30"
    )
    parser.add_argument(
        "--trust-mode", type=str, default="teacher", choices=["teacher", "prior", "random"],
        help="Trusted target: the teacher's designation, the pool's constant q (prior), or the teacher "
             "with random labels (random)"
    )
    parser.add_argument(
        "--trust-omega", type=float, default=0.0,
        help="Weight of the pull toward all-free on untrusted episodes (default: 0)"
    )
    parser.add_argument(
        "--save-latest", action="store_true", default=False,
        help="Also save latest.pt after every update (resume point)"
    )
    parser.add_argument(
        "--auto-resume", action="store_true", default=False,
        help="Resume the run named --run-name from its newest readable checkpoint "
             "(exit if it already finished); --total-timesteps is then the absolute horizon"
    )

    # Logging and checkpointing
    parser.add_argument(
        "--eval-freq", type=int, default=10000,
        help="Evaluate every N timesteps (default: 10000)"
    )
    parser.add_argument(
        "--checkpoint-freq", type=int, default=50000,
        help="Checkpoint every N timesteps (default: 50000)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="../outputs",
        help="Base output directory (default: ../outputs)"
    )
    parser.add_argument(
        "--run-name", type=str, default=None,
        help="Custom run name"
    )

    # Device
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'auto', 'cuda', or 'cpu'"
    )

    # Resume training
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--tb-log-dir", type=str, default=None,
        help="TensorBoard log directory"
    )
    parser.add_argument(
        "--log-file", type=str, default=None,
        help="JSONL log file path"
    )

    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device(device_str: str) -> torch.device:
    """Get torch device from string."""
    if device_str == "auto":
        return default_device
    return torch.device(device_str)


def create_run_directories(output_dir: str, algorithm: str = "ppo", run_name: str = None) -> tuple:
    """Create timestamped run directories with algorithm prefix."""
    if run_name is None:
        run_name = f"{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    elif not run_name.startswith(f"{algorithm}_"):
        # Add algorithm prefix if not already present
        run_name = f"{algorithm}_{run_name}"

    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints" / run_name
    log_dir = output_path / "logs" / run_name

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    return str(checkpoint_dir), str(log_dir), run_name


def main():
    args = parse_args()
    explicit = _explicit_cli_args(sys.argv[1:])

    # Get device early so the checkpoint can be loaded onto it.
    device = get_device(args.device)

    # On resume: load checkpoint once and backfill any non-explicit training
    # args (total_timesteps, decision_interval, randomize, seed, ...) with the
    # values stored in the checkpoint, so env construction and trainer.train()
    # use the original run's settings.
    checkpoint = None
    if args.algorithm == 'td3' and (args.auto_resume or args.save_latest):
        raise ValueError("--auto-resume and --save-latest support PPO only")
    if args.auto_resume:
        if args.run_name is None:
            raise ValueError("--auto-resume needs a fixed --run-name")
        auto_name = args.run_name if args.run_name.startswith(f"{args.algorithm}_") \
            else f"{args.algorithm}_{args.run_name}"
        auto_dir = Path(args.output_dir) / "checkpoints" / auto_name
        if list(auto_dir.glob("final_*.pt")):
            print(f"Run {auto_name} has already finished; nothing to do.")
            return
        if auto_dir.exists():
            found_path, found_ck = _find_resume_checkpoint(auto_dir, device)
            if found_path is not None:
                args.resume = found_path
                checkpoint = found_ck
                print(f"Auto-resume from {found_path} (step {found_ck['timesteps_collected']})")
    if args.resume:
        print(f"Loading checkpoint: {args.resume}")
        if checkpoint is None:
            checkpoint = torch.load(args.resume, map_location=device)
        ckpt_algo = checkpoint.get('algorithm')
        if ckpt_algo is not None and 'algorithm' not in explicit:
            args.algorithm = ckpt_algo
        _backfill_training_args_from_checkpoint(args, explicit, checkpoint)
    if args.reward_view != "net" and (args.batched_gpu or args.nimf_training):
        raise ValueError("--reward-view provision needs the stochastic env path (no --batched-gpu, no --nimf-training)")

    # Seed AFTER backfill so a resumed run uses the saved seed by default.
    # A resumed run continues with fresh random streams keyed by its start step.
    start_step = int(checkpoint['timesteps_collected']) if checkpoint is not None else 0
    run_seed = args.seed if args.seed is not None else 0
    if start_step > 0:
        set_seed(int(np.random.SeedSequence([run_seed, start_step]).generate_state(1)[0]))
    else:
        set_seed(run_seed)
    env_seed = int(np.random.SeedSequence([run_seed, start_step, 1]).generate_state(1)[0])

    print(f"Using device: {device}")
    print(f"Algorithm: {args.algorithm.upper()}")

    # Create run directories
    if args.resume:
        checkpoint_path = Path(args.resume)
        run_name = checkpoint_path.parent.name
        output_path = Path(args.output_dir)
        checkpoint_dir = str(checkpoint_path.parent)
        log_dir = str(output_path / "logs" / run_name)
        print(f"Resuming run: {run_name}")
    else:
        checkpoint_dir, log_dir, run_name = create_run_directories(
            args.output_dir, args.algorithm, args.run_name
        )
        print(f"Starting new run: {run_name}")

    print(f"  Checkpoint dir: {checkpoint_dir}")
    print(f"  Log dir: {log_dir}")

    # Trust-gated guidance is recorded next to the checkpoints too (no file = no gate)
    trust = None
    if args.trust_pool:
        from revision1.trust_train import TrustGate
        trust = TrustGate(args)
    elif (Path(checkpoint_dir) / "trust_config.json").exists():
        raise ValueError(f"Run {run_name} was trained with trust-gated guidance (trust_config.json)")
    elif explicit & {"trust_label", "trust_mode", "trust_omega"}:
        raise ValueError("--trust-label, --trust-mode and --trust-omega need --trust-pool")

    # The reward view is recorded next to the checkpoints (no file = net cost)
    view_file = Path(checkpoint_dir) / "reward_view.json"
    if args.resume or view_file.exists():
        recorded = json.loads(view_file.read_text())["reward_view"] if view_file.exists() else "net"
        if recorded != args.reward_view:
            raise ValueError(f"Run {run_name} was trained with --reward-view {recorded}")
    elif args.reward_view != "net":
        view_file.write_text(json.dumps({"reward_view": args.reward_view}))

    # Create training config (shared between algorithms). Env-construction
    # settings (num_envs, batched_gpu, ...) are stored here too so the
    # checkpoint records them and --resume can reproduce the original layout.
    training_config = TrainingConfig(
        total_timesteps=args.total_timesteps,
        eval_freq=args.eval_freq,
        checkpoint_freq=args.checkpoint_freq,
        randomize=args.randomize,
        decision_interval=args.decision_interval,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
        num_envs=args.num_envs,
        sequential=args.sequential,
        max_concurrent=args.max_concurrent,
        batched_gpu=args.batched_gpu,
        nimf_training=args.nimf_training,
        save_latest=args.save_latest,
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
    )

    # Create environment (TD3 only supports single env for now)
    if args.algorithm == 'td3' and (args.num_envs > 1 or args.batched_gpu):
        print("Warning: TD3 currently only supports single environment. Using num_envs=1.")
        args.num_envs = 1
        args.batched_gpu = False

    if args.nimf_training and args.batched_gpu:
        raise ValueError("--nimf-training is not supported with --batched-gpu. Use --num-envs 1 or >1 (vec env path).")

    if args.batched_gpu:
        from rl.batched_env import BatchedVaccineEnvironment
        from params import env_params_range
        N = env_params_range["N"][0]
        K = env_params_range["K"][0]
        print(f"Creating BATCHED GPU environment with {args.num_envs} envs (N={N}, K={K})...")
        env = BatchedVaccineEnvironment(
            num_envs=args.num_envs,
            N=N,
            K=K,
            decision_interval=args.decision_interval,
            max_episode_steps=args.max_episode_steps,
            randomize=args.randomize,
            terminate_on_eradication=False,
            device=device,
        )
    elif args.num_envs > 1:
        mode_str = "sequential" if args.sequential else f"max_concurrent={args.max_concurrent or args.num_envs}"
        print(f"Creating vectorized environment with {args.num_envs} envs ({mode_str})...")
        env = VecEnv(
            num_envs=args.num_envs,
            randomize=args.randomize,
            decision_interval=args.decision_interval,
            max_episode_steps=args.max_episode_steps,
            terminate_on_eradication=False,
            sequential=args.sequential,
            max_concurrent=args.max_concurrent,
            use_nimf=args.nimf_training,
            seed=env_seed,
        )
    else:
        print("Creating environment...")
        env = VaccineAllocationGymEnv(
            randomize=args.randomize,
            decision_interval=args.decision_interval,
            max_episode_steps=args.max_episode_steps,
            terminate_on_eradication=False,
            device=device,
            use_nimf=args.nimf_training,
            auto_seed_base=env_seed,
        )

    if args.reward_view == "provision":
        print("Reward view: provision cost (c_V charged on paid doses too)")
        for gym_env in (env.envs if isinstance(env, VecEnv) else [env]):
            _wrap_provision_reward(gym_env)
    if trust is not None:
        trust.wrap_envs(env, env_seed)

    # Algorithm-specific setup
    if args.algorithm == 'ppo':
        trainer = _setup_ppo(
            args, env, device, training_config, log_dir, checkpoint_dir, run_name,
            explicit=explicit, checkpoint=checkpoint,
        )
    elif args.algorithm == 'td3':
        trainer = _setup_td3(
            args, env, device, training_config, log_dir, checkpoint_dir, run_name,
            explicit=explicit, checkpoint=checkpoint,
        )
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")
    if trust is not None:
        trust.attach(trainer, checkpoint_dir, start_step)

    # Train
    try:
        train_kwargs = dict(
            total_timesteps=args.total_timesteps,
            eval_freq=args.eval_freq,
            checkpoint_freq=args.checkpoint_freq,
            verbose=True,
        )
        if args.auto_resume:
            train_kwargs['absolute'] = True  # stop at the same step as an uninterrupted run
        results = trainer.train(**train_kwargs)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"  Total timesteps: {results['total_timesteps']:,}")
        print(f"  Total episodes: {results['total_episodes']:,}")
        print(f"  Total time: {results['total_time']:.1f} seconds")
        print(f"  Final checkpoint: {results['final_checkpoint']}")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        checkpoint_path = trainer.save_checkpoint(prefix="interrupted")
        print(f"Saved checkpoint: {checkpoint_path}")


def _setup_ppo(
    args, env, device, training_config, log_dir, checkpoint_dir, run_name,
    explicit=None, checkpoint=None,
):
    """Setup PPO training. On resume, only CLI args the user explicitly passed
    override the checkpoint's PPOConfig; everything else is taken verbatim from
    the checkpoint so the resumed run reproduces the original configuration."""
    explicit = explicit or set()

    print("Creating GNN actor-critic policy (PPO)...")

    if args.resume:
        ckpt_config = checkpoint.get('config', {}).get('ppo', {})
        hidden_dim = ckpt_config.get('hidden_dim', args.hidden_dim)
        num_gnn_layers = ckpt_config.get('num_gnn_layers', args.num_gnn_layers)
        dropout = ckpt_config.get('dropout', args.dropout)
        shared_encoder = ckpt_config.get('shared_encoder', True)
        encoder = ckpt_config.get('encoder', 'gcn')
        print(f"  Architecture from checkpoint: hidden_dim={hidden_dim}, "
              f"num_gnn_layers={num_gnn_layers}, dropout={dropout}, "
              f"shared_encoder={shared_encoder}, encoder={encoder}")
    else:
        hidden_dim = args.hidden_dim
        num_gnn_layers = args.num_gnn_layers
        dropout = args.dropout
        shared_encoder = args.shared_encoder
        encoder = args.encoder

    policy = GNNActorCritic(
        hidden_dim=hidden_dim,
        num_gnn_layers=num_gnn_layers,
        dropout=dropout,
        shared_encoder=shared_encoder,
        encoder=encoder,
    )

    num_params = sum(p.numel() for p in policy.parameters())

    if args.resume:
        ckpt_config = checkpoint.get('config', {}).get('ppo', {})
        config_overrides = _build_config_overrides(
            args, explicit, _PPO_CLI_MAP, ckpt_config,
        )
        if config_overrides:
            print(f"  Config overrides from explicit CLI args: {config_overrides}")
        else:
            print("  No CLI overrides; using PPOConfig from checkpoint verbatim.")
        trainer = PPOTrainer.load_checkpoint(
            path=args.resume,
            env=env,
            policy=policy,
            device=device,
            tb_log_dir=args.tb_log_dir,
            log_file=args.log_file,
            checkpoint=checkpoint,
            config_overrides=config_overrides,
        )
        _sync_trainer_after_resume(trainer, args, log_dir, checkpoint_dir)
    else:
        ppo_config = PPOConfig(
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            vf_coef=args.vf_coef,
            ent_coef=args.ent_coef,
            hidden_dim=args.hidden_dim,
            num_gnn_layers=args.num_gnn_layers,
            dropout=args.dropout,
            lr_schedule=args.lr_schedule,
            lr_end=args.lr_end,
            shared_encoder=args.shared_encoder,
            use_kl_regularization=args.kl_regularization,
            kl_coef=args.kl_coef,
            kl_coef_end=args.kl_coef_end,
            kl_schedule=args.kl_schedule,
            kl_anneal_fraction=args.kl_anneal_fraction,
            heuristic_horizon=args.heuristic_horizon,
            heuristic_temperature=args.heuristic_temperature,
            log_gradient_norms=args.log_gradient_norms,
            encoder=args.encoder,
            batched_kl_probs=args.batched_kl_probs,
            graph_batch_size=args.graph_batch_size,
            guidance_loss=args.guidance_loss,
            imitation_until=args.imitation_until,
            teacher_flip_prob=args.teacher_flip_prob,
            teacher_prior_prob=args.teacher_prior_prob,
            imitation_teacher_acts=args.imitation_teacher_acts,
            shaping=args.shaping,
        )
        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=ppo_config,
            training_config=training_config,
            device=device,
            log_dir=log_dir,
            checkpoint_dir=checkpoint_dir,
            tb_log_dir=args.tb_log_dir,
            log_file=args.log_file,
        )

    _print_full_config(
        trainer, args, run_name, num_params, checkpoint_dir, log_dir,
        resumed_from=args.resume,
    )

    return trainer


def _setup_td3(
    args, env, device, training_config, log_dir, checkpoint_dir, run_name,
    explicit=None, checkpoint=None,
):
    """Setup TD3 training. On resume, only explicitly-passed CLI args override
    the checkpoint's TD3Config; everything else is taken verbatim from the
    checkpoint."""
    from rl import TD3Config, TD3ActorCritic, TD3Trainer

    explicit = explicit or set()

    print("Creating TD3 actor-critic networks...")

    if args.resume:
        ckpt_config = checkpoint.get('config', {}).get('td3', {})
        hidden_dim = ckpt_config.get('hidden_dim', args.hidden_dim)
        num_gnn_layers = ckpt_config.get('num_gnn_layers', args.num_gnn_layers)
        dropout = ckpt_config.get('dropout', args.dropout)
        print(f"  Architecture from checkpoint: hidden_dim={hidden_dim}, "
              f"num_gnn_layers={num_gnn_layers}, dropout={dropout}")
    else:
        hidden_dim = args.hidden_dim
        num_gnn_layers = args.num_gnn_layers
        dropout = args.dropout

    actor_critic = TD3ActorCritic(
        hidden_dim=hidden_dim,
        num_gnn_layers=num_gnn_layers,
        dropout=dropout,
    )

    num_params = sum(p.numel() for p in actor_critic.parameters())

    if args.resume:
        ckpt_config = checkpoint.get('config', {}).get('td3', {})
        config_overrides = _build_config_overrides(
            args, explicit, _TD3_CLI_MAP, ckpt_config,
        )
        if config_overrides:
            print(f"  Config overrides from explicit CLI args: {config_overrides}")
        else:
            print("  No CLI overrides; using TD3Config from checkpoint verbatim.")
        trainer = TD3Trainer.load_checkpoint(
            path=args.resume,
            env=env,
            actor_critic=actor_critic,
            device=device,
            tb_log_dir=args.tb_log_dir,
            log_file=args.log_file,
            checkpoint=checkpoint,
            config_overrides=config_overrides,
        )
        _sync_trainer_after_resume(trainer, args, log_dir, checkpoint_dir)
    else:
        td3_config = TD3Config(
            actor_lr=args.learning_rate,
            critic_lr=args.learning_rate,
            gamma=args.gamma,
            tau=args.tau,
            policy_delay=args.policy_delay,
            exploration_noise=args.exploration_noise,
            target_noise=args.target_noise,
            noise_clip=args.noise_clip,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            learning_starts=args.learning_starts,
            update_every=args.update_every,
            hidden_dim=args.hidden_dim,
            num_gnn_layers=args.num_gnn_layers,
            dropout=args.dropout,
            use_mse_guidance=args.mse_guidance,
            mse_coef=args.mse_coef,
            mse_coef_end=args.mse_coef_end,
            mse_schedule=args.mse_schedule,
            mse_anneal_fraction=args.mse_anneal_fraction,
            heuristic_horizon=args.heuristic_horizon,
            heuristic_temperature=args.heuristic_temperature,
            log_gradient_norms=args.log_gradient_norms,
        )
        trainer = TD3Trainer(
            env=env,
            actor_critic=actor_critic,
            config=td3_config,
            training_config=training_config,
            device=device,
            log_dir=log_dir,
            checkpoint_dir=checkpoint_dir,
            tb_log_dir=args.tb_log_dir,
            log_file=args.log_file,
        )

    _print_full_config(
        trainer, args, run_name, num_params, checkpoint_dir, log_dir,
        resumed_from=args.resume,
    )

    return trainer


if __name__ == "__main__":
    main()
