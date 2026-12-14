"""
Configuration dataclasses for RL training with GNN-based policy.

Supports PPO and TD3 algorithms.
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class PPOConfig:
    """PPO algorithm hyperparameters."""

    # Core PPO parameters
    learning_rate: float = 3e-4
    n_steps: int = 128               # Steps per rollout
    batch_size: int = 64             # Mini-batch size
    n_epochs: int = 10               # PPO epochs per rollout
    gamma: float = 0.99              # Discount factor
    gae_lambda: float = 0.95         # GAE lambda
    clip_range: float = 0.2          # PPO clip ratio
    clip_range_vf: Optional[float] = None  # Value function clip (None = no clip)

    # Loss coefficients
    vf_coef: float = 0.5             # Value function loss coefficient
    ent_coef: float = 0.01           # Entropy bonus coefficient
    max_grad_norm: float = 0.5       # Gradient clipping norm

    # Network architecture
    hidden_dim: int = 128            # GNN hidden dimension
    num_gnn_layers: int = 2          # Number of GCN layers
    global_feature_dim: int = 8      # Global feature dimension
    dropout: float = 0.1             # Dropout rate
    shared_encoder: bool = False     # If True, share GNN encoder between actor and critic

    # Training settings
    normalize_advantage: bool = True
    target_kl: Optional[float] = None  # Early stopping KL threshold

    # Learning rate schedule
    lr_schedule: str = "constant"    # "constant" or "linear"
    lr_end: float = 0.0              # Final learning rate for linear schedule (as fraction of initial)

    # KL regularization (heuristic guidance)
    use_kl_regularization: bool = False  # Enable KL regularization with heuristic
    kl_coef: float = 1.0             # Initial KL coefficient (lambda)
    kl_coef_end: float = 0.0         # Final KL coefficient (for annealing)
    kl_schedule: str = "linear"      # "constant", "linear", or "exponential"
    kl_anneal_fraction: float = 1.0  # Fraction of training over which to anneal (0.8 = anneal over 80%)
    heuristic_horizon: int = 10      # Horizon for multi-step heuristic
    heuristic_temperature: float = 1.0  # Temperature for softening heuristic actions

    # Debugging
    log_gradient_norms: bool = False  # Log gradient norms for policy/entropy/KL losses (slower)

    # Revision-1 options. The defaults reproduce the published code path.
    encoder: str = "gcn"             # "gcn", "mlp" (no edges, same parameter count), "mlp_deg" (no edges + degree), "gat"
    batched_kl_probs: bool = False   # Take KL probabilities from the batched forward pass (faster)
    graph_batch_size: int = 8        # Graphs per forward pass in the update (speed only)
    guidance_loss: str = "reverse_kl"  # "reverse_kl" (published) or "cross_entropy" (imitation loss on teacher actions)
    imitation_until: int = 0         # Before this many steps: guidance loss + value loss only (no PPO surrogate)
    teacher_flip_prob: float = 0.0   # Flip each teacher label with this probability (a teacher with errors)
    teacher_prior_prob: Optional[float] = None  # Replace the teacher by a state-independent target P(free) = q
    imitation_teacher_acts: bool = False  # In the imitation phase, execute the teacher's action (behaviour cloning)
    shaping: bool = False            # Potential-based reward shaping with Phi(s) = -(teacher's lookahead cost)/N


@dataclass
class TD3Config:
    """TD3 algorithm hyperparameters."""

    # Learning rates
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    # TD3 core parameters
    gamma: float = 0.99              # Discount factor
    tau: float = 0.005               # Soft update coefficient for target networks
    policy_delay: int = 2            # Update actor every N critic updates

    # Exploration noise
    exploration_noise: float = 0.1   # Gaussian noise std for exploration
    target_noise: float = 0.2        # Noise added to target actions
    noise_clip: float = 0.5          # Clip range for target noise

    # Replay buffer
    buffer_size: int = 1_000_000     # Replay buffer capacity
    batch_size: int = 256            # Mini-batch size for training
    learning_starts: int = 10_000    # Steps before training begins (warm-up)
    update_every: int = 4            # Gradient update every N environment steps

    # Network architecture
    hidden_dim: int = 128            # GNN hidden dimension
    num_gnn_layers: int = 2          # Number of GCN layers
    dropout: float = 0.1             # Dropout rate

    # Gradient clipping
    max_grad_norm: float = 0.5       # Gradient clipping norm

    # MSE guidance loss (heuristic guidance) - uses MSE between actor output and heuristic
    use_mse_guidance: bool = False   # Enable MSE guidance with heuristic
    mse_coef: float = 0.1            # Initial MSE guidance coefficient (lambda)
    mse_coef_end: float = 0.0        # Final MSE guidance coefficient (for annealing)
    mse_schedule: str = "linear"     # "constant", "linear", or "exponential"
    mse_anneal_fraction: float = 1.0 # Fraction of training over which to anneal (0.8 = anneal over 80%)
    heuristic_horizon: int = 10      # Horizon for multi-step heuristic
    heuristic_temperature: float = 1.0  # Temperature for softening heuristic actions

    # Debugging
    log_gradient_norms: bool = False  # Log gradient norms for actor/MSE loss (slower)


@dataclass
class TrainingConfig:
    """Training loop configuration."""

    total_timesteps: int = 1_000_000
    eval_freq: int = 10000           # Evaluate every N timesteps
    eval_episodes: int = 10          # Episodes per evaluation
    checkpoint_freq: int = 50000     # Checkpoint every N timesteps
    log_interval: int = 1            # Log every N rollouts

    # Environment settings
    randomize: bool = True           # Domain randomization
    decision_interval: int = 100     # dt steps between decisions
    max_episode_steps: int = 30      # Max decisions per episode
    terminate_on_resolution: bool = True  # End episode on termination condition

    # Env-construction settings (persisted so --resume reproduces the same env layout)
    num_envs: int = 1                # Parallel environments
    sequential: bool = False         # VecEnv steps envs sequentially when True
    max_concurrent: Optional[int] = None  # Cap on concurrent VecEnv steps
    batched_gpu: bool = False        # Use fully-batched GPU environment
    nimf_training: bool = False      # NIMF deterministic surrogate environment
    save_latest: bool = False        # Also save latest.pt after every update (resume point)

    # Reproducibility
    seed: Optional[int] = 42

    # Directories
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"

    # Device
    device: str = "auto"             # "auto", "cuda", "cpu"


@dataclass
class EvalConfig:
    """Evaluation configuration."""

    num_episodes: int = 100          # Number of episodes to evaluate
    problem_dir: Optional[str] = None  # Directory with saved problems
    deterministic: bool = True       # Use deterministic actions
    save_results: bool = True        # Save evaluation results
    results_dir: str = "./eval_results"

    # Baselines to compare against
    # TODO: Customize baselines for your problem
    baselines: List[str] = field(default_factory=lambda: [
        "random", "all_high", "all_low", "fixed_initial"
    ])
