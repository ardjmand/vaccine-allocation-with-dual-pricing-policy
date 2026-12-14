"""
Custom PPO trainer for GNN-based policy.

Implements Proximal Policy Optimization with:
- Clipped surrogate objective
- Value function loss
- Entropy bonus
- GAE advantage estimation
- Periodic checkpointing and logging
- TensorBoard integration for live training curves

This module is largely problem-agnostic. Main customization points are
in the TensorBoard logging section.
"""

import os
import sys
import time
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

from .config import PPOConfig, TrainingConfig
from .gym_env import VaccineAllocationGymEnv
from .vec_env import VecEnv
from .gnn_networks import GNNActorCritic
from .rollout_buffer import RolloutBuffer, EpisodeBuffer, StepMetricsBuffer
from .policies import MultiStepNetworkHeuristicPolicy

# Import batched env (may not be available)
try:
    from .batched_env import BatchedVaccineEnvironment
    BATCHED_ENV_AVAILABLE = True
except ImportError:
    BATCHED_ENV_AVAILABLE = False
    BatchedVaccineEnvironment = None


class PPOTrainer:
    """
    Custom PPO trainer for GNN-based policy.

    Features:
    - Handles variable-size graphs
    - Custom rollout collection with episode tracking
    - GAE advantage estimation
    - Clipped surrogate objective
    - Periodic checkpointing
    - Comprehensive logging
    """

    def __init__(
        self,
        env: Union[VaccineAllocationGymEnv, VecEnv, 'BatchedVaccineEnvironment'],
        policy: GNNActorCritic,
        config: PPOConfig,
        training_config: Optional[TrainingConfig] = None,
        device: Optional[torch.device] = None,
        log_dir: str = "../outputs/logs",
        checkpoint_dir: str = "../outputs/checkpoints",
        tb_log_dir: Optional[str] = None,
        log_file: Optional[str] = None,
    ):
        """
        Initialize the PPO trainer.

        Args:
            env: Gymnasium environment (single or vectorized)
            policy: GNN actor-critic network
            config: PPO hyperparameters
            training_config: Training configuration
            device: Torch device
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
            tb_log_dir: TensorBoard log directory
            log_file: JSONL log file path
        """
        self.env = env
        self.policy = policy
        self.config = config
        self.training_config = training_config or TrainingConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Check if using vectorized environment
        self.is_vec_env = isinstance(env, VecEnv) or (BATCHED_ENV_AVAILABLE and isinstance(env, BatchedVaccineEnvironment))
        self.is_batched_env = BATCHED_ENV_AVAILABLE and isinstance(env, BatchedVaccineEnvironment)
        self.num_envs = env.num_envs if self.is_vec_env else 1

        # Move policy to device
        self.policy = self.policy.to(self.device)

        # Optimizer
        self.optimizer = Adam(
            self.policy.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
        )

        # Learning rate scheduler
        if config.lr_schedule == "linear":
            # Linear decay from 1.0 to lr_end over total updates
            lr_end_frac = config.lr_end
            # Number of PPO updates = total_timesteps / n_steps
            num_updates = max(1, self.training_config.total_timesteps // config.n_steps)
            self.lr_scheduler = LambdaLR(
                self.optimizer,
                lr_lambda=lambda step: lr_end_frac + (1 - lr_end_frac) * max(0, 1 - step / num_updates)
            )
        else:
            self.lr_scheduler = None

        # Buffers
        self.rollout_buffer = RolloutBuffer(
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        self.episode_buffer = EpisodeBuffer(max_episodes=100)
        self.step_metrics_buffer = StepMetricsBuffer(max_steps=10000)

        # Logging
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard writer
        self.writer = None
        self.tb_log_dir = tb_log_dir
        if TENSORBOARD_AVAILABLE:
            if tb_log_dir is None:
                self.tb_log_dir = str(self.log_dir / f"tensorboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            self.writer = SummaryWriter(log_dir=self.tb_log_dir)

        # JSONL log file
        if log_file is None:
            self.log_file = str(self.log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        else:
            self.log_file = log_file

        # Training state
        self.timesteps_collected = 0
        self.episodes_completed = 0
        self.updates_performed = 0
        self.start_time = None

        # Metrics history
        self.metrics_history: List[Dict[str, float]] = []

        # Current episode tracking
        self._current_episode_rewards = [0.0] * self.num_envs
        self._current_episode_lengths = [0] * self.num_envs

        # KL regularization with heuristic policy
        self.use_kl_regularization = config.use_kl_regularization
        self.heuristic_policy = None
        self.kl_coef = config.kl_coef
        self.kl_coef_start = config.kl_coef
        self.kl_coef_end = config.kl_coef_end
        self.kl_schedule = config.kl_schedule
        self.heuristic_temperature = config.heuristic_temperature

        if self.use_kl_regularization:
            self.heuristic_policy = MultiStepNetworkHeuristicPolicy(
                horizon=config.heuristic_horizon,
                discount=config.gamma,
            )
            print(f"KL regularization enabled: kl_coef={self.kl_coef} -> {self.kl_coef_end} ({self.kl_schedule})")

        # Guidance variants (revision 1). Seeded from the run seed so label flips repeat.
        self.teacher_rng = np.random.default_rng(
            [int(self.training_config.seed or 0), 7919]
        )
        self._imitation_phase = False
        # Potential-based shaping: index of the last stored transition per env whose
        # gamma * Phi(s') term is still missing (filled when Phi(s') is known)
        self._shape_pending = {}
        if config.shaping and config.teacher_prior_prob is not None:
            raise ValueError("shaping needs the network heuristic as teacher")
        if config.guidance_loss not in ("reverse_kl", "cross_entropy"):
            raise ValueError(f"Unknown guidance_loss: {config.guidance_loss}")
        if config.teacher_prior_prob is not None and config.guidance_loss != "reverse_kl":
            raise ValueError("teacher_prior_prob needs guidance_loss='reverse_kl'")
        if not config.use_kl_regularization and (
                config.imitation_until > 0 or config.teacher_flip_prob > 0
                or config.teacher_prior_prob is not None or config.shaping or config.imitation_teacher_acts):
            raise ValueError("imitation_until, teacher_flip_prob and teacher_prior_prob need "
                             "use_kl_regularization (the teacher labels come from the KL heuristic)")

    def _get_heuristic_action_batched(self, obs: Dict[str, Any], env_idx: int) -> np.ndarray:
        """
        Get heuristic action for a single environment in batched mode.

        For batched environments, this requires creating a temporary view
        of the environment state. Currently returns a simple heuristic
        based on observation data.
        """
        # For batched environments, we use a simplified heuristic based on observation
        # The full multi-step heuristic requires access to the actual environment
        # We'll fall back to computing a score-based decision from the observation

        K = obs.get('num_groups', 5)
        group_params = obs.get('group_params', None)

        if group_params is None:
            # Fallback: return all-paid
            return np.zeros(K, dtype=np.int32)

        # Simple heuristic: make groups free if they have high price sensitivity (d)
        # or high transmission rate (beta)
        # group_params shape: [K, GROUP_PARAM_DIM] where GROUP_PARAM_D = 3, GROUP_PARAM_BETA = 0
        if isinstance(group_params, torch.Tensor):
            group_params = group_params.cpu().numpy()

        betas = group_params[:, 0]  # GROUP_PARAM_BETA
        d_values = group_params[:, 3]  # GROUP_PARAM_D

        # Score = beta * d (high transmission and price sensitive = prioritize free)
        scores = betas * d_values

        # Make top half free based on score
        n_free = max(1, K // 2)
        top_indices = np.argsort(scores)[-n_free:]

        action = np.zeros(K, dtype=np.int32)
        action[top_indices] = 1
        return action

    def _compute_gradient_norm(self, params) -> float:
        """Compute total gradient norm across parameters."""
        total_norm = 0.0
        for p in params:
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5

    def _update_kl_coef(self, progress: float) -> None:
        """
        Update KL coefficient based on training progress.

        Annealing spans kl_anneal_fraction of training (e.g., 0.8 = anneal over
        first 80%, then stay at end value for remaining 20%).

        Args:
            progress: Training progress in [0, 1] (timesteps_collected / total_timesteps)
        """
        if not self.use_kl_regularization:
            return

        # Scale progress by anneal fraction
        anneal_fraction = self.config.kl_anneal_fraction
        scaled_progress = progress / max(anneal_fraction, 1e-8)
        scaled_progress = min(1.0, scaled_progress)  # Clamp to 1.0 after annealing phase ends

        if self.kl_schedule == "constant":
            self.kl_coef = self.kl_coef_start
        elif self.kl_schedule == "linear":
            # Linear interpolation from start to end
            self.kl_coef = self.kl_coef_start + (self.kl_coef_end - self.kl_coef_start) * scaled_progress
        elif self.kl_schedule == "exponential":
            # Exponential decay from start to end
            # kl_coef = start * (end/start)^progress = start * exp(progress * log(end/start))
            if self.kl_coef_end > 0 and self.kl_coef_start > 0:
                ratio = self.kl_coef_end / self.kl_coef_start
                self.kl_coef = self.kl_coef_start * (ratio ** scaled_progress)
            else:
                # Fallback to linear if end is 0
                self.kl_coef = self.kl_coef_start * (1 - scaled_progress)
        else:
            self.kl_coef = self.kl_coef_start

    def train(
        self,
        total_timesteps: Optional[int] = None,
        eval_freq: Optional[int] = None,
        eval_episodes: int = 10,
        checkpoint_freq: Optional[int] = None,
        verbose: bool = True,
        absolute: bool = False,
    ) -> Dict[str, Any]:
        """Main training loop.

        Args:
            total_timesteps: Number of timesteps to train (relative to current position).
                             If already at 1000 steps and total_timesteps=500, will train to 1500.
            absolute: If True, total_timesteps is the run's absolute horizon, so a
                      resumed run stops at the same step, and the KL schedule keeps
                      the same progress, as an uninterrupted run.
        """
        total_timesteps = total_timesteps or self.training_config.total_timesteps
        eval_freq = eval_freq or self.training_config.eval_freq
        checkpoint_freq = checkpoint_freq or self.training_config.checkpoint_freq

        # Target is relative to current position (or absolute)
        if absolute:
            target_timesteps = total_timesteps
        else:
            target_timesteps = self.timesteps_collected + total_timesteps

        self.start_time = time.time()

        # Initialize environment(s)
        if self.is_vec_env:
            observations = self.env.reset()
        else:
            obs, info = self.env.reset()
            observations = [obs]

        self._current_episode_rewards = [0.0] * self.num_envs
        self._current_episode_lengths = [0] * self.num_envs

        if verbose:
            print(f"Starting PPO training for {total_timesteps} timesteps")
            print(f"  Device: {self.device}")
            print(f"  Num envs: {self.num_envs}")
            print(f"  Log file: {self.log_file}")
            print(f"  Checkpoint dir: {self.checkpoint_dir}")
            if self.writer is not None:
                print(f"  TensorBoard: tensorboard --logdir \"{self.log_dir.resolve()}\"")

            # Diagnostic: check initial action probabilities and env state
            with torch.no_grad():
                try:
                    probs = self.policy.get_action_probs(observations[0])
                    print(f"  Initial action probs: mean={probs.mean().item():.3f}, "
                          f"min={probs.min().item():.3f}, max={probs.max().item():.3f}")
                except Exception as e:
                    print(f"  Could not get initial probs: {e}")

            # Diagnostic: check observation structure
            obs0 = observations[0]
            print(f"  Obs keys: {list(obs0.keys())}")
            print(f"  N={obs0.get('num_individuals', 'MISSING')}, K={obs0.get('num_groups', 'MISSING')}")

            print("-" * 60)

        rollout_count = 0

        while self.timesteps_collected < target_timesteps:
            # Collect rollouts
            if verbose:
                print(f"\r[Rollout {rollout_count + 1}] Collecting experience...", end="", flush=True)
            self._imitation_phase = self.timesteps_collected < self.config.imitation_until
            steps_collected, observations = self._collect_rollouts(observations)
            rollout_count += 1

            # Get bootstrap values
            with torch.no_grad():
                if self.is_vec_env:
                    last_values = self.policy.get_value_batched(observations)
                else:
                    last_values = self.policy.get_value(observations[0]).unsqueeze(0)

            # Compute advantages
            last_dones = [False] * self.num_envs
            self.rollout_buffer.compute_returns_and_advantages_vec(
                last_values.cpu().numpy(), last_dones
            )

            # PPO update
            if verbose:
                print(f"\r[Rollout {rollout_count}] Training PPO ({self.config.n_epochs} epochs)...", end="", flush=True)
            update_metrics = self._ppo_update()
            self.updates_performed += 1

            # Update learning rate
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            # Update KL coefficient (annealing)
            progress = self.timesteps_collected / target_timesteps
            self._update_kl_coef(progress)

            # Get stats
            episode_stats = self.episode_buffer.get_stats()
            step_stats = self.step_metrics_buffer.get_stats()

            # Combine metrics
            metrics = {
                'timesteps': self.timesteps_collected,
                'episodes': self.episodes_completed,
                'updates': self.updates_performed,
                'rollout': rollout_count,
                'time_elapsed': time.time() - self.start_time,
                **update_metrics,
                **episode_stats,
                **step_stats,
            }
            self.metrics_history.append(metrics)

            # Log to file
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

            # Log to TensorBoard
            self._log_to_tensorboard(metrics)

            # Print progress
            if verbose and rollout_count % self.training_config.log_interval == 0:
                self._print_progress(metrics)

            # Evaluation
            if eval_freq > 0 and self.timesteps_collected % eval_freq < self.config.n_steps * self.num_envs:
                eval_metrics = self.evaluate(n_episodes=eval_episodes)
                if verbose:
                    print(f"  Eval: reward={eval_metrics['mean_reward']:.2f} +/- {eval_metrics['std_reward']:.2f}")
                # Reset environment(s) after eval
                if self.is_vec_env:
                    observations = self.env.reset()
                else:
                    obs, info = self.env.reset()
                    observations = [obs]
                self._current_episode_rewards = [0.0] * self.num_envs
                self._current_episode_lengths = [0] * self.num_envs

            # Checkpointing
            if checkpoint_freq > 0 and self.timesteps_collected % checkpoint_freq < self.config.n_steps * self.num_envs:
                checkpoint_path = self.save_checkpoint()
                if verbose:
                    print(f"  Saved checkpoint: {checkpoint_path}")

            # Rolling resume point after every update
            if getattr(self.training_config, "save_latest", False):
                self.save_checkpoint(path=str(self.checkpoint_dir / "latest.pt"))

            # Clear buffer
            self.rollout_buffer.clear()

        # Final checkpoint
        final_checkpoint = self.save_checkpoint(prefix="final")

        # Close TensorBoard
        self.close()

        if verbose:
            print("-" * 60)
            print(f"Training complete! Final checkpoint: {final_checkpoint}")

        return {
            'total_timesteps': self.timesteps_collected,
            'total_episodes': self.episodes_completed,
            'total_updates': self.updates_performed,
            'total_time': time.time() - self.start_time,
            'final_checkpoint': str(final_checkpoint),
        }

    def _collect_rollouts(
        self,
        observations: List[Dict[str, Any]]
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Collect experience by running policy in environment(s)."""
        steps = 0
        debug_first_step = (self.timesteps_collected == 0)

        for _ in range(self.config.n_steps):
            with torch.no_grad():
                if self.is_vec_env:
                    actions, log_probs, _, values = self.policy.forward_batched(observations)
                    log_prob_vals = log_probs.cpu().numpy()
                    value_vals = values.cpu().numpy()
                else:
                    action, log_prob, _, value = self.policy(observations[0])
                    actions = [action]
                    log_prob_vals = [log_prob.item()]
                    value_vals = [value.item()]

            # Compute heuristic actions for KL regularization. The teacher is skipped
            # once its labels are no longer used (weight 0 after the imitation phase).
            heuristic_actions = [None] * self.num_envs
            teacher_used = self._imitation_phase or self.kl_coef > 0 or self.config.shaping
            if (self.use_kl_regularization and self.heuristic_policy is not None and teacher_used
                    and self.config.teacher_prior_prob is not None):
                # State-independent target: placeholders; the loss uses q directly
                for env_idx in range(self.num_envs):
                    K_env = observations[env_idx].get('num_groups', 1)
                    heuristic_actions[env_idx] = np.zeros(K_env, dtype=np.float32)
            elif self.use_kl_regularization and self.heuristic_policy is not None and teacher_used:
                if self.is_batched_env:
                    # For batched env, we need to get heuristic actions per env
                    # This is more complex - we'll compute from the batched state
                    for env_idx in range(self.num_envs):
                        # Create a wrapper that provides access to the sim_env state for env_idx
                        heuristic_actions[env_idx] = self._get_heuristic_action_batched(
                            observations[env_idx], env_idx
                        )
                elif self.is_vec_env:
                    for env_idx in range(self.num_envs):
                        h_action = self.heuristic_policy.get_action(
                            observations[env_idx], self.env.envs[env_idx]
                        )
                        heuristic_actions[env_idx] = h_action
                else:
                    h_action = self.heuristic_policy.get_action(observations[0], self.env)
                    heuristic_actions[0] = h_action

                # Shaping potential of the current states: Phi(s_t) = -J^H(s_t) / N
                if self.config.shaping:
                    phis = [-self._teacher_cost(observations[e], e) for e in range(self.num_envs)]

                # Teacher with errors: flip each label independently
                p_flip = self.config.teacher_flip_prob
                if p_flip > 0:
                    for env_idx in range(self.num_envs):
                        h = np.asarray(heuristic_actions[env_idx], dtype=np.float32)
                        flip = self.teacher_rng.random(h.shape[0]) < p_flip
                        heuristic_actions[env_idx] = np.where(flip, 1.0 - h, h).astype(np.float32)

            # Behaviour cloning: in the imitation phase the teacher's action is executed
            if (self._imitation_phase and self.config.imitation_teacher_acts
                    and heuristic_actions[0] is not None):
                actions = [torch.as_tensor(np.asarray(h), dtype=torch.float32, device=self.device)
                           for h in heuristic_actions]

            # Step environment(s)
            if self.is_batched_env:
                # BatchedVaccineEnvironment expects tensor [num_envs, K]
                actions_tensor = torch.stack([a if isinstance(a, torch.Tensor) else torch.tensor(a, device=self.device) for a in actions])
                next_observations, rewards_tensor, terminateds_tensor, truncateds_tensor, infos, reset_infos = \
                    self.env.step_and_reset(actions_tensor)
                # Convert tensors to lists for compatibility
                rewards = rewards_tensor.cpu().tolist()
                dones = (terminateds_tensor | truncateds_tensor).cpu().tolist()
            elif self.is_vec_env:
                next_observations, rewards, terminateds, truncateds, infos, reset_infos = \
                    self.env.step_and_reset(actions)
                dones = [t or tr for t, tr in zip(terminateds, truncateds)]
            else:
                next_obs, reward, terminated, truncated, info = self.env.step(actions[0])
                rewards = [reward]
                dones = [terminated or truncated]
                infos = [info]

                # Reset environment if episode ended (single env doesn't auto-reset)
                if terminated or truncated:
                    next_obs, reset_info = self.env.reset()
                    reset_infos = [reset_info]
                else:
                    reset_infos = [{}]
                next_observations = [next_obs]

            # Debug: print first step info
            if debug_first_step:
                action0 = actions[0]
                if hasattr(action0, 'sum'):
                    action_sum = action0.sum().item()
                else:
                    action_sum = sum(action0)
                print(f"  [DEBUG] First step action sum (free groups): {action_sum}")
                print(f"  [DEBUG] First step info keys: {list(infos[0].keys())}")
                print(f"  [DEBUG] First step info sample: "
                      f"current_I={infos[0].get('current_infected', 'MISSING')}, "
                      f"current_S={infos[0].get('current_susceptible', 'MISSING')}, "
                      f"free_groups={infos[0].get('free_vaccination_groups', 'MISSING')}")
                debug_first_step = False

            # Shaping: complete the previous transition of each env with gamma * Phi(s_t)
            if self.config.shaping:
                for env_idx in range(self.num_envs):
                    idx = self._shape_pending.pop(env_idx, None)
                    if idx is not None:
                        self.rollout_buffer.rewards[idx] += self.config.gamma * phis[env_idx]

            # Store transitions
            for env_idx in range(self.num_envs):
                stored_reward = rewards[env_idx]
                if self.config.shaping:
                    stored_reward = rewards[env_idx] - phis[env_idx]  # Phi(terminal) = 0
                    if not dones[env_idx]:
                        self._shape_pending[env_idx] = len(self.rollout_buffer.rewards)
                self.rollout_buffer.add(
                    obs=observations[env_idx],
                    action=actions[env_idx],
                    log_prob=log_prob_vals[env_idx],
                    reward=stored_reward,
                    value=value_vals[env_idx],
                    done=dones[env_idx],
                    env_idx=env_idx,
                    heuristic_action=heuristic_actions[env_idx],
                )

                # Track step metrics
                N = observations[env_idx].get('num_individuals', 1)
                K = observations[env_idx].get('num_groups', 1)
                self.step_metrics_buffer.add_step(infos[env_idx], N, K)

                # Update episode tracking
                self._current_episode_rewards[env_idx] += rewards[env_idx]
                self._current_episode_lengths[env_idx] += 1

                if dones[env_idx]:
                    self.episode_buffer.add_episode(
                        total_reward=self._current_episode_rewards[env_idx],
                        length=self._current_episode_lengths[env_idx],
                        info=infos[env_idx].get('episode_info', {}),
                    )
                    self.episodes_completed += 1
                    self._current_episode_rewards[env_idx] = 0.0
                    self._current_episode_lengths[env_idx] = 0

            steps += self.num_envs
            self.timesteps_collected += self.num_envs
            observations = next_observations

        # Shaping: transitions still open at the end of the rollout get gamma * Phi(s_T)
        if self.config.shaping:
            for env_idx, idx in list(self._shape_pending.items()):
                self.rollout_buffer.rewards[idx] += self.config.gamma * (-self._teacher_cost(observations[env_idx], env_idx))
            self._shape_pending = {}

        return steps, observations

    def _teacher_cost(self, obs, env_idx):
        """Network heuristic's lookahead cost of its chosen plan, per person."""
        env = self.env.envs[env_idx] if self.is_vec_env else self.env
        self.heuristic_policy.get_action(obs, env)
        return self.heuristic_policy.last_min_cost / max(1, obs.get('num_individuals', 1))

    def _ppo_update(self) -> Dict[str, float]:
        """Perform PPO update using collected rollouts."""
        policy_losses = []
        value_losses = []
        entropy_losses = []
        kl_losses = []
        total_losses = []
        approx_kls = []
        clip_fractions = []
        advantage_means = []
        advantage_stds = []

        # Gradient norms (only tracked if log_gradient_norms is True)
        policy_grad_norms = []
        entropy_grad_norms = []
        kl_grad_norms = []

        graph_batch_size = min(self.config.graph_batch_size, self.config.batch_size)
        imitation_phase = self._imitation_phase

        for epoch in range(self.config.n_epochs):
            for batch in self.rollout_buffer.get_batches(self.config.batch_size):
                batch_size = len(batch['indices'])
                observations = batch['observations']
                actions = batch['actions']
                heuristic_actions = batch['heuristic_actions']

                actions_tensors = []
                for action in actions:
                    if not isinstance(action, torch.Tensor):
                        actions_tensors.append(torch.tensor(action, dtype=torch.float32, device=self.device))
                    else:
                        actions_tensors.append(action.to(device=self.device, dtype=torch.float32))

                # Convert heuristic actions to tensors for KL computation
                heuristic_tensors = []
                has_heuristic = self.use_kl_regularization and heuristic_actions[0] is not None
                if has_heuristic:
                    for h_action in heuristic_actions:
                        if not isinstance(h_action, torch.Tensor):
                            heuristic_tensors.append(torch.tensor(h_action, dtype=torch.float32, device=self.device))
                        else:
                            heuristic_tensors.append(h_action.to(device=self.device, dtype=torch.float32))

                old_log_probs = torch.tensor(batch['old_log_probs'], dtype=torch.float32, device=self.device)
                advantages = torch.tensor(batch['advantages'], dtype=torch.float32, device=self.device)
                returns = torch.tensor(batch['returns'], dtype=torch.float32, device=self.device)
                old_values = torch.tensor(batch['values'], dtype=torch.float32, device=self.device)

                # Track advantage statistics before normalization
                adv_mean_raw = advantages.mean().item()
                adv_std_raw = advantages.std().item()

                if self.config.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                all_new_log_probs = []
                all_entropies = []
                all_values = []
                all_action_probs = []

                for start_idx in range(0, batch_size, graph_batch_size):
                    end_idx = min(start_idx + graph_batch_size, batch_size)
                    sub_obs = observations[start_idx:end_idx]
                    sub_actions = actions_tensors[start_idx:end_idx]

                    with torch.set_grad_enabled(True):
                        if has_heuristic and self.config.batched_kl_probs:
                            # Probabilities from the same forward pass (no extra passes)
                            sub_log_probs, sub_entropies, sub_values, sub_probs = \
                                self.policy.evaluate_actions_batched(sub_obs, sub_actions, return_probs=True)
                            all_action_probs.extend(sub_probs)
                        else:
                            sub_log_probs, sub_entropies, sub_values = self.policy.evaluate_actions_batched(
                                sub_obs, sub_actions
                            )
                            # Get action probabilities for KL computation
                            if has_heuristic:
                                sub_probs = []
                                for obs in sub_obs:
                                    probs = self.policy.get_action_probs(obs)
                                    sub_probs.append(probs)
                                all_action_probs.extend(sub_probs)

                    all_new_log_probs.append(sub_log_probs)
                    all_entropies.append(sub_entropies)
                    all_values.append(sub_values)

                new_log_probs = torch.cat(all_new_log_probs, dim=0)
                entropies = torch.cat(all_entropies, dim=0)
                values = torch.cat(all_values, dim=0)

                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)

                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_range, 1 + self.config.clip_range) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                if self.config.clip_range_vf is not None:
                    value_clipped = old_values + torch.clamp(
                        values - old_values,
                        -self.config.clip_range_vf,
                        self.config.clip_range_vf
                    )
                    value_loss_unclipped = (values - returns) ** 2
                    value_loss_clipped = (value_clipped - returns) ** 2
                    value_loss = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    value_loss = ((values - returns) ** 2).mean()

                entropy_loss = -entropies.mean()

                # Compute guidance loss (KL divergence or imitation loss) with heuristic
                kl_loss = torch.tensor(0.0, device=self.device)
                if has_heuristic and (self.kl_coef > 0 or imitation_phase):
                    kl_loss = self._compute_guidance_loss(all_action_probs, heuristic_tensors)

                if imitation_phase:
                    # Imitation phase: learn from the teacher's labels only; the
                    # critic is fitted at the same time (no PPO surrogate, no entropy bonus)
                    total_loss = self.config.vf_coef * value_loss + kl_loss
                else:
                    total_loss = (
                        policy_loss +
                        self.config.vf_coef * value_loss +
                        self.config.ent_coef * entropy_loss +
                        self.kl_coef * kl_loss
                    )

                # Compute gradient norms for each loss component (if enabled)
                policy_grad_norm = None
                entropy_grad_norm = None
                kl_grad_norm = None

                if self.config.log_gradient_norms:
                    # Get actor parameters (for policy gradient we only care about actor)
                    # Handle both shared and separate encoder configurations
                    if self.policy.shared_encoder:
                        actor_params = list(self.policy.encoder.parameters()) + \
                                       list(self.policy.actor_head.parameters())
                    else:
                        actor_params = list(self.policy.actor_encoder.parameters()) + \
                                       list(self.policy.actor_head.parameters())

                    # Policy loss gradient
                    self.optimizer.zero_grad()
                    policy_loss.backward(retain_graph=True)
                    policy_grad_norm = self._compute_gradient_norm(actor_params)

                    # Entropy loss gradient (with coefficient)
                    self.optimizer.zero_grad()
                    (self.config.ent_coef * entropy_loss).backward(retain_graph=True)
                    entropy_grad_norm = self._compute_gradient_norm(actor_params)

                    # KL loss gradient (if using KL regularization)
                    if has_heuristic and self.kl_coef > 0:
                        self.optimizer.zero_grad()
                        (self.kl_coef * kl_loss).backward(retain_graph=True)
                        kl_grad_norm = self._compute_gradient_norm(actor_params)

                # Actual optimization step (a non-finite loss is skipped and counted)
                if not torch.isfinite(total_loss):
                    self.nonfinite_skips = getattr(self, 'nonfinite_skips', 0) + 1
                    self.optimizer.zero_grad()
                    continue
                self.optimizer.zero_grad()
                total_loss.backward()
                if self.config.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (old_log_probs - new_log_probs).mean().item()
                    clip_frac = ((torch.abs(ratio - 1) > self.config.clip_range).float().mean()).item()

                # Log histograms (every 100 updates to avoid overhead)
                if self.writer is not None and self.updates_performed % 100 == 0:
                    hist_step = self.timesteps_collected

                    # Action probabilities distribution (shows policy confidence)
                    # For PPO, action_probs are probabilities of choosing "free" for each group
                    if all_action_probs:
                        action_probs_tensor = torch.stack(all_action_probs).detach()
                        self.writer.add_histogram('distributions/action_probs', action_probs_tensor, hist_step)

                    # Value estimates distribution
                    self.writer.add_histogram('distributions/values', values.detach(), hist_step)

                    # Heuristic targets (if KL regularization enabled)
                    if has_heuristic and heuristic_tensors:
                        heuristic_tensor = torch.stack(heuristic_tensors).detach()
                        self.writer.add_histogram('distributions/heuristic_targets', heuristic_tensor, hist_step)

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropies.mean().item())
                kl_losses.append(kl_loss.item())
                total_losses.append(total_loss.item())
                approx_kls.append(approx_kl)
                clip_fractions.append(clip_frac)
                advantage_means.append(adv_mean_raw)
                advantage_stds.append(adv_std_raw)

                # Track gradient norms
                if policy_grad_norm is not None:
                    policy_grad_norms.append(policy_grad_norm)
                if entropy_grad_norm is not None:
                    entropy_grad_norms.append(entropy_grad_norm)
                if kl_grad_norm is not None:
                    kl_grad_norms.append(kl_grad_norm)

            if self.config.target_kl is not None:
                if np.mean(approx_kls) > self.config.target_kl:
                    break

        metrics = {
            'policy_loss': float(np.mean(policy_losses)),
            'value_loss': float(np.mean(value_losses)),
            'entropy': float(np.mean(entropy_losses)),
            'total_loss': float(np.mean(total_losses)),
            'approx_kl': float(np.mean(approx_kls)),
            'clip_fraction': float(np.mean(clip_fractions)),
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'advantage_mean': float(np.mean(advantage_means)),
            'advantage_std': float(np.mean(advantage_stds)),
        }

        if self.use_kl_regularization:
            metrics['kl_loss'] = float(np.mean(kl_losses))
            metrics['kl_coef'] = self.kl_coef
            metrics['imitation_phase'] = bool(imitation_phase)
            metrics['guidance_weight'] = 1.0 if imitation_phase else self.kl_coef
        metrics['nonfinite_skips'] = int(getattr(self, 'nonfinite_skips', 0))

        # Add gradient norm metrics
        if self.config.log_gradient_norms and policy_grad_norms:
            metrics['policy_grad_norm'] = float(np.mean(policy_grad_norms))
            metrics['entropy_grad_norm'] = float(np.mean(entropy_grad_norms))
            if kl_grad_norms:
                metrics['kl_grad_norm'] = float(np.mean(kl_grad_norms))
                # Compute ratio of entropy and KL gradients to policy gradient
                metrics['entropy_to_policy_ratio'] = metrics['entropy_grad_norm'] / max(metrics['policy_grad_norm'], 1e-8)
                metrics['kl_to_policy_ratio'] = metrics['kl_grad_norm'] / max(metrics['policy_grad_norm'], 1e-8)
            else:
                metrics['entropy_to_policy_ratio'] = metrics['entropy_grad_norm'] / max(metrics['policy_grad_norm'], 1e-8)

        return metrics

    def _compute_guidance_loss(
        self,
        action_probs: List[torch.Tensor],
        heuristic_actions: List[torch.Tensor],
    ) -> torch.Tensor:
        """Guidance loss selected by config.guidance_loss.

        reverse_kl: the published KL(pi || soft teacher) (or KL to a fixed target
            q = teacher_prior_prob, when set).
        cross_entropy: the imitation (behaviour-cloning) loss on the teacher's
            hard actions, -[h log p + (1 - h) log(1 - p)], averaged over groups.
        """
        if self.config.guidance_loss == "cross_entropy":
            total = torch.tensor(0.0, device=self.device)
            count = 0
            for probs, h in zip(action_probs, heuristic_actions):
                # binary_cross_entropy clamps the log at -100: finite even at p = 0 or 1
                ce = F.binary_cross_entropy(probs, h.to(probs.dtype), reduction='none')
                total = total + ce.sum()
                count += ce.numel()
            return total / max(count, 1)
        return self._compute_kl_loss(action_probs, heuristic_actions)

    def _compute_kl_loss(
        self,
        action_probs: List[torch.Tensor],
        heuristic_actions: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute KL divergence loss between learned policy and heuristic.

        KL(π_learned || π_heuristic) for each group, averaged over batch.

        The heuristic provides binary actions (0 or 1). We convert these to
        soft probabilities using temperature:
            p_heuristic = sigmoid((action - 0.5) * 2 / temperature)

        For temperature -> 0: hard probabilities (0 or 1)
        For temperature -> inf: uniform (0.5)
        For temperature = 1: moderate softening

        Args:
            action_probs: List of [K] tensors with learned action probabilities
            heuristic_actions: List of [K] tensors with binary heuristic actions

        Returns:
            Scalar KL divergence loss
        """
        # 1e-6, not 1e-8: 1 - 1e-8 rounds to 1.0 in float32, so log(1 - p)
        # would be -inf (NaN loss) once a probability saturates
        eps = 1e-6
        temp = self.heuristic_temperature

        total_kl = torch.tensor(0.0, device=self.device)
        count = 0

        for probs, h_action in zip(action_probs, heuristic_actions):
            # Convert binary heuristic action to soft probability
            # action=1 -> high prob, action=0 -> low prob
            # Using sigmoid with temperature scaling
            if self.config.teacher_prior_prob is not None:
                # State-independent target (no-teacher control)
                h_soft = torch.full_like(probs, float(self.config.teacher_prior_prob))
            else:
                h_soft = torch.sigmoid((h_action - 0.5) * 2.0 / temp)
            h_soft = h_soft.clamp(eps, 1 - eps)  # Numerical stability

            # Learned policy probabilities
            p = probs.clamp(eps, 1 - eps)

            # KL(π_learned || π_heuristic) for Bernoulli
            # = p * log(p/h) + (1-p) * log((1-p)/(1-h))
            kl = p * (torch.log(p) - torch.log(h_soft)) + \
                 (1 - p) * (torch.log(1 - p) - torch.log(1 - h_soft))

            total_kl = total_kl + kl.sum()
            count += kl.numel()

        return total_kl / max(count, 1)

    def evaluate(
        self,
        eval_env: Optional[VaccineAllocationGymEnv] = None,
        n_episodes: int = 10,
        deterministic: bool = True,
    ) -> Dict[str, float]:
        """Evaluate current policy."""
        if eval_env is not None:
            env = eval_env
        elif self.is_batched_env:
            # Create a temporary single environment for evaluation
            env = VaccineAllocationGymEnv(
                randomize=True,
                decision_interval=self.env.decision_interval,
                max_episode_steps=self.env.max_episode_steps,
                device=self.device,
            )
        elif self.is_vec_env:
            env = self.env.envs[0]
        else:
            env = self.env

        episode_rewards = []
        episode_lengths = []
        episode_costs = []

        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            total_reward = 0.0
            length = 0

            while not done:
                with torch.no_grad():
                    action, _, _, _ = self.policy(obs, deterministic=deterministic)

                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                total_reward += reward
                length += 1

            episode_rewards.append(total_reward)
            episode_lengths.append(length)
            episode_costs.append(-total_reward)

        return {
            'mean_reward': float(np.mean(episode_rewards)),
            'std_reward': float(np.std(episode_rewards)),
            'min_reward': float(np.min(episode_rewards)),
            'max_reward': float(np.max(episode_rewards)),
            'mean_length': float(np.mean(episode_lengths)),
            'mean_cost': float(np.mean(episode_costs)),
        }

    def save_checkpoint(
        self,
        path: Optional[str] = None,
        prefix: str = "checkpoint",
    ) -> str:
        """Save model checkpoint."""
        if path is None:
            path = self.checkpoint_dir / f"{prefix}_{self.timesteps_collected}.pt"
        else:
            path = Path(path)

        checkpoint = {
            'algorithm': 'ppo',  # Algorithm identifier for loading
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'timesteps_collected': self.timesteps_collected,
            'episodes_completed': self.episodes_completed,
            'updates_performed': self.updates_performed,
            'config': {
                'ppo': self.config.__dict__,
                'training': self.training_config.__dict__,
            },
            'metrics_history': self.metrics_history[-100:],
            'saved_at': datetime.now().isoformat(),
            'tb_log_dir': self.tb_log_dir,
            'log_file': self.log_file,
            'kl_coef': self.kl_coef,  # Current KL coefficient (for resuming)
        }

        if self.lr_scheduler is not None:
            checkpoint['lr_scheduler_state_dict'] = self.lr_scheduler.state_dict()

        # Atomic write: a kill during the save never leaves a truncated checkpoint
        tmp_path = Path(str(path) + ".tmp")
        torch.save(checkpoint, tmp_path)
        for attempt in range(10):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:  # transient lock (e.g. a sync client); retry
                time.sleep(0.5 * (attempt + 1))
        else:
            os.replace(tmp_path, path)
        return str(path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        env: Union[VaccineAllocationGymEnv, VecEnv, 'BatchedVaccineEnvironment'],
        policy: GNNActorCritic,
        device: Optional[torch.device] = None,
        tb_log_dir: Optional[str] = None,
        log_file: Optional[str] = None,
        checkpoint: Optional[Dict] = None,
        config_overrides: Optional[Dict] = None,
    ) -> 'PPOTrainer':
        """Load trainer from checkpoint.

        Args:
            path: Path to checkpoint file
            env: Environment instance
            policy: Policy network (must match checkpoint architecture)
            device: Device to load on
            tb_log_dir: TensorBoard log directory
            log_file: JSONL log file path
            checkpoint: Pre-loaded checkpoint dict (optional, avoids loading twice)
            config_overrides: Dict of PPOConfig fields to override (e.g., {'ent_coef': 0.05})
        """
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if checkpoint is None:
            checkpoint = torch.load(path, map_location=device)

        # Load config from checkpoint, then apply overrides
        config_dict = checkpoint['config']['ppo'].copy()
        if config_overrides:
            config_dict.update(config_overrides)
            print(f"  Config overrides: {config_overrides}")
        config = PPOConfig(**config_dict)
        training_config = TrainingConfig(**checkpoint['config']['training'])

        if tb_log_dir is None:
            tb_log_dir = checkpoint.get('tb_log_dir', None)

        if log_file is None:
            log_file = checkpoint.get('log_file', None)

        trainer = cls(
            env=env,
            policy=policy,
            config=config,
            training_config=training_config,
            device=device,
            tb_log_dir=tb_log_dir,
            log_file=log_file,
        )

        trainer.policy.load_state_dict(checkpoint['policy_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.timesteps_collected = checkpoint['timesteps_collected']
        trainer.episodes_completed = checkpoint['episodes_completed']
        trainer.updates_performed = checkpoint['updates_performed']
        trainer.metrics_history = checkpoint.get('metrics_history', [])

        if 'lr_scheduler_state_dict' in checkpoint and trainer.lr_scheduler is not None:
            trainer.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])

        # Restore KL coefficient if using KL regularization
        if 'kl_coef' in checkpoint and trainer.use_kl_regularization:
            trainer.kl_coef = checkpoint['kl_coef']

        print(f"Resumed from checkpoint: {path}")
        print(f"  Timesteps: {trainer.timesteps_collected}, Episodes: {trainer.episodes_completed}")
        if trainer.use_kl_regularization:
            print(f"  KL coefficient: {trainer.kl_coef}")

        return trainer

    def _print_progress(self, metrics: Dict[str, float]) -> None:
        """Print training progress."""
        elapsed = metrics['time_elapsed']
        fps = self.timesteps_collected / elapsed if elapsed > 0 else 0

        # Build progress string
        progress_str = (
            f"\rSteps: {self.timesteps_collected:>8d} | "
            f"Episodes: {self.episodes_completed:>4d} | "
            f"Reward: {metrics.get('mean_reward', 0):>8.1f} | "
            f"Policy Loss: {metrics['policy_loss']:>7.4f} | "
            f"Value Loss: {metrics['value_loss']:>7.4f} | "
            f"Entropy: {metrics['entropy']:>6.4f}"
        )

        # Add KL loss if using KL regularization
        if self.use_kl_regularization and 'kl_loss' in metrics:
            progress_str += f" | KL: {metrics['kl_loss']:>6.4f} (coef={metrics.get('kl_coef', 0):.2f})"

        progress_str += f" | FPS: {fps:>6.0f}"

        print(progress_str.ljust(140))

    def _log_to_tensorboard(self, metrics: Dict[str, float]) -> None:
        """
        Log metrics to TensorBoard.

        Logs vaccine allocation specific metrics including:
        - Cost components: illness, free vaccination, paid vaccination revenue
        - State fractions: susceptible, infected, vaccinated
        - Vaccination metrics: new infections, free/paid vaccinations
        - Policy metrics: free group fraction
        """
        if self.writer is None:
            return

        step = self.timesteps_collected

        # Losses
        self.writer.add_scalar('losses/policy_loss', metrics['policy_loss'], step)
        self.writer.add_scalar('losses/value_loss', metrics['value_loss'], step)
        self.writer.add_scalar('losses/total_loss', metrics['total_loss'], step)

        # Policy metrics
        self.writer.add_scalar('policy/entropy', metrics['entropy'], step)
        self.writer.add_scalar('policy/approx_kl', metrics['approx_kl'], step)
        self.writer.add_scalar('policy/clip_fraction', metrics['clip_fraction'], step)
        self.writer.add_scalar('policy/learning_rate', metrics['learning_rate'], step)

        # Advantage statistics (diagnostic for learning)
        if 'advantage_mean' in metrics:
            self.writer.add_scalar('policy/advantage_mean', metrics['advantage_mean'], step)
            self.writer.add_scalar('policy/advantage_std', metrics['advantage_std'], step)

        # KL regularization metrics
        if 'kl_loss' in metrics:
            self.writer.add_scalar('losses/kl_loss', metrics['kl_loss'], step)
            self.writer.add_scalar('policy/kl_coef', metrics['kl_coef'], step)

        # Gradient norm metrics (if enabled)
        if 'policy_grad_norm' in metrics:
            self.writer.add_scalar('gradients/policy_grad_norm', metrics['policy_grad_norm'], step)
            self.writer.add_scalar('gradients/entropy_grad_norm', metrics['entropy_grad_norm'], step)
            if 'kl_grad_norm' in metrics:
                self.writer.add_scalar('gradients/kl_grad_norm', metrics['kl_grad_norm'], step)
                self.writer.add_scalar('gradients/kl_to_policy_ratio', metrics['kl_to_policy_ratio'], step)
            self.writer.add_scalar('gradients/entropy_to_policy_ratio', metrics['entropy_to_policy_ratio'], step)

        # Episode metrics
        if metrics.get('mean_reward') is not None and metrics.get('num_episodes', 0) > 0:
            self.writer.add_scalar('episode/mean_reward', metrics['mean_reward'], step)
            self.writer.add_scalar('episode/std_reward', metrics.get('std_reward', 0), step)
            self.writer.add_scalar('episode/mean_length', metrics.get('mean_length', 0), step)

        # Cost components (vaccine allocation specific)
        if 'mean_illness_cost' in metrics:
            self.writer.add_scalar('costs/illness', metrics['mean_illness_cost'], step)
            self.writer.add_scalar('costs/free_vaccination', metrics['mean_free_vax_cost'], step)
            self.writer.add_scalar('costs/paid_vax_revenue', metrics['mean_paid_vax_revenue'], step)
            self.writer.add_scalar('costs/total', metrics['mean_total_cost'], step)

        # State fractions (SIV model)
        if 'mean_susceptible_frac' in metrics:
            self.writer.add_scalar('states/susceptible', metrics['mean_susceptible_frac'], step)
            self.writer.add_scalar('states/infected', metrics['mean_infected_frac'], step)
            self.writer.add_scalar('states/vaccinated', metrics['mean_vaccinated_frac'], step)

        # Vaccination dynamics
        if 'mean_new_infections' in metrics:
            self.writer.add_scalar('dynamics/new_infections', metrics['mean_new_infections'], step)
            self.writer.add_scalar('dynamics/new_vax_free', metrics['mean_new_vax_free'], step)
            self.writer.add_scalar('dynamics/new_vax_paid', metrics['mean_new_vax_paid'], step)

        # Action/decision metrics
        if 'mean_free_group_frac' in metrics:
            self.writer.add_scalar('decisions/free_group_fraction', metrics['mean_free_group_frac'], step)

        # Training progress
        elapsed = metrics.get('time_elapsed', 1)
        fps = step / elapsed if elapsed > 0 else 0
        self.writer.add_scalar('time/fps', fps, step)
        self.writer.add_scalar('time/episodes', self.episodes_completed, step)

        self.writer.flush()

    def close(self) -> None:
        """Close TensorBoard writer."""
        if self.writer is not None:
            self.writer.close()

    def get_metrics_dataframe(self):
        """Get metrics history as pandas DataFrame."""
        try:
            import pandas as pd
            return pd.DataFrame(self.metrics_history)
        except ImportError:
            return self.metrics_history
