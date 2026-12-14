"""
TD3 (Twin Delayed DDPG) trainer for GNN-based policy.

Implements TD3 with:
- Twin Q-networks to reduce overestimation
- Delayed policy updates
- Target policy smoothing
- Optional MSE guidance loss with heuristic

Uses soft actions (continuous outputs in (0,1)) thresholded at 0.5 for deployment.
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

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

from .config import TD3Config, TrainingConfig
from .gym_env import VaccineAllocationGymEnv
from .td3_networks import TD3ActorCritic
from .replay_buffer import GraphReplayBuffer
from .policies import MultiStepNetworkHeuristicPolicy


class TD3Trainer:
    """
    TD3 trainer for GNN-based policy.

    Features:
    - Off-policy learning with replay buffer
    - Twin Q-networks for stable value estimation
    - Delayed policy updates
    - Optional MSE guidance loss with heuristic
    - Warm-up with heuristic policy
    """

    def __init__(
        self,
        env: VaccineAllocationGymEnv,
        actor_critic: TD3ActorCritic,
        config: TD3Config,
        training_config: Optional[TrainingConfig] = None,
        device: Optional[torch.device] = None,
        log_dir: str = "../outputs/logs",
        checkpoint_dir: str = "../outputs/checkpoints",
        tb_log_dir: Optional[str] = None,
        log_file: Optional[str] = None,
    ):
        """
        Initialize the TD3 trainer.

        Args:
            env: Gymnasium environment
            actor_critic: TD3 actor-critic networks
            config: TD3 hyperparameters
            training_config: Training configuration
            device: Torch device
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
            tb_log_dir: TensorBoard log directory
            log_file: JSONL log file path
        """
        self.env = env
        self.actor_critic = actor_critic
        self.config = config
        self.training_config = training_config or TrainingConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move networks to device
        self.actor_critic = self.actor_critic.to(self.device)

        # Optimizers
        self.actor_optimizer = Adam(
            self.actor_critic.get_actor_params(),
            lr=config.actor_lr,
            eps=1e-5,
        )
        self.critic_optimizer = Adam(
            self.actor_critic.get_critic_params(),
            lr=config.critic_lr,
            eps=1e-5,
        )

        # Replay buffer
        self.replay_buffer = GraphReplayBuffer(capacity=config.buffer_size)

        # Heuristic policy for warm-up and KL regularization
        self.heuristic_policy = MultiStepNetworkHeuristicPolicy(
            horizon=config.heuristic_horizon,
        )

        # MSE guidance
        self.mse_coef = config.mse_coef if config.use_mse_guidance else 0.0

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
        self.critic_updates = 0

        # Metrics history
        self.metrics_history = []

        # Episode tracking
        self.current_obs = None
        self.episode_reward = 0.0
        self.episode_length = 0
        self.episode_costs = {
            'illness': 0.0,
            'free_vax': 0.0,
            'paid_vax_revenue': 0.0,
        }
        self.episode_states = {
            'susceptible': [],
            'infected': [],
            'vaccinated': [],
        }
        self.episode_actions = []  # Track free_group_fraction per step

        # Recent metrics for progress display
        self.recent_episode_rewards = []
        self.recent_update_metrics = {}
        self.recent_actor_metrics = {}  # Track most recent actor update separately

    def _update_mse_coef(self) -> None:
        """Update MSE guidance coefficient based on schedule.

        Progress is computed from when learning starts (after warm-up),
        not from the beginning of training. Annealing spans mse_anneal_fraction
        of the learning phase (e.g., 0.8 = anneal over first 80%, then stay at end value).
        """
        if not self.config.use_mse_guidance:
            return

        # Keep initial value during warm-up (no learning happening)
        if self.timesteps_collected <= self.config.learning_starts:
            self.mse_coef = self.config.mse_coef
            return

        # Compute progress based on learning phase only
        learning_steps = self.timesteps_collected - self.config.learning_starts
        total_learning_steps = self.training_config.total_timesteps - self.config.learning_starts

        # Anneal over mse_anneal_fraction of the learning phase
        anneal_steps = total_learning_steps * self.config.mse_anneal_fraction
        progress = learning_steps / max(anneal_steps, 1)
        progress = min(1.0, progress)  # Clamp to 1.0 after annealing phase ends

        if self.config.mse_schedule == "constant":
            self.mse_coef = self.config.mse_coef
        elif self.config.mse_schedule == "linear":
            self.mse_coef = self.config.mse_coef + (self.config.mse_coef_end - self.config.mse_coef) * progress
        elif self.config.mse_schedule == "exponential":
            decay_rate = -np.log(max(self.config.mse_coef_end / self.config.mse_coef, 1e-8))
            self.mse_coef = self.config.mse_coef * np.exp(-decay_rate * progress)

    def collect_experience(self, num_steps: int) -> Dict[str, float]:
        """
        Collect experience by interacting with the environment.

        During warm-up (before learning_starts), uses heuristic policy.
        After warm-up, uses actor with exploration noise.

        Args:
            num_steps: Number of steps to collect

        Returns:
            Dict with collection metrics
        """
        if self.current_obs is None:
            self.current_obs, _ = self.env.reset()

        total_reward = 0.0
        episodes_completed = 0
        steps_collected = 0

        while steps_collected < num_steps:
            # Select action and optionally compute heuristic target for MSE guidance
            # Heuristic must be computed BEFORE env.step to match current_obs state
            heuristic_target = None

            if self.timesteps_collected < self.config.learning_starts:
                # Warm-up: use heuristic policy
                action = self.heuristic_policy.get_action(self.current_obs, self.env)
                continuous_action = action.astype(np.float32)  # Already 0 or 1

                # For MSE guidance, convert hard action to soft target (avoid recomputing)
                # Only compute if mse_coef > 0 (skip when annealed to 0)
                if self.config.use_mse_guidance and self.mse_coef > 0:
                    temp = self.config.heuristic_temperature
                    heuristic_target = np.where(
                        action == 1,
                        1.0 - 0.1 / temp,
                        0.1 / temp,
                    ).astype(np.float32)
                    heuristic_target = np.clip(heuristic_target, 0.01, 0.99)
            else:
                # Use actor with exploration noise
                continuous_action, discrete_action = self.actor_critic.select_action(
                    self.current_obs,
                    self.device,
                    add_noise=True,
                    noise_std=self.config.exploration_noise,
                )
                continuous_action = continuous_action.cpu().numpy()
                action = discrete_action.cpu().numpy().astype(np.int32)

                # Compute heuristic target for MSE guidance
                # Only compute if mse_coef > 0 (skip when annealed to 0)
                if self.config.use_mse_guidance and self.mse_coef > 0:
                    heuristic_target = self.heuristic_policy.get_soft_action(
                        self.current_obs, self.env, temperature=self.config.heuristic_temperature
                    )

            # Step environment
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Store transition with heuristic target
            self.replay_buffer.push(
                state=self.current_obs,
                action=continuous_action,
                reward=reward,
                next_state=next_obs,
                done=done,
                heuristic_target=heuristic_target,
            )

            # Track episode metrics
            self.episode_reward += reward
            self.episode_length += 1
            if 'illness_cost' in info:
                self.episode_costs['illness'] += info['illness_cost']
            if 'free_vax_cost' in info:
                self.episode_costs['free_vax'] += info['free_vax_cost']
            if 'paid_vax_revenue' in info:
                self.episode_costs['paid_vax_revenue'] += info['paid_vax_revenue']

            # Track state fractions and actions
            if 'susceptible_frac' in info:
                self.episode_states['susceptible'].append(info['susceptible_frac'])
                self.episode_states['infected'].append(info['infected_frac'])
                self.episode_states['vaccinated'].append(info['vaccinated_frac'])
            self.episode_actions.append(action.mean())  # Mean free fraction

            total_reward += reward
            steps_collected += 1
            self.timesteps_collected += 1

            if done:
                # Log episode
                self._log_episode()
                episodes_completed += 1
                self.episodes_completed += 1

                # Reset
                self.current_obs, _ = self.env.reset()
                self.episode_reward = 0.0
                self.episode_length = 0
                self.episode_costs = {'illness': 0.0, 'free_vax': 0.0, 'paid_vax_revenue': 0.0}
                self.episode_states = {'susceptible': [], 'infected': [], 'vaccinated': []}
                self.episode_actions = []
            else:
                self.current_obs = next_obs

        return {
            'steps': steps_collected,
            'episodes': episodes_completed,
            'mean_reward': total_reward / max(steps_collected, 1),
        }

    def _log_episode(self) -> None:
        """Log episode metrics to TensorBoard."""
        # Track recent rewards for progress display
        self.recent_episode_rewards.append(self.episode_reward)
        if len(self.recent_episode_rewards) > 10:
            self.recent_episode_rewards.pop(0)

        if self.writer is not None:
            step = self.timesteps_collected

            # Episode metrics
            self.writer.add_scalar('episode/reward', self.episode_reward, step)
            self.writer.add_scalar('episode/length', self.episode_length, step)

            # Cost metrics
            total_cost = self.episode_costs['illness'] + self.episode_costs['free_vax'] - self.episode_costs['paid_vax_revenue']
            self.writer.add_scalar('costs/illness', self.episode_costs['illness'], step)
            self.writer.add_scalar('costs/free_vaccination', self.episode_costs['free_vax'], step)
            self.writer.add_scalar('costs/paid_vax_revenue', self.episode_costs['paid_vax_revenue'], step)
            self.writer.add_scalar('costs/total', total_cost, step)

            # State metrics (mean over episode)
            if self.episode_states['susceptible']:
                self.writer.add_scalar('states/susceptible', np.mean(self.episode_states['susceptible']), step)
                self.writer.add_scalar('states/infected', np.mean(self.episode_states['infected']), step)
                self.writer.add_scalar('states/vaccinated', np.mean(self.episode_states['vaccinated']), step)

            # Decision metrics
            if self.episode_actions:
                self.writer.add_scalar('decisions/free_group_fraction', np.mean(self.episode_actions), step)

            # Time metrics
            self.writer.add_scalar('time/episodes', self.episodes_completed, step)

    def update(self) -> Dict[str, float]:
        """
        Perform one update step (multiple gradient updates).

        Returns:
            Dict with update metrics
        """
        if not self.replay_buffer.is_ready(self.config.batch_size):
            return {}

        critic_losses = []
        actor_losses = []
        mse_losses = []
        q1_values = []
        q2_values = []

        # Sample batch (now includes heuristic_targets)
        states, actions, rewards, next_states, dones, heuristic_targets = self.replay_buffer.sample_tensors(
            self.config.batch_size, self.device
        )

        # Update critics
        critic_loss, q1_mean, q2_mean = self._update_critics(states, actions, rewards, next_states, dones)
        critic_losses.append(critic_loss)
        q1_values.append(q1_mean)
        q2_values.append(q2_mean)
        self.critic_updates += 1

        # Delayed actor update
        actor_metrics = None
        if self.critic_updates % self.config.policy_delay == 0:
            actor_metrics = self._update_actor(states, heuristic_targets)
            actor_losses.append(actor_metrics['actor_loss'])
            if self.config.use_mse_guidance:
                mse_losses.append(actor_metrics['mse_loss'])

            # Soft update targets
            self.actor_critic.soft_update(tau=self.config.tau)
            self.updates_performed += 1

            # Update MSE coefficient
            self._update_mse_coef()

        metrics = {
            'critic_loss': np.mean(critic_losses) if critic_losses else 0.0,
            'actor_loss': np.mean(actor_losses) if actor_losses else 0.0,
            'q1_mean': np.mean(q1_values) if q1_values else 0.0,
            'q2_mean': np.mean(q2_values) if q2_values else 0.0,
        }

        if self.config.use_mse_guidance and mse_losses:
            metrics['mse_loss'] = np.mean(mse_losses)
            metrics['guidance_coef'] = self.mse_coef

        # Add gradient norms if actor was updated and gradient logging is enabled
        if actor_metrics is not None:
            metrics['pure_actor_loss'] = actor_metrics['pure_actor_loss']
            if 'pure_actor_grad_norm' in actor_metrics:
                metrics['pure_actor_grad_norm'] = actor_metrics['pure_actor_grad_norm']
                metrics['mse_grad_norm'] = actor_metrics['mse_grad_norm']

        return metrics

    def _update_critics(
        self,
        states: List[Dict],
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: List[Dict],
        dones: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Update twin critics."""
        batch_size = len(states)

        # Convert to tensors
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # Compute target Q-values
        with torch.no_grad():
            target_q_values = []
            for i in range(batch_size):
                next_obs = next_states[i]
                K = next_obs['num_groups']

                # Get target action with noise
                next_action = self.actor_critic.actor_target.forward_from_obs(next_obs, self.device)
                noise = torch.randn_like(next_action) * self.config.target_noise
                noise = torch.clamp(noise, -self.config.noise_clip, self.config.noise_clip)
                next_action = torch.clamp(next_action + noise, 0, 1)

                # Get target Q-values (take minimum)
                tensors = self.actor_critic.critic1_target._obs_to_tensors(next_obs, self.device)
                q1_target = self.actor_critic.critic1_target(
                    tensors[0], tensors[1], tensors[2], tensors[3], next_action, tensors[4]
                )
                q2_target = self.actor_critic.critic2_target(
                    tensors[0], tensors[1], tensors[2], tensors[3], next_action, tensors[4]
                )
                target_q = torch.min(q1_target, q2_target)
                target_q_values.append(target_q)

            target_q_values = torch.stack(target_q_values)
            target_q = rewards_t + (1 - dones_t) * self.config.gamma * target_q_values

        # Compute current Q-values
        q1_values = []
        q2_values = []
        for i in range(batch_size):
            obs = states[i]
            action = torch.tensor(actions[i], dtype=torch.float32, device=self.device)
            K = obs['num_groups']
            action = action[:K]  # Trim to actual K

            tensors = self.actor_critic.critic1._obs_to_tensors(obs, self.device)
            q1 = self.actor_critic.critic1(
                tensors[0], tensors[1], tensors[2], tensors[3], action, tensors[4]
            )
            q2 = self.actor_critic.critic2(
                tensors[0], tensors[1], tensors[2], tensors[3], action, tensors[4]
            )
            q1_values.append(q1)
            q2_values.append(q2)

        q1_values = torch.stack(q1_values)
        q2_values = torch.stack(q2_values)

        # Critic loss
        critic_loss = F.mse_loss(q1_values, target_q) + F.mse_loss(q2_values, target_q)

        # Optimize critics
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.config.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(self.actor_critic.get_critic_params(), self.config.max_grad_norm)
        self.critic_optimizer.step()

        return critic_loss.item(), q1_values.mean().item(), q2_values.mean().item()

    def _compute_gradient_norm(self, params) -> float:
        """Compute total gradient norm across parameters."""
        total_norm = 0.0
        for p in params:
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5

    def _update_actor(
        self,
        states: List[Dict],
        heuristic_targets: List[Optional[np.ndarray]],
    ) -> Dict[str, float]:
        """Update actor with optional MSE guidance loss.

        Args:
            states: List of observation dicts
            heuristic_targets: List of soft heuristic targets (stored at collection time)

        Returns:
            Dict with actor_loss, mse_loss, and gradient norms
        """
        batch_size = len(states)

        # Compute actor loss: -Q1(s, actor(s))
        q_values = []
        actor_outputs = []
        for i in range(batch_size):
            obs = states[i]

            # Get actor output
            action = self.actor_critic.actor.forward_from_obs(obs, self.device)
            actor_outputs.append(action)

            # Get Q1 value for this action
            tensors = self.actor_critic.critic1._obs_to_tensors(obs, self.device)
            q1 = self.actor_critic.critic1(
                tensors[0], tensors[1], tensors[2], tensors[3], action, tensors[4]
            )
            q_values.append(q1)

        q_values = torch.stack(q_values)
        pure_actor_loss = -q_values.mean()

        # MSE guidance loss (pushes actor toward heuristic)
        # Uses stored heuristic targets computed at collection time (correct state)
        mse_loss = None
        mse_loss_value = 0.0
        if self.config.use_mse_guidance and self.mse_coef > 0:
            mse_losses = []
            for i in range(batch_size):
                # Use stored heuristic target (computed at collection time)
                h_target = heuristic_targets[i]
                if h_target is None:
                    # Skip if no heuristic target stored (e.g., old buffer entries)
                    continue

                heuristic_target = torch.tensor(h_target, dtype=torch.float32, device=self.device)

                # Compute MSE between actor output and heuristic target
                actor_output = actor_outputs[i]
                mse = F.mse_loss(actor_output, heuristic_target)
                mse_losses.append(mse)

            if mse_losses:
                mse_loss = torch.stack(mse_losses).mean()
                mse_loss_value = mse_loss.item()

        # Compute gradient norms for each component separately (optional, slower)
        actor_params = list(self.actor_critic.get_actor_params())
        pure_actor_grad_norm = 0.0
        mse_grad_norm = 0.0

        if self.config.log_gradient_norms and mse_loss is not None:
            # Compute gradient from pure actor loss
            self.actor_optimizer.zero_grad()
            pure_actor_loss.backward(retain_graph=True)
            pure_actor_grad_norm = self._compute_gradient_norm(actor_params)

            # Compute gradient from MSE loss (scaled by coefficient)
            self.actor_optimizer.zero_grad()
            (self.mse_coef * mse_loss).backward(retain_graph=True)
            mse_grad_norm = self._compute_gradient_norm(actor_params)

            # Now compute combined loss and step
            combined_loss = pure_actor_loss + self.mse_coef * mse_loss
            self.actor_optimizer.zero_grad()
            combined_loss.backward()
        elif mse_loss is not None:
            # No gradient logging, just compute combined loss directly
            combined_loss = pure_actor_loss + self.mse_coef * mse_loss
            self.actor_optimizer.zero_grad()
            combined_loss.backward()
        else:
            # No MSE loss, just use pure actor loss
            self.actor_optimizer.zero_grad()
            pure_actor_loss.backward()
            if self.config.log_gradient_norms:
                pure_actor_grad_norm = self._compute_gradient_norm(actor_params)

        if self.config.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(actor_params, self.config.max_grad_norm)
        self.actor_optimizer.step()

        # Log histograms (every 100 actor updates to avoid overhead)
        if self.writer is not None and self.updates_performed % 100 == 0:
            step = self.timesteps_collected

            # Actor outputs distribution (shows policy confidence)
            actor_outputs_tensor = torch.stack(actor_outputs).detach()
            self.writer.add_histogram('distributions/actor_outputs', actor_outputs_tensor, step)

            # Q-values distribution (shows value estimation health)
            self.writer.add_histogram('distributions/q_values', q_values.detach(), step)

            # Actor vs Heuristic comparison (when using MSE guidance)
            if mse_loss is not None:
                # Collect valid heuristic targets
                valid_targets = [
                    torch.tensor(h_target, dtype=torch.float32, device=self.device)
                    for h_target in heuristic_targets if h_target is not None
                ]
                if valid_targets:
                    heuristic_tensor = torch.stack(valid_targets)
                    self.writer.add_histogram('distributions/heuristic_targets', heuristic_tensor, step)

        # Return metrics dict
        total_loss = pure_actor_loss.item()
        if mse_loss is not None:
            total_loss += self.mse_coef * mse_loss_value

        result = {
            'actor_loss': total_loss,
            'pure_actor_loss': pure_actor_loss.item(),
            'mse_loss': mse_loss_value,
        }

        if self.config.log_gradient_norms:
            result['pure_actor_grad_norm'] = pure_actor_grad_norm
            result['mse_grad_norm'] = mse_grad_norm

        return result

    def train(
        self,
        total_timesteps: Optional[int] = None,
        eval_freq: int = 10000,
        checkpoint_freq: int = 50000,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Main training loop.

        Args:
            total_timesteps: Total timesteps to train
            eval_freq: Evaluate every N timesteps
            checkpoint_freq: Checkpoint every N timesteps
            verbose: Print progress

        Returns:
            Training results dict
        """
        total_timesteps = total_timesteps or self.training_config.total_timesteps
        target_timesteps = self.timesteps_collected + total_timesteps

        start_time = time.time()
        last_log_time = start_time
        last_checkpoint_timesteps = self.timesteps_collected

        if verbose:
            print(f"Starting TD3 training for {total_timesteps:,} timesteps")
            print(f"  Device: {self.device}")
            print(f"  Log file: {self.log_file}")
            print(f"  Checkpoint dir: {self.checkpoint_dir}")
            if self.writer is not None:
                print(f"  TensorBoard: tensorboard --logdir \"{Path(self.tb_log_dir).resolve()}\"")
            print(f"  Warm-up: {self.config.learning_starts:,} steps (heuristic H={self.config.heuristic_horizon})")
            print(f"  Update every: {self.config.update_every} steps")
            if self.config.use_mse_guidance:
                anneal_info = f"coef={self.config.mse_coef} -> {self.config.mse_coef_end} ({self.config.mse_schedule})"
                if self.config.mse_anneal_fraction < 1.0:
                    anneal_info += f", anneal over {self.config.mse_anneal_fraction:.0%} of training"
                print(f"  MSE guidance: {anneal_info}")

        while self.timesteps_collected < target_timesteps:
            # Collect experience
            collect_metrics = self.collect_experience(num_steps=1)

            # Update if buffer is ready and it's time to update
            if (self.replay_buffer.is_ready(self.config.learning_starts) and
                    self.timesteps_collected % self.config.update_every == 0):
                update_metrics = self.update()

                # Save for progress display
                if update_metrics:
                    self.recent_update_metrics = update_metrics
                    # Track actor metrics separately (only when actor was updated)
                    if 'pure_actor_loss' in update_metrics:
                        self.recent_actor_metrics = {
                            'actor_loss': update_metrics['actor_loss'],
                            'pure_actor_loss': update_metrics['pure_actor_loss'],
                            'mse_loss': update_metrics.get('mse_loss', 0.0),
                            'guidance_coef': update_metrics.get('guidance_coef', 0.0),
                        }

                # Log to TensorBoard
                if self.writer is not None and update_metrics:
                    step = self.timesteps_collected

                    # Always log critic metrics (critic updates every step)
                    self.writer.add_scalar('losses/critic_loss', update_metrics.get('critic_loss', 0), step)
                    self.writer.add_scalar('policy/q1_mean', update_metrics.get('q1_mean', 0), step)
                    self.writer.add_scalar('policy/q2_mean', update_metrics.get('q2_mean', 0), step)

                    # Only log actor metrics when actor was actually updated (avoids oscillating 0s)
                    if 'pure_actor_loss' in update_metrics:
                        self.writer.add_scalar('losses/actor_loss', update_metrics['actor_loss'], step)
                        if 'mse_loss' in update_metrics:
                            self.writer.add_scalar('losses/mse_guidance', update_metrics['mse_loss'], step)
                            self.writer.add_scalar('policy/guidance_coef', update_metrics['guidance_coef'], step)

                        # Gradient norms (to understand relative impact of actor vs MSE loss)
                        if 'pure_actor_grad_norm' in update_metrics:
                            self.writer.add_scalar('gradients/pure_actor_grad_norm', update_metrics['pure_actor_grad_norm'], step)
                            self.writer.add_scalar('gradients/mse_grad_norm', update_metrics['mse_grad_norm'], step)
                            # Also log the ratio for easy comparison
                            pure_norm = update_metrics['pure_actor_grad_norm']
                            mse_norm = update_metrics['mse_grad_norm']
                            if pure_norm > 1e-8:
                                self.writer.add_scalar('gradients/mse_to_actor_ratio', mse_norm / pure_norm, step)

                    # FPS
                    elapsed = time.time() - start_time
                    fps = self.timesteps_collected / elapsed if elapsed > 0 else 0
                    self.writer.add_scalar('time/fps', fps, step)

            # Logging (similar to PPO output)
            current_time = time.time()
            if verbose and current_time - last_log_time > 10:  # Log every 10 seconds
                elapsed = current_time - start_time
                fps = self.timesteps_collected / elapsed if elapsed > 0 else 0

                # Build progress string
                mean_reward = np.mean(self.recent_episode_rewards) if self.recent_episode_rewards else 0.0
                critic_loss = self.recent_update_metrics.get('critic_loss', 0.0)

                progress_str = (
                    f"\rSteps: {self.timesteps_collected:>8d} | "
                    f"Episodes: {self.episodes_completed:>4d} | "
                    f"Reward: {mean_reward:>8.1f} | "
                    f"Critic Loss: {critic_loss:>7.4f}"
                )

                # Show actor/MSE losses from most recent actor update
                if self.recent_actor_metrics:
                    actor_loss = self.recent_actor_metrics['actor_loss']
                    progress_str += f" | Actor Loss: {actor_loss:>7.4f}"

                    # Add MSE guidance loss if using heuristic guidance
                    if self.config.use_mse_guidance and self.recent_actor_metrics.get('mse_loss', 0) > 0:
                        mse_loss = self.recent_actor_metrics['mse_loss']
                        guidance_coef = self.recent_actor_metrics.get('guidance_coef', 0)
                        progress_str += f" | MSE: {mse_loss:>6.4f} (coef={guidance_coef:.2f})"

                progress_str += f" | FPS: {fps:>6.0f}"

                print(progress_str.ljust(140))
                last_log_time = current_time

            # Checkpoint
            if self.timesteps_collected - last_checkpoint_timesteps >= checkpoint_freq:
                checkpoint_path = self.save_checkpoint()
                if verbose:
                    print(f"  Saved checkpoint: {checkpoint_path}")
                last_checkpoint_timesteps = self.timesteps_collected

        # Final checkpoint
        final_checkpoint = self.save_checkpoint(prefix="final")

        total_time = time.time() - start_time
        results = {
            'total_timesteps': self.timesteps_collected,
            'total_episodes': self.episodes_completed,
            'total_updates': self.updates_performed,
            'total_time': total_time,
            'final_checkpoint': final_checkpoint,
        }

        if verbose:
            print(f"\nTraining complete!")
            print(f"  Total timesteps: {self.timesteps_collected:,}")
            print(f"  Total episodes: {self.episodes_completed:,}")
            print(f"  Total time: {total_time:.1f}s")

        return results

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
            'algorithm': 'td3',  # Algorithm identifier
            'model_state_dict': {
                'actor': self.actor_critic.actor.state_dict(),
                'critic1': self.actor_critic.critic1.state_dict(),
                'critic2': self.actor_critic.critic2.state_dict(),
            },
            'target_state_dict': {
                'actor': self.actor_critic.actor_target.state_dict(),
                'critic1': self.actor_critic.critic1_target.state_dict(),
                'critic2': self.actor_critic.critic2_target.state_dict(),
            },
            'optimizer_state_dict': {
                'actor': self.actor_optimizer.state_dict(),
                'critic': self.critic_optimizer.state_dict(),
            },
            'timesteps_collected': self.timesteps_collected,
            'episodes_completed': self.episodes_completed,
            'updates_performed': self.updates_performed,
            'critic_updates': self.critic_updates,
            'config': {
                'td3': self.config.__dict__,
                'training': self.training_config.__dict__,
            },
            'mse_coef': self.mse_coef,
            'saved_at': datetime.now().isoformat(),
            'tb_log_dir': self.tb_log_dir,
            'log_file': self.log_file,
        }

        torch.save(checkpoint, path)
        return str(path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        env: VaccineAllocationGymEnv,
        actor_critic: TD3ActorCritic,
        device: Optional[torch.device] = None,
        tb_log_dir: Optional[str] = None,
        log_file: Optional[str] = None,
        checkpoint: Optional[Dict] = None,
        config_overrides: Optional[Dict] = None,
    ) -> 'TD3Trainer':
        """Load trainer from checkpoint."""
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if checkpoint is None:
            checkpoint = torch.load(path, map_location=device)

        # Load config with backward compatibility for old kl_* parameter names
        config_dict = checkpoint['config']['td3'].copy()

        # Map old kl_* parameters to new mse_* parameters for backward compatibility
        kl_to_mse_mapping = {
            'use_kl_regularization': 'use_mse_guidance',
            'kl_coef': 'mse_coef',
            'kl_coef_end': 'mse_coef_end',
            'kl_schedule': 'mse_schedule',
        }
        for old_key, new_key in kl_to_mse_mapping.items():
            if old_key in config_dict and new_key not in config_dict:
                config_dict[new_key] = config_dict.pop(old_key)
            elif old_key in config_dict:
                # Remove old key if new key already exists
                config_dict.pop(old_key)

        if config_overrides:
            config_dict.update(config_overrides)
        config = TD3Config(**config_dict)
        training_config = TrainingConfig(**checkpoint['config']['training'])

        if tb_log_dir is None:
            tb_log_dir = checkpoint.get('tb_log_dir', None)
        if log_file is None:
            log_file = checkpoint.get('log_file', None)

        trainer = cls(
            env=env,
            actor_critic=actor_critic,
            config=config,
            training_config=training_config,
            device=device,
            tb_log_dir=tb_log_dir,
            log_file=log_file,
        )

        # Load model state
        trainer.actor_critic.actor.load_state_dict(checkpoint['model_state_dict']['actor'])
        trainer.actor_critic.critic1.load_state_dict(checkpoint['model_state_dict']['critic1'])
        trainer.actor_critic.critic2.load_state_dict(checkpoint['model_state_dict']['critic2'])

        # Load target state
        trainer.actor_critic.actor_target.load_state_dict(checkpoint['target_state_dict']['actor'])
        trainer.actor_critic.critic1_target.load_state_dict(checkpoint['target_state_dict']['critic1'])
        trainer.actor_critic.critic2_target.load_state_dict(checkpoint['target_state_dict']['critic2'])

        # Load optimizer state
        trainer.actor_optimizer.load_state_dict(checkpoint['optimizer_state_dict']['actor'])
        trainer.critic_optimizer.load_state_dict(checkpoint['optimizer_state_dict']['critic'])

        # Load training state
        trainer.timesteps_collected = checkpoint['timesteps_collected']
        trainer.episodes_completed = checkpoint['episodes_completed']
        trainer.updates_performed = checkpoint['updates_performed']
        trainer.critic_updates = checkpoint.get('critic_updates', 0)
        # Backward compatibility: support old 'kl_coef' checkpoints
        trainer.mse_coef = checkpoint.get('mse_coef', checkpoint.get('kl_coef', config.mse_coef))

        return trainer
