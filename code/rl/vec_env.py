"""
Vectorized environment wrapper for parallel rollout collection.

Manages multiple environment instances running in parallel using
ThreadPoolExecutor for concurrent environment stepping.

This module is problem-agnostic and can be reused across different domains.
"""

from typing import List, Dict, Any, Tuple, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import torch
from torch import Tensor

from .gym_env import VaccineAllocationGymEnv


class VecEnv:
    """
    Vectorized environment that manages multiple environment instances.

    Uses ThreadPoolExecutor for parallel environment stepping.
    Handles async resets when individual environments finish episodes.

    Attributes:
        num_envs: Number of parallel environments
        envs: List of environment instances
        observations: Current observations from all environments
        sequential: If True, step environments one at a time
        max_concurrent: Maximum number of environments to step concurrently
    """

    def __init__(
        self,
        num_envs: int = 4,
        randomize: bool = True,
        decision_interval: int = 100,
        max_episode_steps: int = 30,
        terminate_on_eradication: bool = False,
        num_workers: Optional[int] = None,
        sequential: bool = False,
        max_concurrent: Optional[int] = None,
        use_nimf: bool = False,
        seed: Optional[int] = None,
    ):
        """
        Initialize vectorized environment.

        Args:
            num_envs: Number of parallel environments
            randomize: Whether to randomize environment parameters
            decision_interval: Steps between RL decisions
            max_episode_steps: Maximum steps per episode
            terminate_on_eradication: End episode when infection is eradicated
            num_workers: Number of worker threads
            sequential: If True, step environments sequentially
            max_concurrent: Maximum environments to step concurrently
            seed: If set, environment i draws its episode seeds from
                (seed, i, reset counter), so training episodes are reproducible.
        """
        self.num_envs = num_envs
        self.randomize = randomize
        self.decision_interval = decision_interval
        self.max_episode_steps = max_episode_steps
        self.terminate_on_eradication = terminate_on_eradication
        self.sequential = sequential

        # Determine effective concurrency
        if sequential:
            self.max_concurrent = 1
            self.num_workers = 1
        elif max_concurrent is not None:
            self.max_concurrent = min(max_concurrent, num_envs)
            self.num_workers = self.max_concurrent
        else:
            self.num_workers = num_workers or num_envs
            self.max_concurrent = self.num_workers

        # Create environments
        self.envs: List[VaccineAllocationGymEnv] = []
        for i in range(num_envs):
            auto_seed_base = None
            if seed is not None:
                auto_seed_base = int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0])
            env = VaccineAllocationGymEnv(
                randomize=randomize,
                decision_interval=decision_interval,
                max_episode_steps=max_episode_steps,
                terminate_on_eradication=terminate_on_eradication,
                use_nimf=use_nimf,
                auto_seed_base=auto_seed_base,
            )
            self.envs.append(env)

        # Thread pool for parallel execution
        if self.max_concurrent > 1:
            self.executor = ThreadPoolExecutor(max_workers=self.num_workers)
        else:
            self.executor = None

        # Current observations
        self.observations: List[Dict[str, Any]] = [None] * num_envs

        # Track which envs need reset
        self._needs_reset = [True] * num_envs

    def reset(self) -> List[Dict[str, Any]]:
        """Reset all environments."""
        if self.sequential or self.executor is None:
            for i in range(self.num_envs):
                obs, _ = self.envs[i].reset()
                self.observations[i] = obs
                self._needs_reset[i] = False
        else:
            def reset_env(idx: int) -> Tuple[int, Dict[str, Any]]:
                obs, _ = self.envs[idx].reset()
                return idx, obs

            futures = [self.executor.submit(reset_env, i) for i in range(self.num_envs)]

            for future in as_completed(futures):
                idx, obs = future.result()
                self.observations[idx] = obs
                self._needs_reset[idx] = False

        return self.observations.copy()

    def step(
        self,
        actions: List[Union[np.ndarray, Tensor]],
    ) -> Tuple[List[Dict[str, Any]], List[float], List[bool], List[bool], List[Dict[str, Any]]]:
        """Step all environments."""
        assert len(actions) == self.num_envs

        next_observations = [None] * self.num_envs
        rewards = [0.0] * self.num_envs
        terminateds = [False] * self.num_envs
        truncateds = [False] * self.num_envs
        infos = [{}] * self.num_envs

        if self.sequential or self.executor is None:
            for idx in range(self.num_envs):
                obs, reward, terminated, truncated, info = self.envs[idx].step(actions[idx])
                next_observations[idx] = obs
                rewards[idx] = reward
                terminateds[idx] = terminated
                truncateds[idx] = truncated
                infos[idx] = info

                if terminated or truncated:
                    self._needs_reset[idx] = True
        else:
            def step_env(idx: int, action: Union[np.ndarray, Tensor]) -> Tuple:
                obs, reward, terminated, truncated, info = self.envs[idx].step(action)
                return idx, obs, reward, terminated, truncated, info

            futures = [
                self.executor.submit(step_env, i, actions[i])
                for i in range(self.num_envs)
            ]

            for future in as_completed(futures):
                idx, obs, reward, terminated, truncated, info = future.result()
                next_observations[idx] = obs
                rewards[idx] = reward
                terminateds[idx] = terminated
                truncateds[idx] = truncated
                infos[idx] = info

                if terminated or truncated:
                    self._needs_reset[idx] = True

        self.observations = next_observations
        return next_observations, rewards, terminateds, truncateds, infos

    def step_and_reset(
        self,
        actions: List[Union[np.ndarray, Tensor]],
    ) -> Tuple[List[Dict[str, Any]], List[float], List[bool], List[bool], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Step all environments and auto-reset finished ones."""
        assert len(actions) == self.num_envs

        next_observations = [None] * self.num_envs
        rewards = [0.0] * self.num_envs
        terminateds = [False] * self.num_envs
        truncateds = [False] * self.num_envs
        infos = [{}] * self.num_envs
        reset_infos = [{}] * self.num_envs

        if self.sequential or self.executor is None:
            for idx in range(self.num_envs):
                obs, reward, terminated, truncated, info = self.envs[idx].step(actions[idx])
                reset_info = {}

                if terminated or truncated:
                    obs, reset_info = self.envs[idx].reset()

                next_observations[idx] = obs
                rewards[idx] = reward
                terminateds[idx] = terminated
                truncateds[idx] = truncated
                infos[idx] = info
                reset_infos[idx] = reset_info
        else:
            def step_and_maybe_reset(idx: int, action: Union[np.ndarray, Tensor]) -> Tuple:
                obs, reward, terminated, truncated, info = self.envs[idx].step(action)
                reset_info = {}

                if terminated or truncated:
                    obs, reset_info = self.envs[idx].reset()

                return idx, obs, reward, terminated, truncated, info, reset_info

            futures = [
                self.executor.submit(step_and_maybe_reset, i, actions[i])
                for i in range(self.num_envs)
            ]

            for future in as_completed(futures):
                idx, obs, reward, terminated, truncated, info, reset_info = future.result()
                next_observations[idx] = obs
                rewards[idx] = reward
                terminateds[idx] = terminated
                truncateds[idx] = truncated
                infos[idx] = info
                reset_infos[idx] = reset_info

        self.observations = next_observations
        return next_observations, rewards, terminateds, truncateds, infos, reset_infos

    def close(self):
        """Clean up resources."""
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        for env in self.envs:
            env.close()

    def __del__(self):
        try:
            self.close()
        except:
            pass

    @property
    def single_observation_space(self):
        return self.envs[0].observation_space

    @property
    def single_action_space(self):
        return self.envs[0].action_space
