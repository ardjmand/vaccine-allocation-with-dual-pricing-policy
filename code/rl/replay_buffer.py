"""
Replay buffer for off-policy RL with graph-structured observations.

Stores transitions (state, action, reward, next_state, done) where states
are graph observations from the vaccine allocation environment.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque
import random


@dataclass
class Transition:
    """Single transition in replay buffer."""
    state: Dict[str, Any]
    action: np.ndarray  # Continuous action [K]
    reward: float
    next_state: Dict[str, Any]
    done: bool
    heuristic_target: Optional[np.ndarray] = None  # Soft heuristic target [K] for MSE guidance


class GraphReplayBuffer:
    """
    Replay buffer for graph-structured observations.

    Stores transitions with variable-sized graphs (different N, K across episodes).
    Uses efficient storage by keeping tensors on CPU until sampling.
    """

    def __init__(self, capacity: int = 1_000_000):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        reward: float,
        next_state: Dict[str, Any],
        done: bool,
        heuristic_target: Optional[np.ndarray] = None,
    ) -> None:
        """
        Store a transition.

        Args:
            state: Current observation dictionary
            action: Action taken (continuous values)
            reward: Reward received
            next_state: Next observation dictionary
            done: Whether episode ended
            heuristic_target: Optional soft heuristic target for MSE guidance
        """
        # Convert tensors to numpy for CPU storage
        state_cpu = self._to_numpy(state)
        next_state_cpu = self._to_numpy(next_state)

        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()

        # Convert heuristic target to numpy if needed
        if heuristic_target is not None:
            if isinstance(heuristic_target, torch.Tensor):
                heuristic_target = heuristic_target.cpu().numpy()
            heuristic_target = heuristic_target.astype(np.float32)

        transition = Transition(
            state=state_cpu,
            action=action.astype(np.float32),
            reward=float(reward),
            next_state=next_state_cpu,
            done=bool(done),
            heuristic_target=heuristic_target,
        )
        self.buffer.append(transition)

    def _to_numpy(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Convert observation tensors to numpy arrays."""
        result = {}
        for key, value in obs.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.cpu().numpy()
            elif isinstance(value, np.ndarray):
                result[key] = value.copy()
            else:
                result[key] = value
        return result

    def sample(self, batch_size: int) -> List[Transition]:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            List of Transition objects
        """
        return random.sample(list(self.buffer), min(batch_size, len(self.buffer)))

    def sample_tensors(
        self,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[List[Dict], np.ndarray, np.ndarray, List[Dict], np.ndarray, List[Optional[np.ndarray]]]:
        """
        Sample and convert to tensors.

        Args:
            batch_size: Number of transitions to sample
            device: Target device for tensors

        Returns:
            Tuple of (states, actions, rewards, next_states, dones, heuristic_targets)
            - states, next_states: List of observation dicts (tensors on device)
            - actions: [batch_size, max_K] numpy array
            - rewards: [batch_size] numpy array
            - dones: [batch_size] numpy array
            - heuristic_targets: List of [K] numpy arrays (or None if not stored)
        """
        transitions = self.sample(batch_size)

        states = []
        next_states = []
        actions = []
        rewards = []
        dones = []
        heuristic_targets = []

        for t in transitions:
            states.append(self._to_device(t.state, device))
            next_states.append(self._to_device(t.next_state, device))
            actions.append(t.action)
            rewards.append(t.reward)
            dones.append(float(t.done))
            heuristic_targets.append(t.heuristic_target)

        return (
            states,
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            next_states,
            np.array(dones, dtype=np.float32),
            heuristic_targets,
        )

    def _to_device(self, obs: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
        """Convert observation to tensors on device."""
        result = {}
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                if value.dtype in [np.float32, np.float64]:
                    result[key] = torch.tensor(value, dtype=torch.float32, device=device)
                elif value.dtype in [np.int32, np.int64]:
                    result[key] = torch.tensor(value, dtype=torch.long, device=device)
                else:
                    result[key] = value
            else:
                result[key] = value
        return result

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, min_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= min_size

    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()

    def save(self, path: str) -> None:
        """
        Save buffer to file.

        Note: Can be large for big buffers. Consider saving only recent transitions.
        """
        data = {
            'capacity': self.capacity,
            'transitions': list(self.buffer),
        }
        torch.save(data, path)

    @classmethod
    def load(cls, path: str) -> 'GraphReplayBuffer':
        """Load buffer from file."""
        data = torch.load(path)
        buffer = cls(capacity=data['capacity'])
        buffer.buffer = deque(data['transitions'], maxlen=data['capacity'])
        return buffer
