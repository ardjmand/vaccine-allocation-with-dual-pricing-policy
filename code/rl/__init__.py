"""
RL module for Vaccine Allocation with Dual Pricing Policy.

This module provides:
- PPO and TD3 configuration and training
- Gymnasium environment wrapper
- GNN-based actor-critic networks
- Rollout buffer with GAE (PPO) and replay buffer (TD3)
- Vectorized environment support
- Policy implementations (static and trained)
- Evaluation framework with problem generation and results storage
"""

from .config import PPOConfig, TD3Config, TrainingConfig, EvalConfig
from .gym_env import VaccineAllocationGymEnv
from .vec_env import VecEnv
from .batched_env import BatchedVaccineEnvironment
from .gnn_networks import GNNEncoder, ActorHead, CriticHead, GNNActorCritic
from .td3_networks import TD3Actor, TD3Critic, TD3ActorCritic
from .ppo_trainer import PPOTrainer
from .td3_trainer import TD3Trainer
from .rollout_buffer import RolloutBuffer, EpisodeBuffer, StepMetricsBuffer
from .replay_buffer import GraphReplayBuffer

# Policy implementations
from .policies import (
    BasePolicy,
    AllFreePolicy,
    AllPaidPolicy,
    RandomPolicy,
    HalfFreePolicy,
    HighRiskFreePolicy,
    PriceSensitiveFreePolicy,
    LargestGroupsFreePolicy,
    MostInfectedFreePolicy,
    CompositeScorePolicy,
    TrainedPolicy,
    get_policy,
    list_policies,
    register_policy,
    POLICY_REGISTRY,
)

# Evaluation framework
from .evaluation import (
    Problem,
    ProblemSet,
    EpisodeResult,
    PolicyEvaluation,
    EvaluationResults,
    Evaluator,
)

__all__ = [
    # Config
    'PPOConfig',
    'TD3Config',
    'TrainingConfig',
    'EvalConfig',
    # Environment
    'VaccineAllocationGymEnv',
    'VecEnv',
    'BatchedVaccineEnvironment',
    # Networks (PPO)
    'GNNEncoder',
    'ActorHead',
    'CriticHead',
    'GNNActorCritic',
    # Networks (TD3)
    'TD3Actor',
    'TD3Critic',
    'TD3ActorCritic',
    # Training
    'PPOTrainer',
    'TD3Trainer',
    'RolloutBuffer',
    'EpisodeBuffer',
    'StepMetricsBuffer',
    'GraphReplayBuffer',
    # Policies
    'BasePolicy',
    'AllFreePolicy',
    'AllPaidPolicy',
    'RandomPolicy',
    'HalfFreePolicy',
    'HighRiskFreePolicy',
    'PriceSensitiveFreePolicy',
    'LargestGroupsFreePolicy',
    'MostInfectedFreePolicy',
    'CompositeScorePolicy',
    'TrainedPolicy',
    'get_policy',
    'list_policies',
    'register_policy',
    'POLICY_REGISTRY',
    # Evaluation
    'Problem',
    'ProblemSet',
    'EpisodeResult',
    'PolicyEvaluation',
    'EvaluationResults',
    'Evaluator',
]
