"""
Multi-AUV Autonomous Collaborative Search System using MADRL.

A research-grade implementation of multi-agent deep reinforcement learning
for autonomous underwater vehicle coordination in target search tasks.

Modules:
    env: PettingZoo-based multi-AUV environment
    algorithms: MAPPO, MADDPG, TD3-MADDPG implementations
    utils: Configuration, buffers, networks, normalization
    train: Training scripts with CLI
    evaluation: Metrics, visualization, plotting tools

Usage:
    # Create environment
    from multi_auv_project.env import make_env
    env = make_env(num_auvs=3, num_targets=2)

    # Train MAPPO
    python -m multi_auv_project.train.train_mappo --device cuda

    # Train MADDPG
    python -m multi_auv_project.train.train_maddpg --device cuda

    # Train TD3-MADDPG
    python -m multi_auv_project.train.train_td3 --device cuda
"""

__version__ = "1.0.0"
__author__ = "Multi-AUV Research Team"

from .env import make_env, MultiAUVEnv
from .algorithms import MAPPO, MADDPG, TD3MADDPG
from .utils import MAPPOConfig, MADDPGConfig, TD3MADDPGConfig, EnvConfig

__all__ = [
    # Environment
    "make_env",
    "MultiAUVEnv",
    # Algorithms
    "MAPPO",
    "MADDPG",
    "TD3MADDPG",
    # Configs
    "MAPPOConfig",
    "MADDPGConfig",
    "TD3MADDPGConfig",
    "EnvConfig",
]
