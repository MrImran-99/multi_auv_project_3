"""
Environment module for the multi-AUV system.
"""

from .dynamics import AUVDynamics
from .target import Target, TargetManager, TargetBehavior
from .reward import RewardComputer, RewardWeights, RewardConfig, compute_team_reward
from .auv_env import MultiAUVEnv, make_env

__all__ = [
    'AUVDynamics',
    'Target',
    'TargetManager', 
    'TargetBehavior',
    'RewardComputer',
    'RewardWeights',
    'RewardConfig',
    'compute_team_reward',
    'MultiAUVEnv',
    'make_env',
]