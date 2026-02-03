"""
Training module.
"""

from .train_mappo import train as train_mappo
from .train_maddpg import train as train_maddpg
from .train_td3 import train as train_td3

__all__ = [
    "train_mappo",
    "train_maddpg",
    "train_td3",
]