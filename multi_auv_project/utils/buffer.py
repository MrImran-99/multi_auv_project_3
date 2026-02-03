"""
File: buffer.py
Description: Experience replay buffers for MARL algorithms.

Implements:
- RolloutBuffer: On-policy buffer for PPO/MAPPO
- ReplayBuffer: Off-policy buffer for DDPG/MADDPG/TD3
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Generator, NamedTuple
from dataclasses import dataclass


class RolloutBatch(NamedTuple):
    """Batch of rollout data for PPO."""
    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    values: torch.Tensor
    global_states: torch.Tensor


class RolloutBuffer:
    """
    Rollout buffer for on-policy algorithms (MAPPO).
    
    Stores trajectories and computes GAE advantages.
    """
    
    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        action_dim: int,
        global_state_dim: int,
        num_agents: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        """
        Initialize rollout buffer.
        
        Args:
            buffer_size: Number of timesteps to store
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            global_state_dim: Global state dimension for centralized critic
            num_agents: Number of agents
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            device: PyTorch device
        """
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.num_agents = num_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        
        # Initialize storage
        self.reset()
        
    def reset(self):
        """Reset buffer."""
        self.observations = np.zeros(
            (self.buffer_size, self.num_agents, self.obs_dim),
            dtype=np.float32
        )
        self.actions = np.zeros(
            (self.buffer_size, self.num_agents, self.action_dim),
            dtype=np.float32
        )
        self.rewards = np.zeros(
            (self.buffer_size, self.num_agents),
            dtype=np.float32
        )
        self.dones = np.zeros(
            (self.buffer_size, self.num_agents),
            dtype=np.float32
        )
        self.values = np.zeros(
            (self.buffer_size, self.num_agents),
            dtype=np.float32
        )
        self.log_probs = np.zeros(
            (self.buffer_size, self.num_agents),
            dtype=np.float32
        )
        self.global_states = np.zeros(
            (self.buffer_size, self.global_state_dim),
            dtype=np.float32
        )
        
        self.advantages = np.zeros(
            (self.buffer_size, self.num_agents),
            dtype=np.float32
        )
        self.returns = np.zeros(
            (self.buffer_size, self.num_agents),
            dtype=np.float32
        )
        
        self.ptr = 0
        self.path_start_idx = 0
        self.full = False
        
    def add(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        log_probs: np.ndarray,
        global_state: np.ndarray,
    ):
        """
        Add a timestep to the buffer.
        
        Args:
            observations: Observations [num_agents, obs_dim]
            actions: Actions [num_agents, action_dim]
            rewards: Rewards [num_agents]
            dones: Done flags [num_agents]
            values: Value estimates [num_agents]
            log_probs: Log probabilities [num_agents]
            global_state: Global state [global_state_dim]
        """
        self.observations[self.ptr] = observations
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.dones[self.ptr] = dones
        self.values[self.ptr] = values
        self.log_probs[self.ptr] = log_probs
        self.global_states[self.ptr] = global_state
        
        self.ptr += 1
        if self.ptr == self.buffer_size:
            self.full = True
            
    def compute_gae(self, last_values: np.ndarray, last_dones: np.ndarray):
        """
        Compute Generalized Advantage Estimation.
        
        Args:
            last_values: Value estimates for last state [num_agents]
            last_dones: Done flags for last state [num_agents]
        """
        # Extend values with last value for GAE computation
        values = np.concatenate([self.values[:self.ptr], last_values.reshape(1, -1)], axis=0)
        dones = np.concatenate([self.dones[:self.ptr], last_dones.reshape(1, -1)], axis=0)
        
        gae = np.zeros(self.num_agents, dtype=np.float32)
        
        for t in reversed(range(self.ptr)):
            delta = (
                self.rewards[t]
                + self.gamma * values[t + 1] * (1 - dones[t + 1])
                - values[t]
            )
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t + 1]) * gae
            self.advantages[t] = gae
            
        self.returns[:self.ptr] = self.advantages[:self.ptr] + self.values[:self.ptr]
        
    def get(self) -> Tuple[np.ndarray, ...]:
        """Get all data from buffer."""
        return (
            self.observations[:self.ptr],
            self.actions[:self.ptr],
            self.log_probs[:self.ptr],
            self.returns[:self.ptr],
            self.advantages[:self.ptr],
            self.values[:self.ptr],
            self.global_states[:self.ptr],
        )
        
    def get_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
    ) -> Generator[RolloutBatch, None, None]:
        """
        Generate mini-batches for training.
        
        Args:
            batch_size: Batch size
            shuffle: Whether to shuffle data
            
        Yields:
            RolloutBatch for each mini-batch
        """
        data_size = self.ptr * self.num_agents
        indices = np.arange(data_size)
        
        if shuffle:
            np.random.shuffle(indices)
            
        # Flatten agent dimension
        obs = self.observations[:self.ptr].reshape(-1, self.obs_dim)
        actions = self.actions[:self.ptr].reshape(-1, self.action_dim)
        log_probs = self.log_probs[:self.ptr].reshape(-1)
        returns = self.returns[:self.ptr].reshape(-1)
        advantages = self.advantages[:self.ptr].reshape(-1)
        values = self.values[:self.ptr].reshape(-1)
        
        # Repeat global state for each agent
        global_states = np.repeat(
            self.global_states[:self.ptr],
            self.num_agents,
            axis=0
        )
        
        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std
        
        for start in range(0, data_size, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]
            
            yield RolloutBatch(
                observations=torch.from_numpy(obs[batch_indices]).to(self.device),
                actions=torch.from_numpy(actions[batch_indices]).to(self.device),
                old_log_probs=torch.from_numpy(log_probs[batch_indices]).to(self.device),
                returns=torch.from_numpy(returns[batch_indices]).to(self.device),
                advantages=torch.from_numpy(advantages[batch_indices]).to(self.device),
                values=torch.from_numpy(values[batch_indices]).to(self.device),
                global_states=torch.from_numpy(global_states[batch_indices]).to(self.device),
            )


class ReplayBatch(NamedTuple):
    """Batch of replay data for off-policy algorithms."""
    observations: torch.Tensor  # [batch, num_agents, obs_dim]
    actions: torch.Tensor       # [batch, num_agents, action_dim]
    rewards: torch.Tensor       # [batch, num_agents]
    next_observations: torch.Tensor
    dones: torch.Tensor
    global_states: torch.Tensor
    next_global_states: torch.Tensor


class ReplayBuffer:
    """
    Replay buffer for off-policy algorithms (MADDPG, TD3).
    
    Stores transitions for experience replay.
    """
    
    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        action_dim: int,
        global_state_dim: int,
        num_agents: int,
        device: str = "cpu",
    ):
        """
        Initialize replay buffer.
        
        Args:
            buffer_size: Maximum number of transitions to store
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            global_state_dim: Global state dimension
            num_agents: Number of agents
            device: PyTorch device
        """
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.num_agents = num_agents
        self.device = device
        
        # Initialize storage
        self.observations = np.zeros(
            (buffer_size, num_agents, obs_dim),
            dtype=np.float32
        )
        self.actions = np.zeros(
            (buffer_size, num_agents, action_dim),
            dtype=np.float32
        )
        self.rewards = np.zeros(
            (buffer_size, num_agents),
            dtype=np.float32
        )
        self.next_observations = np.zeros(
            (buffer_size, num_agents, obs_dim),
            dtype=np.float32
        )
        self.dones = np.zeros(
            (buffer_size, num_agents),
            dtype=np.float32
        )
        self.global_states = np.zeros(
            (buffer_size, global_state_dim),
            dtype=np.float32
        )
        self.next_global_states = np.zeros(
            (buffer_size, global_state_dim),
            dtype=np.float32
        )
        
        self.ptr = 0
        self.size = 0
        
    def add(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        dones: np.ndarray,
        global_state: np.ndarray,
        next_global_state: np.ndarray,
    ):
        """
        Add a transition to the buffer.
        
        Args:
            observations: Current observations [num_agents, obs_dim]
            actions: Actions taken [num_agents, action_dim]
            rewards: Rewards received [num_agents]
            next_observations: Next observations [num_agents, obs_dim]
            dones: Done flags [num_agents]
            global_state: Current global state
            next_global_state: Next global state
        """
        self.observations[self.ptr] = observations
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.next_observations[self.ptr] = next_observations
        self.dones[self.ptr] = dones
        self.global_states[self.ptr] = global_state
        self.next_global_states[self.ptr] = next_global_state
        
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)
        
    def sample(self, batch_size: int) -> ReplayBatch:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            ReplayBatch containing sampled transitions
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return ReplayBatch(
            observations=torch.from_numpy(self.observations[indices]).to(self.device),
            actions=torch.from_numpy(self.actions[indices]).to(self.device),
            rewards=torch.from_numpy(self.rewards[indices]).to(self.device),
            next_observations=torch.from_numpy(self.next_observations[indices]).to(self.device),
            dones=torch.from_numpy(self.dones[indices]).to(self.device),
            global_states=torch.from_numpy(self.global_states[indices]).to(self.device),
            next_global_states=torch.from_numpy(self.next_global_states[indices]).to(self.device),
        )
        
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size