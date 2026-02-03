"""
File: mappo.py
Description: Multi-Agent Proximal Policy Optimization (MAPPO) algorithm.

Implements CTDE with:
- Decentralized actors (per-agent policy)
- Centralized critic with multi-head attention
- GAE for advantage estimation
- PPO clipping for stable updates
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from copy import deepcopy

from ..utils.networks import Actor, AttentionCritic, Critic
from ..utils.buffer import RolloutBuffer
from ..utils.normalization import ObservationNormalizer, ValueNormalizer
from ..utils.config import MAPPOConfig


class MAPPO:
    """
    Multi-Agent Proximal Policy Optimization.
    
    Uses CTDE paradigm with decentralized actors and a centralized
    attention-based critic for value estimation.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        global_state_dim: int,
        num_agents: int,
        config: Optional[MAPPOConfig] = None,
        device: str = "cpu",
    ):
        """
        Initialize MAPPO.
        
        Args:
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            global_state_dim: Global state dimension for critic
            num_agents: Number of agents
            config: MAPPO configuration
            device: PyTorch device
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.num_agents = num_agents
        self.config = config or MAPPOConfig()
        self.device = device
        
        # Create shared actor (parameter sharing across agents)
        self.actor = Actor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            activation=self.config.activation,
        ).to(device)
        
        # Create attention-based centralized critic
        if self.config.use_attention:
            self.critic = AttentionCritic(
                obs_dim=obs_dim,
                action_dim=action_dim,
                num_agents=num_agents,
                hidden_dim=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                num_layers=self.config.num_layers,
            ).to(device)
        else:
            # Standard centralized critic for ablation
            self.critic = Critic(
                global_state_dim=global_state_dim,
                hidden_dim=self.config.hidden_dim,
                num_layers=self.config.num_layers,
            ).to(device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=self.config.lr_actor,
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=self.config.lr_critic,
        )
        
        # Normalization
        if self.config.use_obs_norm:
            self.obs_normalizer = ObservationNormalizer(obs_dim)
        else:
            self.obs_normalizer = None
            
        if self.config.use_value_norm:
            self.value_normalizer = ValueNormalizer()
        else:
            self.value_normalizer = None
            
        # Rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=self.config.rollout_length,
            obs_dim=obs_dim,
            action_dim=action_dim,
            global_state_dim=global_state_dim,
            num_agents=num_agents,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            device=device,
        )
        
        # Training stats
        self.train_step = 0
        
    def select_action(
        self,
        obs: np.ndarray,
        agent_idx: int,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Select action for a single agent.
        
        Args:
            obs: Agent observation [obs_dim]
            agent_idx: Agent index (for logging)
            deterministic: Whether to use deterministic action
            
        Returns:
            action: Selected action [action_dim]
            log_prob: Log probability of action
            value: Placeholder (value computed centrally)
        """
        if self.obs_normalizer is not None:
            obs = self.obs_normalizer.normalize(obs)
            
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob, _ = self.actor(obs_tensor, deterministic=deterministic)
            
        return (
            action.squeeze(0).cpu().numpy(),
            log_prob.item(),
            0.0,  # Value computed centrally
        )
    
    def get_value(
        self,
        observations: np.ndarray,
        actions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Get centralized value estimate.
        
        Args:
            observations: All agent observations [num_agents, obs_dim]
            actions: All agent actions [num_agents, action_dim] (for attention critic)
            
        Returns:
            values: Value estimates [num_agents]
        """
        if self.obs_normalizer is not None:
            observations = np.array([
                self.obs_normalizer.normalize(obs) for obs in observations
            ])
            
        obs_tensor = torch.from_numpy(observations).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if self.config.use_attention:
                if actions is None:
                    actions = np.zeros((self.num_agents, self.action_dim), dtype=np.float32)
                act_tensor = torch.from_numpy(actions).float().unsqueeze(0).to(self.device)
                value, _ = self.critic(obs_tensor, act_tensor)
            else:
                # For standard critic, flatten observations
                global_state = obs_tensor.reshape(1, -1)
                value = self.critic(global_state)
                
        # Return same value for all agents (shared value function)
        value_np = value.squeeze().cpu().numpy()
        if self.value_normalizer is not None:
            value_np = self.value_normalizer.denormalize(value_np)
        return np.full(self.num_agents, value_np, dtype=np.float32)
    
    def update(self) -> Dict[str, float]:
        """
        Perform PPO update using collected rollout data.
        
        Returns:
            info: Dictionary of training metrics
        """
        # Compute GAE
        last_obs = self.buffer.observations[self.buffer.ptr - 1]
        last_actions = self.buffer.actions[self.buffer.ptr - 1]
        last_values = self.get_value(last_obs, last_actions)
        last_dones = self.buffer.dones[self.buffer.ptr - 1]
        
        self.buffer.compute_gae(last_values, last_dones)
        
        # Get data
        obs, actions, old_log_probs, returns, advantages, values, global_states = self.buffer.get()
        
        # Update value normalizer
        if self.value_normalizer is not None:
            self.value_normalizer.update(returns.flatten())
            returns_normalized = self.value_normalizer.normalize(returns)
        else:
            returns_normalized = returns
        
        # Training metrics
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        num_updates = 0
        
        batch_size = max(1, (self.buffer.ptr * self.num_agents) // self.config.num_mini_batches)
        
        for _ in range(self.config.ppo_epochs):
            for batch in self.buffer.get_batches(batch_size):
                # Actor update
                new_log_probs, entropy = self.actor.evaluate_actions(
                    batch.observations, batch.actions
                )
                
                # PPO clipping
                ratio = torch.exp(new_log_probs - batch.old_log_probs)
                surr1 = ratio * batch.advantages
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_eps,
                    1.0 + self.config.clip_eps,
                ) * batch.advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -entropy.mean()
                
                total_actor_loss_step = (
                    actor_loss + self.config.entropy_coef * entropy_loss
                )
                
                self.actor_optimizer.zero_grad()
                total_actor_loss_step.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.config.max_grad_norm,
                )
                self.actor_optimizer.step()
                
                # Critic update
                if self.config.use_attention:
                    # Reshape for attention critic
                    batch_size_actual = batch.observations.shape[0] // self.num_agents
                    obs_reshaped = batch.observations.reshape(
                        batch_size_actual, self.num_agents, -1
                    )
                    act_reshaped = batch.actions.reshape(
                        batch_size_actual, self.num_agents, -1
                    )
                    values_pred, _ = self.critic(obs_reshaped, act_reshaped)
                    values_pred = values_pred.repeat(1, self.num_agents).reshape(-1)
                else:
                    values_pred = self.critic(batch.global_states).squeeze()
                
                # Normalize target returns
                if self.value_normalizer is not None:
                    returns_batch = self.value_normalizer.normalize(batch.returns)
                else:
                    returns_batch = batch.returns
                    
                critic_loss = self.config.value_coef * nn.functional.mse_loss(
                    values_pred, returns_batch
                )
                
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.config.max_grad_norm,
                )
                self.critic_optimizer.step()
                
                # Compute KL divergence
                with torch.no_grad():
                    kl = (batch.old_log_probs - new_log_probs).mean()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                total_kl += kl.item()
                num_updates += 1
        
        # Reset buffer
        self.buffer.reset()
        self.train_step += 1
        
        return {
            'actor_loss': total_actor_loss / num_updates,
            'critic_loss': total_critic_loss / num_updates,
            'entropy': total_entropy / num_updates,
            'kl_divergence': total_kl / num_updates,
        }
    
    def store_transition(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        log_probs: np.ndarray,
        global_state: np.ndarray,
    ):
        """
        Store a transition in the rollout buffer.
        
        Args:
            observations: Agent observations [num_agents, obs_dim]
            actions: Agent actions [num_agents, action_dim]
            rewards: Rewards [num_agents]
            dones: Done flags [num_agents]
            log_probs: Log probabilities [num_agents]
            global_state: Global state [global_state_dim]
        """
        # Update observation normalizer
        if self.obs_normalizer is not None:
            for obs in observations:
                self.obs_normalizer.update(obs)
        
        # Get value estimates
        values = self.get_value(observations, actions)
        
        self.buffer.add(
            observations=observations,
            actions=actions,
            rewards=rewards,
            dones=dones,
            values=values,
            log_probs=log_probs,
            global_state=global_state,
        )
    
    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'config': self.config.to_dict(),
            'train_step': self.train_step,
        }
        if self.obs_normalizer is not None:
            checkpoint['obs_normalizer'] = self.obs_normalizer.state_dict()
        if self.value_normalizer is not None:
            checkpoint['value_normalizer'] = self.value_normalizer.state_dict()
            
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.train_step = checkpoint['train_step']
        
        if 'obs_normalizer' in checkpoint and self.obs_normalizer is not None:
            self.obs_normalizer.load_state_dict(checkpoint['obs_normalizer'])
        if 'value_normalizer' in checkpoint and self.value_normalizer is not None:
            self.value_normalizer.load_state_dict(checkpoint['value_normalizer'])
    
    def get_attention_weights(self) -> Optional[np.ndarray]:
        """Get last attention weights from critic."""
        if self.config.use_attention and hasattr(self.critic, 'get_attention_weights'):
            weights = self.critic.get_attention_weights()
            if weights is not None:
                return weights.cpu().numpy()
        return None


def collect_rollout(
    env,
    mappo: MAPPO,
    rollout_length: int,
    deterministic: bool = False,
) -> Dict[str, Any]:
    """
    Collect a rollout of experience.
    
    Args:
        env: PettingZoo parallel environment
        mappo: MAPPO agent
        rollout_length: Number of steps to collect
        deterministic: Whether to use deterministic actions
        
    Returns:
        info: Rollout statistics
    """
    total_reward = 0.0
    total_captures = 0
    total_collisions = 0
    episode_count = 0
    
    obs_dict, _ = env.reset()
    
    for step in range(rollout_length):
        # Collect observations
        observations = np.array([obs_dict[agent] for agent in env.agents])
        
        # Select actions
        actions = {}
        log_probs = []
        
        for i, agent in enumerate(env.agents):
            action, log_prob, _ = mappo.select_action(
                observations[i],
                agent_idx=i,
                deterministic=deterministic,
            )
            actions[agent] = action
            log_probs.append(log_prob)
        
        log_probs = np.array(log_probs)
        actions_array = np.array([actions[agent] for agent in env.agents])
        
        # Step environment
        next_obs_dict, rewards_dict, terms, truncs, infos = env.step(actions)
        
        # Get rewards and dones
        rewards = np.array([rewards_dict[agent] for agent in env.agents])
        dones = np.array([
            terms[agent] or truncs[agent] for agent in env.agents
        ], dtype=np.float32)
        
        # Get global state
        global_state = env.get_global_state()
        
        # Store transition
        mappo.store_transition(
            observations=observations,
            actions=actions_array,
            rewards=rewards,
            dones=dones,
            log_probs=log_probs,
            global_state=global_state,
        )
        
        total_reward += rewards.sum()
        
        # Check episode end
        if all(terms.values()) or all(truncs.values()):
            # Get info from any agent
            agent_info = infos.get(env.agents[0], {})
            total_captures += agent_info.get('captures', 0)
            total_collisions += agent_info.get('num_collisions', 0)
            episode_count += 1
            
            obs_dict, _ = env.reset()
        else:
            obs_dict = next_obs_dict
    
    return {
        'total_reward': total_reward,
        'mean_reward': total_reward / (rollout_length * mappo.num_agents),
        'total_captures': total_captures,
        'total_collisions': total_collisions,
        'episode_count': episode_count,
    }