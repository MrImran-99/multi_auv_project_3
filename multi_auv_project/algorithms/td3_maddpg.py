"""
File: td3_maddpg.py
Description: TD3-MADDPG - Twin Delayed DDPG for multi-agent settings.

Implements CTDE with TD3 improvements:
- Twin Q-networks (clipped double Q-learning)
- Delayed policy updates
- Target policy smoothing
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from copy import deepcopy

from ..utils.networks import DDPGActor, TD3Critic
from ..utils.buffer import ReplayBuffer
from ..utils.config import TD3MADDPGConfig


class TD3MADDPG:
    """
    TD3-MADDPG: Twin Delayed DDPG for Multi-Agent settings.
    
    Combines TD3 improvements with MADDPG's centralized training:
    - Clipped double Q-learning
    - Delayed policy updates
    - Target policy smoothing
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        global_state_dim: int,
        num_agents: int,
        config: Optional[TD3MADDPGConfig] = None,
        device: str = "cpu",
    ):
        """
        Initialize TD3-MADDPG.
        
        Args:
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            global_state_dim: Global state dimension
            num_agents: Number of agents
            config: TD3-MADDPG configuration
            device: PyTorch device
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.num_agents = num_agents
        self.config = config or TD3MADDPGConfig()
        self.device = device
        
        # Create actors
        self.actors = []
        self.target_actors = []
        self.actor_optimizers = []
        
        for i in range(num_agents):
            actor = DDPGActor(
                obs_dim=obs_dim,
                action_dim=action_dim,
                hidden_dim=self.config.hidden_dim,
                num_layers=self.config.num_layers,
            ).to(device)
            
            target_actor = deepcopy(actor)
            target_actor.eval()
            
            optimizer = optim.Adam(actor.parameters(), lr=self.config.lr_actor)
            
            self.actors.append(actor)
            self.target_actors.append(target_actor)
            self.actor_optimizers.append(optimizer)
        
        # Create twin critics (one pair per agent)
        self.critics = []
        self.target_critics = []
        self.critic_optimizers = []
        
        for i in range(num_agents):
            critic = TD3Critic(
                obs_dim=obs_dim,
                action_dim=action_dim,
                num_agents=num_agents,
                hidden_dim=self.config.hidden_dim,
                num_layers=self.config.num_layers,
            ).to(device)
            
            target_critic = deepcopy(critic)
            target_critic.eval()
            
            optimizer = optim.Adam(critic.parameters(), lr=self.config.lr_critic)
            
            self.critics.append(critic)
            self.target_critics.append(target_critic)
            self.critic_optimizers.append(optimizer)
        
        # Replay buffer
        self.buffer = ReplayBuffer(
            buffer_size=self.config.buffer_size,
            obs_dim=obs_dim,
            action_dim=action_dim,
            global_state_dim=global_state_dim,
            num_agents=num_agents,
            device=device,
        )
        
        # Training stats
        self.train_step = 0
        self.update_step = 0
        
    def select_action(
        self,
        obs: np.ndarray,
        agent_idx: int,
        explore: bool = True,
    ) -> np.ndarray:
        """
        Select action for a single agent.
        
        Args:
            obs: Agent observation [obs_dim]
            agent_idx: Agent index
            explore: Whether to add exploration noise
            
        Returns:
            action: Selected action [action_dim]
        """
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actors[agent_idx](obs_tensor)
            
        action = action.squeeze(0).cpu().numpy()
        
        if explore:
            noise = np.random.normal(0, self.config.noise_std, size=action.shape)
            action = action + noise
            action = np.clip(action, -1.0, 1.0)
            
        return action
    
    def select_actions(
        self,
        observations: np.ndarray,
        explore: bool = True,
    ) -> np.ndarray:
        """
        Select actions for all agents.
        
        Args:
            observations: All agent observations [num_agents, obs_dim]
            explore: Whether to add exploration noise
            
        Returns:
            actions: All agent actions [num_agents, action_dim]
        """
        actions = []
        for i in range(self.num_agents):
            action = self.select_action(observations[i], i, explore)
            actions.append(action)
        return np.array(actions)
    
    def update(self) -> Dict[str, float]:
        """
        Perform one update step with TD3 improvements.
        
        Returns:
            info: Dictionary of training metrics
        """
        if len(self.buffer) < self.config.batch_size:
            return {}
            
        batch = self.buffer.sample(self.config.batch_size)
        
        total_critic_loss = 0.0
        total_actor_loss = 0.0
        
        # Get target actions with smoothing
        with torch.no_grad():
            target_actions = []
            for i in range(self.num_agents):
                target_action = self.target_actors[i](batch.next_observations[:, i])
                
                # Target policy smoothing
                noise = torch.randn_like(target_action) * self.config.target_noise
                noise = noise.clamp(-self.config.noise_clip, self.config.noise_clip)
                target_action = (target_action + noise).clamp(-1.0, 1.0)
                
                target_actions.append(target_action)
            target_actions = torch.stack(target_actions, dim=1)
        
        # Update each agent's critic
        for agent_idx in range(self.num_agents):
            # Clipped double Q-learning
            with torch.no_grad():
                target_q1, target_q2 = self.target_critics[agent_idx](
                    batch.next_observations,
                    target_actions,
                )
                target_q = torch.min(target_q1, target_q2)
                target_value = (
                    batch.rewards[:, agent_idx:agent_idx+1]
                    + self.config.gamma * (1 - batch.dones[:, agent_idx:agent_idx+1]) * target_q
                )
            
            current_q1, current_q2 = self.critics[agent_idx](
                batch.observations,
                batch.actions,
            )
            critic_loss = (
                nn.functional.mse_loss(current_q1, target_value)
                + nn.functional.mse_loss(current_q2, target_value)
            )
            
            self.critic_optimizers[agent_idx].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[agent_idx].step()
            
            total_critic_loss += critic_loss.item()
        
        # Delayed policy update
        if self.update_step % self.config.policy_delay == 0:
            for agent_idx in range(self.num_agents):
                # Get current actions with gradients
                current_actions = []
                for i in range(self.num_agents):
                    if i == agent_idx:
                        action = self.actors[i](batch.observations[:, i])
                    else:
                        with torch.no_grad():
                            action = self.actors[i](batch.observations[:, i])
                    current_actions.append(action)
                current_actions = torch.stack(current_actions, dim=1)
                
                # Use Q1 for actor update
                actor_loss = -self.critics[agent_idx].q1_forward(
                    batch.observations,
                    current_actions,
                ).mean()
                
                self.actor_optimizers[agent_idx].zero_grad()
                actor_loss.backward()
                self.actor_optimizers[agent_idx].step()
                
                total_actor_loss += actor_loss.item()
            
            # Soft update targets
            self._soft_update_targets()
        
        self.update_step += 1
        self.train_step += 1
        
        return {
            'critic_loss': total_critic_loss / self.num_agents,
            'actor_loss': total_actor_loss / self.num_agents if total_actor_loss > 0 else 0.0,
        }
    
    def _soft_update_targets(self):
        """Soft update target networks."""
        tau = self.config.tau
        
        for i in range(self.num_agents):
            for param, target_param in zip(
                self.actors[i].parameters(),
                self.target_actors[i].parameters(),
            ):
                target_param.data.copy_(
                    tau * param.data + (1 - tau) * target_param.data
                )
            
            for param, target_param in zip(
                self.critics[i].parameters(),
                self.target_critics[i].parameters(),
            ):
                target_param.data.copy_(
                    tau * param.data + (1 - tau) * target_param.data
                )
    
    def store_transition(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        dones: np.ndarray,
        global_state: np.ndarray,
        next_global_state: np.ndarray,
    ):
        """Store a transition in the replay buffer."""
        self.buffer.add(
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            dones=dones,
            global_state=global_state,
            next_global_state=next_global_state,
        )
    
    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'actors': [actor.state_dict() for actor in self.actors],
            'critics': [critic.state_dict() for critic in self.critics],
            'target_actors': [ta.state_dict() for ta in self.target_actors],
            'target_critics': [tc.state_dict() for tc in self.target_critics],
            'actor_optimizers': [opt.state_dict() for opt in self.actor_optimizers],
            'critic_optimizers': [opt.state_dict() for opt in self.critic_optimizers],
            'config': self.config.to_dict(),
            'train_step': self.train_step,
            'update_step': self.update_step,
        }
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        for i in range(self.num_agents):
            self.actors[i].load_state_dict(checkpoint['actors'][i])
            self.critics[i].load_state_dict(checkpoint['critics'][i])
            self.target_actors[i].load_state_dict(checkpoint['target_actors'][i])
            self.target_critics[i].load_state_dict(checkpoint['target_critics'][i])
            self.actor_optimizers[i].load_state_dict(checkpoint['actor_optimizers'][i])
            self.critic_optimizers[i].load_state_dict(checkpoint['critic_optimizers'][i])
        
        self.train_step = checkpoint['train_step']
        self.update_step = checkpoint['update_step']