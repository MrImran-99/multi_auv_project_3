"""
File: networks.py
Description: Neural network architectures for MARL algorithms.

Implements:
- Actor: Policy network for decentralized execution
- Critic: Value network for centralized training
- AttentionCritic: Multi-head attention critic for MAPPO
- ContinuousActor: Actor with Gaussian policy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Tuple, Optional, List


def init_weights(m: nn.Module, gain: float = np.sqrt(2)):
    """Initialize network weights using orthogonal initialization."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class MLP(nn.Module):
    """Multi-layer perceptron with configurable architecture."""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = 'relu',
        output_activation: Optional[str] = None,
    ):
        """
        Initialize MLP.
        
        Args:
            input_dim: Input dimension
            output_dim: Output dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            activation: Activation function ('relu', 'tanh', 'elu')
            output_activation: Output activation (None, 'tanh', 'softmax')
        """
        super().__init__()
        
        # Select activation
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for _ in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(act_fn())
            prev_dim = hidden_dim
            
        layers.append(nn.Linear(prev_dim, output_dim))
        
        # Output activation
        if output_activation == 'tanh':
            layers.append(nn.Tanh())
        elif output_activation == 'softmax':
            layers.append(nn.Softmax(dim=-1))
            
        self.network = nn.Sequential(*layers)
        self.apply(lambda m: init_weights(m))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class Actor(nn.Module):
    """
    Decentralized actor network with Gaussian policy.
    
    Used for continuous action spaces.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = 'relu',
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        action_scale: float = 1.0,
    ):
        """
        Initialize actor.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            activation: Activation function
            log_std_min: Minimum log standard deviation
            log_std_max: Maximum log standard deviation
            action_scale: Scale for action output
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.action_scale = action_scale
        
        # Shared feature extractor
        self.feature_net = MLP(
            input_dim=obs_dim,
            output_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers - 1,
            activation=activation,
        )
        
        # Mean and log_std heads
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)
        
        # Initialize output layers with smaller weights
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        
    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            obs: Observations [batch, obs_dim]
            deterministic: Whether to use deterministic action
            
        Returns:
            action: Sampled or mean action [batch, action_dim]
            log_prob: Log probability of action
            entropy: Policy entropy
        """
        features = self.feature_net(obs)
        
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        
        dist = Normal(mean, std)
        
        if deterministic:
            action = mean
        else:
            action = dist.rsample()
            
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        # Scale action
        action = torch.tanh(action) * self.action_scale
        
        return action, log_prob, entropy
    
    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given actions.
        
        Args:
            obs: Observations [batch, obs_dim]
            actions: Actions to evaluate [batch, action_dim]
            
        Returns:
            log_prob: Log probability of actions
            entropy: Policy entropy
        """
        features = self.feature_net(obs)
        
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        
        dist = Normal(mean, std)
        
        # Inverse tanh to get pre-squashed action
        actions_clipped = torch.clamp(actions / self.action_scale, -0.999, 0.999)
        pre_tanh_action = torch.atanh(actions_clipped)
        
        log_prob = dist.log_prob(pre_tanh_action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy


class Critic(nn.Module):
    """
    Centralized critic for value estimation.
    
    Takes global state as input for CTDE.
    """
    
    def __init__(
        self,
        global_state_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = 'relu',
    ):
        """
        Initialize critic.
        
        Args:
            global_state_dim: Global state dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            activation: Activation function
        """
        super().__init__()
        
        self.network = MLP(
            input_dim=global_state_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
        )
        
    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            global_state: Global state [batch, global_state_dim]
            
        Returns:
            value: Value estimate [batch, 1]
        """
        return self.network(global_state)


class AttentionCritic(nn.Module):
    """
    Attention-based centralized critic for MAPPO.
    
    Uses multi-head self-attention for dynamic credit assignment
    across agents based on their states and actions.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        activation: str = 'relu',
    ):
        """
        Initialize attention critic.
        
        Args:
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            num_agents: Number of agents
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            num_layers: Number of MLP layers
            activation: Activation function
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Agent embedding
        self.agent_embedding = nn.Linear(obs_dim + action_dim, hidden_dim)
        
        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        
        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
        # Value head
        self.value_head = MLP(
            input_dim=hidden_dim * num_agents,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
        )
        
        self.apply(lambda m: init_weights(m))
        
        # Store attention weights for visualization
        self.last_attention_weights: Optional[torch.Tensor] = None
        
    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with attention mechanism.
        
        Args:
            observations: Agent observations [batch, num_agents, obs_dim]
            actions: Agent actions [batch, num_agents, action_dim]
            return_attention: Whether to return attention weights
            
        Returns:
            value: Value estimate [batch, 1]
            attention_weights: Attention weights if requested [batch, num_agents, num_agents]
        """
        batch_size = observations.shape[0]
        
        # Concatenate observations and actions
        agent_inputs = torch.cat([observations, actions], dim=-1)
        
        # Embed agent features
        embeddings = self.agent_embedding(agent_inputs)  # [batch, num_agents, hidden_dim]
        
        # Self-attention
        attn_output, attn_weights = self.attention(
            embeddings, embeddings, embeddings,
            need_weights=True,
        )
        
        # Store attention weights for visualization
        self.last_attention_weights = attn_weights.detach()
        
        # Residual connection and layer norm
        embeddings = self.layer_norm1(embeddings + attn_output)
        
        # Feed-forward with residual
        ffn_output = self.ffn(embeddings)
        embeddings = self.layer_norm2(embeddings + ffn_output)
        
        # Flatten and compute value
        flat_embeddings = embeddings.reshape(batch_size, -1)
        value = self.value_head(flat_embeddings)
        
        if return_attention:
            return value, attn_weights
        return value, None
    
    def get_attention_weights(self) -> Optional[torch.Tensor]:
        """Return last computed attention weights."""
        return self.last_attention_weights


class DDPGActor(nn.Module):
    """
    Deterministic actor for DDPG/MADDPG/TD3.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        action_scale: float = 1.0,
    ):
        """
        Initialize deterministic actor.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_dim: Hidden dimension
            num_layers: Number of hidden layers
            action_scale: Scale for action output
        """
        super().__init__()
        
        self.action_scale = action_scale
        
        self.network = MLP(
            input_dim=obs_dim,
            output_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation='relu',
            output_activation='tanh',
        )
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Get deterministic action."""
        return self.network(obs) * self.action_scale


class DDPGCritic(nn.Module):
    """
    Centralized Q-network for MADDPG.
    
    Takes all observations and actions as input.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        """
        Initialize Q-network.
        
        Args:
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            num_agents: Number of agents
            hidden_dim: Hidden dimension
            num_layers: Number of hidden layers
        """
        super().__init__()
        
        total_input_dim = num_agents * (obs_dim + action_dim)
        
        self.network = MLP(
            input_dim=total_input_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation='relu',
        )
        
    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            observations: All observations [batch, num_agents, obs_dim]
            actions: All actions [batch, num_agents, action_dim]
            
        Returns:
            q_value: Q-value estimate [batch, 1]
        """
        batch_size = observations.shape[0]
        
        # Flatten all inputs
        obs_flat = observations.reshape(batch_size, -1)
        act_flat = actions.reshape(batch_size, -1)
        inputs = torch.cat([obs_flat, act_flat], dim=-1)
        
        return self.network(inputs)


class TD3Critic(nn.Module):
    """
    Twin Q-networks for TD3.
    
    Implements clipped double Q-learning.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        """
        Initialize twin Q-networks.
        
        Args:
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            num_agents: Number of agents
            hidden_dim: Hidden dimension
            num_layers: Number of hidden layers
        """
        super().__init__()
        
        total_input_dim = num_agents * (obs_dim + action_dim)
        
        self.q1 = MLP(
            input_dim=total_input_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation='relu',
        )
        
        self.q2 = MLP(
            input_dim=total_input_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation='relu',
        )
        
    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for both Q-networks.
        
        Args:
            observations: All observations [batch, num_agents, obs_dim]
            actions: All actions [batch, num_agents, action_dim]
            
        Returns:
            q1: Q-value from first network
            q2: Q-value from second network
        """
        batch_size = observations.shape[0]
        
        # Flatten all inputs
        obs_flat = observations.reshape(batch_size, -1)
        act_flat = actions.reshape(batch_size, -1)
        inputs = torch.cat([obs_flat, act_flat], dim=-1)
        
        return self.q1(inputs), self.q2(inputs)
    
    def q1_forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for Q1 only (for actor update)."""
        batch_size = observations.shape[0]
        
        obs_flat = observations.reshape(batch_size, -1)
        act_flat = actions.reshape(batch_size, -1)
        inputs = torch.cat([obs_flat, act_flat], dim=-1)
        
        return self.q1(inputs)