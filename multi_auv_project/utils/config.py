"""
File: config.py
Description: Configuration classes for environment and algorithm hyperparameters.

Provides dataclasses for:
- Environment configuration
- MAPPO hyperparameters
- MADDPG hyperparameters
- TD3-MADDPG hyperparameters
- Curriculum learning stages
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import json
import os


@dataclass
class EnvConfig:
    """Environment configuration."""
    num_auvs: int = 3
    num_targets: int = 2
    arena_size: float = 100.0
    dt: float = 0.1
    max_steps: int = 500
    capture_radius: float = 5.0
    collision_radius: float = 2.0
    sensing_radius: float = 1000.0  # Full observability
    obs_noise: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'num_auvs': self.num_auvs,
            'num_targets': self.num_targets,
            'arena_size': self.arena_size,
            'dt': self.dt,
            'max_steps': self.max_steps,
            'capture_radius': self.capture_radius,
            'collision_radius': self.collision_radius,
            'sensing_radius': self.sensing_radius,
            'obs_noise': self.obs_noise,
        }


@dataclass
class MAPPOConfig:
    """MAPPO algorithm configuration."""
    # Learning rates
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    
    # Discount and GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95
    
    # PPO specific
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 10
    num_mini_batches: int = 4
    
    # Network architecture
    hidden_dim: int = 256
    num_layers: int = 2
    activation: str = 'relu'
    
    # Attention mechanism
    num_heads: int = 4
    use_attention: bool = True
    
    # Training
    rollout_length: int = 2048
    total_steps: int = 3000000
    
    # Normalization
    use_value_norm: bool = True
    use_obs_norm: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'lr_actor': self.lr_actor,
            'lr_critic': self.lr_critic,
            'gamma': self.gamma,
            'gae_lambda': self.gae_lambda,
            'clip_eps': self.clip_eps,
            'entropy_coef': self.entropy_coef,
            'value_coef': self.value_coef,
            'max_grad_norm': self.max_grad_norm,
            'ppo_epochs': self.ppo_epochs,
            'num_mini_batches': self.num_mini_batches,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'activation': self.activation,
            'num_heads': self.num_heads,
            'use_attention': self.use_attention,
            'rollout_length': self.rollout_length,
            'total_steps': self.total_steps,
            'use_value_norm': self.use_value_norm,
            'use_obs_norm': self.use_obs_norm,
        }


@dataclass
class MADDPGConfig:
    """MADDPG algorithm configuration."""
    # Learning rates
    lr_actor: float = 1e-4
    lr_critic: float = 1e-3
    
    # Discount
    gamma: float = 0.99
    tau: float = 0.01  # Soft update coefficient
    
    # Replay buffer
    buffer_size: int = 1000000
    batch_size: int = 256
    
    # Exploration
    noise_std: float = 0.1
    noise_decay: float = 0.9999
    min_noise: float = 0.01
    
    # Network architecture
    hidden_dim: int = 256
    num_layers: int = 2
    
    # Training
    total_steps: int = 2000000
    learning_starts: int = 10000
    update_interval: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'lr_actor': self.lr_actor,
            'lr_critic': self.lr_critic,
            'gamma': self.gamma,
            'tau': self.tau,
            'buffer_size': self.buffer_size,
            'batch_size': self.batch_size,
            'noise_std': self.noise_std,
            'noise_decay': self.noise_decay,
            'min_noise': self.min_noise,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'total_steps': self.total_steps,
            'learning_starts': self.learning_starts,
            'update_interval': self.update_interval,
        }


@dataclass
class TD3MADDPGConfig:
    """TD3-MADDPG algorithm configuration."""
    # Learning rates
    lr_actor: float = 1e-4
    lr_critic: float = 1e-3
    
    # Discount
    gamma: float = 0.99
    tau: float = 0.005
    
    # Replay buffer
    buffer_size: int = 1000000
    batch_size: int = 256
    
    # TD3 specific
    policy_delay: int = 2
    target_noise: float = 0.2
    noise_clip: float = 0.5
    
    # Exploration
    noise_std: float = 0.1
    
    # Network architecture
    hidden_dim: int = 256
    num_layers: int = 2
    
    # Training
    total_steps: int = 2000000
    learning_starts: int = 10000
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'lr_actor': self.lr_actor,
            'lr_critic': self.lr_critic,
            'gamma': self.gamma,
            'tau': self.tau,
            'buffer_size': self.buffer_size,
            'batch_size': self.batch_size,
            'policy_delay': self.policy_delay,
            'target_noise': self.target_noise,
            'noise_clip': self.noise_clip,
            'noise_std': self.noise_std,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'total_steps': self.total_steps,
            'learning_starts': self.learning_starts,
        }


@dataclass
class CurriculumStage:
    """Single curriculum stage configuration."""
    stage_id: int
    num_auvs: int
    num_targets: int
    sensing_radius: float
    obs_noise: float
    num_episodes: int
    description: str = ""


@dataclass
class CurriculumConfig:
    """Curriculum learning configuration."""
    stages: List[CurriculumStage] = field(default_factory=lambda: [
        CurriculumStage(
            stage_id=1,
            num_auvs=3,
            num_targets=2,
            sensing_radius=1000.0,
            obs_noise=0.0,
            num_episodes=8000,
            description="Basic multi-agent coordination",
        ),
        CurriculumStage(
            stage_id=2,
            num_auvs=5,
            num_targets=3,
            sensing_radius=1000.0,
            obs_noise=0.0,
            num_episodes=10000,
            description="Increased team size",
        ),
        CurriculumStage(
            stage_id=3,
            num_auvs=7,
            num_targets=4,
            sensing_radius=50.0,
            obs_noise=0.0,
            num_episodes=12000,
            description="Partial observability",
        ),
    ])
    
    def get_stage(self, episode: int) -> CurriculumStage:
        """Get curriculum stage for given episode number."""
        cumulative_episodes = 0
        for stage in self.stages:
            cumulative_episodes += stage.num_episodes
            if episode < cumulative_episodes:
                return stage
        return self.stages[-1]
    
    def get_stage_start_episode(self, stage_id: int) -> int:
        """Get starting episode for a given stage."""
        cumulative = 0
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return cumulative
            cumulative += stage.num_episodes
        return cumulative
    
    @property
    def total_episodes(self) -> int:
        """Total episodes across all stages."""
        return sum(stage.num_episodes for stage in self.stages)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'stages': [
                {
                    'stage_id': s.stage_id,
                    'num_auvs': s.num_auvs,
                    'num_targets': s.num_targets,
                    'sensing_radius': s.sensing_radius,
                    'obs_noise': s.obs_noise,
                    'num_episodes': s.num_episodes,
                    'description': s.description,
                }
                for s in self.stages
            ],
            'total_episodes': self.total_episodes,
        }


@dataclass
class TrainingConfig:
    """Overall training configuration."""
    # Experiment
    exp_name: str = "multi_auv_marl"
    seed: int = 42
    device: str = "cuda"
    
    # Logging
    log_interval: int = 10
    save_interval: int = 100
    eval_interval: int = 50
    eval_episodes: int = 10
    save_dir: str = "./results"
    
    # Visualization
    render: bool = False
    render_mode: str = "human"
    
    # Ablation
    ablation: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'exp_name': self.exp_name,
            'seed': self.seed,
            'device': self.device,
            'log_interval': self.log_interval,
            'save_interval': self.save_interval,
            'eval_interval': self.eval_interval,
            'eval_episodes': self.eval_episodes,
            'save_dir': self.save_dir,
            'render': self.render,
            'render_mode': self.render_mode,
            'ablation': self.ablation,
        }


def save_config(config: Any, path: str):
    """Save configuration to JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config.to_dict(), f, indent=2)


def load_config(path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)