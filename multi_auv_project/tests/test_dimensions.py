"""
File: test_dimensions.py
Description: Unit tests for dimension validation.

Tests ensure all tensor dimensions are correct throughout the pipeline:
- Observation spaces
- Action spaces
- Network inputs/outputs
- Buffer shapes
"""

import pytest
import numpy as np
import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.auv_env import make_env, MultiAUVEnv
from env.dynamics import AUVDynamics
from env.target import TargetManager
from env.reward import RewardComputer, RewardConfig
from utils.config import MAPPOConfig, MADDPGConfig, TD3MADDPGConfig, EnvConfig
from utils.normalization import RunningMeanStd, ObservationNormalizer, ValueNormalizer
from utils.buffer import RolloutBuffer, ReplayBuffer
from utils.networks import MLP, Actor, Critic, AttentionCritic, DDPGActor, DDPGCritic, TD3Critic
from algorithms.mappo import MAPPO
from algorithms.maddpg import MADDPG
from algorithms.td3_maddpg import TD3MADDPG


class TestAUVDynamics:
    """Test AUV dynamics dimensions."""
    
    def test_state_dimension(self):
        """Test that AUV state has 6 dimensions."""
        auv = AUVDynamics(
            position=np.array([50.0, 50.0, 50.0]),
            yaw=0.0,
            pitch=0.0,
            velocity=5.0
        )
        state = auv.get_state()
        assert state.shape == (6,), f"Expected state shape (6,), got {state.shape}"
    
    def test_action_dimension(self):
        """Test that AUV accepts 3D actions."""
        auv = AUVDynamics(
            position=np.array([50.0, 50.0, 50.0]),
            yaw=0.0,
            pitch=0.0,
            velocity=5.0
        )
        action = np.array([0.5, 0.1, 0.1])  # (delta_v, delta_yaw, delta_pitch)
        auv.step(action, dt=0.1)
        state = auv.get_state()
        assert state.shape == (6,)
    
    def test_velocity_vector(self):
        """Test velocity vector dimension."""
        auv = AUVDynamics(
            position=np.array([50.0, 50.0, 50.0]),
            yaw=0.0,
            pitch=0.0,
            velocity=5.0
        )
        vel = auv.get_velocity_vector()
        assert vel.shape == (3,), f"Expected velocity shape (3,), got {vel.shape}"


class TestTargetManager:
    """Test target manager dimensions."""
    
    def test_target_positions(self):
        """Test target positions shape."""
        manager = TargetManager(num_targets=3, arena_size=100.0)
        positions = manager.get_positions()
        assert positions.shape == (3, 3), f"Expected shape (3, 3), got {positions.shape}"
    
    def test_target_velocities(self):
        """Test target velocities shape."""
        manager = TargetManager(num_targets=3, arena_size=100.0)
        velocities = manager.get_velocities()
        assert velocities.shape == (3, 3), f"Expected shape (3, 3), got {velocities.shape}"


class TestEnvironment:
    """Test environment dimensions."""
    
    @pytest.fixture
    def env(self):
        """Create test environment."""
        return make_env(num_auvs=3, num_targets=2, arena_size=100.0)
    
    def test_observation_space(self, env):
        """Test observation space dimensions."""
        obs_space = env.observation_space('auv_0')
        # obs_dim = 6 (self) + 6*(n-1) (others) + 6*m (targets) = 6 + 12 + 12 = 30
        expected_dim = 6 + 6 * (3 - 1) + 6 * 2
        assert obs_space.shape[0] == expected_dim, \
            f"Expected obs_dim {expected_dim}, got {obs_space.shape[0]}"
    
    def test_action_space(self, env):
        """Test action space dimensions."""
        act_space = env.action_space('auv_0')
        assert act_space.shape == (3,), f"Expected action shape (3,), got {act_space.shape}"
    
    def test_reset_observations(self, env):
        """Test reset returns correct observation shapes."""
        obs_dict, info = env.reset()
        
        for agent in env.agents:
            obs = obs_dict[agent]
            assert obs.shape == env.observation_space(agent).shape, \
                f"Observation shape mismatch for {agent}"
    
    def test_step_dimensions(self, env):
        """Test step returns correct shapes."""
        env.reset()
        
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        obs_dict, rewards_dict, terms, truncs, infos = env.step(actions)
        
        for agent in env.agents:
            assert obs_dict[agent].shape == env.observation_space(agent).shape
            assert isinstance(rewards_dict[agent], (int, float))
            assert isinstance(terms[agent], bool)
            assert isinstance(truncs[agent], bool)
    
    def test_global_state_dimension(self, env):
        """Test global state dimension."""
        env.reset()
        global_state = env.get_global_state()
        
        # global_state_dim = 6*n + 6*m
        expected_dim = 6 * 3 + 6 * 2
        assert global_state.shape == (expected_dim,), \
            f"Expected global state shape ({expected_dim},), got {global_state.shape}"


class TestBuffers:
    """Test buffer dimensions."""
    
    def test_rollout_buffer_shapes(self):
        """Test rollout buffer stores correct shapes."""
        buffer = RolloutBuffer(
            obs_dim=30,
            action_dim=3,
            global_state_dim=30,
            num_agents=3,
            buffer_size=100,
            gamma=0.99,
            gae_lambda=0.95
        )
        
        # Add samples
        for _ in range(10):
            buffer.add(
                observations=np.random.randn(3, 30),
                actions=np.random.randn(3, 3),
                rewards=np.random.randn(3),
                values=np.random.randn(3),
                log_probs=np.random.randn(3),
                dones=np.zeros(3),
                global_state=np.random.randn(30)
            )
        
        buffer.compute_returns_and_advantages(last_values=np.zeros(3))
        batch = buffer.get()
        
        assert batch.observations.shape == (10, 3, 30)
        assert batch.actions.shape == (10, 3, 3)
        assert batch.returns.shape == (10, 3)
        assert batch.advantages.shape == (10, 3)
    
    def test_replay_buffer_shapes(self):
        """Test replay buffer stores correct shapes."""
        buffer = ReplayBuffer(
            obs_dim=30,
            action_dim=3,
            global_state_dim=30,
            num_agents=3,
            buffer_size=1000
        )
        
        # Add samples
        for _ in range(100):
            buffer.add(
                observations=np.random.randn(3, 30),
                actions=np.random.randn(3, 3),
                rewards=np.random.randn(3),
                next_observations=np.random.randn(3, 30),
                dones=np.zeros(3),
                global_state=np.random.randn(30),
                next_global_state=np.random.randn(30)
            )
        
        batch = buffer.sample(32)
        
        assert batch.observations.shape == (32, 3, 30)
        assert batch.actions.shape == (32, 3, 3)
        assert batch.rewards.shape == (32, 3)
        assert batch.next_observations.shape == (32, 3, 30)


class TestNetworks:
    """Test network dimensions."""
    
    def test_mlp_output(self):
        """Test MLP output dimension."""
        mlp = MLP(input_dim=30, hidden_dim=256, output_dim=64, num_layers=2)
        x = torch.randn(16, 30)
        out = mlp(x)
        assert out.shape == (16, 64), f"Expected (16, 64), got {out.shape}"
    
    def test_actor_output(self):
        """Test Actor output dimensions."""
        actor = Actor(obs_dim=30, action_dim=3, hidden_dim=256)
        obs = torch.randn(16, 30)
        
        mean, std = actor(obs)
        assert mean.shape == (16, 3), f"Expected mean (16, 3), got {mean.shape}"
        assert std.shape == (16, 3), f"Expected std (16, 3), got {std.shape}"
    
    def test_critic_output(self):
        """Test Critic output dimension."""
        critic = Critic(obs_dim=30, hidden_dim=256)
        obs = torch.randn(16, 30)
        
        value = critic(obs)
        assert value.shape == (16, 1), f"Expected (16, 1), got {value.shape}"
    
    def test_attention_critic_output(self):
        """Test AttentionCritic output dimension."""
        critic = AttentionCritic(
            obs_dim=30,
            global_state_dim=30,
            num_agents=3,
            hidden_dim=256,
            num_heads=4
        )
        
        obs = torch.randn(16, 3, 30)  # (batch, agents, obs_dim)
        global_state = torch.randn(16, 30)
        
        values = critic(obs, global_state)
        assert values.shape == (16, 3), f"Expected (16, 3), got {values.shape}"
    
    def test_ddpg_actor_output(self):
        """Test DDPGActor output dimension."""
        actor = DDPGActor(obs_dim=30, action_dim=3, hidden_dim=256)
        obs = torch.randn(16, 30)
        
        action = actor(obs)
        assert action.shape == (16, 3), f"Expected (16, 3), got {action.shape}"
    
    def test_ddpg_critic_output(self):
        """Test DDPGCritic output dimension."""
        critic = DDPGCritic(
            obs_dim=30,
            action_dim=3,
            num_agents=3,
            global_state_dim=30,
            hidden_dim=256
        )
        
        obs = torch.randn(16, 3, 30)
        actions = torch.randn(16, 3, 3)
        global_state = torch.randn(16, 30)
        
        q_values = critic(obs, actions, global_state)
        assert q_values.shape == (16, 1), f"Expected (16, 1), got {q_values.shape}"
    
    def test_td3_critic_output(self):
        """Test TD3Critic twin Q output dimensions."""
        critic = TD3Critic(
            obs_dim=30,
            action_dim=3,
            num_agents=3,
            global_state_dim=30,
            hidden_dim=256
        )
        
        obs = torch.randn(16, 3, 30)
        actions = torch.randn(16, 3, 3)
        global_state = torch.randn(16, 30)
        
        q1, q2 = critic(obs, actions, global_state)
        assert q1.shape == (16, 1), f"Expected Q1 (16, 1), got {q1.shape}"
        assert q2.shape == (16, 1), f"Expected Q2 (16, 1), got {q2.shape}"


class TestNormalization:
    """Test normalization dimensions."""
    
    def test_running_mean_std(self):
        """Test RunningMeanStd shapes."""
        rms = RunningMeanStd(shape=(30,))
        
        for _ in range(10):
            rms.update(np.random.randn(32, 30))
        
        assert rms.mean.shape == (30,)
        assert rms.var.shape == (30,)
    
    def test_observation_normalizer(self):
        """Test ObservationNormalizer preserves shape."""
        normalizer = ObservationNormalizer(obs_dim=30)
        
        obs = np.random.randn(32, 30)
        normalized = normalizer.normalize(obs, update=True)
        
        assert normalized.shape == obs.shape
    
    def test_value_normalizer(self):
        """Test ValueNormalizer preserves shape."""
        normalizer = ValueNormalizer(shape=())
        
        values = np.random.randn(32)
        normalized = normalizer.normalize(values)
        denormalized = normalizer.denormalize(normalized)
        
        assert normalized.shape == values.shape
        assert denormalized.shape == values.shape


class TestAlgorithms:
    """Test algorithm dimensions."""
    
    @pytest.fixture
    def mappo_config(self):
        return MAPPOConfig()
    
    @pytest.fixture
    def maddpg_config(self):
        return MADDPGConfig()
    
    @pytest.fixture
    def td3_config(self):
        return TD3MADDPGConfig()
    
    def test_mappo_action_selection(self, mappo_config):
        """Test MAPPO action selection dimensions."""
        mappo = MAPPO(
            obs_dim=30,
            action_dim=3,
            global_state_dim=30,
            num_agents=3,
            config=mappo_config,
            device='cpu'
        )
        
        obs = np.random.randn(3, 30)
        actions, log_probs, values = mappo.select_actions(obs)
        
        assert actions.shape == (3, 3), f"Expected actions (3, 3), got {actions.shape}"
        assert log_probs.shape == (3,), f"Expected log_probs (3,), got {log_probs.shape}"
        assert values.shape == (3,), f"Expected values (3,), got {values.shape}"
    
    def test_maddpg_action_selection(self, maddpg_config):
        """Test MADDPG action selection dimensions."""
        maddpg = MADDPG(
            obs_dim=30,
            action_dim=3,
            global_state_dim=30,
            num_agents=3,
            config=maddpg_config,
            device='cpu'
        )
        
        obs = np.random.randn(3, 30)
        actions = maddpg.select_actions(obs, explore=True)
        
        assert actions.shape == (3, 3), f"Expected actions (3, 3), got {actions.shape}"
    
    def test_td3_action_selection(self, td3_config):
        """Test TD3-MADDPG action selection dimensions."""
        td3 = TD3MADDPG(
            obs_dim=30,
            action_dim=3,
            global_state_dim=30,
            num_agents=3,
            config=td3_config,
            device='cpu'
        )
        
        obs = np.random.randn(3, 30)
        actions = td3.select_actions(obs, explore=True)
        
        assert actions.shape == (3, 3), f"Expected actions (3, 3), got {actions.shape}"


class TestRewardDimensions:
    """Test reward computation dimensions."""
    
    def test_compute_returns_shape(self):
        """Test reward computer returns scalar per agent."""
        config = RewardConfig()
        computer = RewardComputer(config, arena_size=100.0)
        
        num_auvs = 3
        num_targets = 2
        
        auv_positions = np.random.rand(num_auvs, 3) * 100
        auv_velocities = np.random.rand(num_auvs, 3)
        target_positions = np.random.rand(num_targets, 3) * 100
        prev_actions = np.random.randn(num_auvs, 3)
        curr_actions = np.random.randn(num_auvs, 3)
        captured = np.zeros(num_targets, dtype=bool)
        prev_distances = np.random.rand(num_auvs, num_targets) * 100
        
        rewards, components = computer.compute_rewards(
            auv_positions=auv_positions,
            auv_velocities=auv_velocities,
            target_positions=target_positions,
            prev_actions=prev_actions,
            curr_actions=curr_actions,
            captured=captured,
            prev_distances=prev_distances
        )
        
        assert rewards.shape == (num_auvs,), \
            f"Expected rewards shape ({num_auvs},), got {rewards.shape}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])