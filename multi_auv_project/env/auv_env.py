"""
File: auv_env.py
Description: PettingZoo parallel environment for Multi-AUV collaborative search.

Implements a parallel multi-agent environment following PettingZoo API.
Supports curriculum learning with dynamic agent/target counts.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import functools

from gymnasium import spaces
from pettingzoo import ParallelEnv
from pettingzoo.utils import wrappers

from .dynamics import AUVDynamics
from .target import TargetManager, TargetBehavior
from .reward import RewardComputer, RewardWeights, RewardConfig


class MultiAUVEnv(ParallelEnv):
    """
    Multi-AUV Collaborative Search Environment.
    
    A parallel PettingZoo environment where multiple AUVs work together
    to locate and capture dynamic underwater targets.
    
    Observation space per agent:
        - Own state: [x, y, z, yaw, pitch, v] (6)
        - Relative positions of other AUVs (flattened)
        - Relative positions of visible targets (flattened)
        - Target capture status (one-hot)
        
    Action space per agent:
        - Continuous: [Δv, Δyaw, Δpitch] (3)
    """
    
    metadata = {
        "render_modes": ["human", "rgb_array", "2d"],
        "name": "multi_auv_v1",
    }
    
    def __init__(
        self,
        num_auvs: int = 3,
        num_targets: int = 2,
        arena_size: float = 100.0,
        dt: float = 0.1,
        max_steps: int = 500,
        capture_radius: float = 5.0,
        collision_radius: float = 2.0,
        sensing_radius: float = 1000.0,  # Large = full observability
        obs_noise: float = 0.0,
        render_mode: Optional[str] = None,
        ablation: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize the Multi-AUV environment.
        
        Args:
            num_auvs: Number of AUV agents
            num_targets: Number of targets to capture
            arena_size: Size of the cubic arena
            dt: Simulation timestep
            max_steps: Maximum steps per episode
            capture_radius: Distance to capture a target
            collision_radius: Distance for collision detection
            sensing_radius: Maximum sensing range (partial observability)
            obs_noise: Observation noise standard deviation
            render_mode: Rendering mode ('human', 'rgb_array', '2d')
            ablation: Ablation mode for reward components
            seed: Random seed
        """
        super().__init__()
        
        self.num_auvs = num_auvs
        self.num_targets = num_targets
        self.arena_size = arena_size
        self.dt = dt
        self.max_steps = max_steps
        self.capture_radius = capture_radius
        self.collision_radius = collision_radius
        self.sensing_radius = sensing_radius
        self.obs_noise = obs_noise
        self.render_mode = render_mode
        self.ablation = ablation
        
        # Initialize random generator
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        
        # Agent IDs
        self.possible_agents = [f"auv_{i}" for i in range(num_auvs)]
        self.agents = self.possible_agents.copy()
        
        # Initialize dynamics
        self.dynamics = AUVDynamics(dt=dt)
        
        # Initialize target manager
        self.target_manager = TargetManager(
            num_targets=num_targets,
            arena_size=arena_size,
            dt=dt,
            behavior=TargetBehavior.RANDOM_WALK,
        )
        
        # Initialize reward computer
        reward_config = RewardConfig(
            capture_radius=capture_radius,
            collision_radius=collision_radius,
            arena_size=arena_size,
        )
        self.reward_computer = RewardComputer(
            config=reward_config,
            ablation=ablation,
        )
        
        # State storage
        self.auv_states: Dict[str, np.ndarray] = {}
        self.timestep = 0
        self.episode_rewards: Dict[str, float] = {}
        
        # Metrics
        self.total_captures = 0
        self.total_collisions = 0
        
        # Compute observation and action dimensions
        self._obs_dim = self._compute_obs_dim()
        self._action_dim = AUVDynamics.ACTION_DIM
        
        # Global state dimension for centralized critic
        self._global_state_dim = self._compute_global_state_dim()
        
        # Visualization
        self._fig = None
        self._ax = None
        self._trail_history: Dict[str, List[np.ndarray]] = {}
        
    def _compute_obs_dim(self) -> int:
        """Compute observation dimension for a single agent."""
        # Own state: 6
        own_state = 6
        # Relative positions of other AUVs: (num_auvs - 1) * 3
        other_auvs = (self.num_auvs - 1) * 3
        # Relative positions of targets: num_targets * 3
        targets = self.num_targets * 3
        # Target capture status: num_targets
        capture_status = self.num_targets
        # Visibility mask for targets: num_targets
        visibility = self.num_targets
        
        return own_state + other_auvs + targets + capture_status + visibility
    
    def _compute_global_state_dim(self) -> int:
        """Compute global state dimension for centralized critic."""
        # All AUV states: num_auvs * 6
        auv_states = self.num_auvs * 6
        # All target states: num_targets * 6
        target_states = self.num_targets * 6
        # Target capture status: num_targets
        capture_status = self.num_targets
        
        return auv_states + target_states + capture_status
    
    @property
    def global_state_dim(self) -> int:
        """Return global state dimension."""
        return self._global_state_dim
    
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        """Return observation space for an agent."""
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._obs_dim,),
            dtype=np.float32,
        )
    
    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Box:
        """Return action space for an agent."""
        low, high = self.dynamics.get_action_bounds()
        return spaces.Box(low=low, high=high, dtype=np.float32)
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Reset the environment.
        
        Args:
            seed: Optional random seed
            options: Optional reset options
            
        Returns:
            observations: Dict of agent observations
            infos: Dict of agent info dicts
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            
        # Reset agents
        self.agents = self.possible_agents.copy()
        
        # Reset AUV states
        self.auv_states = {}
        for agent in self.agents:
            self.auv_states[agent] = self.dynamics.random_state(
                arena_size=self.arena_size,
                rng=self.rng,
            )
        
        # Reset targets
        self.target_manager.reset(rng=self.rng)
        
        # Reset reward computer
        self.reward_computer.reset()
        
        # Reset counters
        self.timestep = 0
        self.episode_rewards = {agent: 0.0 for agent in self.agents}
        self.total_captures = 0
        self.total_collisions = 0
        
        # Reset trail history
        self._trail_history = {agent: [] for agent in self.agents}
        
        # Get observations
        observations = self._get_observations()
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos
    
    def step(
        self,
        actions: Dict[str, np.ndarray],
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any],
    ]:
        """
        Execute one step in the environment.
        
        Args:
            actions: Dict mapping agent IDs to actions
            
        Returns:
            observations: New observations
            rewards: Rewards for each agent
            terminations: Termination flags
            truncations: Truncation flags
            infos: Additional info
        """
        # Update AUV states
        for agent in self.agents:
            if agent in actions:
                action = np.array(actions[agent], dtype=np.float32)
                self.auv_states[agent] = self.dynamics.step(
                    self.auv_states[agent],
                    action,
                )
                
                # Update trail history
                pos = self.dynamics.get_position(self.auv_states[agent])
                self._trail_history[agent].append(pos.copy())
                if len(self._trail_history[agent]) > 50:
                    self._trail_history[agent].pop(0)
        
        # Get AUV positions for target update
        auv_positions = np.array([
            self.dynamics.get_position(self.auv_states[agent])
            for agent in self.agents
        ])
        
        # Update targets
        self.target_manager.step(auv_positions)
        
        # Check captures
        self._check_captures()
        
        # Compute rewards
        auv_velocities = np.array([
            self.dynamics.get_velocity_vector(self.auv_states[agent])
            for agent in self.agents
        ])
        target_positions = self.target_manager.get_all_positions()
        target_captured = [t.captured for t in self.target_manager.targets]
        actions_array = np.array([actions.get(agent, np.zeros(3)) for agent in self.agents])
        
        rewards_dict, reward_info = self.reward_computer.compute_rewards(
            auv_positions=auv_positions,
            auv_velocities=auv_velocities,
            target_positions=target_positions,
            target_captured=target_captured,
            actions=actions_array,
            timestep=self.timestep,
        )
        
        # Map rewards to agent IDs
        rewards = {
            agent: rewards_dict[i]
            for i, agent in enumerate(self.agents)
        }
        
        # Update episode rewards
        for agent in self.agents:
            self.episode_rewards[agent] += rewards[agent]
        
        # Update metrics
        self.total_captures = self.target_manager.num_captured()
        self.total_collisions += reward_info['num_collisions']
        
        # Increment timestep
        self.timestep += 1
        
        # Check termination conditions
        all_captured = self.target_manager.all_captured()
        max_steps_reached = self.timestep >= self.max_steps
        
        terminations = {agent: all_captured for agent in self.agents}
        truncations = {agent: max_steps_reached for agent in self.agents}
        
        # Get new observations
        observations = self._get_observations()
        
        # Build info dict
        infos = {
            agent: {
                'timestep': self.timestep,
                'captures': self.total_captures,
                'collisions': self.total_collisions,
                **reward_info,
            }
            for agent in self.agents
        }
        
        # Render if needed
        if self.render_mode == "human":
            self.render()
        
        return observations, rewards, terminations, truncations, infos
    
    def _check_captures(self):
        """Check and process target captures."""
        auv_positions = np.array([
            self.dynamics.get_position(self.auv_states[agent])
            for agent in self.agents
        ])
        
        for t_idx, target in enumerate(self.target_manager.targets):
            if target.captured:
                continue
                
            for a_pos in auv_positions:
                dist = np.linalg.norm(a_pos - target.position)
                if dist < self.capture_radius:
                    self.target_manager.mark_captured(t_idx, self.timestep)
                    break
    
    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Get observations for all agents."""
        observations = {}
        
        for i, agent in enumerate(self.agents):
            obs = self._get_agent_observation(i, agent)
            observations[agent] = obs
            
        return observations
    
    def _get_agent_observation(self, agent_idx: int, agent: str) -> np.ndarray:
        """Get observation for a single agent."""
        own_state = self.auv_states[agent]
        own_pos = self.dynamics.get_position(own_state)
        
        obs_parts = []
        
        # Own state (6)
        obs_parts.append(own_state.copy())
        
        # Relative positions of other AUVs (num_auvs - 1) * 3
        for j, other_agent in enumerate(self.agents):
            if j == agent_idx:
                continue
            other_pos = self.dynamics.get_position(self.auv_states[other_agent])
            rel_pos = other_pos - own_pos
            obs_parts.append(rel_pos)
        
        # Relative positions of targets (num_targets * 3)
        target_positions = self.target_manager.get_all_positions()
        visibility = []
        
        for t_pos in target_positions:
            rel_pos = t_pos - own_pos
            dist = np.linalg.norm(rel_pos)
            
            # Check visibility (partial observability)
            if dist <= self.sensing_radius:
                obs_parts.append(rel_pos)
                visibility.append(1.0)
            else:
                # Target not visible - use zeros
                obs_parts.append(np.zeros(3, dtype=np.float32))
                visibility.append(0.0)
        
        # Target capture status (num_targets)
        capture_status = np.array([
            1.0 if t.captured else 0.0
            for t in self.target_manager.targets
        ], dtype=np.float32)
        obs_parts.append(capture_status)
        
        # Visibility mask (num_targets)
        obs_parts.append(np.array(visibility, dtype=np.float32))
        
        # Concatenate all parts
        obs = np.concatenate(obs_parts).astype(np.float32)
        
        # Add observation noise
        if self.obs_noise > 0:
            obs += self.rng.normal(0, self.obs_noise, size=obs.shape).astype(np.float32)
        
        return obs
    
    def get_global_state(self) -> np.ndarray:
        """Get global state for centralized critic."""
        parts = []
        
        # All AUV states
        for agent in self.agents:
            parts.append(self.auv_states[agent])
        
        # All target states
        for target in self.target_manager.targets:
            parts.append(target.get_state())
        
        # Capture status
        capture_status = np.array([
            1.0 if t.captured else 0.0
            for t in self.target_manager.targets
        ], dtype=np.float32)
        parts.append(capture_status)
        
        return np.concatenate(parts).astype(np.float32)
    
    def render(self):
        """Render the environment."""
        if self.render_mode is None:
            return
            
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        if self._fig is None:
            plt.ion()
            if self.render_mode == "2d":
                self._fig, self._ax = plt.subplots(figsize=(8, 8))
            else:
                self._fig = plt.figure(figsize=(10, 8))
                self._ax = self._fig.add_subplot(111, projection='3d')
        
        self._ax.clear()
        
        # Get positions
        auv_positions = np.array([
            self.dynamics.get_position(self.auv_states[agent])
            for agent in self.agents
        ])
        
        target_positions = self.target_manager.get_all_positions()
        target_captured = [t.captured for t in self.target_manager.targets]
        
        if self.render_mode == "2d":
            # 2D top-down view
            self._ax.scatter(
                auv_positions[:, 0], auv_positions[:, 1],
                c='blue', s=100, marker='o', label='AUVs'
            )
            
            for t_idx, (t_pos, captured) in enumerate(zip(target_positions, target_captured)):
                color = 'gray' if captured else 'red'
                self._ax.scatter(t_pos[0], t_pos[1], c=color, s=150, marker='*')
            
            # Draw trails
            for agent in self.agents:
                if len(self._trail_history[agent]) > 1:
                    trail = np.array(self._trail_history[agent])
                    self._ax.plot(trail[:, 0], trail[:, 1], 'b-', alpha=0.3)
            
            self._ax.set_xlim(0, self.arena_size)
            self._ax.set_ylim(0, self.arena_size)
            self._ax.set_xlabel('X')
            self._ax.set_ylabel('Y')
            
        else:
            # 3D view
            self._ax.scatter(
                auv_positions[:, 0], auv_positions[:, 1], auv_positions[:, 2],
                c='blue', s=100, marker='o', label='AUVs'
            )
            
            # Draw velocity vectors
            for agent in self.agents:
                pos = self.dynamics.get_position(self.auv_states[agent])
                vel = self.dynamics.get_velocity_vector(self.auv_states[agent])
                self._ax.quiver(
                    pos[0], pos[1], pos[2],
                    vel[0] * 5, vel[1] * 5, vel[2] * 5,
                    color='blue', alpha=0.6
                )
            
            # Draw targets
            for t_idx, (t_pos, captured) in enumerate(zip(target_positions, target_captured)):
                color = 'gray' if captured else 'red'
                self._ax.scatter(t_pos[0], t_pos[1], t_pos[2], c=color, s=150, marker='*')
            
            # Draw trails
            for agent in self.agents:
                if len(self._trail_history[agent]) > 1:
                    trail = np.array(self._trail_history[agent])
                    self._ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], 'b-', alpha=0.3)
            
            self._ax.set_xlim(0, self.arena_size)
            self._ax.set_ylim(0, self.arena_size)
            self._ax.set_zlim(0, self.arena_size)
            self._ax.set_xlabel('X')
            self._ax.set_ylabel('Y')
            self._ax.set_zlabel('Z')
        
        # Status text
        title = f"Step: {self.timestep} | Captures: {self.total_captures}/{self.num_targets}"
        self._ax.set_title(title)
        
        plt.pause(0.01)
        
        if self.render_mode == "rgb_array":
            self._fig.canvas.draw()
            image = np.frombuffer(self._fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(self._fig.canvas.get_width_height()[::-1] + (3,))
            return image
    
    def close(self):
        """Close the environment."""
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None
            self._ax = None
    
    def update_curriculum(
        self,
        num_auvs: int,
        num_targets: int,
        sensing_radius: float,
        obs_noise: float = 0.0,
    ):
        """
        Update environment parameters for curriculum learning.
        
        Args:
            num_auvs: New number of AUVs
            num_targets: New number of targets
            sensing_radius: New sensing radius
            obs_noise: New observation noise
        """
        self.num_auvs = num_auvs
        self.num_targets = num_targets
        self.sensing_radius = sensing_radius
        self.obs_noise = obs_noise
        
        # Update agent list
        self.possible_agents = [f"auv_{i}" for i in range(num_auvs)]
        
        # Update target manager
        self.target_manager.set_num_targets(num_targets)
        
        # Recompute dimensions
        self._obs_dim = self._compute_obs_dim()
        self._global_state_dim = self._compute_global_state_dim()
        
        # Clear cached spaces
        self.observation_space.cache_clear()
        self.action_space.cache_clear()


def make_env(
    num_auvs: int = 3,
    num_targets: int = 2,
    arena_size: float = 100.0,
    max_steps: int = 500,
    render_mode: Optional[str] = None,
    ablation: Optional[str] = None,
    seed: Optional[int] = None,
) -> MultiAUVEnv:
    """
    Create a Multi-AUV environment.
    
    Args:
        num_auvs: Number of AUV agents
        num_targets: Number of targets
        arena_size: Arena size
        max_steps: Maximum steps per episode
        render_mode: Rendering mode
        ablation: Ablation mode
        seed: Random seed
        
    Returns:
        Configured MultiAUVEnv instance
    """
    env = MultiAUVEnv(
        num_auvs=num_auvs,
        num_targets=num_targets,
        arena_size=arena_size,
        max_steps=max_steps,
        render_mode=render_mode,
        ablation=ablation,
        seed=seed,
    )
    return env