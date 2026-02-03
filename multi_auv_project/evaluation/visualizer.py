"""
File: visualizer.py
Description: Real-time environment and policy visualization tools.

Provides:
- Real-time 3D environment visualization
- Episode replay
- Policy behavior analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Dict, Optional, Any, Callable
import time


class EnvironmentVisualizer:
    """
    Real-time visualizer for the Multi-AUV environment.
    
    Supports:
    - Live 3D rendering
    - Episode recording and replay
    - Trajectory tracking
    """
    
    def __init__(
        self,
        arena_size: float = 100.0,
        update_interval: float = 0.05,
        record: bool = False
    ):
        """
        Initialize visualizer.
        
        Args:
            arena_size: Size of the arena.
            update_interval: Time between frame updates.
            record: Whether to record frames for replay.
        """
        self.arena_size = arena_size
        self.update_interval = update_interval
        self.record = record
        
        self.fig = None
        self.ax = None
        self.auv_scatter = None
        self.target_scatter = None
        self.trail_lines = {}
        self.frames: List[Dict[str, np.ndarray]] = []
        
        self._initialized = False
    
    def initialize(self, num_auvs: int, num_targets: int) -> None:
        """
        Initialize the visualization.
        
        Args:
            num_auvs: Number of AUVs.
            num_targets: Number of targets.
        """
        plt.ion()
        
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        self.ax.set_xlim(0, self.arena_size)
        self.ax.set_ylim(0, self.arena_size)
        self.ax.set_zlim(0, self.arena_size)
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title('Multi-AUV Environment')
        
        # Initialize scatter plots
        self.auv_scatter = self.ax.scatter(
            [], [], [],
            c='blue', s=100, marker='o', label='AUVs'
        )
        self.target_scatter = self.ax.scatter(
            [], [], [],
            c='red', s=80, marker='x', label='Targets'
        )
        
        # Initialize trail lines
        colors = plt.cm.tab10(np.linspace(0, 1, num_auvs))
        for i in range(num_auvs):
            line, = self.ax.plot([], [], [], color=colors[i], alpha=0.5, linewidth=1)
            self.trail_lines[f'auv_{i}'] = {
                'line': line,
                'positions': []
            }
        
        self.ax.legend()
        
        self._initialized = True
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def update(
        self,
        auv_positions: np.ndarray,
        target_positions: np.ndarray,
        captured: Optional[np.ndarray] = None
    ) -> None:
        """
        Update visualization with new positions.
        
        Args:
            auv_positions: AUV positions (num_auvs, 3).
            target_positions: Target positions (num_targets, 3).
            captured: Optional array indicating captured targets.
        """
        if not self._initialized:
            num_auvs = auv_positions.shape[0]
            num_targets = target_positions.shape[0]
            self.initialize(num_auvs, num_targets)
        
        # Update AUV positions
        self.auv_scatter._offsets3d = (
            auv_positions[:, 0],
            auv_positions[:, 1],
            auv_positions[:, 2]
        )
        
        # Update target positions (only non-captured)
        if captured is not None:
            active_targets = target_positions[~captured]
        else:
            active_targets = target_positions
        
        if len(active_targets) > 0:
            self.target_scatter._offsets3d = (
                active_targets[:, 0],
                active_targets[:, 1],
                active_targets[:, 2]
            )
        else:
            self.target_scatter._offsets3d = ([], [], [])
        
        # Update trails
        for i, (agent, data) in enumerate(self.trail_lines.items()):
            if i < auv_positions.shape[0]:
                data['positions'].append(auv_positions[i].copy())
                # Keep last 100 positions
                if len(data['positions']) > 100:
                    data['positions'] = data['positions'][-100:]
                
                if len(data['positions']) > 1:
                    trail = np.array(data['positions'])
                    data['line'].set_data(trail[:, 0], trail[:, 1])
                    data['line'].set_3d_properties(trail[:, 2])
        
        # Record frame
        if self.record:
            self.frames.append({
                'auv_positions': auv_positions.copy(),
                'target_positions': target_positions.copy(),
                'captured': captured.copy() if captured is not None else None
            })
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        time.sleep(self.update_interval)
    
    def reset(self) -> None:
        """Reset trails and recorded frames."""
        for data in self.trail_lines.values():
            data['positions'] = []
            data['line'].set_data([], [])
            data['line'].set_3d_properties([])
        
        if not self.record:
            self.frames = []
    
    def close(self) -> None:
        """Close the visualization."""
        if self.fig is not None:
            plt.close(self.fig)
        plt.ioff()
        self._initialized = False
    
    def save_animation(
        self,
        filepath: str,
        fps: int = 20
    ) -> None:
        """
        Save recorded frames as animation.
        
        Args:
            filepath: Path to save animation (MP4 or GIF).
            fps: Frames per second.
        """
        if not self.frames:
            print("No frames recorded!")
            return
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.set_xlim(0, self.arena_size)
        ax.set_ylim(0, self.arena_size)
        ax.set_zlim(0, self.arena_size)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Multi-AUV Episode Replay')
        
        auv_scatter = ax.scatter([], [], [], c='blue', s=100, marker='o')
        target_scatter = ax.scatter([], [], [], c='red', s=80, marker='x')
        
        def animate(frame_idx):
            frame = self.frames[frame_idx]
            auv_pos = frame['auv_positions']
            target_pos = frame['target_positions']
            captured = frame['captured']
            
            auv_scatter._offsets3d = (auv_pos[:, 0], auv_pos[:, 1], auv_pos[:, 2])
            
            if captured is not None:
                active_targets = target_pos[~captured]
            else:
                active_targets = target_pos
            
            if len(active_targets) > 0:
                target_scatter._offsets3d = (
                    active_targets[:, 0],
                    active_targets[:, 1],
                    active_targets[:, 2]
                )
            else:
                target_scatter._offsets3d = ([], [], [])
            
            return auv_scatter, target_scatter
        
        anim = animation.FuncAnimation(
            fig, animate,
            frames=len(self.frames),
            interval=1000/fps,
            blit=False
        )
        
        if filepath.endswith('.gif'):
            anim.save(filepath, writer='pillow', fps=fps)
        else:
            anim.save(filepath, writer='ffmpeg', fps=fps)
        
        plt.close(fig)
        print(f"Saved animation to {filepath}")


def replay_episode(
    env,
    policy_fn: Callable,
    max_steps: int = 500,
    visualizer: Optional[EnvironmentVisualizer] = None,
    save_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Replay an episode with the given policy.
    
    Args:
        env: The Multi-AUV environment.
        policy_fn: Function that takes observations and returns actions.
        max_steps: Maximum steps to replay.
        visualizer: Optional visualizer (creates one if None).
        save_path: Optional path to save animation.
        
    Returns:
        Dictionary of episode statistics.
    """
    if visualizer is None:
        visualizer = EnvironmentVisualizer(
            arena_size=env.arena_size,
            record=save_path is not None
        )
    
    obs_dict, _ = env.reset()
    
    total_reward = 0.0
    captures = 0
    collisions = 0
    
    for step in range(max_steps):
        # Get actions from policy
        actions = policy_fn(obs_dict)
        
        # Step environment
        next_obs_dict, rewards_dict, terms, truncs, infos = env.step(actions)
        
        total_reward += sum(rewards_dict.values())
        
        # Update visualization
        auv_positions = np.array([env.auvs[a].position for a in env.agents])
        target_positions = np.array([t.position for t in env.target_manager.targets])
        captured = np.array([t.captured for t in env.target_manager.targets])
        
        visualizer.update(auv_positions, target_positions, captured)
        
        obs_dict = next_obs_dict
        
        if all(terms.values()) or all(truncs.values()):
            agent_info = infos.get(env.agents[0], {})
            captures = agent_info.get('captures', 0)
            collisions = agent_info.get('num_collisions', 0)
            break
    
    if save_path:
        visualizer.save_animation(save_path)
    
    visualizer.close()
    
    return {
        'total_reward': total_reward,
        'captures': captures,
        'collisions': collisions,
        'steps': step + 1
    }


def visualize_policy_behavior(
    env,
    policy_fn: Callable,
    num_episodes: int = 5,
    save_dir: Optional[str] = None
) -> None:
    """
    Visualize policy behavior over multiple episodes.
    
    Args:
        env: The Multi-AUV environment.
        policy_fn: Policy function.
        num_episodes: Number of episodes to visualize.
        save_dir: Optional directory to save visualizations.
    """
    import os
    
    for ep in range(num_episodes):
        print(f"\nEpisode {ep + 1}/{num_episodes}")
        
        save_path = None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"episode_{ep}.gif")
        
        stats = replay_episode(
            env, policy_fn,
            save_path=save_path
        )
        
        print(f"  Reward: {stats['total_reward']:.2f}")
        print(f"  Captures: {stats['captures']}")
        print(f"  Collisions: {stats['collisions']}")
        print(f"  Steps: {stats['steps']}")