"""
File: metrics.py
Description: Performance metrics tracking for training and evaluation.

Tracks:
- Episode rewards
- Capture counts
- Collision counts
- Coverage ratios
- Training losses
"""

import json
import os
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class EpisodeMetrics:
    """Metrics for a single episode."""
    episode: int
    total_steps: int
    reward: float
    captures: int
    collisions: int
    coverage: float = 0.0
    stage: int = 1
    extra: Dict[str, float] = field(default_factory=dict)


class MetricsTracker:
    """
    Tracks and aggregates training metrics.
    
    Provides running statistics and periodic summaries.
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize metrics tracker.
        
        Args:
            window_size: Window size for moving averages.
        """
        self.window_size = window_size
        self.history: List[Dict[str, Any]] = []
        self.episode_rewards: List[float] = []
        self.episode_captures: List[int] = []
        self.episode_collisions: List[int] = []
        self.episode_coverages: List[float] = []
        self.actor_losses: List[float] = []
        self.critic_losses: List[float] = []
    
    def log(self, data: Dict[str, Any]) -> None:
        """
        Log a data point.
        
        Args:
            data: Dictionary of metrics to log.
        """
        self.history.append(data)
        
        # Track specific metrics
        if 'episode_reward' in data:
            self.episode_rewards.append(data['episode_reward'])
        if 'reward' in data:
            self.episode_rewards.append(data['reward'])
        if 'captures' in data:
            self.episode_captures.append(data['captures'])
        if 'collisions' in data:
            self.episode_collisions.append(data['collisions'])
        if 'coverage' in data:
            self.episode_coverages.append(data['coverage'])
        if 'actor_loss' in data:
            self.actor_losses.append(data['actor_loss'])
        if 'critic_loss' in data:
            self.critic_losses.append(data['critic_loss'])
    
    def log_episode(self, metrics: EpisodeMetrics) -> None:
        """Log episode metrics."""
        data = asdict(metrics)
        self.log(data)
    
    def get_mean_reward(self, window: Optional[int] = None) -> float:
        """Get mean reward over recent episodes."""
        if not self.episode_rewards:
            return 0.0
        window = window or self.window_size
        recent = self.episode_rewards[-window:]
        return float(np.mean(recent))
    
    def get_mean_captures(self, window: Optional[int] = None) -> float:
        """Get mean captures over recent episodes."""
        if not self.episode_captures:
            return 0.0
        window = window or self.window_size
        recent = self.episode_captures[-window:]
        return float(np.mean(recent))
    
    def get_mean_collisions(self, window: Optional[int] = None) -> float:
        """Get mean collisions over recent episodes."""
        if not self.episode_collisions:
            return 0.0
        window = window or self.window_size
        recent = self.episode_collisions[-window:]
        return float(np.mean(recent))
    
    def get_mean_coverage(self, window: Optional[int] = None) -> float:
        """Get mean coverage over recent episodes."""
        if not self.episode_coverages:
            return 0.0
        window = window or self.window_size
        recent = self.episode_coverages[-window:]
        return float(np.mean(recent))
    
    def get_summary(self, window: Optional[int] = None) -> Dict[str, float]:
        """
        Get summary statistics.
        
        Args:
            window: Window size for statistics.
            
        Returns:
            Dictionary of summary statistics.
        """
        window = window or self.window_size
        
        summary = {
            'mean_reward': self.get_mean_reward(window),
            'mean_captures': self.get_mean_captures(window),
            'mean_collisions': self.get_mean_collisions(window),
            'mean_coverage': self.get_mean_coverage(window),
            'total_episodes': len(self.episode_rewards),
        }
        
        if self.episode_rewards:
            recent_rewards = self.episode_rewards[-window:]
            summary['std_reward'] = float(np.std(recent_rewards))
            summary['max_reward'] = float(np.max(recent_rewards))
            summary['min_reward'] = float(np.min(recent_rewards))
        
        if self.actor_losses:
            summary['mean_actor_loss'] = float(np.mean(self.actor_losses[-window:]))
        
        if self.critic_losses:
            summary['mean_critic_loss'] = float(np.mean(self.critic_losses[-window:]))
        
        return summary
    
    def save(self, filepath: str) -> None:
        """
        Save metrics to JSON file.
        
        Args:
            filepath: Path to save file.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        data = {
            'history': self.history,
            'summary': self.get_summary(),
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str) -> None:
        """
        Load metrics from JSON file.
        
        Args:
            filepath: Path to load from.
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.history = data.get('history', [])
        
        # Rebuild tracking lists
        for entry in self.history:
            if 'episode_reward' in entry:
                self.episode_rewards.append(entry['episode_reward'])
            if 'reward' in entry:
                self.episode_rewards.append(entry['reward'])
            if 'captures' in entry:
                self.episode_captures.append(entry['captures'])
            if 'collisions' in entry:
                self.episode_collisions.append(entry['collisions'])
            if 'coverage' in entry:
                self.episode_coverages.append(entry['coverage'])
    
    def clear(self) -> None:
        """Clear all tracked metrics."""
        self.history.clear()
        self.episode_rewards.clear()
        self.episode_captures.clear()
        self.episode_collisions.clear()
        self.episode_coverages.clear()
        self.actor_losses.clear()
        self.critic_losses.clear()


def compute_capture_rate(captures: List[int], num_targets: int) -> float:
    """
    Compute capture rate.
    
    Args:
        captures: List of capture counts per episode.
        num_targets: Total number of targets.
        
    Returns:
        Capture rate as fraction.
    """
    if not captures or num_targets == 0:
        return 0.0
    return float(np.sum(captures)) / (len(captures) * num_targets)


def compute_collision_rate(collisions: List[int], num_auvs: int) -> float:
    """
    Compute collision rate per AUV.
    
    Args:
        collisions: List of collision counts per episode.
        num_auvs: Number of AUVs.
        
    Returns:
        Collision rate per AUV per episode.
    """
    if not collisions or num_auvs == 0:
        return 0.0
    return float(np.mean(collisions)) / num_auvs


def compute_mean_time_to_capture(
    episode_lengths: List[int],
    captures: List[int],
    max_steps: int
) -> float:
    """
    Compute mean time to first capture.
    
    Args:
        episode_lengths: List of episode lengths.
        captures: List of capture counts.
        max_steps: Maximum episode steps.
        
    Returns:
        Mean normalized time to capture.
    """
    if not episode_lengths or not captures:
        return 1.0
    
    # Use episode length as proxy for time to capture
    successful = [(l, c) for l, c in zip(episode_lengths, captures) if c > 0]
    if not successful:
        return 1.0
    
    lengths = [l for l, _ in successful]
    return float(np.mean(lengths)) / max_steps