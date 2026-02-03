"""
File: reward.py
Description: Multi-component reward function for Multi-AUV collaborative search.

Reward Components:
- R_capture: Target interception reward (main objective)
- R_safety: Collision avoidance penalty
- R_spacing: Inter-AUV distance maintenance
- R_coverage: Area exploration bonus
- R_smooth: Action smoothness penalty
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Weights for each reward component."""
    capture: float = 100.0      # R_capture weight
    safety: float = 10.0        # R_safety weight (penalty)
    spacing: float = 1.0        # R_spacing weight
    coverage: float = 0.5       # R_coverage weight
    smooth: float = 0.1         # R_smooth weight (penalty)
    
    # Distance-based reward shaping
    approach: float = 0.5       # Reward for getting closer to targets


@dataclass
class RewardConfig:
    """Configuration for reward computation."""
    capture_radius: float = 5.0         # Distance to capture target
    collision_radius: float = 2.0       # Distance for collision
    min_spacing: float = 5.0            # Minimum desired inter-AUV distance
    max_spacing: float = 30.0           # Maximum desired inter-AUV distance
    coverage_grid_size: float = 10.0    # Size of coverage grid cells
    arena_size: float = 100.0           # Arena size for coverage


class RewardComputer:
    """
    Computes multi-component rewards for the Multi-AUV environment.
    
    Follows CTDE paradigm - rewards can be computed per-agent or as team reward.
    """
    
    def __init__(
        self,
        weights: Optional[RewardWeights] = None,
        config: Optional[RewardConfig] = None,
        ablation: Optional[str] = None,
    ):
        """
        Initialize reward computer.
        
        Args:
            weights: Reward component weights
            config: Reward configuration
            ablation: Ablation mode - which component to disable
                     Options: 'no_safety', 'no_spacing', 'no_coverage', 'no_smooth'
        """
        self.weights = weights or RewardWeights()
        self.config = config or RewardConfig()
        self.ablation = ablation
        
        # Apply ablation
        if ablation == 'no_safety':
            self.weights.safety = 0.0
        elif ablation == 'no_spacing':
            self.weights.spacing = 0.0
        elif ablation == 'no_coverage':
            self.weights.coverage = 0.0
        elif ablation == 'no_smooth':
            self.weights.smooth = 0.0
        
        # Coverage tracking
        self.visited_cells: Set[Tuple[int, int, int]] = set()
        self.prev_actions: Dict[int, np.ndarray] = {}
        self.prev_target_distances: Dict[int, float] = {}
        
    def reset(self):
        """Reset episode-specific state."""
        self.visited_cells.clear()
        self.prev_actions.clear()
        self.prev_target_distances.clear()
        
    def compute_rewards(
        self,
        auv_positions: np.ndarray,
        auv_velocities: np.ndarray,
        target_positions: np.ndarray,
        target_captured: List[bool],
        actions: np.ndarray,
        timestep: int,
    ) -> Tuple[Dict[int, float], Dict[str, float]]:
        """
        Compute rewards for all agents.
        
        Args:
            auv_positions: AUV positions [num_auvs, 3]
            auv_velocities: AUV velocities [num_auvs, 3]
            target_positions: Target positions [num_targets, 3]
            target_captured: List of capture status for each target
            actions: Actions taken [num_auvs, action_dim]
            timestep: Current timestep
            
        Returns:
            rewards: Dict mapping agent index to reward
            info: Dict with reward component breakdown
        """
        num_auvs = len(auv_positions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        
        # Compute each reward component
        r_capture, capture_events = self._compute_capture_reward(
            auv_positions, target_positions, target_captured
        )
        r_safety, collision_events = self._compute_safety_reward(auv_positions)
        r_spacing = self._compute_spacing_reward(auv_positions)
        r_coverage = self._compute_coverage_reward(auv_positions)
        r_smooth = self._compute_smoothness_reward(actions)
        r_approach = self._compute_approach_reward(
            auv_positions, target_positions, target_captured
        )
        
        # Aggregate rewards per agent
        for i in range(num_auvs):
            rewards[i] = (
                self.weights.capture * r_capture[i] +
                self.weights.safety * r_safety[i] +
                self.weights.spacing * r_spacing[i] +
                self.weights.coverage * r_coverage[i] +
                self.weights.smooth * r_smooth[i] +
                self.weights.approach * r_approach[i]
            )
        
        # Store actions for next step smoothness computation
        for i in range(num_auvs):
            self.prev_actions[i] = actions[i].copy()
        
        # Store distances for approach reward
        self._update_target_distances(auv_positions, target_positions, target_captured)
        
        # Info for logging
        info = {
            'r_capture': np.mean(list(r_capture.values())),
            'r_safety': np.mean(list(r_safety.values())),
            'r_spacing': np.mean(list(r_spacing.values())),
            'r_coverage': np.mean(list(r_coverage.values())),
            'r_smooth': np.mean(list(r_smooth.values())),
            'r_approach': np.mean(list(r_approach.values())),
            'num_captures': sum(capture_events.values()),
            'num_collisions': sum(collision_events.values()),
            'coverage_cells': len(self.visited_cells),
        }
        
        return rewards, info
    
    def _compute_capture_reward(
        self,
        auv_positions: np.ndarray,
        target_positions: np.ndarray,
        target_captured: List[bool],
    ) -> Tuple[Dict[int, float], Dict[int, int]]:
        """
        Compute capture reward: +1 for each target captured this step.
        
        Returns:
            rewards: Per-agent capture reward
            events: Per-agent capture count
        """
        num_auvs = len(auv_positions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        events = {i: 0 for i in range(num_auvs)}
        
        for t_idx, (t_pos, captured) in enumerate(zip(target_positions, target_captured)):
            if captured:
                continue
                
            for a_idx, a_pos in enumerate(auv_positions):
                dist = np.linalg.norm(a_pos - t_pos)
                if dist < self.config.capture_radius:
                    # Reward the capturing agent more, but give team bonus
                    rewards[a_idx] += 1.0
                    events[a_idx] += 1
                    # Small team bonus for coordination
                    for other in range(num_auvs):
                        if other != a_idx:
                            rewards[other] += 0.2
                    break  # Target can only be captured once
                    
        return rewards, events
    
    def _compute_safety_reward(
        self,
        auv_positions: np.ndarray,
    ) -> Tuple[Dict[int, float], Dict[int, int]]:
        """
        Compute safety penalty for collisions between AUVs.
        
        Returns:
            rewards: Per-agent safety penalty (negative)
            events: Per-agent collision count
        """
        num_auvs = len(auv_positions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        events = {i: 0 for i in range(num_auvs)}
        
        for i in range(num_auvs):
            for j in range(i + 1, num_auvs):
                dist = np.linalg.norm(auv_positions[i] - auv_positions[j])
                if dist < self.config.collision_radius:
                    # Both agents get penalty
                    rewards[i] -= 1.0
                    rewards[j] -= 1.0
                    events[i] += 1
                    events[j] += 1
                elif dist < self.config.collision_radius * 2:
                    # Soft penalty for getting too close
                    penalty = (self.config.collision_radius * 2 - dist) / self.config.collision_radius
                    rewards[i] -= 0.1 * penalty
                    rewards[j] -= 0.1 * penalty
                    
        return rewards, events
    
    def _compute_spacing_reward(
        self,
        auv_positions: np.ndarray,
    ) -> Dict[int, float]:
        """
        Compute spacing reward to maintain good inter-AUV distances.
        
        Encourages agents to stay within [min_spacing, max_spacing] from each other.
        """
        num_auvs = len(auv_positions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        
        if num_auvs < 2:
            return rewards
            
        for i in range(num_auvs):
            spacing_score = 0.0
            count = 0
            
            for j in range(num_auvs):
                if i == j:
                    continue
                    
                dist = np.linalg.norm(auv_positions[i] - auv_positions[j])
                
                if dist < self.config.min_spacing:
                    # Too close - penalty
                    spacing_score -= (self.config.min_spacing - dist) / self.config.min_spacing
                elif dist > self.config.max_spacing:
                    # Too far - small penalty
                    spacing_score -= 0.5 * (dist - self.config.max_spacing) / self.config.max_spacing
                else:
                    # Good spacing - small reward
                    spacing_score += 0.1
                    
                count += 1
                
            if count > 0:
                rewards[i] = spacing_score / count
                
        return rewards
    
    def _compute_coverage_reward(
        self,
        auv_positions: np.ndarray,
    ) -> Dict[int, float]:
        """
        Compute coverage reward for exploring new areas.
        
        Tracks visited grid cells and rewards visiting new ones.
        """
        num_auvs = len(auv_positions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        
        grid_size = self.config.coverage_grid_size
        
        for i, pos in enumerate(auv_positions):
            cell = (
                int(pos[0] // grid_size),
                int(pos[1] // grid_size),
                int(pos[2] // grid_size),
            )
            
            if cell not in self.visited_cells:
                self.visited_cells.add(cell)
                rewards[i] += 1.0  # Bonus for new cell
            else:
                rewards[i] += 0.0  # No reward for revisiting
                
        return rewards
    
    def _compute_smoothness_reward(
        self,
        actions: np.ndarray,
    ) -> Dict[int, float]:
        """
        Compute smoothness penalty for jerky actions.
        
        Penalizes large changes in action between timesteps.
        """
        num_auvs = len(actions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        
        for i in range(num_auvs):
            if i in self.prev_actions:
                action_diff = np.linalg.norm(actions[i] - self.prev_actions[i])
                rewards[i] = -action_diff  # Penalty for large action changes
            else:
                rewards[i] = 0.0
                
        return rewards
    
    def _compute_approach_reward(
        self,
        auv_positions: np.ndarray,
        target_positions: np.ndarray,
        target_captured: List[bool],
    ) -> Dict[int, float]:
        """
        Compute approach reward for getting closer to targets.
        
        Positive reward for decreasing distance to nearest active target.
        """
        num_auvs = len(auv_positions)
        rewards = {i: 0.0 for i in range(num_auvs)}
        
        active_targets = [
            pos for pos, captured in zip(target_positions, target_captured)
            if not captured
        ]
        
        if len(active_targets) == 0:
            return rewards
            
        active_targets = np.array(active_targets)
        
        for i, a_pos in enumerate(auv_positions):
            # Find distance to nearest active target
            distances = np.linalg.norm(active_targets - a_pos, axis=1)
            min_dist = np.min(distances)
            
            if i in self.prev_target_distances:
                # Reward for getting closer
                dist_change = self.prev_target_distances[i] - min_dist
                rewards[i] = np.clip(dist_change, -1.0, 1.0)
                
        return rewards
    
    def _update_target_distances(
        self,
        auv_positions: np.ndarray,
        target_positions: np.ndarray,
        target_captured: List[bool],
    ):
        """Update stored distances for approach reward."""
        active_targets = [
            pos for pos, captured in zip(target_positions, target_captured)
            if not captured
        ]
        
        if len(active_targets) == 0:
            self.prev_target_distances.clear()
            return
            
        active_targets = np.array(active_targets)
        
        for i, a_pos in enumerate(auv_positions):
            distances = np.linalg.norm(active_targets - a_pos, axis=1)
            self.prev_target_distances[i] = np.min(distances)


def compute_team_reward(individual_rewards: Dict[int, float]) -> float:
    """Compute team reward as mean of individual rewards."""
    if len(individual_rewards) == 0:
        return 0.0
    return sum(individual_rewards.values()) / len(individual_rewards)