"""
File: target.py
Description: Multi-target motion models for underwater search tasks.

Supports multiple target behavior patterns:
- Random walk: Brownian motion with velocity limits
- Evasive: Moves away from nearest AUV
- Constant velocity: Straight-line motion
"""

import numpy as np
from typing import List, Optional, Tuple
from enum import Enum


class TargetBehavior(Enum):
    """Target motion behavior types."""
    RANDOM_WALK = "random_walk"
    EVASIVE = "evasive"
    CONSTANT_VELOCITY = "constant_velocity"


class Target:
    """
    Single target with 3D position and velocity.
    
    State: [x, y, z, vx, vy, vz]
    """
    
    STATE_DIM = 6
    
    def __init__(
        self,
        position: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        behavior: TargetBehavior = TargetBehavior.RANDOM_WALK,
        v_max: float = 1.0,
        target_id: int = 0,
    ):
        """
        Initialize target.
        
        Args:
            position: Initial 3D position [x, y, z]
            velocity: Initial velocity [vx, vy, vz] (optional)
            behavior: Motion behavior type
            v_max: Maximum velocity magnitude
            target_id: Unique target identifier
        """
        self.position = np.array(position, dtype=np.float32)
        self.velocity = velocity if velocity is not None else np.zeros(3, dtype=np.float32)
        self.behavior = behavior
        self.v_max = v_max
        self.target_id = target_id
        self.captured = False
        self.capture_time: Optional[int] = None
        
    def get_state(self) -> np.ndarray:
        """Get full target state [x, y, z, vx, vy, vz]."""
        return np.concatenate([self.position, self.velocity])
    
    def set_state(self, state: np.ndarray):
        """Set target state from array."""
        self.position = state[:3].copy()
        self.velocity = state[3:6].copy()


class TargetManager:
    """
    Manages multiple dynamic targets in the environment.
    """
    
    def __init__(
        self,
        num_targets: int = 2,
        arena_size: float = 100.0,
        dt: float = 0.1,
        v_max: float = 1.0,
        z_min: float = 0.0,
        z_max: float = 100.0,
        behavior: TargetBehavior = TargetBehavior.RANDOM_WALK,
        evasion_strength: float = 0.5,
        random_walk_std: float = 0.3,
    ):
        """
        Initialize target manager.
        
        Args:
            num_targets: Number of targets to manage
            arena_size: Size of the cubic arena
            dt: Simulation timestep
            v_max: Maximum target velocity
            z_min: Minimum depth
            z_max: Maximum depth
            behavior: Default behavior for all targets
            evasion_strength: How strongly targets evade (for evasive behavior)
            random_walk_std: Standard deviation of random velocity changes
        """
        self.num_targets = num_targets
        self.arena_size = arena_size
        self.dt = dt
        self.v_max = v_max
        self.z_min = z_min
        self.z_max = z_max
        self.behavior = behavior
        self.evasion_strength = evasion_strength
        self.random_walk_std = random_walk_std
        
        self.targets: List[Target] = []
        self.rng = np.random.default_rng()
        
    def reset(self, rng: Optional[np.random.Generator] = None) -> List[Target]:
        """
        Reset all targets to random positions.
        
        Args:
            rng: Optional random generator for reproducibility
            
        Returns:
            List of reset targets
        """
        if rng is not None:
            self.rng = rng
            
        self.targets = []
        for i in range(self.num_targets):
            position = np.array([
                self.rng.uniform(0.2 * self.arena_size, 0.8 * self.arena_size),
                self.rng.uniform(0.2 * self.arena_size, 0.8 * self.arena_size),
                self.rng.uniform(self.z_min + 10, min(self.z_max, self.arena_size) - 10),
            ], dtype=np.float32)
            
            # Random initial velocity
            velocity = self.rng.uniform(-0.5, 0.5, size=3).astype(np.float32)
            velocity = self._clip_velocity(velocity)
            
            target = Target(
                position=position,
                velocity=velocity,
                behavior=self.behavior,
                v_max=self.v_max,
                target_id=i,
            )
            self.targets.append(target)
            
        return self.targets
    
    def step(self, auv_positions: Optional[np.ndarray] = None) -> List[Target]:
        """
        Update all target positions based on their behavior.
        
        Args:
            auv_positions: Array of AUV positions [num_auvs, 3] for evasive behavior
            
        Returns:
            List of updated targets
        """
        for target in self.targets:
            if target.captured:
                continue
                
            if target.behavior == TargetBehavior.RANDOM_WALK:
                self._update_random_walk(target)
            elif target.behavior == TargetBehavior.EVASIVE:
                self._update_evasive(target, auv_positions)
            elif target.behavior == TargetBehavior.CONSTANT_VELOCITY:
                self._update_constant_velocity(target)
                
        return self.targets
    
    def _update_random_walk(self, target: Target):
        """Update target with random walk behavior."""
        # Add random velocity perturbation
        dv = self.rng.normal(0, self.random_walk_std, size=3).astype(np.float32)
        target.velocity = self._clip_velocity(target.velocity + dv)
        
        # Update position
        new_pos = target.position + target.velocity * self.dt
        target.position = self._clip_position(new_pos)
        
        # Bounce off boundaries
        self._apply_boundary_bounce(target)
        
    def _update_evasive(self, target: Target, auv_positions: Optional[np.ndarray]):
        """Update target with evasive behavior - moves away from nearest AUV."""
        if auv_positions is None or len(auv_positions) == 0:
            self._update_random_walk(target)
            return
            
        # Find nearest AUV
        distances = np.linalg.norm(auv_positions - target.position, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_dist = distances[nearest_idx]
        
        if nearest_dist < 30.0:  # Evasion trigger distance
            # Move away from nearest AUV
            direction = target.position - auv_positions[nearest_idx]
            norm = np.linalg.norm(direction)
            if norm > 1e-6:
                direction = direction / norm
                evasion_vel = direction * self.evasion_strength
                target.velocity = self._clip_velocity(target.velocity + evasion_vel)
        else:
            # Random walk when no AUV is close
            dv = self.rng.normal(0, self.random_walk_std * 0.5, size=3).astype(np.float32)
            target.velocity = self._clip_velocity(target.velocity + dv)
        
        # Update position
        new_pos = target.position + target.velocity * self.dt
        target.position = self._clip_position(new_pos)
        self._apply_boundary_bounce(target)
        
    def _update_constant_velocity(self, target: Target):
        """Update target with constant velocity motion."""
        new_pos = target.position + target.velocity * self.dt
        target.position = self._clip_position(new_pos)
        self._apply_boundary_bounce(target)
        
    def _clip_velocity(self, velocity: np.ndarray) -> np.ndarray:
        """Clip velocity to maximum magnitude."""
        speed = np.linalg.norm(velocity)
        if speed > self.v_max:
            velocity = velocity * (self.v_max / speed)
        return velocity.astype(np.float32)
    
    def _clip_position(self, position: np.ndarray) -> np.ndarray:
        """Clip position to arena bounds."""
        position[0] = np.clip(position[0], 0, self.arena_size)
        position[1] = np.clip(position[1], 0, self.arena_size)
        position[2] = np.clip(position[2], self.z_min, min(self.z_max, self.arena_size))
        return position
    
    def _apply_boundary_bounce(self, target: Target):
        """Reverse velocity component when hitting boundary."""
        for i in range(2):  # x, y
            if target.position[i] <= 0 or target.position[i] >= self.arena_size:
                target.velocity[i] *= -0.8
        # z-axis
        if target.position[2] <= self.z_min or target.position[2] >= min(self.z_max, self.arena_size):
            target.velocity[2] *= -0.8
            
    def mark_captured(self, target_idx: int, timestep: int):
        """Mark a target as captured."""
        if 0 <= target_idx < len(self.targets):
            self.targets[target_idx].captured = True
            self.targets[target_idx].capture_time = timestep
            
    def get_active_targets(self) -> List[Target]:
        """Get list of targets that haven't been captured."""
        return [t for t in self.targets if not t.captured]
    
    def get_all_positions(self) -> np.ndarray:
        """Get positions of all targets as array [num_targets, 3]."""
        return np.array([t.position for t in self.targets], dtype=np.float32)
    
    def get_active_positions(self) -> np.ndarray:
        """Get positions of active (not captured) targets."""
        active = self.get_active_targets()
        if len(active) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return np.array([t.position for t in active], dtype=np.float32)
    
    def get_all_states(self) -> np.ndarray:
        """Get full states of all targets [num_targets, 6]."""
        return np.array([t.get_state() for t in self.targets], dtype=np.float32)
    
    def num_captured(self) -> int:
        """Return number of captured targets."""
        return sum(1 for t in self.targets if t.captured)
    
    def all_captured(self) -> bool:
        """Check if all targets have been captured."""
        return all(t.captured for t in self.targets)
    
    def set_num_targets(self, num_targets: int):
        """Update number of targets (for curriculum learning)."""
        self.num_targets = num_targets