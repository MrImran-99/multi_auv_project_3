"""
File: dynamics.py
Description: AUV kinematic and motion model for 3D underwater navigation.

State representation: (x, y, z, yaw, pitch, v)
    - x, y, z: 3D position in meters
    - yaw: heading angle in radians [-π, π]
    - pitch: pitch angle in radians [-π/2, π/2]
    - v: forward velocity in m/s

Action representation: (Δv, Δyaw, Δpitch)
    - Δv: velocity change in m/s
    - Δyaw: yaw rate change in rad
    - Δpitch: pitch rate change in rad
"""

import numpy as np
from typing import Tuple, Optional


class AUVDynamics:
    """
    3D AUV kinematic model with realistic underwater vehicle constraints.
    
    Implements a simplified 6-DOF kinematic model suitable for
    multi-agent reinforcement learning simulations.
    """
    
    # State indices
    X = 0
    Y = 1
    Z = 2
    YAW = 3
    PITCH = 4
    V = 5
    
    # State dimension
    STATE_DIM = 6
    
    # Action indices
    DV = 0
    DYAW = 1
    DPITCH = 2
    
    # Action dimension
    ACTION_DIM = 3
    
    def __init__(
        self,
        dt: float = 0.1,
        v_min: float = 0.0,
        v_max: float = 2.0,
        yaw_rate_max: float = 0.5,
        pitch_rate_max: float = 0.3,
        accel_max: float = 0.5,
        z_min: float = 0.0,
        z_max: float = 100.0,
    ):
        """
        Initialize AUV dynamics model.
        
        Args:
            dt: Simulation timestep in seconds
            v_min: Minimum forward velocity (m/s)
            v_max: Maximum forward velocity (m/s)
            yaw_rate_max: Maximum yaw rate (rad/s)
            pitch_rate_max: Maximum pitch rate (rad/s)
            accel_max: Maximum acceleration (m/s^2)
            z_min: Minimum depth (m)
            z_max: Maximum depth (m)
        """
        self.dt = dt
        self.v_min = v_min
        self.v_max = v_max
        self.yaw_rate_max = yaw_rate_max
        self.pitch_rate_max = pitch_rate_max
        self.accel_max = accel_max
        self.z_min = z_min
        self.z_max = z_max
        
    def step(
        self,
        state: np.ndarray,
        action: np.ndarray,
    ) -> np.ndarray:
        """
        Advance AUV state by one timestep using kinematic equations.
        
        Args:
            state: Current state [x, y, z, yaw, pitch, v]
            action: Control action [Δv, Δyaw, Δpitch]
            
        Returns:
            next_state: Updated state after applying action
        """
        x, y, z, yaw, pitch, v = state
        dv, dyaw, dpitch = action
        
        # Clip action to physical limits
        dv = np.clip(dv, -self.accel_max * self.dt, self.accel_max * self.dt)
        dyaw = np.clip(dyaw, -self.yaw_rate_max * self.dt, self.yaw_rate_max * self.dt)
        dpitch = np.clip(dpitch, -self.pitch_rate_max * self.dt, self.pitch_rate_max * self.dt)
        
        # Update velocity
        v_new = np.clip(v + dv, self.v_min, self.v_max)
        
        # Update orientation
        yaw_new = self._wrap_angle(yaw + dyaw)
        pitch_new = np.clip(pitch + dpitch, -np.pi / 2, np.pi / 2)
        
        # Compute velocity components in world frame
        vx = v_new * np.cos(pitch_new) * np.cos(yaw_new)
        vy = v_new * np.cos(pitch_new) * np.sin(yaw_new)
        vz = v_new * np.sin(pitch_new)
        
        # Update position
        x_new = x + vx * self.dt
        y_new = y + vy * self.dt
        z_new = np.clip(z + vz * self.dt, self.z_min, self.z_max)
        
        return np.array([x_new, y_new, z_new, yaw_new, pitch_new, v_new], dtype=np.float32)
    
    def get_position(self, state: np.ndarray) -> np.ndarray:
        """Extract 3D position from state."""
        return state[:3].copy()
    
    def get_velocity_vector(self, state: np.ndarray) -> np.ndarray:
        """
        Compute 3D velocity vector in world frame.
        
        Args:
            state: AUV state [x, y, z, yaw, pitch, v]
            
        Returns:
            velocity: 3D velocity vector [vx, vy, vz]
        """
        _, _, _, yaw, pitch, v = state
        vx = v * np.cos(pitch) * np.cos(yaw)
        vy = v * np.cos(pitch) * np.sin(yaw)
        vz = v * np.sin(pitch)
        return np.array([vx, vy, vz], dtype=np.float32)
    
    def get_heading_vector(self, state: np.ndarray) -> np.ndarray:
        """
        Compute unit heading vector in world frame.
        
        Args:
            state: AUV state [x, y, z, yaw, pitch, v]
            
        Returns:
            heading: Unit heading vector [hx, hy, hz]
        """
        _, _, _, yaw, pitch, _ = state
        hx = np.cos(pitch) * np.cos(yaw)
        hy = np.cos(pitch) * np.sin(yaw)
        hz = np.sin(pitch)
        return np.array([hx, hy, hz], dtype=np.float32)
    
    def compute_distance(self, state1: np.ndarray, state2: np.ndarray) -> float:
        """
        Compute Euclidean distance between two AUV states.
        
        Args:
            state1: First AUV state
            state2: Second AUV state
            
        Returns:
            distance: Euclidean distance in meters
        """
        pos1 = self.get_position(state1)
        pos2 = self.get_position(state2)
        return float(np.linalg.norm(pos1 - pos2))
    
    def random_state(
        self,
        arena_size: float = 100.0,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Generate a random valid AUV state within the arena.
        
        Args:
            arena_size: Size of the cubic arena
            rng: Random number generator (optional)
            
        Returns:
            state: Random state [x, y, z, yaw, pitch, v]
        """
        if rng is None:
            rng = np.random.default_rng()
            
        x = rng.uniform(0, arena_size)
        y = rng.uniform(0, arena_size)
        z = rng.uniform(self.z_min, min(self.z_max, arena_size))
        yaw = rng.uniform(-np.pi, np.pi)
        pitch = rng.uniform(-np.pi / 4, np.pi / 4)  # Limited pitch at spawn
        v = rng.uniform(self.v_min, self.v_max)
        
        return np.array([x, y, z, yaw, pitch, v], dtype=np.float32)
    
    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap angle to [-π, π]."""
        return ((angle + np.pi) % (2 * np.pi)) - np.pi
    
    def get_action_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get action space bounds.
        
        Returns:
            low: Lower bounds for actions
            high: Upper bounds for actions
        """
        low = np.array([
            -self.accel_max * self.dt,
            -self.yaw_rate_max * self.dt,
            -self.pitch_rate_max * self.dt,
        ], dtype=np.float32)
        
        high = np.array([
            self.accel_max * self.dt,
            self.yaw_rate_max * self.dt,
            self.pitch_rate_max * self.dt,
        ], dtype=np.float32)
        
        return low, high
    
    def get_state_bounds(self, arena_size: float = 100.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get state space bounds.
        
        Args:
            arena_size: Size of the arena
            
        Returns:
            low: Lower bounds for state
            high: Upper bounds for state
        """
        low = np.array([
            -arena_size, -arena_size, self.z_min,
            -np.pi, -np.pi / 2, self.v_min
        ], dtype=np.float32)
        
        high = np.array([
            2 * arena_size, 2 * arena_size, self.z_max,
            np.pi, np.pi / 2, self.v_max
        ], dtype=np.float32)
        
        return low, high