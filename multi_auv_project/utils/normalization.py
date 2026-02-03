"""
File: normalization.py
Description: Running statistics for observation and value normalization.

Implements:
- RunningMeanStd: Welford's online algorithm for mean/variance
- ObservationNormalizer: Normalize observations with running statistics
- ValueNormalizer: Normalize value targets (PopArt style)
"""

import numpy as np
import torch
from typing import Optional, Tuple, Union


class RunningMeanStd:
    """
    Tracks running mean and standard deviation using Welford's algorithm.
    
    Numerically stable for online updates.
    """
    
    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1e-8):
        """
        Initialize running statistics.
        
        Args:
            shape: Shape of the data
            epsilon: Small constant for numerical stability
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.epsilon = epsilon
        
    def update(self, x: np.ndarray):
        """
        Update running statistics with new batch of data.
        
        Args:
            x: New data batch [batch_size, *shape]
        """
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        
        self._update_from_moments(batch_mean, batch_var, batch_count)
        
    def _update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: int,
    ):
        """Update statistics from batch moments."""
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        new_mean = self.mean + delta * batch_count / total_count
        
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        
        new_var = m2 / total_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = total_count
        
    @property
    def std(self) -> np.ndarray:
        """Return standard deviation."""
        return np.sqrt(self.var + self.epsilon)
    
    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize data using current statistics."""
        return (x - self.mean) / self.std
    
    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """Denormalize data using current statistics."""
        return x * self.std + self.mean
    
    def state_dict(self) -> dict:
        """Get state for saving."""
        return {
            'mean': self.mean,
            'var': self.var,
            'count': self.count,
        }
    
    def load_state_dict(self, state_dict: dict):
        """Load state from saved dict."""
        self.mean = state_dict['mean']
        self.var = state_dict['var']
        self.count = state_dict['count']


class ObservationNormalizer:
    """
    Normalizes observations using running mean and standard deviation.
    
    Supports both NumPy arrays and PyTorch tensors.
    """
    
    def __init__(
        self,
        obs_dim: int,
        clip_range: float = 10.0,
        epsilon: float = 1e-8,
    ):
        """
        Initialize observation normalizer.
        
        Args:
            obs_dim: Observation dimension
            clip_range: Range to clip normalized observations
            epsilon: Small constant for numerical stability
        """
        self.obs_dim = obs_dim
        self.clip_range = clip_range
        self.rms = RunningMeanStd(shape=(obs_dim,), epsilon=epsilon)
        
    def update(self, obs: Union[np.ndarray, torch.Tensor]):
        """Update statistics with new observations."""
        if isinstance(obs, torch.Tensor):
            obs = obs.cpu().numpy()
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        self.rms.update(obs)
        
    def normalize(
        self,
        obs: Union[np.ndarray, torch.Tensor],
        update: bool = False,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Normalize observations.
        
        Args:
            obs: Observations to normalize
            update: Whether to update statistics
            
        Returns:
            Normalized observations
        """
        is_tensor = isinstance(obs, torch.Tensor)
        device = obs.device if is_tensor else None
        
        if is_tensor:
            obs_np = obs.cpu().numpy()
        else:
            obs_np = obs
            
        if update:
            if obs_np.ndim == 1:
                self.rms.update(obs_np.reshape(1, -1))
            else:
                self.rms.update(obs_np)
        
        normalized = self.rms.normalize(obs_np)
        normalized = np.clip(normalized, -self.clip_range, self.clip_range)
        
        if is_tensor:
            return torch.from_numpy(normalized).float().to(device)
        return normalized.astype(np.float32)
    
    def state_dict(self) -> dict:
        """Get state for saving."""
        return {
            'obs_dim': self.obs_dim,
            'clip_range': self.clip_range,
            'rms': self.rms.state_dict(),
        }
    
    def load_state_dict(self, state_dict: dict):
        """Load state from saved dict."""
        self.rms.load_state_dict(state_dict['rms'])


class ValueNormalizer:
    """
    Normalizes value targets using running mean and standard deviation.
    
    Implements PopArt-style normalization for stable value learning.
    """
    
    def __init__(
        self,
        clip_range: float = 10.0,
        epsilon: float = 1e-8,
        beta: float = 0.99,
    ):
        """
        Initialize value normalizer.
        
        Args:
            clip_range: Range to clip normalized values
            epsilon: Small constant for numerical stability
            beta: Exponential moving average coefficient
        """
        self.clip_range = clip_range
        self.epsilon = epsilon
        self.beta = beta
        
        # Running statistics
        self.running_mean = 0.0
        self.running_var = 1.0
        self.count = epsilon
        
        # For denormalization during updates
        self.old_mean = 0.0
        self.old_std = 1.0
        
    def update(self, values: Union[np.ndarray, torch.Tensor]) -> Tuple[float, float]:
        """
        Update statistics with new value batch.
        
        Returns old mean and std for network weight correction.
        
        Args:
            values: Value batch
            
        Returns:
            Tuple of (old_mean, old_std)
        """
        if isinstance(values, torch.Tensor):
            values = values.cpu().numpy()
        
        values = values.flatten()
        batch_mean = np.mean(values)
        batch_var = np.var(values)
        batch_count = len(values)
        
        # Save old statistics
        self.old_mean = self.running_mean
        self.old_std = np.sqrt(self.running_var + self.epsilon)
        
        # Update using Welford's algorithm
        delta = batch_mean - self.running_mean
        total_count = self.count + batch_count
        
        self.running_mean = self.running_mean + delta * batch_count / total_count
        
        m_a = self.running_var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        
        self.running_var = m2 / total_count
        self.count = total_count
        
        return self.old_mean, self.old_std
    
    @property
    def mean(self) -> float:
        """Return current mean."""
        return self.running_mean
    
    @property
    def std(self) -> float:
        """Return current standard deviation."""
        return np.sqrt(self.running_var + self.epsilon)
    
    def normalize(
        self,
        values: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """Normalize values."""
        is_tensor = isinstance(values, torch.Tensor)
        device = values.device if is_tensor else None
        
        if is_tensor:
            values_np = values.cpu().numpy()
        else:
            values_np = values
        
        normalized = (values_np - self.running_mean) / self.std
        normalized = np.clip(normalized, -self.clip_range, self.clip_range)
        
        if is_tensor:
            return torch.from_numpy(normalized).float().to(device)
        return normalized.astype(np.float32)
    
    def denormalize(
        self,
        values: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """Denormalize values."""
        is_tensor = isinstance(values, torch.Tensor)
        device = values.device if is_tensor else None
        
        if is_tensor:
            values_np = values.cpu().numpy()
        else:
            values_np = values
        
        denormalized = values_np * self.std + self.running_mean
        
        if is_tensor:
            return torch.from_numpy(denormalized).float().to(device)
        return denormalized.astype(np.float32)
    
    def state_dict(self) -> dict:
        """Get state for saving."""
        return {
            'running_mean': self.running_mean,
            'running_var': self.running_var,
            'count': self.count,
        }
    
    def load_state_dict(self, state_dict: dict):
        """Load state from saved dict."""
        self.running_mean = state_dict['running_mean']
        self.running_var = state_dict['running_var']
        self.count = state_dict['count']