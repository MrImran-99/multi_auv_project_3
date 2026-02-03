"""
File: plots.py
Description: Plotting utilities for results visualization.

Provides:
- Training curves
- Attention heatmaps
- Coverage heatmaps (3D)
- Trajectory visualization
- Ablation comparison plots
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Dict, Optional, Tuple, Any
import json
import os


def plot_training_curves(
    metrics_files: List[str],
    labels: List[str],
    save_path: Optional[str] = None,
    window: int = 100
) -> None:
    """
    Plot training curves from multiple runs.
    
    Args:
        metrics_files: List of paths to metrics JSON files.
        labels: Labels for each run.
        save_path: Optional path to save the figure.
        window: Smoothing window size.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    for metrics_file, label in zip(metrics_files, labels):
        with open(metrics_file, 'r') as f:
            data = json.load(f)
        
        history = data.get('history', [])
        
        # Extract metrics
        episodes = [h.get('episode', i) for i, h in enumerate(history)]
        rewards = [h.get('episode_reward', h.get('reward', 0)) for h in history]
        captures = [h.get('captures', 0) for h in history]
        collisions = [h.get('collisions', 0) for h in history]
        
        # Smooth
        def smooth(arr, w):
            if len(arr) < w:
                return arr
            return np.convolve(arr, np.ones(w)/w, mode='valid')
        
        smooth_episodes = episodes[:len(smooth(rewards, window))]
        
        # Plot reward
        axes[0, 0].plot(smooth_episodes, smooth(rewards, window), label=label)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Episode Reward')
        axes[0, 0].set_title('Training Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot captures
        axes[0, 1].plot(smooth_episodes, smooth(captures, window), label=label)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Captures')
        axes[0, 1].set_title('Target Captures')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot collisions
        axes[1, 0].plot(smooth_episodes, smooth(collisions, window), label=label)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Collisions')
        axes[1, 0].set_title('Collisions')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Leave bottom-right for custom metrics
    axes[1, 1].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    plt.show()


def plot_attention_heatmap(
    attention_weights: np.ndarray,
    agent_labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Attention Weights"
) -> None:
    """
    Plot attention weight heatmap.
    
    Args:
        attention_weights: Attention weights of shape (num_agents, num_agents).
        agent_labels: Optional labels for agents.
        save_path: Optional path to save the figure.
        title: Plot title.
    """
    num_agents = attention_weights.shape[0]
    
    if agent_labels is None:
        agent_labels = [f'AUV {i}' for i in range(num_agents)]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(attention_weights, cmap='viridis', aspect='auto')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight')
    
    # Set ticks
    ax.set_xticks(np.arange(num_agents))
    ax.set_yticks(np.arange(num_agents))
    ax.set_xticklabels(agent_labels)
    ax.set_yticklabels(agent_labels)
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Add value annotations
    for i in range(num_agents):
        for j in range(num_agents):
            text = ax.text(j, i, f'{attention_weights[i, j]:.2f}',
                          ha='center', va='center', color='white',
                          fontsize=8)
    
    ax.set_title(title)
    ax.set_xlabel('Target Agent')
    ax.set_ylabel('Source Agent')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved attention heatmap to {save_path}")
    
    plt.show()


def plot_coverage_heatmap_3d(
    coverage_grid: np.ndarray,
    arena_size: float = 100.0,
    save_path: Optional[str] = None,
    title: str = "3D Coverage Heatmap"
) -> None:
    """
    Plot 3D coverage heatmap.
    
    Args:
        coverage_grid: 3D array of visit counts.
        arena_size: Arena size for axis labels.
        save_path: Optional path to save the figure.
        title: Plot title.
    """
    # Sum over z-axis for 2D visualization
    coverage_2d = np.sum(coverage_grid, axis=2)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 2D heatmap (XY plane)
    im = axes[0].imshow(
        coverage_2d.T,
        origin='lower',
        extent=[0, arena_size, 0, arena_size],
        cmap='hot',
        aspect='equal'
    )
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_title('Coverage (XY Projection)')
    plt.colorbar(im, ax=axes[0], label='Visit Count')
    
    # 3D surface plot
    ax3d = fig.add_subplot(1, 2, 2, projection='3d')
    
    x = np.linspace(0, arena_size, coverage_2d.shape[0])
    y = np.linspace(0, arena_size, coverage_2d.shape[1])
    X, Y = np.meshgrid(x, y)
    
    ax3d.plot_surface(X, Y, coverage_2d.T, cmap='viridis', alpha=0.8)
    ax3d.set_xlabel('X')
    ax3d.set_ylabel('Y')
    ax3d.set_zlabel('Visit Count')
    ax3d.set_title('Coverage Surface')
    
    # Hide original axes[1]
    axes[1].set_visible(False)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved coverage heatmap to {save_path}")
    
    plt.show()


def plot_trajectory_3d(
    trajectories: Dict[str, np.ndarray],
    target_trajectories: Optional[Dict[str, np.ndarray]] = None,
    arena_size: float = 100.0,
    save_path: Optional[str] = None,
    title: str = "AUV Trajectories"
) -> None:
    """
    Plot 3D trajectories of AUVs and targets.
    
    Args:
        trajectories: Dict mapping agent name to trajectory array (T, 3).
        target_trajectories: Optional dict of target trajectories.
        arena_size: Arena size.
        save_path: Optional path to save.
        title: Plot title.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Color palette for AUVs
    auv_colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
    
    for i, (agent, traj) in enumerate(trajectories.items()):
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                color=auv_colors[i], label=agent, linewidth=1.5)
        # Mark start and end
        ax.scatter(*traj[0], color=auv_colors[i], marker='o', s=50)
        ax.scatter(*traj[-1], color=auv_colors[i], marker='s', s=50)
    
    # Plot targets
    if target_trajectories:
        target_colors = plt.cm.Set2(np.linspace(0, 1, len(target_trajectories)))
        for i, (target, traj) in enumerate(target_trajectories.items()):
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                    color=target_colors[i], linestyle='--',
                    label=target, linewidth=1.5, alpha=0.7)
    
    ax.set_xlim(0, arena_size)
    ax.set_ylim(0, arena_size)
    ax.set_zlim(0, arena_size)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved trajectory plot to {save_path}")
    
    plt.show()


def plot_ablation_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = 'mean_reward',
    save_path: Optional[str] = None,
    title: str = "Ablation Study Results"
) -> None:
    """
    Plot ablation study comparison bar chart.
    
    Args:
        results: Dict mapping ablation name to metrics dict.
        metric: Metric to compare.
        save_path: Optional path to save.
        title: Plot title.
    """
    ablations = list(results.keys())
    values = [results[a].get(metric, 0) for a in ablations]
    
    # Sort by value
    sorted_pairs = sorted(zip(ablations, values), key=lambda x: x[1], reverse=True)
    ablations, values = zip(*sorted_pairs)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(ablations)))
    bars = ax.barh(ablations, values, color=colors)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.02 * max(values), bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', fontsize=10)
    
    ax.set_xlabel(metric.replace('_', ' ').title())
    ax.set_title(title)
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved ablation comparison to {save_path}")
    
    plt.show()


def plot_curriculum_progression(
    metrics_file: str,
    save_path: Optional[str] = None,
    title: str = "Curriculum Learning Progression"
) -> None:
    """
    Plot metrics across curriculum stages.
    
    Args:
        metrics_file: Path to metrics JSON file.
        save_path: Optional path to save.
        title: Plot title.
    """
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    history = data.get('history', [])
    
    # Group by stage
    stages = {}
    for h in history:
        stage = h.get('stage', 1)
        if stage not in stages:
            stages[stage] = {'rewards': [], 'captures': [], 'episodes': []}
        stages[stage]['rewards'].append(h.get('episode_reward', h.get('reward', 0)))
        stages[stage]['captures'].append(h.get('captures', 0))
        stages[stage]['episodes'].append(h.get('episode', len(stages[stage]['episodes'])))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    for i, (stage, data) in enumerate(sorted(stages.items())):
        color = colors[i % len(colors)]
        axes[0].plot(data['episodes'], data['rewards'], 
                    color=color, alpha=0.3, linewidth=0.5)
        # Smoothed
        if len(data['rewards']) > 50:
            smooth = np.convolve(data['rewards'], np.ones(50)/50, mode='valid')
            axes[0].plot(data['episodes'][:len(smooth)], smooth,
                        color=color, label=f'Stage {stage}', linewidth=2)
        
        axes[1].plot(data['episodes'], data['captures'],
                    color=color, alpha=0.3, linewidth=0.5)
        if len(data['captures']) > 50:
            smooth = np.convolve(data['captures'], np.ones(50)/50, mode='valid')
            axes[1].plot(data['episodes'][:len(smooth)], smooth,
                        color=color, label=f'Stage {stage}', linewidth=2)
    
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Reward by Stage')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Captures')
    axes[1].set_title('Captures by Stage')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved curriculum progression to {save_path}")
    
    plt.show()