"""
Evaluation module for Multi-AUV project.
"""

from .metrics import (
    MetricsTracker,
    EpisodeMetrics,
    compute_capture_rate,
    compute_collision_rate,
    compute_mean_time_to_capture,
)

from .plots import (
    plot_training_curves,
    plot_attention_heatmap,
    plot_coverage_heatmap_3d,
    plot_trajectory_3d,
    plot_ablation_comparison,
    plot_curriculum_progression,
)

from .visualizer import (
    EnvironmentVisualizer,
    replay_episode,
    visualize_policy_behavior,
)

__all__ = [
    # Metrics
    "MetricsTracker",
    "EpisodeMetrics",
    "compute_capture_rate",
    "compute_collision_rate",
    "compute_mean_time_to_capture",
    # Plots
    "plot_training_curves",
    "plot_attention_heatmap",
    "plot_coverage_heatmap_3d",
    "plot_trajectory_3d",
    "plot_ablation_comparison",
    "plot_curriculum_progression",
    # Visualizer
    "EnvironmentVisualizer",
    "replay_episode",
    "visualize_policy_behavior",
]