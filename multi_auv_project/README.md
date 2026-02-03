# Multi-AUV Autonomous Collaborative Search

A fully decentralized multi-AUV cooperative search and multi-target pursuit system using Multi-Agent Deep Reinforcement Learning (MADRL).

## Project Overview

This project implements a collaborative search system where multiple Autonomous Underwater Vehicles (AUVs) work together to locate and intercept dynamic underwater targets in a 3D unbounded environment. The system uses the **Centralized Training with Decentralized Execution (CTDE)** paradigm.

### Key Features

- **3D AUV Kinematic Model**: Realistic underwater vehicle dynamics with state (x, y, z, yaw, pitch, v) and action (Δv, Δyaw, Δpitch)
- **Multi-Target Pursuit**: Simultaneous tracking and interception of multiple dynamic targets
- **Curriculum Learning**: Progressive 3-stage training from (3 AUVs, 2 targets) to (7 AUVs, 4 targets) with limited sensing
- **Attention-Based Critic**: Multi-head self-attention mechanism for dynamic agent credit assignment
- **Multiple Algorithms**: MAPPO (main), MADDPG (baseline 1), TD3-MADDPG (baseline 2)
- **Ablation Studies**: Support for evaluating individual reward component contributions

### Reward Components

The multi-component reward function includes:
- **R_capture**: Target interception reward (main objective)
- **R_safety**: Collision avoidance penalty
- **R_spacing**: Inter-AUV distance maintenance
- **R_coverage**: Area exploration bonus
- **R_smooth**: Action smoothness penalty

## Project Structure

```
multi_auv_project/
├── env/
│   ├── __init__.py
│   ├── dynamics.py      # AUV kinematic model
│   ├── target.py        # Target motion models
│   ├── reward.py        # Multi-component reward
│   └── auv_env.py       # PettingZoo environment
├── algorithms/
│   ├── __init__.py
│   ├── mappo.py         # Main algorithm
│   ├── maddpg.py        # Baseline 1
│   └── td3_maddpg.py    # Baseline 2
├── utils/
│   ├── __init__.py
│   ├── config.py        # Configuration classes
│   ├── normalization.py # Running statistics
│   ├── buffer.py        # Experience replay
│   └── networks.py      # Neural networks
├── train/
│   ├── __init__.py
│   ├── train_mappo.py   # MAPPO training
│   ├── train_maddpg.py  # MADDPG training
│   └── train_td3.py     # TD3-MADDPG training
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py       # Performance metrics
│   ├── plots.py         # Visualization
│   └── visualizer.py    # Real-time environment visualizer
├── tests/
│   ├── __init__.py
│   └── test_dimensions.py  # Dimension validation tests
├── requirements.txt         # Python dependencies
├── setup_gpu.py             # GPU installation script
└── README.md
```

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+ (with CUDA for GPU acceleration)
- PettingZoo 1.22+
- Gymnasium 0.26+
- NumPy
- Matplotlib
- NVIDIA GPU with CUDA 11.8+ (recommended)

### GPU Setup (Recommended)

```bash
# Clone the repository
cd MAPPO_TD3

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

cd multi_auv_project

# Automatic GPU setup (detects CUDA and installs correct PyTorch)
python setup_gpu.py

# Or manual installation for specific CUDA versions:
# CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
# CUDA 12.4
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Then install remaining dependencies
pip install -r requirements.txt
```

### CPU-Only Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

cd multi_auv_project

# Install CPU-only PyTorch
pip install torch

# Install dependencies
pip install -r requirements.txt
```

## Training

### Verify GPU Availability

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

### Train MAPPO (Main Algorithm)

```bash
# GPU training (default, headless)
python -m multi_auv_project.train.train_mappo --device cuda

# CPU training (slower)
python -m multi_auv_project.train.train_mappo --device cpu

# With real-time 3D visualization
python -m multi_auv_project.train.train_mappo --device cuda --render

# With 2D visualization (faster rendering)
python -m multi_auv_project.train.train_mappo --device cuda --render --render-mode 2d

# With custom settings
python -m multi_auv_project.train.train_mappo \
    --total_steps 3000000 \
    --lr 3e-4 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --entropy_coef 0.01 \
    --save_dir ./results/mappo

# Ablation study (remove specific reward component)
python -m multi_auv_project.train.train_mappo --ablation no_safety
python -m multi_auv_project.train.train_mappo --ablation no_spacing
python -m multi_auv_project.train.train_mappo --ablation no_coverage
python -m multi_auv_project.train.train_mappo --ablation no_smooth
python -m multi_auv_project.train.train_mappo --ablation no_attention
```

### Train MADDPG (Baseline 1)

```bash
# Headless training
python -m multi_auv_project.train.train_maddpg \
    --total_steps 2000000 \
    --batch_size 256 \
    --buffer_size 1000000 \
    --save_dir ./results/maddpg

# With visualization
python -m multi_auv_project.train.train_maddpg --render
```

### Train TD3-MADDPG (Baseline 2)

```bash
# Headless training
python -m multi_auv_project.train.train_td3 \
    --total_steps 2000000 \
    --policy_delay 2 \
    --target_noise 0.2 \
    --save_dir ./results/td3_maddpg

# With visualization
python -m multi_auv_project.train.train_td3 --render
```

## Real-Time Visualization

The project supports optional real-time visualization of the Multi-AUV environment during training and evaluation. Visualization is **disabled by default** to maximize training speed.

### Visualization Modes

| Mode | Flag | Description |
|------|------|-------------|
| **Headless** (default) | (no flag) | No visualization, fastest training |
| **3D View** | `--render` | Interactive 3D view with trails and velocity vectors |
| **2D View** | `--render --render-mode 2d` | Faster top-down 2D visualization |

### Visualization Features

- **3D scatter plot** of AUVs (blue) and targets (red/gray)
- **Velocity vectors** showing AUV movement direction
- **Trail history** showing recent positions
- **Status overlay** with step count, captures, collisions
- **Dynamic agent support** for curriculum learning (handles changing AUV/target counts)
- **Close window to disable** - training continues headless if you close the visualization

### Usage Notes

1. Visualization requires a display (not available on headless servers)
2. Training with visualization is slower due to rendering overhead
3. Use `--render-mode 2d` for faster rendering if 3D is too slow
4. Close the visualization window at any time to continue training headless

## Configuration Options

### Environment Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_auvs` | 3-7 | Number of AUV agents (curriculum) |
| `num_targets` | 2-4 | Number of targets (curriculum) |
| `dt` | 0.1 | Simulation timestep (s) |
| `max_steps` | 500 | Maximum episode length |
| `arena_size` | 100.0 | Environment boundary |
| `capture_radius` | 5.0 | Target capture distance |
| `collision_radius` | 2.0 | Collision detection radius |

### MAPPO Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lr` | 3e-4 | Learning rate |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | GAE parameter |
| `clip_eps` | 0.2 | PPO clip epsilon |
| `entropy_coef` | 0.01 | Entropy coefficient |
| `value_coef` | 0.5 | Value loss coefficient |
| `max_grad_norm` | 0.5 | Gradient clipping |
| `ppo_epochs` | 10 | PPO update epochs |
| `hidden_dim` | 256 | Network hidden size |
| `num_heads` | 4 | Attention heads |

### Curriculum Stages

The curriculum automatically advances based on episode count:

| Stage | AUVs | Targets | Sensing Radius | Obs. Noise | Episodes | Description |
|-------|------|---------|----------------|------------|----------|-------------|
| 1 | 3 | 2 | 1000.0 (full) | 0.0 | 8,000 | Basic multi-agent coordination |
| 2 | 5 | 3 | 1000.0 (full) | 0.0 | 10,000 | Increased team size |
| 3 | 7 | 4 | 50.0 (limited) | 0.0 | 12,000 | Partial observability |

**Total episodes**: 30,000 across all stages

## Reproducing Experiments

### Main Experiments

1. **Train all algorithms with curriculum learning:**

```bash
# Train MAPPO
python -m multi_auv_project.train.train_mappo --seed 42 --save_dir results/mappo_seed42

# Train MADDPG
python -m multi_auv_project.train.train_maddpg --seed 42 --save_dir results/maddpg_seed42

# Train TD3-MADDPG
python -m multi_auv_project.train.train_td3 --seed 42 --save_dir results/td3_seed42
```

2. **Run with multiple seeds (recommended 3 seeds):**

```bash
for seed in 42 123 456; do
    python -m multi_auv_project.train.train_mappo --seed $seed --save_dir results/mappo_seed$seed
done
```

### Ablation Study

Run ablation experiments to evaluate each reward component:

```bash
# Full reward (baseline)
python -m multi_auv_project.train.train_mappo --save_dir results/ablation/full

# Remove individual components
python -m multi_auv_project.train.train_mappo --ablation no_safety --save_dir results/ablation/no_safety
python -m multi_auv_project.train.train_mappo --ablation no_spacing --save_dir results/ablation/no_spacing
python -m multi_auv_project.train.train_mappo --ablation no_coverage --save_dir results/ablation/no_coverage
python -m multi_auv_project.train.train_mappo --ablation no_smooth --save_dir results/ablation/no_smooth
python -m multi_auv_project.train.train_mappo --ablation no_attention --save_dir results/ablation/no_attention
```

### Evaluation

After training, evaluate the saved models:

```python
from multi_auv_project.algorithms.mappo import MAPPO, collect_rollout
from multi_auv_project.env.auv_env import make_env
from multi_auv_project.evaluation.metrics import MetricsTracker
import torch

# Load trained model
env = make_env(num_auvs=7, num_targets=4)
mappo = MAPPO(
    obs_dim=env.observation_space('auv_0').shape[0],
    action_dim=env.action_space('auv_0').shape[0],
    global_state_dim=env.global_state_dim,
    num_agents=7
)

checkpoint = torch.load('results/mappo/best_model.pt')
mappo.load_state_dict(checkpoint)

# Evaluate
tracker = MetricsTracker()
for episode in range(100):
    obs, _ = env.reset()
    done = {agent: False for agent in env.agents}
    total_reward = 0
    
    while not all(done.values()):
        actions = {}
        for agent in env.agents:
            action, _, _ = mappo.select_action(obs[agent], agent_idx=int(agent.split('_')[1]))
            actions[agent] = action
        
        obs, rewards, terms, truncs, infos = env.step(actions)
        done = {agent: terms[agent] or truncs[agent] for agent in env.agents}
        total_reward += sum(rewards.values())
    
    tracker.log({'total_reward': total_reward})

print(f"Mean reward: {tracker.get_mean('total_reward')}")
```

## Expected Results

### Performance Metrics

| Algorithm | Success Rate | Mean Reward | Collision Rate |
|-----------|-------------|-------------|----------------|
| MAPPO (ours) | ~88% | ~165 | <4% |
| MADDPG | ~76% | ~130 | ~9% |
| TD3-MADDPG | ~81% | ~145 | ~6% |

### Ablation Results

| Configuration | Success Rate | Collision Rate | Notes |
|---------------|--------------|----------------|-------|
| Full Reward | 88% | <4% | Baseline (all components) |
| No Safety (R_safety=0) | 78% | ~14% | More collisions |
| No Spacing (R_spacing=0) | 73% | ~7% | Agent crowding |
| No Coverage (R_coverage=0) | 82% | <4% | Unbalanced pursuit |
| No Smooth (R_smooth=0) | 85% | <4% | Jerky trajectories |
| No Attention | 83% | ~5% | Standard centralized critic |

## Advanced Visualizations and Analysis

This section documents the comprehensive visualization and analysis tools available in the `evaluation/` module for examining multi-agent learning dynamics, emergent behaviors, and system performance.

### 1. Attention-Based Critic Visualizations

The attention mechanism in MAPPO's centralized critic provides interpretable insights into dynamic credit assignment and inter-agent coordination.

#### 1.1 Inter-Agent Attention Heatmaps
- **Symmetric attention matrices** showing pairwise agent importance at each timestep
- **Color-coded intensity** indicating attention weight magnitude (0.0 to 1.0)
- **Agent-level aggregation** revealing which agents contribute most to value estimation
- **Purpose**: Identify critical agents during pursuit and understand coordination patterns

#### 1.2 Temporal Attention Evolution
- **Time-series plots** of attention weights across episode duration
- **Multi-head visualization** showing different attention patterns per head
- **Stage-wise comparison** demonstrating how attention adapts during curriculum transitions
- **Purpose**: Analyze how agent importance shifts during different phases of pursuit

#### 1.3 Attention Graph Overlays
- **3D environment overlay** with directed edges representing attention flows
- **Edge thickness** proportional to attention weight magnitude
- **Dynamic updates** synchronized with environment state
- **Purpose**: Visual correlation between spatial configuration and attention distribution

#### 1.4 Attention Ablation Analysis
- **Comparison plots** between attention-based critic and standard centralized critic
- **Credit assignment accuracy** measured via gradient attribution
- **Convergence speed** comparison during multi-agent coordination tasks
- **Purpose**: Quantify the interpretability and performance benefits of attention

### 2. Coverage and Exploration Analysis

Spatial exploration metrics provide insights into the effectiveness of the coverage reward component and team-level search strategies.

#### 2.1 Spatial Visitation Heatmaps
- **2D top-down heatmaps** showing cumulative visitation frequency across arena
- **3D voxel-based heatmaps** for full 3D environment coverage analysis
- **Grid-based discretization** (configurable resolution, default 1m × 1m × 1m)
- **Purpose**: Evaluate search completeness and identify under-explored regions

#### 2.2 Exploration Density Visualization
- **Kernel density estimation (KDE)** of AUV positions over time
- **Gaussian smoothing** for continuous density surfaces
- **Multi-agent overlay** distinguishing individual vs. collective exploration
- **Purpose**: Assess spatial distribution efficiency and redundancy

#### 2.3 Entropy-Based Exploration Maps
- **Shannon entropy** computed over spatial grid cells
- **Temporal entropy evolution** showing exploration decay over episodes
- **Stage-wise comparison** revealing impact of partial observability on exploration
- **Purpose**: Quantify exploration-exploitation tradeoff and information gain

#### 2.4 Coverage Reward Correlation
- **Scatter plots** correlating coverage reward with success rate
- **Episode-level coverage metrics** (area explored, entropy, redundancy)
- **Ablation comparison** (with vs. without R_coverage)
- **Purpose**: Validate the contribution of coverage reward to overall performance

### 3. Trajectory and Motion Analysis

Kinematic analysis tools for understanding AUV behavior and target pursuit dynamics.

#### 3.1 3D Trajectory Visualization
- **Smooth trajectory curves** for all AUVs and targets over full episodes
- **Color gradients** indicating temporal progression (early: blue → late: red)
- **Capture event markers** highlighting successful interceptions
- **Collision event markers** showing safety violations
- **Purpose**: Qualitative assessment of pursuit strategies and motion smoothness

#### 3.2 Velocity Vector Fields
- **Arrow-based representation** of AUV velocity at sampled timesteps
- **Vector magnitude** indicated by arrow length and color intensity
- **Superimposed on 3D trajectories** for comprehensive motion analysis
- **Purpose**: Identify acceleration patterns, turning behaviors, and reactive maneuvers

#### 3.3 Distance-to-Target Convergence
- **Multi-line plots** showing distance evolution from each AUV to nearest target
- **Exponential decay curves** indicating successful pursuit
- **Divergence detection** for failed interceptions
- **Average convergence time** computed across episodes
- **Purpose**: Quantify pursuit efficiency and convergence characteristics

#### 3.4 Capture-Time Distribution
- **Histograms** of time-to-capture for all successful interceptions
- **Cumulative distribution functions (CDF)** for statistical comparison
- **Stage-wise and algorithm-wise comparisons**
- **Outlier detection** for exceptionally long/short captures
- **Purpose**: Benchmark temporal efficiency and identify anomalies

### 4. Curriculum Learning Diagnostics

Specialized visualizations for analyzing the three-stage curriculum progression.

#### 4.1 Stage-Wise Training Curves
- **Segmented reward curves** with vertical lines marking stage transitions
- **Episode count vs. mean reward** for each curriculum stage
- **Separate plots** for success rate, collision rate, and episode length
- **Purpose**: Visualize learning progress and adaptation across curriculum stages

#### 4.2 Performance Drop and Recovery Analysis
- **Transient response plots** showing immediate performance impact after stage transitions
- **Recovery time metrics** (episodes required to regain pre-transition performance)
- **Comparison across algorithms** (MAPPO vs. MADDPG vs. TD3-MADDPG)
- **Purpose**: Assess curriculum difficulty and algorithmic robustness to environment changes

#### 4.3 Learning Stability Comparison
- **Rolling standard deviation** of episodic rewards within each stage
- **Variance ratio** before and after curriculum transitions
- **Bootstrap confidence intervals** for mean performance estimates
- **Purpose**: Quantify training stability and sample efficiency

#### 4.4 Partial Observability Effects
- **Sensing radius visualization** overlaid on 3D environment (Stage 3 only)
- **Occlusion frequency heatmaps** showing where targets are most often unobserved
- **Performance degradation metrics** when transitioning to limited sensing
- **Communication efficiency** (if inter-agent message passing is enabled)
- **Purpose**: Isolate the impact of partial observability on cooperative search

### 5. Training and Algorithm Diagnostics

Low-level training metrics for debugging and optimization analysis.

#### 5.1 Loss Function Decomposition
- **Separate plots** for actor loss, critic loss, and entropy loss over training steps
- **Multi-seed averaging** with shaded standard error regions
- **Log-scale Y-axis** for early training dynamics
- **Purpose**: Diagnose training instabilities and convergence issues

#### 5.2 KL-Divergence Monitoring
- **PPO-specific metric** tracking policy update magnitude
- **Adaptive KL penalty visualization** (if enabled)
- **Clip ratio statistics** showing percentage of clipped updates
- **Purpose**: Ensure PPO updates remain within trust region constraints

#### 5.3 Gradient Norm Tracking
- **Time-series plots** of gradient L2-norm for actor and critic networks
- **Gradient clipping events** highlighted as scatter points
- **Gradient explosion detection** via threshold exceedance
- **Purpose**: Monitor gradient flow and identify numerical instabilities

#### 5.4 Multi-Algorithm Training Comparison
- **Side-by-side plots** of MAPPO, MADDPG, and TD3-MADDPG training curves
- **Sample efficiency comparison** (reward vs. environment steps)
- **Computational efficiency** (wall-clock time per episode)
- **Final performance distribution** via box plots
- **Purpose**: Benchmark algorithm performance and identify best practices

### 6. Emergent Cooperative Behavior Analysis

Advanced tools for detecting and quantifying emergent multi-agent coordination strategies.

#### 6.1 Cooperative Formation Detection
- **Geometric pattern recognition** (line, wedge, circle, surround formations)
- **Formation stability metrics** (duration, coherence, symmetry)
- **Automatic classification** using unsupervised clustering (DBSCAN, K-means)
- **Purpose**: Identify learned coordination strategies without manual labeling

#### 6.2 Encirclement and Pincer Behaviors
- **Angular coverage computation** around targets
- **Pincer angle detection** (agents approaching from opposite directions)
- **Encirclement completion events** (full 360° coverage within threshold distance)
- **Frequency statistics** across episodes and curriculum stages
- **Purpose**: Quantify sophisticated multi-agent pursuit tactics

#### 6.3 Dynamic Role Assignment
- **Role inference** based on behavior patterns (pursuer, blocker, explorer)
- **Role transition frequency** and duration statistics
- **Spatial role distribution** (e.g., explorers on perimeter, pursuers near targets)
- **Emergent specialization** metrics across agents
- **Purpose**: Detect implicit task decomposition without explicit role assignment

#### 6.4 Behavior Frequency Statistics
- **Histogram plots** of detected behaviors across all episodes
- **Stage-wise behavior evolution** (simple → complex behaviors with curriculum)
- **Algorithm comparison** (which algorithms exhibit more sophisticated cooperation)
- **Correlation with success rate** (do advanced behaviors improve performance?)
- **Purpose**: Provide quantitative evidence of emergent intelligence

### 7. Statistical Performance Visualization

Rigorous statistical analysis for publication-quality performance reporting.

#### 7.1 Multi-Seed Aggregation
- **Mean ± standard deviation plots** over 3+ random seeds
- **Shaded error regions** for visual uncertainty quantification
- **Individual seed trajectories** overlaid as thin lines
- **Purpose**: Demonstrate reproducibility and statistical reliability

#### 7.2 Success-Rate Confidence Intervals
- **Binomial proportion confidence intervals** (Wilson score or Clopper-Pearson)
- **95% confidence bands** around success rate curves
- **Hypothesis testing** for pairwise algorithm comparisons (Chi-square, Fisher's exact)
- **Purpose**: Enable statistically sound performance claims

#### 7.3 Collision-Rate Distributions
- **Violin plots** showing full collision rate distribution across episodes
- **Median, quartiles, and outliers** clearly marked
- **Algorithm and ablation comparisons** side-by-side
- **Purpose**: Assess safety characteristics with complete distributional information

#### 7.4 Effect-Size Comparison
- **Cohen's d** for pairwise algorithm performance differences
- **Effect-size magnitude interpretation** (small, medium, large)
- **Forest plots** summarizing effect sizes across multiple metrics
- **Purpose**: Quantify practical significance beyond statistical significance

### 8. Video-Based Visualization and Rendering

Automated video generation for qualitative evaluation and presentation.

#### 8.1 Rollout Recording
- **Automatic video capture** during evaluation episodes
- **Configurable frame rate** (default 30 FPS) and resolution (720p, 1080p)
- **MP4 output format** with H.264 encoding for compatibility
- **Batch processing** for multiple episodes
- **Purpose**: Generate shareable visual evidence of learned behaviors

#### 8.2 Side-by-Side Algorithm Comparison
- **Synchronized multi-panel videos** showing MAPPO, MADDPG, TD3-MADDPG simultaneously
- **Identical initial conditions** for fair comparison
- **Aligned timestamps** and episode metrics overlay
- **Purpose**: Direct visual comparison of algorithm performance

#### 8.3 Information Overlay
- **Real-time reward components** displayed as time-series graphs
- **Attention heatmap overlay** (semi-transparent) on environment view
- **Capture radius visualization** as transparent spheres around targets
- **Text annotations** for key events (capture, collision, stage transition)
- **Purpose**: Integrate quantitative data with qualitative visualization

#### 8.4 Qualitative Evaluation Guidelines
- **Suggested evaluation criteria**: smoothness, coordination, efficiency, safety
- **Manual annotation tools** for labeling emergent behaviors
- **Video montage generation** for thesis/paper supplementary material
- **Purpose**: Facilitate human-in-the-loop qualitative assessment

---

### Visualization Output Formats

All visualization modules in `evaluation/plots.py` and `evaluation/visualizer.py` support multiple output formats:

- **Static images**: PNG (default), PDF (vector graphics for publications), SVG
- **Interactive plots**: HTML with Plotly for web-based exploration
- **Video formats**: MP4 (H.264), AVI, GIF (for animations)
- **Data exports**: CSV, JSON for further analysis in external tools

### Usage Example

```python
from multi_auv_project.evaluation.plots import (
    plot_attention_heatmap,
    plot_coverage_heatmap_3d,
    plot_trajectory_3d,
    plot_curriculum_diagnostics,
    plot_emergent_behaviors,
    generate_comparison_video
)

# Generate all visualizations for a trained model
plot_attention_heatmap(attention_weights, save_path='results/attention.png')
plot_coverage_heatmap_3d(auv_positions, save_path='results/coverage.png')
plot_trajectory_3d(auv_traj, target_traj, save_path='results/trajectories.png')
plot_curriculum_diagnostics(training_metrics, save_path='results/curriculum.png')
plot_emergent_behaviors(behavior_data, save_path='results/behaviors.png')
generate_comparison_video(
    models=['mappo', 'maddpg', 'td3'],
    output_path='results/comparison.mp4'
)
```

### Performance Considerations

- **3D visualizations** may require GPU acceleration for real-time rendering
- **High-resolution heatmaps** (>100×100×100 voxels) can consume significant memory
- **Video generation** is computationally intensive; use lower frame rates for faster processing
- **Batch processing** is recommended for generating figures across multiple seeds/configurations

---

## Visualization

Generate thesis-grade plots:

```python
from multi_auv_project.evaluation.plots import (
    plot_training_curves,
    plot_comparison,
    plot_trajectories_3d,
    plot_ablation_study
)

# Load metrics and generate plots
plot_training_curves(metrics_data, 'results/training_curves.png')
plot_comparison(algorithm_data, 'total_reward', 'results/reward_comparison.png')
plot_trajectories_3d(auv_trajectories, target_trajectories, 'results/trajectories.png')
```

## Citation

If you use this code in your research, please cite:

```bibtex
@thesis{multi_auv_marl,
  title={Multi-AUVs Autonomous Collaborative Search Based on Multi-Agent Deep Reinforcement Learning},
  author={Mohammad Imran Khan},
  school={Southwest Jiaotong University},
  year={2025}
}
```

## License

MIT License

## Acknowledgments

- PettingZoo multi-agent RL framework
- PyTorch deep learning library
- OpenAI Spinning Up for MAPPO reference