"""
File: train_mappo.py
Description: Training script for MAPPO with curriculum learning.

Usage:
    python -m multi_auv_project.train.train_mappo --device cuda
    python -m multi_auv_project.train.train_mappo --render --render-mode 2d
    python -m multi_auv_project.train.train_mappo --ablation no_attention
"""

import argparse
import os
import time
import numpy as np
import torch
from typing import Dict, Any, Optional

from ..env.auv_env import make_env, MultiAUVEnv
from ..algorithms.mappo import MAPPO, collect_rollout
from ..utils.config import (
    MAPPOConfig,
    CurriculumConfig,
    TrainingConfig,
    save_config,
)
from ..evaluation.metrics import MetricsTracker


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train MAPPO on Multi-AUV environment")
    
    # Training
    parser.add_argument("--total_steps", type=int, default=3000000, help="Total training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    
    # MAPPO hyperparameters
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip_eps", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--value_coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm")
    parser.add_argument("--ppo_epochs", type=int, default=10, help="PPO update epochs")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--num_heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--rollout_length", type=int, default=2048, help="Rollout length")
    
    # Environment
    parser.add_argument("--max_steps", type=int, default=500, help="Max episode steps")
    parser.add_argument("--arena_size", type=float, default=100.0, help="Arena size")
    
    # Logging and saving
    parser.add_argument("--save_dir", type=str, default="./results/mappo", help="Save directory")
    parser.add_argument("--log_interval", type=int, default=10, help="Logging interval (episodes)")
    parser.add_argument("--save_interval", type=int, default=100, help="Save interval (episodes)")
    parser.add_argument("--eval_interval", type=int, default=50, help="Evaluation interval")
    parser.add_argument("--eval_episodes", type=int, default=10, help="Evaluation episodes")
    
    # Visualization
    parser.add_argument("--render", action="store_true", help="Enable visualization")
    parser.add_argument("--render-mode", type=str, default="human", choices=["human", "2d"])
    
    # Ablation
    parser.add_argument("--ablation", type=str, default=None,
                       choices=["no_safety", "no_spacing", "no_coverage", "no_smooth", "no_attention"],
                       help="Ablation mode")
    
    return parser.parse_args()


def create_env(args: argparse.Namespace, curriculum_stage: Dict[str, Any]) -> MultiAUVEnv:
    """Create environment with curriculum parameters."""
    render_mode = args.render_mode if args.render else None
    
    env = make_env(
        num_auvs=curriculum_stage['num_auvs'],
        num_targets=curriculum_stage['num_targets'],
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        render_mode=render_mode,
        ablation=args.ablation if args.ablation not in ['no_attention'] else None,
        seed=args.seed,
    )
    
    # Update sensing radius for curriculum
    env.sensing_radius = curriculum_stage['sensing_radius']
    env.obs_noise = curriculum_stage['obs_noise']
    
    return env


def train(args: argparse.Namespace):
    """Main training loop."""
    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Curriculum configuration
    curriculum = CurriculumConfig()
    current_stage = curriculum.stages[0]
    
    # Create initial environment
    env = create_env(args, {
        'num_auvs': current_stage.num_auvs,
        'num_targets': current_stage.num_targets,
        'sensing_radius': current_stage.sensing_radius,
        'obs_noise': current_stage.obs_noise,
    })
    
    # Create MAPPO config
    mappo_config = MAPPOConfig(
        lr_actor=args.lr,
        lr_critic=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        max_grad_norm=args.max_grad_norm,
        ppo_epochs=args.ppo_epochs,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        rollout_length=args.rollout_length,
        use_attention=args.ablation != 'no_attention',
    )
    
    # Create MAPPO agent
    obs_dim = env.observation_space('auv_0').shape[0]
    action_dim = env.action_space('auv_0').shape[0]
    
    mappo = MAPPO(
        obs_dim=obs_dim,
        action_dim=action_dim,
        global_state_dim=env.global_state_dim,
        num_agents=current_stage.num_auvs,
        config=mappo_config,
        device=device,
    )
    
    # Save config
    save_config(mappo_config, os.path.join(args.save_dir, "mappo_config.json"))
    save_config(curriculum, os.path.join(args.save_dir, "curriculum_config.json"))
    
    # Metrics tracker
    metrics = MetricsTracker()
    
    # Training loop
    total_steps = 0
    episode = 0
    best_reward = float('-inf')
    
    print(f"Starting MAPPO training on {device}")
    print(f"Curriculum: {curriculum.total_episodes} total episodes across {len(curriculum.stages)} stages")
    print(f"Current stage: {current_stage.description}")
    
    start_time = time.time()
    
    while episode < curriculum.total_episodes:
        # Check curriculum stage transition
        new_stage = curriculum.get_stage(episode)
        if new_stage.stage_id != current_stage.stage_id:
            print(f"\n=== Advancing to Stage {new_stage.stage_id}: {new_stage.description} ===")
            current_stage = new_stage
            
            # Recreate environment with new parameters
            env.close()
            env = create_env(args, {
                'num_auvs': current_stage.num_auvs,
                'num_targets': current_stage.num_targets,
                'sensing_radius': current_stage.sensing_radius,
                'obs_noise': current_stage.obs_noise,
            })
            
            # Recreate MAPPO with new dimensions if needed
            new_obs_dim = env.observation_space('auv_0').shape[0]
            if new_obs_dim != mappo.obs_dim or current_stage.num_agents != mappo.num_agents:
                # Save old weights
                old_actor_state = mappo.actor.state_dict()
                
                mappo = MAPPO(
                    obs_dim=new_obs_dim,
                    action_dim=action_dim,
                    global_state_dim=env.global_state_dim,
                    num_agents=current_stage.num_auvs,
                    config=mappo_config,
                    device=device,
                )
                
                # Try to load compatible weights
                try:
                    mappo.actor.load_state_dict(old_actor_state, strict=False)
                except:
                    print("Could not transfer actor weights, starting fresh")
        
        # Collect rollout
        rollout_info = collect_rollout(
            env=env,
            mappo=mappo,
            rollout_length=args.rollout_length,
            deterministic=False,
        )
        
        total_steps += args.rollout_length
        episode += max(1, rollout_info['episode_count'])
        
        # Update
        update_info = mappo.update()
        
        # Log metrics
        metrics.log({
            'episode': episode,
            'total_steps': total_steps,
            'stage': current_stage.stage_id,
            'mean_reward': rollout_info['mean_reward'],
            'total_captures': rollout_info['total_captures'],
            'total_collisions': rollout_info['total_collisions'],
            **update_info,
        })
        
        # Logging
        if episode % args.log_interval == 0:
            elapsed = time.time() - start_time
            fps = total_steps / elapsed
            
            print(f"Episode {episode}/{curriculum.total_episodes} | "
                  f"Stage {current_stage.stage_id} | "
                  f"Steps: {total_steps} | "
                  f"Reward: {rollout_info['mean_reward']:.2f} | "
                  f"Captures: {rollout_info['total_captures']} | "
                  f"Collisions: {rollout_info['total_collisions']} | "
                  f"FPS: {fps:.0f}")
        
        # Save checkpoint
        if episode % args.save_interval == 0:
            mappo.save(os.path.join(args.save_dir, f"checkpoint_{episode}.pt"))
            metrics.save(os.path.join(args.save_dir, "metrics.json"))
        
        # Save best model
        if rollout_info['mean_reward'] > best_reward:
            best_reward = rollout_info['mean_reward']
            mappo.save(os.path.join(args.save_dir, "best_model.pt"))
    
    # Final save
    mappo.save(os.path.join(args.save_dir, "final_model.pt"))
    metrics.save(os.path.join(args.save_dir, "metrics.json"))
    
    env.close()
    print(f"\nTraining complete! Best reward: {best_reward:.2f}")
    print(f"Models saved to {args.save_dir}")


def main():
    """Entry point."""
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()