"""
File: train_td3.py
Description: Training script for TD3-MADDPG baseline.

Usage:
    python -m multi_auv_project.train.train_td3 --device cuda
    python -m multi_auv_project.train.train_td3 --render
"""

import argparse
import os
import time
import numpy as np
import torch
from typing import Dict, Any

from ..env.auv_env import make_env, MultiAUVEnv
from ..algorithms.td3_maddpg import TD3MADDPG
from ..utils.config import TD3MADDPGConfig, CurriculumConfig, save_config
from ..evaluation.metrics import MetricsTracker


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train TD3-MADDPG on Multi-AUV environment")
    
    # Training
    parser.add_argument("--total_steps", type=int, default=2000000, help="Total training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    
    # TD3-MADDPG hyperparameters
    parser.add_argument("--lr_actor", type=float, default=1e-4, help="Actor learning rate")
    parser.add_argument("--lr_critic", type=float, default=1e-3, help="Critic learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--tau", type=float, default=0.005, help="Soft update coefficient")
    parser.add_argument("--buffer_size", type=int, default=1000000, help="Replay buffer size")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--policy_delay", type=int, default=2, help="Policy update delay")
    parser.add_argument("--target_noise", type=float, default=0.2, help="Target policy noise")
    parser.add_argument("--noise_clip", type=float, default=0.5, help="Target noise clip")
    parser.add_argument("--noise_std", type=float, default=0.1, help="Exploration noise std")
    parser.add_argument("--learning_starts", type=int, default=10000, help="Steps before learning")
    
    # Environment
    parser.add_argument("--max_steps", type=int, default=500, help="Max episode steps")
    parser.add_argument("--arena_size", type=float, default=100.0, help="Arena size")
    
    # Logging and saving
    parser.add_argument("--save_dir", type=str, default="./results/td3_maddpg", help="Save directory")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval (steps)")
    parser.add_argument("--save_interval", type=int, default=10000, help="Save interval (steps)")
    
    # Visualization
    parser.add_argument("--render", action="store_true", help="Enable visualization")
    parser.add_argument("--render-mode", type=str, default="human", choices=["human", "2d"])
    
    return parser.parse_args()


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
    
    # Create environment
    render_mode = args.render_mode if args.render else None
    env = make_env(
        num_auvs=current_stage.num_auvs,
        num_targets=current_stage.num_targets,
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        render_mode=render_mode,
        seed=args.seed,
    )
    
    # Create TD3-MADDPG config
    td3_config = TD3MADDPGConfig(
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        gamma=args.gamma,
        tau=args.tau,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        policy_delay=args.policy_delay,
        target_noise=args.target_noise,
        noise_clip=args.noise_clip,
        noise_std=args.noise_std,
        learning_starts=args.learning_starts,
    )
    
    # Create TD3-MADDPG agent
    obs_dim = env.observation_space('auv_0').shape[0]
    action_dim = env.action_space('auv_0').shape[0]
    
    td3 = TD3MADDPG(
        obs_dim=obs_dim,
        action_dim=action_dim,
        global_state_dim=env.global_state_dim,
        num_agents=current_stage.num_auvs,
        config=td3_config,
        device=device,
    )
    
    # Save config
    save_config(td3_config, os.path.join(args.save_dir, "td3_config.json"))
    
    # Metrics tracker
    metrics = MetricsTracker()
    
    # Training loop
    total_steps = 0
    episode = 0
    episode_reward = 0.0
    episode_captures = 0
    episode_collisions = 0
    best_reward = float('-inf')
    
    obs_dict, _ = env.reset()
    observations = np.array([obs_dict[agent] for agent in env.agents])
    global_state = env.get_global_state()
    
    print(f"Starting TD3-MADDPG training on {device}")
    print(f"Curriculum stage: {current_stage.description}")
    
    start_time = time.time()
    
    while total_steps < args.total_steps:
        # Check curriculum stage transition
        stage_episode_threshold = sum(s.num_episodes for s in curriculum.stages[:current_stage.stage_id])
        if episode >= stage_episode_threshold and current_stage.stage_id < len(curriculum.stages):
            new_stage = curriculum.stages[current_stage.stage_id]
            print(f"\n=== Advancing to Stage {new_stage.stage_id}: {new_stage.description} ===")
            current_stage = new_stage
            
            # Recreate environment
            env.close()
            env = make_env(
                num_auvs=current_stage.num_auvs,
                num_targets=current_stage.num_targets,
                arena_size=args.arena_size,
                max_steps=args.max_steps,
                render_mode=render_mode,
                seed=args.seed,
            )
            
            # Recreate TD3 if agent count changed
            new_obs_dim = env.observation_space('auv_0').shape[0]
            if current_stage.num_auvs != td3.num_agents:
                td3 = TD3MADDPG(
                    obs_dim=new_obs_dim,
                    action_dim=action_dim,
                    global_state_dim=env.global_state_dim,
                    num_agents=current_stage.num_auvs,
                    config=td3_config,
                    device=device,
                )
            
            obs_dict, _ = env.reset()
            observations = np.array([obs_dict[agent] for agent in env.agents])
            global_state = env.get_global_state()
        
        # Select actions
        explore = total_steps < args.learning_starts or np.random.random() < 0.1
        actions = td3.select_actions(observations, explore=explore)
        
        # Convert to dict
        actions_dict = {agent: actions[i] for i, agent in enumerate(env.agents)}
        
        # Step environment
        next_obs_dict, rewards_dict, terms, truncs, infos = env.step(actions_dict)
        
        next_observations = np.array([next_obs_dict[agent] for agent in env.agents])
        rewards = np.array([rewards_dict[agent] for agent in env.agents])
        dones = np.array([terms[agent] or truncs[agent] for agent in env.agents], dtype=np.float32)
        next_global_state = env.get_global_state()
        
        # Store transition
        td3.store_transition(
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            dones=dones,
            global_state=global_state,
            next_global_state=next_global_state,
        )
        
        episode_reward += rewards.sum()
        
        # Update
        if total_steps >= args.learning_starts:
            update_info = td3.update()
        else:
            update_info = {}
        
        total_steps += 1
        
        # Episode end
        if all(terms.values()) or all(truncs.values()):
            agent_info = infos.get(env.agents[0], {})
            episode_captures = agent_info.get('captures', 0)
            episode_collisions = agent_info.get('num_collisions', 0)
            
            metrics.log({
                'episode': episode,
                'total_steps': total_steps,
                'stage': current_stage.stage_id,
                'episode_reward': episode_reward,
                'captures': episode_captures,
                'collisions': episode_collisions,
                **update_info,
            })
            
            if episode_reward > best_reward:
                best_reward = episode_reward
                td3.save(os.path.join(args.save_dir, "best_model.pt"))
            
            episode += 1
            episode_reward = 0.0
            
            obs_dict, _ = env.reset()
            observations = np.array([obs_dict[agent] for agent in env.agents])
            global_state = env.get_global_state()
        else:
            observations = next_observations
            global_state = next_global_state
        
        # Logging
        if total_steps % args.log_interval == 0:
            elapsed = time.time() - start_time
            fps = total_steps / elapsed
            print(f"Step {total_steps}/{args.total_steps} | "
                  f"Episode {episode} | "
                  f"Stage {current_stage.stage_id} | "
                  f"FPS: {fps:.0f}")
        
        # Save checkpoint
        if total_steps % args.save_interval == 0:
            td3.save(os.path.join(args.save_dir, f"checkpoint_{total_steps}.pt"))
            metrics.save(os.path.join(args.save_dir, "metrics.json"))
    
    # Final save
    td3.save(os.path.join(args.save_dir, "final_model.pt"))
    metrics.save(os.path.join(args.save_dir, "metrics.json"))
    
    env.close()
    print(f"\nTraining complete! Best reward: {best_reward:.2f}")


def main():
    """Entry point."""
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()