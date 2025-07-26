# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to collect initial poses from environments after a timeout period."""

"""Launch Isaac Sim Simulator first."""

import argparse
import json
import numpy as np
from tqdm import tqdm
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Collect initial poses from environments after timeout.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during pose collection.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--timeout_seconds", type=float, default=5.0, help="Timeout in seconds before collecting poses.")
parser.add_argument("--total_poses", type=int, default=10000, help="Total number of poses to collect across all environments.")
parser.add_argument("--output_file", type=str, default="collected_poses.json", help="Output file to save collected poses.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main():
    """Collect initial poses from environments after timeout."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    
    # Modify environment configuration for pose collection
    env_cfg.episode_length_s = args_cli.timeout_seconds
    # Disable standing_recovered termination to prevent early episode termination
    if hasattr(env_cfg, 'terminations') and hasattr(env_cfg.terminations, 'standing_recovered'):
        env_cfg.terminations.standing_recovered = None

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": "videos/pose_collection",
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during pose collection.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # --- Setup ---
    N = getattr(env.unwrapped, "num_envs", env.num_envs if hasattr(env, "num_envs") else 1)
    device = env.unwrapped.device
    
    print(f"[INFO] Collecting {args_cli.total_poses} total poses across {N} environments")
    print(f"[INFO] Episode length: {args_cli.timeout_seconds}s")
    print(f"[INFO] Number of environments: {N}")

    # Storage for collected poses
    collected_poses = {f"env_{i}": [] for i in range(N)}
    total_poses_collected = 0  # Total counter across all environments
    
    # Time tracking for each environment
    env_start_times = torch.zeros(N, device=device)  # Start time for each environment
    env_pose_collected = torch.zeros(N, dtype=torch.bool, device=device)  # Track if pose already collected
    dt = env.unwrapped.sim.get_physics_dt()  # Time step duration
    
    # Reset environment to get initial state
    obs, _ = env.reset()
    
    # Initialize start times for all environments
    env_start_times.fill_(0.0)
    env_pose_collected.fill_(False)
    
    # Main collection loop
    pbar = tqdm(total=args_cli.total_poses, desc="Collecting poses", unit="pose")
    
    while simulation_app.is_running() and total_poses_collected < args_cli.total_poses:
        # Random actions to let the robot move naturally
        actions = torch.randn(N, env.action_space.shape[1], device=device) * 0.1
        obs, _, terminated, truncated, infos = env.step(actions)
        
        # Update time for all environments
        env_start_times += dt*4
        
        # Check for environments that should have their pose collected (1 second before timeout)
        pose_collection_time = args_cli.timeout_seconds - 1.0
        should_collect_mask = (env_start_times >= pose_collection_time) & (~env_pose_collected)
        
        # robot = env.unwrapped.scene["robot"]          # Articulation
        # pos = robot.data.root_pos_w[0]                # tensor([x, y, z]) of the single instance
        # print(f"{env_start_times}")

        # Collect poses for environments that reached the collection time
        if should_collect_mask.any():
            collect_envs = torch.nonzero(should_collect_mask, as_tuple=False).flatten().tolist()
            
            for env_idx in collect_envs:
                if total_poses_collected < args_cli.total_poses:
                    # Get robot state/pose from the environment
                    if hasattr(env.unwrapped, 'scene') and hasattr(env.unwrapped.scene, 'articulations'):
                        # Get the first articulation (assuming it's the robot)
                        articulations = env.unwrapped.scene.articulations
                        if len(articulations) > 0:
                            robot_articulation = articulations["robot"]
                            
                            # Get root pose (position + orientation) from data
                            root_pos_w = robot_articulation.data.root_pos_w[env_idx].cpu().numpy()
                            root_quat_w = robot_articulation.data.root_quat_w[env_idx].cpu().numpy()
                            
                            # Get joint states (positions and velocities) from data
                            joint_positions = robot_articulation.data.joint_pos[env_idx].cpu().numpy()
                            joint_velocities = robot_articulation.data.joint_vel[env_idx].cpu().numpy()
                            
                            pose_data = {
                                "position": root_pos_w.tolist(),
                                "orientation": root_quat_w.tolist(),
                                "joint_positions": joint_positions.tolist(),
                                "joint_velocities": joint_velocities.tolist(),
                                "episode_length": args_cli.timeout_seconds,
                                "collection_time": pose_collection_time,
                                "timestamp": time.time()
                            }
                            collected_poses[f"env_{env_idx}"].append(pose_data)
                            total_poses_collected += 1
                            env_pose_collected[env_idx] = True  # Mark as collected
                            # print(root_pos_w)
                            if total_poses_collected % 1000 == 0:  # Print every 100 poses
                                print(f"[INFO] Collected {total_poses_collected}/{args_cli.total_poses} poses")
        
        # Check for episode termination (either terminated or truncated)
        done_mask = terminated | truncated
        
        # Reset environments that have finished their episodes
        if done_mask.any():
            finished_envs = torch.nonzero(done_mask, as_tuple=False).flatten().tolist()
            
            for env_idx in finished_envs:
                # Reset time tracking for this environment
                env_start_times[env_idx] = 0.0
                env_pose_collected[env_idx] = False
        
        # Update progress bar
        pbar.update(total_poses_collected - pbar.n)
    
    pbar.close()
    
    # Save collected poses to file
    output_path = os.path.abspath(args_cli.output_file)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Add metadata
    output_data = {
        "metadata": {
            "task": args_cli.task,
            "num_envs": N,
            "episode_length_seconds": args_cli.timeout_seconds,
            "pose_collection_time": args_cli.timeout_seconds - 1.0,
            "total_poses_collected": total_poses_collected,
            "target_total_poses": args_cli.total_poses,
            "data_includes": ["position", "orientation", "joint_positions", "joint_velocities"],
            "collection_timestamp": time.time()
        },
        "poses": collected_poses
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n[RESULTS] Pose and joint state collection completed")
    print(f"  • Total poses collected: {total_poses_collected}")
    print(f"  • Target poses: {args_cli.total_poses}")
    print(f"  • Collection time: {args_cli.timeout_seconds - 1.0}s (1 second before timeout)")
    print(f"  • Poses per environment: {[len(collected_poses[f'env_{i}']) for i in range(N)]}")
    print(f"  • Data includes: position, orientation, joint positions, joint velocities")
    print(f"  • Output saved to: {output_path}")
    
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
