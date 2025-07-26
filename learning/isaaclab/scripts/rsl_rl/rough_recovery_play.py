# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
from tqdm import tqdm
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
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

from rsl_rl.runners import OnPolicyRunner, OnPolicyRunnerConv2d

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.policy.class_name == "ActorCriticConv2d":
        ppo_runner = OnPolicyRunnerConv2d(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    
    # if agent_cfg.policy.class_name == "ActorCriticConv2d":
    export_policy_as_jit(
        ppo_runner.alg.actor_critic, ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.pt"
    )
    export_policy_as_onnx(
        ppo_runner.alg.actor_critic, normalizer=ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.onnx"
    )
        # --- Metrics setup ---
    dt = env.unwrapped.step_dt
    N  = getattr(env.unwrapped, "num_envs", env.num_envs if hasattr(env, "num_envs") else 1)
    device = env.unwrapped.device

    # per-env step counters (episode length in steps)
    ep_steps = torch.zeros(N, dtype=torch.long, device=device)
    
    # Store terrain type for each environment at the start of each episode
    env_terrain_types = [None] * N  # type: list[str | None]

    # global counters / accumulators
    target_episodes = 100000
    total_episodes  = 0
    success_count   = 0
    timeout_count   = 0
    success_times_s = []  # per successful episode, time-to-recovery (seconds)
    
    # --- Terrain-specific tracking ---
    # Terrain grid: 24 cols x 12 rows (a=24, b=12)
    # 6 terrain types: 4 columns each
    # Difficulty increases from top to bottom (rows 0-11)
    # Types: stairs_up, stairs_down, discrete_up, discrete_down, slope_up, slope_down
    terrain_types = [
        "stairs_up",      # columns 0-3   (pyramid_stairs) - platform 3x3 + border 1
        "stairs_down",    # columns 4-7   (pyramid_stairs_inv) - platform 3x3 + border 1
        "discrete_up",    # columns 8-11  (boxes) - full irregular
        "discrete_down",  # columns 12-15 (random_rough) - full irregular
        "slope_up",       # columns 16-19 (hf_pyramid_slope) - platform 2x2 + border 0.25
        "slope_down"      # columns 20-23 (hf_pyramid_slope_inv) - platform 2x2 + border 0.25
    ]
    
    # Terrain characteristics for flat area analysis
    terrain_characteristics = {
        "stairs_up": {"has_flat": True, "platform_size": 3.0, "border_size": 1.0, "description": "Stairs with 3x3 platform + 1m border"},
        "stairs_down": {"has_flat": True, "platform_size": 3.0, "border_size": 1.0, "description": "Inverted stairs with 3x3 platform + 1m border"},
        "discrete_up": {"has_flat": False, "platform_size": 0.0, "border_size": 0.0, "description": "Full irregular discrete terrain"},
        "discrete_down": {"has_flat": False, "platform_size": 0.0, "border_size": 0.0, "description": "Full irregular random rough terrain"},
        "slope_up": {"has_flat": True, "platform_size": 2.0, "border_size": 0.25, "description": "Slope with 2x2 platform + 0.25m border"},
        "slope_down": {"has_flat": True, "platform_size": 2.0, "border_size": 0.25, "description": "Inverted slope with 2x2 platform + 0.25m border"}
    }
    
    # Track success/failure per terrain type
    terrain_stats = {terrain_type: {"success": 0, "total": 0, "times": [], "flat_success": 0, "flat_total": 0, "slope_first_env_success": 0, "slope_first_env_total": 0} for terrain_type in terrain_types}
    terrain_stats["unknown"] = {"success": 0, "total": 0, "times": [], "flat_success": 0, "flat_total": 0, "slope_first_env_success": 0, "slope_first_env_total": 0}  # For unmapped environments
    
    def get_terrain_type(env_id):
        """Get terrain type for a given environment ID based on robot's current position."""
        try:
            # Get the robot's current position
            robot_pos = env.unwrapped.scene["robot"].data.root_pos_w[env_id]
            
            row = 6+int(robot_pos[0] // 8.0)
            col = 12+int(robot_pos[1] // 8.0)
            
            terrain_type_idx = min(col // 4, len(terrain_types) - 1)
            return terrain_types[terrain_type_idx]
        except (AttributeError, IndexError, TypeError):
            pass
        return "unknown"
    
    def is_in_flat_area(env_id, terrain_type):
        """Check if robot is in the flat area of the terrain (platform + border)."""
        try:
            # Get the robot's current position
            robot_pos = env.unwrapped.scene["robot"].data.root_pos_w[env_id]
            
            # Get terrain characteristics
            if terrain_type not in terrain_characteristics:
                return False
                
            char = terrain_characteristics[terrain_type]
            if not char["has_flat"]:
                return False  # Discrete terrains have no flat areas
            
            # Calculate position within the 8x8 terrain cell
            # Position relative to terrain cell center
            cell_x = robot_pos[0] % 8.0 - 4.0  # -4 to +4
            cell_y = robot_pos[1] % 8.0 - 4.0  # -4 to +4
            #print(robot_pos, cell_x, cell_y)
            # Check if within flat area (platform + border)
            platform_half = char["platform_size"] / 2.0
            border = 4-char["border_size"]
            
            return ((abs(cell_x) >= border) or (abs(cell_x) <= platform_half)) and ((abs(cell_y) >= border) or (abs(cell_y) <= platform_half))
            
        except (AttributeError, IndexError, TypeError):
            pass
        return False
    
    def is_slope_first_env(env_id, terrain_type):
        """Check if this is the first environment of a slope terrain (which is flat)."""
        if terrain_type not in ["slope_up", "slope_down"]:
            return False
        
        try:
            # Get the robot's current position
            robot_pos = env.unwrapped.scene["robot"].data.root_pos_w[env_id]
            
            # Calculate grid position
            row = 6 + int(robot_pos[0] // 8.0)
            col = 12 + int(robot_pos[1] // 8.0)
            
            # For slope_up (columns 16-19), first env is column 16
            # For slope_down (columns 20-23), first env is column 20
            if terrain_type == "slope_up":
                return col == 16
            elif terrain_type == "slope_down":
                return col == 20
                
        except (AttributeError, IndexError, TypeError):
            pass
        return False

    # TerminationManager helpers
    term_mgr = env.unwrapped.termination_manager
    def term(name: str) -> torch.Tensor:
        # returns a bool tensor [N] on the same device
        t = term_mgr.get_term(name)
        # Some managers return Python bools for single-env; normalize shape/device
        if isinstance(t, bool):
            t = torch.tensor([t], dtype=torch.bool, device=device).repeat(N)
        else:
            t = t.to(device=device, dtype=torch.bool)
        return t

    # --- Reset & initial obs ---
    obs, extras = env.get_observations()
    if "sensor" in extras.get("observations", {}):
        image_obs = extras["observations"]["sensor"].permute(0, 3, 1, 2).flatten(start_dim=1)
        obs = torch.cat([obs, image_obs], dim=1)
    
    # Store terrain types for all environments at the start
    for i in range(N):
        env_terrain_types[i] = get_terrain_type(i)

    timestep = 0
    pbar = tqdm(total=target_episodes, desc="Episodes", unit="ep")
    while simulation_app.is_running() and total_episodes < target_episodes:
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, infos = env.step(actions)

            # Merge image observations if present
            if "sensor" in infos.get("observations", {}):
                image_obs = infos["observations"]["sensor"].permute(0, 3, 1, 2).flatten(start_dim=1)
                obs = torch.cat([obs, image_obs], dim=1)

        # steps tick for all active envs
        ep_steps += 1

        # --- Use ONLY your two terms from the TerminationManager ---
        m_success = term("standing_recovered")  # success
        m_tout    = term("time_out")            # timeout (failure)

        ended = m_success | m_tout
        if ended.any():
            inc = int(ended.sum().item())
            ended_ids = torch.nonzero(ended, as_tuple=False).flatten().tolist()
            for i in ended_ids:
                ep_time_s = float(ep_steps[i].item() * dt)
                
                # Use stored terrain type for this environment (from start of episode)
                terrain_type = env_terrain_types[i] if env_terrain_types[i] is not None else "unknown"
                
                # Update terrain-specific stats
                if terrain_type in terrain_stats:
                    terrain_stats[terrain_type]["total"] += 1
                    if bool(m_success[i]):
                        terrain_stats[terrain_type]["success"] += 1
                        terrain_stats[terrain_type]["times"].append(ep_time_s)
                    
                    # Check if robot is in flat area for flat area statistics
                    is_flat = is_in_flat_area(i, terrain_type)
                    # print(terrain_type, is_flat)
                    if is_flat:
                        terrain_stats[terrain_type]["flat_total"] += 1
                        if bool(m_success[i]):
                            terrain_stats[terrain_type]["flat_success"] += 1
                    
                    # Check if this is the first env of slope (which is flat)
                    if is_slope_first_env(i, terrain_type):
                        terrain_stats[terrain_type]["slope_first_env_total"] += 1
                        if bool(m_success[i]):
                            terrain_stats[terrain_type]["slope_first_env_success"] += 1

                if bool(m_success[i]):
                    success_count += 1
                    success_times_s.append(ep_time_s)
                elif bool(m_tout[i]):
                    timeout_count += 1

                total_episodes += 1
                ep_steps[i] = 0  # reset counter for that env
                
                # Update terrain type for reset environments
                env_terrain_types[i] = get_terrain_type(i)
                
            remaining = pbar.total - pbar.n
            pbar.update(min(inc, remaining))
            if total_episodes >= target_episodes:
                break

        # Optional: stop after a single recorded clip
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        # Real-time pacing
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # --- Final metrics ---
    success_rate   = (success_count / total_episodes) if total_episodes else 0.0
    avg_time_s     = (sum(success_times_s) / len(success_times_s)) if success_times_s else float("nan")

    print("\n[RESULTS] Recovery evaluation over {} episodes".format(total_episodes))
    print("  • Successful recoveries: {}".format(success_count))
    print("  • Timeouts:              {}".format(timeout_count))
    print("  • Success accuracy:      {:.3f}".format(success_rate))
    print("  • Avg time-to-recovery:  {:.3f} s".format(avg_time_s))
    
    # --- Terrain-specific results ---
    print("\n[TERRAIN-SPECIFIC RESULTS]")
    print("=" * 120)
    print(f"{'Terrain Type':<15} {'Episodes':<8} {'Success':<8} {'Accuracy':<10} {'Avg Time (s)':<12} {'Flat Episodes':<12} {'Flat Success':<12} {'Flat Accuracy':<12}")
    print("-" * 120)
    
    for terrain_type in terrain_types + ["unknown"]:
        stats = terrain_stats[terrain_type]
        total_eps = stats["total"]
        success_eps = stats["success"]
        accuracy = (success_eps / total_eps) if total_eps > 0 else 0.0
        avg_time = (sum(stats["times"]) / len(stats["times"])) if stats["times"] else 0.0
        
        flat_total = stats["flat_total"]
        flat_success = stats["flat_success"]
        flat_accuracy = (flat_success / flat_total) if flat_total > 0 else 0.0
        
        print(f"{terrain_type:<15} {total_eps:<8} {success_eps:<8} {accuracy:<10.3f} {avg_time:<12.3f} {flat_total:<12} {flat_success:<12} {flat_accuracy:<12.3f}")
    
    print("-" * 120)
    print(f"{'TOTAL':<15} {total_episodes:<8} {success_count:<8} {success_rate:<10.3f} {avg_time_s:<12.3f} {'N/A':<12} {'N/A':<12} {'N/A':<12}")
    print("=" * 120)
    
    # --- Summary by terrain categories ---
    print("\n[SUMMARY BY TERRAIN CATEGORIES]")
    print("=" * 100)
    print(f"{'Category':<25} {'Episodes':<8} {'Success':<8} {'Accuracy':<10} {'Avg Time (s)':<12}")
    print("-" * 100)
    
    # Stairs accuracy (general)
    stairs_types = ["stairs_up", "stairs_down"]
    stairs_total = sum(terrain_stats[t]["total"] for t in stairs_types)
    stairs_success = sum(terrain_stats[t]["success"] for t in stairs_types)
    stairs_accuracy = (stairs_success / stairs_total) if stairs_total > 0 else 0.0
    stairs_times = []
    for t in stairs_types:
        stairs_times.extend(terrain_stats[t]["times"])
    stairs_avg_time = (sum(stairs_times) / len(stairs_times)) if stairs_times else 0.0
    print(f"STAIRS (General):           {stairs_total:<8} {stairs_success:<8} {stairs_accuracy:<10.3f} {stairs_avg_time:<12.3f}")
    
    # Stairs non-flat accuracy
    stairs_nonflat_total = stairs_total - sum(terrain_stats[t]["flat_total"] for t in stairs_types)
    stairs_nonflat_success = stairs_success - sum(terrain_stats[t]["flat_success"] for t in stairs_types)
    stairs_nonflat_accuracy = (stairs_nonflat_success / stairs_nonflat_total) if stairs_nonflat_total > 0 else 0.0
    # For non-flat times, we need to calculate from the difference (approximation)
    stairs_nonflat_avg_time = stairs_avg_time  # Use same time as general for approximation
    print(f"STAIRS (Non-flat only):     {stairs_nonflat_total:<8} {stairs_nonflat_success:<8} {stairs_nonflat_accuracy:<10.3f} {stairs_nonflat_avg_time:<12.3f}")
    
    # Slopes accuracy (general)
    slopes_types = ["slope_up", "slope_down"]
    slopes_total = sum(terrain_stats[t]["total"] for t in slopes_types)
    slopes_success = sum(terrain_stats[t]["success"] for t in slopes_types)
    slopes_accuracy = (slopes_success / slopes_total) if slopes_total > 0 else 0.0
    slopes_times = []
    for t in slopes_types:
        slopes_times.extend(terrain_stats[t]["times"])
    slopes_avg_time = (sum(slopes_times) / len(slopes_times)) if slopes_times else 0.0
    print(f"SLOPES (General):           {slopes_total:<8} {slopes_success:<8} {slopes_accuracy:<10.3f} {slopes_avg_time:<12.3f}")
    
    # Slopes non-flat accuracy (excluding first env which is flat)
    slopes_first_env_total = sum(terrain_stats[t]["slope_first_env_total"] for t in slopes_types)
    slopes_first_env_success = sum(terrain_stats[t]["slope_first_env_success"] for t in slopes_types)
    slopes_nonflat_total = slopes_total - slopes_first_env_total
    slopes_nonflat_success = slopes_success - slopes_first_env_success
    slopes_nonflat_accuracy = (slopes_nonflat_success / slopes_nonflat_total) if slopes_nonflat_total > 0 else 0.0
    slopes_nonflat_avg_time = slopes_avg_time  # Use same time as general for approximation
    print(f"SLOPES (Non-flat only):     {slopes_nonflat_total:<8} {slopes_nonflat_success:<8} {slopes_nonflat_accuracy:<10.3f} {slopes_nonflat_avg_time:<12.3f}")
    
    # Discrete accuracy (always non-flat)
    discrete_types = ["discrete_up", "discrete_down"]
    discrete_total = sum(terrain_stats[t]["total"] for t in discrete_types)
    discrete_success = sum(terrain_stats[t]["success"] for t in discrete_types)
    discrete_accuracy = (discrete_success / discrete_total) if discrete_total > 0 else 0.0
    discrete_times = []
    for t in discrete_types:
        discrete_times.extend(terrain_stats[t]["times"])
    discrete_avg_time = (sum(discrete_times) / len(discrete_times)) if discrete_times else 0.0
    print(f"DISCRETE (Always irregular): {discrete_total:<8} {discrete_success:<8} {discrete_accuracy:<10.3f} {discrete_avg_time:<12.3f}")
    
    print("-" * 100)
    
    # Flat areas accuracy - only slope first envs (slopes are the only ones with flat first env)
    all_flat_total = slopes_first_env_total
    all_flat_success = slopes_first_env_success
    all_flat_accuracy = (all_flat_success / all_flat_total) if all_flat_total > 0 else 0.0
    # For flat areas, we need to collect times from successful flat episodes
    all_flat_times = []
    for t in terrain_types:
        # This is an approximation - we can't easily separate flat vs non-flat times
        # So we'll use the general times for flat areas
        all_flat_times.extend(terrain_stats[t]["times"])
    all_flat_avg_time = (sum(all_flat_times) / len(all_flat_times)) if all_flat_times else 0.0
    print(f"FLAT (Slope 1st env only):  {all_flat_total:<8} {all_flat_success:<8} {all_flat_accuracy:<10.3f} {all_flat_avg_time:<12.3f}")
    
    print("=" * 100)
    
    # --- Final consolidated summary ---
    print("\n[FINAL CONSOLIDATED SUMMARY]")
    print("=" * 100)
    print(f"{'Category':<25} {'Episodes':<8} {'Success':<8} {'Accuracy':<10} {'Avg Time (s)':<12}")
    print("-" * 100)
    print(f"STAIRS (Non-flat only):     {stairs_nonflat_total:<8} {stairs_nonflat_success:<8} {stairs_nonflat_accuracy:<10.3f} {stairs_nonflat_avg_time:<12.3f}")
    print(f"SLOPES (Non-flat only):     {slopes_nonflat_total:<8} {slopes_nonflat_success:<8} {slopes_nonflat_accuracy:<10.3f} {slopes_nonflat_avg_time:<12.3f}")
    print(f"DISCRETE:                   {discrete_total:<8} {discrete_success:<8} {discrete_accuracy:<10.3f} {discrete_avg_time:<12.3f}")
    print(f"FLAT (Slope 1st env only):  {all_flat_total:<8} {all_flat_success:<8} {all_flat_accuracy:<10.3f} {all_flat_avg_time:<12.3f}")
    print("=" * 100)
    
    # --- Terrain characteristics summary ---
    print("\n[TERRAIN CHARACTERISTICS]")
    print("=" * 80)
    for terrain_type in terrain_types:
        char = terrain_characteristics[terrain_type]
        print(f"{terrain_type:<15}: {char['description']}")
    print("=" * 80)


    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
