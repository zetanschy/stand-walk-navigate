# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args

# -----------------------
# CLI arguments
# -----------------------
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_eps", type=int, default=None, help="Number of episodes to simulate.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--terrain-type",
                    choices=["plane", "slope", "stairs", "discrete"],
                    default="slope",
                    help="Terrain kind: flat plane, continuous slope, pyramid stairs, or discrete obstacles.")
parser.add_argument("--direction",
                    choices=["up", "down"],
                    default="up",
                    help="For slope/stairs only: uphill vs downhill. Ignored for plane/discrete.")

# NEW: constant command from CLI (m/s, m/s, rad/s)
parser.add_argument("--cmd-speed", type=float, default=0.5,
                    help="Forward speed vx [m/s] each robot should try to follow (ignored if --keyboard).")
parser.add_argument("--cmd-side", type=float, default=0.0,
                    help="Lateral speed vy [m/s] (ignored if --keyboard).")
parser.add_argument("--cmd-omega", type=float, default=0.0,
                    help="Yaw rate ω [rad/s] (ignored if --keyboard).")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import time
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
import isaaclab.sim as sim_utils

from isaaclab.managers import EventTermCfg
from utils.env_utils import *
import robot_lab.tasks  # noqa: F401
from utils.eval_utils import *
from utils.terrain_utils import *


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

    # Adjust terrain generator and enforce center spawn
    gen = apply_terrain_from_args(env_cfg, args_cli)
    terrain_params = get_terrain_params(gen)

    adjust_env_cfg_params(env_cfg, args_cli, terrain_params)

    print(gen)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    # export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    # export_policy_as_onnx(
    #     actor_critic=ppo_runner.alg.actor_critic,
    #     normalizer=ppo_runner.obs_normalizer,
    #     path=export_model_dir,
    #     filename="policy.onnx",
    # )
    # export_policy_as_jit(
    #     actor_critic=ppo_runner.alg.actor_critic,
    #     normalizer=ppo_runner.obs_normalizer,
    #     path=export_model_dir,
    #     filename="policy.pt",
    # )

    dt = env.unwrapped.physics_dt

    # reset environment (robots will spawn at (0,0,z) relative to each tile center)
    obs, _ = env.get_observations()

    # --- Per-env success stats to JSON (success = terrain_out_of_bounds) -----
    import json
    from pathlib import Path
    from tqdm import tqdm

    N = env.unwrapped.num_envs
    device = env.unwrapped.device
    dt = env.unwrapped.physics_dt

    direction = args_cli.direction

    # Termination masks provider
    tm = env.unwrapped.termination_manager
    term_objs = {
        "illegal_contact": tm.get_term("illegal_contact"),
        "terrain_out_of_bounds": tm.get_term("terrain_out_of_bounds"),
        "time_out": tm.get_term("time_out"),
    }

    # One record per env, aggregated over episodes (no velocities / no commands)
    per_env_records = []
    for env_id in range(N):
        r, c = get_row_col(N, env_id)
        rec = {
            "row_col": [int(r), int(c)],
            "type": args_cli.terrain_type,
            "height": None,
            "slope": None,
            "direction": direction,
            "successful": 0,   # episodes ended by terrain_out_of_bounds
            "total": 0         # total episodes completed
        }
        # attach per-env terrain metadata when applicable
        if args_cli.terrain_type == "stairs":
            rec["height"] = terrain_params[1][env_id].item()
        elif args_cli.terrain_type == "slope":
            rec["slope"] = terrain_params[1][env_id].item()
        per_env_records.append(rec)

    # Output file
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = os.path.join(out_dir, f"{args_cli.terrain_type}-{args_cli.direction}-{args_cli.cmd_speed}.json")

    def flush_json():
        with open(json_path, "w") as f:
            json.dump(per_env_records, f, indent=4)

    # Warm reset and optional progress
    obs, _ = env.get_observations()
    total_eps_target = args_cli.num_eps
    pbar = tqdm(total=total_eps_target if total_eps_target is not None else 0,
                disable=(total_eps_target is None),
                desc="Episodes", unit="ep")

    def total_episodes_done():
        return sum(r["total"] for r in per_env_records)

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, rew, done, info = env.step(actions)

        # Real-time pacing
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        # Termination masks from the manager (bool tensors [N])
        m_illegal = term_objs["illegal_contact"]
        m_oob     = term_objs["terrain_out_of_bounds"]
        m_tout    = term_objs["time_out"]

        ended = m_illegal | m_oob | m_tout
        if ended.any():
            # SUCCESS = ended due to terrain_out_of_bounds
            success_mask = m_oob & ended

            ended_ids = torch.nonzero(ended, as_tuple=False).squeeze(-1).tolist()
            for env_id in ended_ids:
                rec = per_env_records[env_id]
                rec["total"] += 1
                if bool(success_mask[env_id].item()):
                    rec["successful"] += 1

            # Persist after every batch of episode ends
            flush_json()

            # Progress & optional stop
            if total_eps_target is not None:
                pbar.update(len(ended_ids))
                if total_episodes_done() >= total_eps_target:
                    print(f"[INFO] Reached target episodes: {total_eps_target}.")
                    break

    # Close out progress bar (if any)
    try:
        pbar.close()
    except Exception:
        pass

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
