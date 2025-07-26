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

    # global counters / accumulators
    target_episodes = 1000
    total_episodes  = 0
    success_count   = 0
    timeout_count   = 0
    success_times_s = []  # per successful episode, time-to-recovery (seconds)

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

                if bool(m_success[i]):
                    success_count += 1
                    success_times_s.append(ep_time_s)
                elif bool(m_tout[i]):
                    timeout_count += 1

                total_episodes += 1
                ep_steps[i] = 0  # reset counter for that env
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


    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
