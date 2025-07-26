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
import json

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
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--num_eps", type=int, default=None, help="Number of episodes to simulate.")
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
    adjust_env_cfg_params(env_cfg, args_cli, None, center=False)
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
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_onnx(
        actor_critic=ppo_runner.alg.actor_critic,
        normalizer=ppo_runner.obs_normalizer,
        path=export_model_dir,
        filename="policy.onnx",
    )
    export_policy_as_jit(
        actor_critic=ppo_runner.alg.actor_critic,
        normalizer=ppo_runner.obs_normalizer,
        path=export_model_dir,
        filename="policy.pt",
    )

    dt = env.unwrapped.physics_dt

    # reset environment (robots will spawn at (0,0,z) relative to each tile center)
    obs, _ = env.get_observations()

    # --- Setup ---------------------------------------------------------------
    N = env.unwrapped.num_envs
    device = env.unwrapped.device
    dt = env.unwrapped.physics_dt

    tm = env.unwrapped.termination_manager
    term_objs = {
        "illegal_contact": tm.get_term("illegal_contact"),
        "terrain_out_of_bounds": tm.get_term("terrain_out_of_bounds"),
        "time_out": tm.get_term("time_out"),
    }

    # constant commands per env: [vx, vy, vz, w]   (vz = 0.0 por defecto)
    cmd_vec = torch.tensor(
        [args_cli.cmd_speed, args_cli.cmd_side, args_cli.cmd_omega],
        device=device
    ).repeat(N, 1)  # [N,3]
    cmd4_env = torch.stack([
        cmd_vec[:, 0],                      # vx
        cmd_vec[:, 1],                      # vy
        torch.zeros_like(cmd_vec[:, 0]),    # vz (0.0)
        cmd_vec[:, 2],                      # w (yaw rate)
    ], dim=1)  # [N,4]

    info = []
    current_ep_idx = [-1] * N  # env_id -> índice dentro de 'info'

    def _start_episode_record(num_envs, env_id: int):
        """Crea un nuevo registro de episodio para este env con el comando una sola vez."""
        r, c = get_row_col(num_envs, env_id)
        cmd_list = cmd4_env[env_id].detach().cpu().tolist()  # [vx,vy,vz,w]
        info.append({
            "env": env_id,
            "row_col": [int(r), int(c)],
            "commands": [cmd_list],    # <-- una vez por episodio
            "vel_x": [[]],
            "vel_y": [[]],
            "vel_w": [[]],
        })
        current_ep_idx[env_id] = len(info) - 1

    # iniciar un episodio por cada env
    for i_env in range(N):
        _start_episode_record(N, i_env)

    # ---- MINIMAL episode_stats: sólo para contar episodios y cortar ----------
    episode_stats = {
        "episodes": torch.zeros(N, dtype=torch.long, device=device),
    }

    # ---------------------- Bucle principal ----------------------------------
    os.makedirs("logs", exist_ok=True)

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, rew, done, info_step = env.step(actions)  # no sombrear 'info'

        # pacing opcional
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        # velocidades reales en marco del cuerpo
        real_lin = env.unwrapped.scene["robot"].data.root_lin_vel_b  # [N,3] -> (vx,vy,vz)
        real_ang = env.unwrapped.scene["robot"].data.root_ang_vel_b  # [N,3] -> (wx,wy,wz)
        real_vel = torch.stack([real_lin[:, 0], real_lin[:, 1], real_ang[:, 2]], dim=1)  # [N,3] -> (vx,vy,wz)

        real_cpu = real_vel.detach().cpu().numpy()

        # agregar muestras por paso a las series del episodio actual de cada env
        for i in range(N):
            ep = info[current_ep_idx[i]]
            ep["vel_x"][0].append(float(real_cpu[i][0]))
            ep["vel_y"][0].append(float(real_cpu[i][1]))
            ep["vel_w"][0].append(float(real_cpu[i][2]))

        # detección de terminación por env para "cerrar" episodio y abrir uno nuevo
        m_illegal = term_objs["illegal_contact"]
        m_oob     = term_objs["terrain_out_of_bounds"]
        m_tout    = term_objs["time_out"]
        ended = m_illegal | m_oob | m_tout

        if ended.any():
            # contar episodios terminados
            episode_stats["episodes"][ended] += 1

            # condición de corte solicitada
            if int(episode_stats["episodes"].sum().item()) >= args_cli.num_eps:
                break

            # por cada env terminado, empezar un nuevo registro de episodio
            for i in torch.nonzero(ended, as_tuple=False).squeeze(-1).tolist():
                _start_episode_record(N, i)
        #print(int(episode_stats["episodes"].sum().item()))
        print(env.unwrapped.command_manager.get_command("base_velocity"))
    # ---------------------- Guardado ÚNICO -----------------------------------
    with open(os.path.join("logs", "info.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("[INFO] Wrote logs/info.json")

    # cerrar simulador
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
