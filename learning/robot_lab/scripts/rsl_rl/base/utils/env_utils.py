import math
import torch
import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedEnv
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import EventTermCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import TerminationTermCfg as DoneTerm
from .eval_utils import *
from .terrain_utils import *
import robot_lab.tasks.locomotion.velocity.mdp as mdp

def reset_root_states(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    terrain_params: tuple[str, list[float], bool] = ("None", [], False)
):
    """
    Reset the asset root state so each env spawns at its *own* origin (one robot per env),
    with optional jitter from pose_range and absolute velocities from velocity_range.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    # --- sample pose deltas (x,y,z, roll,pitch,yaw) ---
    pose_keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    pose_ranges = torch.as_tensor([pose_range.get(k, (0.0, 0.0)) for k in pose_keys],
                                  device=asset.device, dtype=torch.float32)
    pose_rand = math_utils.sample_uniform(
        pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=asset.device
    )

    origins = rebuild_env_origins_unique(env.scene.env_origins)[env_ids].clone()           # [N, 3]
    positions = origins + pose_rand[:, 0:3]                    # jitter around *this* env's origin
    if terrain_params[0]=="hf_pyramid_stairs":
        if terrain_params[2]:
            positions[:, 2] += -torch.as_tensor(terrain_params[1], device=env_ids.device)[env_ids]*6+0.05
        else:
            positions[:, 2] += torch.as_tensor(terrain_params[1], device=env_ids.device)[env_ids]*7-0.05
    elif terrain_params[0]=="hf_pyramid_slope":
        if terrain_params[2]:
            positions[:, 2] += -torch.as_tensor(terrain_params[1], device=env_ids.device)[env_ids]*2
        else:
            positions[:, 2] += torch.as_tensor(terrain_params[1], device=env_ids.device)[env_ids]*2
    # absolute orientation from sampled rpy (no accumulation from previous state)
    orientations = math_utils.quat_from_euler_xyz(
        pose_rand[:, 3], pose_rand[:, 4], pose_rand[:, 5]
    )

    # --- sample velocities (absolute, not added to previous) ---
    vel_keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    vel_ranges = torch.as_tensor([velocity_range.get(k, (0.0, 0.0)) for k in vel_keys],
                                 device=asset.device, dtype=torch.float32)
    vel_rand = math_utils.sample_uniform(
        vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=asset.device
    )

    # write to sim
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(vel_rand, env_ids=env_ids)

def rebuild_env_origins_unique(origins, tile_size=(6.0, 6.0), z_value=0.0):
    """
    Overwrite env.scene.env_origins so each env gets a unique tile center.
    Use the same rows/cols you used for the terrain generator. 
    """
    rows, cols = get_rows_cols(float(origins.shape[0]))

    new_origins = origins.clone()
    device = origins.device
    n_envs = origins.shape[0]
    sx, sy = float(tile_size[0]), float(tile_size[1])

    # centered grid of tile centers (XY)
    xs = torch.arange(cols, device=device) * sx - (cols - 1) * sx / 2.0
    ys = torch.arange(rows, device=device) * sy - (rows - 1) * sy / 2.0
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    centers_xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)[:n_envs]

    # write unique XY; set a clean Z (you can override Z during reset with z_offset)
    new_origins[:n_envs, 0:2] = centers_xy
    new_origins[:n_envs, 2] = z_value
    return new_origins

def adjust_env_cfg_params(env_cfg, args_cli, params_terrain, height_robot=0.6, center=True):
    #Disable randomization for play
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.randomize_apply_external_force_torque = None
    env_cfg.events.randomize_push_robot = None
    env_cfg.events.push_robot = None
    env_cfg.events.randomize_rigid_body_mass = None

    #Space to start at the center
    env_cfg.scene.env_spacing = 6.0
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_heading_envs  = 0.0
    env_cfg.commands.base_velocity.heading_command   = False
    env_cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
    rng = env_cfg.commands.base_velocity.ranges

    #Constant speed
    try:
        if args_cli.cmd_axis:
            const = False
    except:
        const = True
    if args_cli.terrain_type != "plane" or const:
        vx = float(args_cli.cmd_speed)
        vy = float(args_cli.cmd_side)
        wz = float(args_cli.cmd_omega)
        rng.lin_vel_x = (vx, vx)
        rng.lin_vel_y = (vy, vy)
        rng.ang_vel_z = (wz, wz)
    else:
        rng.lin_vel_x = (0, 0)
        rng.lin_vel_y = (0, 0)
        rng.ang_vel_z = (0, 0)
        if args_cli.cmd_axis == "x":
            rng.lin_vel_x = (args_cli.cmd_min, args_cli.cmd_max)
        elif args_cli.cmd_axis == "y":
            rng.lin_vel_y = (args_cli.cmd_min, args_cli.cmd_max)
        elif args_cli.cmd_axis == "w":
            rng.ang_vel_z = (args_cli.cmd_min, args_cli.cmd_max) 
    rng.heading   = (0.0, 0.0)  

    #Reset params
    delta = 0.0
    x_start = env_cfg.scene.env_spacing/2 if not center else 0.0
    params = {
        "pose_range": {
            "x": (-x_start-delta, -x_start+delta),
            "y": (-delta, delta),
            "z": (height_robot-delta, height_robot+delta),
            "roll": (-delta, delta),
            "pitch": (-delta, delta),
            "yaw": (-delta, delta),
        },
        "velocity_range": {
            "x": rng.lin_vel_x,
            "y": rng.lin_vel_y,
            "z": (-delta, delta),
            "roll": (-delta, delta),
            "pitch": (-delta, delta),
            "yaw": rng.ang_vel_z,
        },
    }
    if center:
        params["terrain_params"] = params_terrain

    print(params)

    env_cfg.events.randomize_reset_base = EventTermCfg(
        func=reset_root_states,
        mode="reset",
        params=params,
    )
    env_cfg.curriculum.command_levels = None
    if args_cli.terrain_type == "plane":
        env_cfg.curriculum.terrain_levels = None

    #Termination
    #env_cfg.terminations.time_out = True
    # env_cfg.terminations.terrain_out_of_bounds.params["distance_buffer"] = 1.0
    if args_cli.terrain_type == "plane":
        env_cfg.episode_length_s = 20
    else:
        env_cfg.episode_length_s = 10
        
    # env_cfg.terminations.terrain_out_of_bounds = None
    env_cfg.terminations.illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_rotated", ".*_link1"]), "threshold": 1.0},
    )

    env_cfg.terminations.terrain_out_of_bounds = DoneTerm(
        func=out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 0.0},
        time_out=True,
    )

def out_of_bounds(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_buffer: float = 0.0,
    center: bool = True
) -> torch.Tensor:
    """
    Terminate an env when its robot leaves the square tile assigned to that env.

    - For 'plane' terrains: always False (no bounds).
    - For 'generator' terrains: checks |x - x0| and |y - y0| against half tile size minus buffer,
      where (x0, y0) is this env's origin (tile center) from env.scene.env_origins.
    """
    # access the actor and device
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    pos = asset.data.root_pos_w[:, :2]                  # [N, 2] (x, y)
    device = pos.device
    num_envs = pos.shape[0]

    # plane: no OOB
    if env.scene.cfg.terrain.terrain_type == "plane":
        # return torch.zeros(num_envs, dtype=torch.bool, device=device)
        center = False
    else:
        # generator: per-tile bounds
        terrain_gen_cfg = env.scene.terrain.cfg.terrain_generator
        tile_w, tile_l = float(terrain_gen_cfg.size[0]), float(terrain_gen_cfg.size[1])  # width (x), length (y)
    
    # if env.scene.cfg.terrain.terrain_type != "generator":
    #     raise ValueError("Unsupported terrain type: must be 'plane' or 'generator'.")

    centers = rebuild_env_origins_unique(env.scene.env_origins)[:, :2]              # [N, 2] per-env tile centers
    d = torch.abs(pos - centers)                        # [N, 2]

    if center:
        # allowable half-extent minus buffer (clamped ≥ 0 to avoid negative thresholds)
        half_x = max(0.0, 0.5 * tile_w - float(distance_buffer))
        half_y = max(0.0, 0.5 * tile_l - float(distance_buffer))

        x_oob = d[:, 0] > half_x
        y_oob = d[:, 1] > half_y
        
        return torch.logical_or(x_oob, y_oob)
    else:
        d = pos - centers
        x_oob = d[:, 0] > - float(distance_buffer)
        env._last_term_masks = x_oob
        return x_oob

