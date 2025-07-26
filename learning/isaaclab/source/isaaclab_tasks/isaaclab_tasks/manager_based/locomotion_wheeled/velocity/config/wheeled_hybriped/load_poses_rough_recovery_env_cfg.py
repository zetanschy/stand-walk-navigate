from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm
import isaaclab_tasks.manager_based.locomotion_wheeled.velocity.mdp as mdp
from isaaclab.envs.mdp.events import reset_root_state_uniform
from isaaclab_tasks.manager_based.locomotion_wheeled.velocity.fall_recovery_env_cfg import FallRecoveryEnvCfg, RewardsCfg
from isaaclab.managers import SceneEntityCfg
import json
import os
import random
import torch
import numpy as np
from isaaclab.utils.math import sample_uniform
##
# Pre-defined configs
##
from isaaclab_assets.robots.hybriped_wheeled import WHEELED_HYBRIPED_CFG  # isort: skip
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.terrains.config.rough import EVAL_ROUGH_TERRAINS_CFG

# Global variable to store loaded poses
_loaded_poses = None

def load_poses_from_file(poses_file_path: str = "collected_poses.json"):
    """Load poses from the collected poses JSON file."""
    global _loaded_poses
    if _loaded_poses is None:
        if os.path.exists(poses_file_path):
            with open(poses_file_path, 'r') as f:
                data = json.load(f)
                # Flatten all poses from all environments into a single list
                all_poses = []
                for env_key, poses in data['poses'].items():
                    all_poses.extend(poses)
                _loaded_poses = all_poses
                print(f"[INFO] Loaded {len(_loaded_poses)} poses from {poses_file_path}")
        else:
            print(f"[WARNING] Poses file {poses_file_path} not found. Using default reset behavior.")
            _loaded_poses = []
    return _loaded_poses

def reset_root_states_from_poses(
    env,
    env_ids: torch.Tensor,
    poses_file_path: str = "collected_poses.json",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    velocity_range: dict[str, tuple[float, float]] | None = None
):
    """
    Reset the asset root state using poses loaded from the collected poses file.
    Each environment gets a random pose from the loaded poses.
    """
    if velocity_range is None:
        velocity_range = {
            "x": (-0.3, 0.3),
            "y": (-0.3, 0.3), 
            "z": (-0.3, 0.3),
            "roll": (-0.5, 0.5),
            "pitch": (-0.5, 0.5),
            "yaw": (-0.5, 0.5),
        }
    asset = env.scene[asset_cfg.name]
    loaded_poses = load_poses_from_file(poses_file_path)
    
    if not loaded_poses:
        # Fallback to default uniform reset if no poses loaded
        print("[WARNING] No poses loaded, using default reset behavior")
        return reset_root_state_uniform(env, env_ids, 
                                       pose_range={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.05, 0.2), 
                                                 "roll": (-3.14, 3.14), "pitch": (-3.14, 3.14), "yaw": (-3.14, 3.14)},
                                       velocity_range=velocity_range,
                                       asset_cfg=asset_cfg)
    
    # Sample random poses for each environment
    num_envs = len(env_ids)
    selected_poses = random.sample(loaded_poses, min(num_envs, len(loaded_poses)))
    
    # If we need more poses than available, repeat some
    while len(selected_poses) < num_envs:
        selected_poses.extend(random.sample(loaded_poses, min(num_envs - len(selected_poses), len(loaded_poses))))
    
    # Extract positions and orientations
    positions = torch.zeros((num_envs, 3), device=asset.device)
    orientations = torch.zeros((num_envs, 4), device=asset.device)
    
    for i, pose in enumerate(selected_poses[:num_envs]):
        positions[i] = torch.tensor(pose["position"], device=asset.device)
        orientations[i] = torch.tensor(pose["orientation"], device=asset.device)
    
    # Add small random jitter to positions to avoid exact duplicates
    jitter = torch.randn_like(positions) * 0.01  # 1cm jitter
    positions += jitter
    
    # Sample velocities
    vel_keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    vel_ranges = torch.as_tensor([velocity_range.get(k, (0.0, 0.0)) for k in vel_keys],
                                 device=asset.device, dtype=torch.float32)
    vel_rand = sample_uniform(
        vel_ranges[:, 0], vel_ranges[:, 1], (num_envs, 6), device=asset.device
    )
    
    # Write to simulation
    sample = torch.zeros((num_envs, 3), device=asset.device)
    sample[:, 0] = 30; sample[:, 1] = -94; sample[:, 2] = 2
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(vel_rand, env_ids=env_ids)
    
    # Also reset joint positions and velocities from the loaded poses
    joint_positions = torch.zeros((num_envs, asset.num_joints), device=asset.device)
    joint_velocities = torch.zeros((num_envs, asset.num_joints), device=asset.device)
    
    for i, pose in enumerate(selected_poses[:num_envs]):
        if pose.get("joint_positions") is not None:
            joint_pos = torch.tensor(pose["joint_positions"], device=asset.device)
            if len(joint_pos) == asset.num_joints:
                joint_positions[i] = joint_pos
        if pose.get("joint_velocities") is not None:
            joint_vel = torch.tensor(pose["joint_velocities"], device=asset.device)
            if len(joint_vel) == asset.num_joints:
                joint_velocities[i] = joint_vel
    
    # Set joint states
    asset.write_joint_state_to_sim(joint_positions, joint_velocities, env_ids=env_ids)

@configclass
class LoadPosesRoughRecoveryEnvCfg(FallRecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot = WHEELED_HYBRIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_rotated"
        self.scene.height_scanner.debug_vis = False
        self.scene.terrain.terrain_generator = EVAL_ROUGH_TERRAINS_CFG
        self.scene.terrain.terrain_generator.incremental = True
        self.scene.terrain.max_init_terrain_level = None

        # no terrain curriculum
        self.curriculum.terrain_levels = None
        self.observations.policy.height_scan = None
        self.episode_length_s = 4.0
        # Replace the default reset_base with our custom pose-based reset
        self.events.reset_base = EventTerm(
            func=reset_root_states_from_poses,
            mode="reset",
            params={
                "poses_file_path": "collected_poses.json",
                "asset_cfg": SceneEntityCfg("robot"),
                "velocity_range": {
                    "x": (-0.3, 0.3),
                    "y": (-0.3, 0.3),
                    "z": (-0.3, 0.3),
                    "roll": (-0.5, 0.5),
                    "pitch": (-0.5, 0.5),
                    "yaw": (-0.5, 0.5),
                },
            },
        )
        
        ###Reduce action scale
        self.actions.joint_pos.scale = 0.5

        #Termination
        params_reached = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"), 
            "base_height_target": 0.55, 
            "height_tol": 0.1,
            "vel_term": False,
            "orient_thresh": 0.05
        }
        self.rewards.standing_pose_reached = RewTerm(func=mdp.standing_pose_reached_still_rough, params=params_reached, weight=50.0)
        self.terminations.standing_recovered = DoneTerm(func=mdp.standing_pose_reached_still_rough, params=params_reached)

        self.rewards.standing_pose_reached.params["sensor_cfg"].body_names = ".*_wheel"
        self.terminations.standing_recovered.params["sensor_cfg"].body_names = ".*_wheel"

        ###Event
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_com.params["asset_cfg"].body_names = "base_rotated"
        
@configclass
class LoadPosesRoughRecoveryEnvCfg_PLAY(LoadPosesRoughRecoveryEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        # self.scene.num_envs = 50
        # self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        #Termination
        params_reached = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"), 
            "base_height_target": 0.55, 
            "height_tol": 0.1,
            "vel_term": False,
            "orient_thresh": 0.05
        }
        self.rewards.standing_pose_reached = RewTerm(func=mdp.standing_pose_reached_still_rough, params=params_reached, weight=50.0)
        self.terminations.standing_recovered = DoneTerm(func=mdp.standing_pose_reached_still_rough, params=params_reached)

        self.rewards.standing_pose_reached.params["sensor_cfg"].body_names = ".*_wheel"
        self.terminations.standing_recovered.params["sensor_cfg"].body_names = ".*_wheel"