# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion_wheeled.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg, CameraLocomotionVelocityRoughEnvCfg
##
# Pre-defined configs
##
from isaaclab_assets import WHEELED_HYBRIPED_CFG  # isort: skip
from isaaclab.sensors import CameraCfg, TiledCameraCfg

@configclass
class Wheeled_HybripedRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = WHEELED_HYBRIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_rotated"
        self.scene.height_scanner.debug_vis = True
        # self.scene.height_scanner = None
        # self.observations.policy.height_scan = None
        
        ##Scale down the terrains because the robot is small
        # self.scene.terrain.terrain_generator.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
        # self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
        # self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_step = 0.01

        ###Reduce action scale
        self.actions.joint_pos.scale = 0.5

        ###Event
        # self.events.push_robot = None
        # self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_com.params["asset_cfg"].body_names = "base_rotated"
        # self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

        # self.events.reset_base.params = {
        #     "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
        #     "velocity_range": {
        #         "x": (0.0, 0.0),
        #         "y": (0.0, 0.0),
        #         "z": (0.0, 0.0),
        #         "roll": (0.0, 0.0),
        #         "pitch": (0.0, 0.0),
        #         "yaw": (0.0, 0.0),
        #     },
        # } 

        ###Rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_wheel"
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_link[23]"

        # #peak 3 terrain level
        # # self.rewards.action_rate_l2.weight = -0.005
        # self.rewards.feet_air_time.weight = 1.0
        # # self.rewards.dof_torques_l2.weight = -5e-5
        self.rewards.track_ang_vel_z_exp.weight = 4.0
        self.rewards.track_lin_vel_xy_exp.weight = 8.0
        # self.rewards.flat_orientation_l2.weight = 0.0
        # self.rewards.undesired_contacts.weight = 0.0

        # FUNCA
        # self.rewards.action_rate_l2.weight = -0.05
        # self.rewards.feet_air_time.weight = 3.0
        # self.rewards.dof_torques_l2.weight = -5e-5
        # self.rewards.track_ang_vel_z_exp.weight = 6.0
        # self.rewards.track_lin_vel_xy_exp.weight = 12.0
        # self.rewards.flat_orientation_l2.weight = 0.0

        #OLD WORKED
        # self.rewards.feet_air_time.weight = 0.125
        # self.rewards.flat_orientation_l2.weight = 0.0
        # self.rewards.dof_torques_l2.weight = -1e-5
        # self.rewards.undesired_contacts.weight = 0.0

        ###Terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_rotated"


@configclass
class Wheeled_HybripedRoughEnvCfg_PLAY(Wheeled_HybripedRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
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

@configclass
class CameraWheeled_HybripedRoughEnvCfg(CameraLocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = WHEELED_HYBRIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.tiled_camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_rotated/cam",
            update_period=0.1,
            height=64,
            width=64,
            data_types=["depth"],#"rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 1.0e5),
            ),
            offset=CameraCfg.OffsetCfg(pos=(0.381, 0.0, -0.204), rot=(0, 0, 0.7933533, 0.6087614), convention="ros"), #0, 0, 180-theta to quat (img reflected in x)
        )

        ###Reduce action scale
        self.actions.joint_pos.scale = 0.5

        ###Event
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_com.params["asset_cfg"].body_names = "base_rotated"

        ###Rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_wheel"
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_link[23]"
        self.rewards.track_ang_vel_z_exp.weight = 6.0
        self.rewards.track_lin_vel_xy_exp.weight = 12.0

        ###Terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_rotated"


@configclass
class CameraWheeled_HybripedRoughEnvCfg_PLAY(CameraWheeled_HybripedRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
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