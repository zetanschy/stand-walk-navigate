# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab.managers import RewardTermCfg as RewTerm
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg
##
# Pre-defined configs
##
from isaaclab_assets import HYBRIPED_CFG  # isort: skip

@configclass
class HybripedRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = HYBRIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_rotated"
        self.scene.height_scanner.debug_vis = True

        ###Reduce action scale
        self.actions.joint_pos.scale = 0.25#0.5

        ###Event
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_com.params["asset_cfg"].body_names = "base_rotated"

        ###Rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_wheel"
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_link[23]"

        # self.rewards.track_ang_vel_z_exp.weight = 6.0
        # self.rewards.track_lin_vel_xy_exp.weight = 12.0

        ### FUNCA but weird behaviour, too high weight for command following and not terrain handling
        # self.rewards.action_rate_l2.weight = -0.05
        # self.rewards.feet_air_time.weight = 3.0
        # self.rewards.dof_torques_l2.weight = -5e-5
        # self.rewards.track_ang_vel_z_exp.weight = 6.0
        # self.rewards.track_lin_vel_xy_exp.weight = 12.0

        ### TRIAL FUNCA
        # self.rewards.action_rate_l2.weight = -0.05
        # self.rewards.feet_air_time.weight = 0.5
        # self.rewards.dof_torques_l2.weight = -5e-5
        # self.rewards.track_ang_vel_z_exp.weight = 5.0
        # self.rewards.track_lin_vel_xy_exp.weight = 10.0
        
        #TRIAL A
        # self.rewards.feet_air_time.weight = 2.0
        # self.rewards.dof_torques_l2.weight = -0.0002
        # self.rewards.track_lin_vel_xy_exp.weight = 8.0
        # self.rewards.track_ang_vel_z_exp.weight = 4.0

        ###Terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_rotated"


@configclass
class HybripedRoughEnvCfg_PLAY(HybripedRoughEnvCfg):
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
