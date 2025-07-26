# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

import io
import os
from typing import List, Optional

# Repo assets dir, resolved relative to this script's real path (handles the symlink that
# setup.sh creates in the Isaac Sim folder). Override with RL_HYBRIPED_ASSETS if needed.
ASSETS_DIR = os.environ.get(
    "RL_HYBRIPED_ASSETS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "assets"),
)

from omni.isaac.core.utils.types import ArticulationAction
import carb
import numpy as np
import omni
import omni.kit.commands
import torch
from omni.isaac.core.articulations import Articulation
from omni.isaac.core.utils.prims import define_prim, get_prim_at_path
from omni.isaac.core.utils.rotations import quat_to_rot_matrix
from omni.isaac.core.utils.stage import get_current_stage
from omni.isaac.nucleus import get_assets_root_path
from pxr import Gf
import re

class RecoveryLab:
    """The ANYmal Robot running a Flat Terrain Locomotion Policy"""
    POS_IDX = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=int)   # 12 leg joints (position controlled)
    VEL_IDX = np.array([12, 13, 14, 15], dtype=int)
    def __init__(
        self,
        prim_path: str,
        name: str = "hybriped",
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
        robot=None
    ) -> None:
        """
        Initialize anymal robot, import policy and actuator network.

        Args:
            prim_path {str} -- prim path of the robot on the stage
            name {str} -- name of the quadruped
            usd_path {str} -- robot usd filepath in the directory
            position {np.ndarray} -- position of the robot
            orientation {np.ndarray} -- orientation of the robot

        """
        self._stage = get_current_stage()
        self._prim_path = prim_path
        prim = get_prim_at_path(self._prim_path)

        assets_root_path = get_assets_root_path()
        if not prim.IsValid():
            prim = define_prim(self._prim_path, "Xform")
            if usd_path:
                prim.GetReferences().AddReference(usd_path)
            else:
                asset_path = os.path.join(ASSETS_DIR, "urdf/final_paper/wheeled_legged/wheeled_legged.usd")
                prim.GetReferences().AddReference(asset_path)

            self.robot = Articulation(prim_path=self._prim_path, name=name, position=position, orientation=orientation)
        else:
            self.robot = robot
        # Policy
        #file_content = omni.client.read_file("/home/zetans/IsaacLab/logs/rsl_rl/Recovery_flat/2025-09-13_21-52-51_best/exported/policy.pt")[2] #no still standing behaviour
        #file_content = omni.client.read_file("/home/zetans/IsaacLab/logs/rsl_rl/Recovery_flat/2025-09-14_00-24-00/exported/policy.pt")[2] #good but small vel
        ###file_content = omni.client.read_file("/home/zetans/IsaacLab/logs/rsl_rl/Recovery_flat/2025-09-14_03-48-36/exported/policy.pt")[2] #good, final pose might improve
        #file_content = omni.client.read_file("/home/zetans/IsaacLab/logs/rsl_rl/Recovery_flat/2025-09-14_18-17-01/exported/policy.pt")[2] #good v2(higher reward factor for joint tracking), final pose might improve

        file_content = omni.client.read_file("/home/zetans/IsaacLab/logs/rsl_rl/Recovery_rough/2025-09-25_01-48-58/exported/policy.pt")[2] #good, final pose might improve#Rough terrain 2nd working 
        file = io.BytesIO(memoryview(file_content).tobytes())
        self._policy = torch.jit.load(file)

        self._previous_action = np.zeros(16, dtype=float)  # (12 pos + 4 vel)
        self._policy_counter = 0
        self.clip_observations = 100.0
        self.decimation = 4 

        # Scales (match your training)
        self.ang_vel_scale  = 1.0
        self.commands_scale = 1.0
        self.dof_pos_scale  = 1.0
        self.dof_vel_scale  = 1.0

        # Joint order mapping (old -> new)
        isaac_order = ['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3', 'l1_wheel', 'l2_wheel', 'l3_wheel', 'l4_wheel']
        #nn_order = ["l1_j1", "l1_j2", "l1_j3", "l2_j1", "l2_j2", "l2_j3", "l3_j1", "l3_j2", "l3_j3", "l4_j1", "l4_j2", "l4_j3", "l1_wheel", "l2_wheel", "l3_wheel", "l4_wheel"]
        nn_order = ['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3', 'l1_wheel', 'l2_wheel', 'l3_wheel', 'l4_wheel'] 
        self.idx_map = [isaac_order.index(j) for j in nn_order] #isaac to nn
        self.idx_map_reverse = [nn_order.index(j) for j in isaac_order]

        self._default_pos = np.array([0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 1.2, -1.2, 0.7, -0.7, 2.2, -2.2, 0.0, 0.0, 0.0, 0.0])[self.idx_map]
        self._dof_count = len(self._default_pos)
        self.action_scale = np.zeros(self._dof_count, dtype=float)
        self.action_scale[self.POS_IDX] = 0.5
        self.action_scale[self.VEL_IDX] = 1.0
        self.action_scale = self.action_scale[self.idx_map]
        self._previous_action = np.zeros(self._dof_count, dtype=float)

    def _compute_observation(self):
        """
        Computes the the observation vector for the policy

        Argument:
        command {np.ndarray} -- the robot command (v_x, v_y, w_z)

        Returns:
        np.ndarray -- The observation vector.

        """
        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        _, q_IB = self.robot.get_world_pose()
        R_IB = quat_to_rot_matrix(q_IB)
        R_BI = R_IB.transpose()
        lin_vel_b = np.matmul(R_BI, lin_vel_I)
        ang_vel_b = R_BI @ ang_vel_I
        gravity_b = R_BI @ np.array([0.0, 0.0, -1.0])

        # Reordered joint states
        self.current_joint_pos = self.robot.get_joint_positions()[self.idx_map]
        self.current_joint_vel = self.robot.get_joint_velocities()[self.idx_map]

        dof_pos_rel = self.current_joint_pos - self._default_pos
        dof_pos_rel[self.VEL_IDX] = 0.0  # wheels: no pos error

        obs = np.zeros(57, dtype=float)
        obs[0:3]   = lin_vel_b
        obs[3:6]   = ang_vel_b * self.ang_vel_scale
        obs[6:9]   = gravity_b
        obs[9:25]  = dof_pos_rel * self.dof_pos_scale
        obs[25:41] = self.current_joint_vel * self.dof_vel_scale
        obs[41:57] = self._previous_action
        return np.clip(obs, -self.clip_observations, self.clip_observations)

    def advance(self, dt):
        """
        Compute the desired torques and apply them to the articulation

        Argument:
        dt {float} -- Timestep update in the world.
        command {np.ndarray} -- the robot command (v_x, v_y, w_z)

        """
        if self._policy_counter % self.decimation == 0:
            obs = self._compute_observation()
            with torch.no_grad():
                obs = torch.from_numpy(obs).view(1, -1).float()
                self.actions = self._policy(obs).detach().view(-1).numpy()
            self._previous_action = self.actions

        actions_scaled = self.actions * self.action_scale

        # Create targets (NaN entries are ignored)
        q = np.asarray(self.robot.get_joint_positions(), dtype=float).reshape(-1)
        target_pos = np.full_like(q, np.nan, dtype=float)
        target_vel = np.full_like(q, np.nan, dtype=float)

        # Legs: position targets, Wheels: velocity targets
        target_pos[self.POS_IDX] = self._default_pos[self.POS_IDX] + actions_scaled[self.POS_IDX]
        target_vel[self.VEL_IDX] = actions_scaled[self.VEL_IDX]

        action = ArticulationAction(
            joint_positions=target_pos[self.idx_map_reverse],
            joint_velocities=target_vel[self.idx_map_reverse],
        )
        self.robot.apply_action(action)
        self._policy_counter += 1

    def initialize(self, physics_sim_view=None) -> None:
        self.robot.initialize(physics_sim_view=physics_sim_view)
        self.robot.get_articulation_controller().set_effort_modes("force")
        self.robot.get_articulation_controller().switch_control_mode("effort")
        self.robot._articulation_view.set_gains(np.concatenate([np.ones(12)*100.0, np.zeros(4)]), np.concatenate([np.ones(12)*4.0,np.ones(4)*0.7]))
        self.robot._articulation_view.set_max_efforts(np.concatenate([np.ones(12)*25.0, np.ones(4)*6.0]))
        self.robot._articulation_view.set_max_joint_velocities(np.concatenate([np.ones(12)*12.78, np.ones(4)*41.89]))

        print(self.robot.dof_names)
        
        # Per-joint action scales
        dof_props = self.robot.dof_properties
        print(dof_props, self.action_scale)
    
    def post_reset(self) -> None:
        """
        Post reset articulation
        """
        self.robot.post_reset()