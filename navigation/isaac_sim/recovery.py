# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

import io
from typing import List, Optional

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
from omni.isaac.lab.sensors import RayCaster, RayCasterCfg, patterns

class Hybriped_recovery:
    """The ANYmal Robot running a Flat Terrain Locomotion Policy"""

    def __init__(
        self,
        prim_path: str,
        name: str = "hybriped",
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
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

        self.recovery_mode = 0

        assets_root_path = get_assets_root_path()
        if not prim.IsValid():
            prim = define_prim(self._prim_path, "Xform")
            if usd_path:
                prim.GetReferences().AddReference(usd_path)
            else:
                #asset_path = assets_root_path + "/Isaac/Robots/ANYbotics/anymal_c.usd"
                asset_path = "/home/zetans/Desktop/rl_hybriped/assets/urdf/hybriped/urdf/hybriped_simplified_wo_limits_cylinder/hybriped_simplified_wo_limits_cylinder.usd"

                prim.GetReferences().AddReference(asset_path)

        self.robot = Articulation(prim_path=self._prim_path, name=name, position=position, orientation=orientation)
        self._default_joint_pos = self.map_dofs_sim_to_gym(np.array([0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 1.2, -1.2, 0.7, -0.7, 2.2, -2.2]))
        
        # Policy
        file_content = omni.client.read_file("/home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped/models/gait-rabbit_regular/policy.pt")[2]
        file = io.BytesIO(memoryview(file_content).tobytes())
        self._policy = torch.jit.load(file)

        #Recovery model
        file_content = omni.client.read_file("/home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped/models/recovery_behaviour/policy_1.pt")[2]
        file = io.BytesIO(memoryview(file_content).tobytes())
        self._policy_recovery = torch.jit.load(file)

        # Policy Scales
        self._base_vel_lin_scale = 2
        self._base_vel_ang_scale = 0.25
        self._dof_pos_scale = 1.0
        self._dof_vel_scale = 0.05
        self._height_measurements_scale = 5.0
        
        self._action_scale = 0.5

        self._previous_action = np.zeros(12)
        self._activate_recovery_counter = 0
        self._recovery_counter = 0
        self._policy_counter = 0

        self._stiffness = 100.0
        self._damping = 4.0

        self.current_joint_pos = np.zeros(12)
        self.current_joint_vel = np.zeros(12)

        self.clip_observations = 100.
        self.clip_actions = 100.
    
    def map_dofs_sim_to_gym(self, array):
        #['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3']
        # to
        #['l1_j1', 'l1_j2', 'l1_j3', 'l2_j1', 'l2_j2', 'l2_j3', 'l3_j1', 'l3_j2', 'l3_j3', 'l4_j1', 'l4_j2', 'l4_j3']
        return np.array([array[0], array[4], array[8], array[1], array[5], array[9], array[2], array[6], array[10], array[3], array[7], array[11]])
    
    def map_dofs_gym_to_sim(self, array):
        #['l1_j1', 'l1_j2', 'l1_j3', 'l2_j1', 'l2_j2', 'l2_j3', 'l3_j1', 'l3_j2', 'l3_j3', 'l4_j1', 'l4_j2', 'l4_j3']
        # to
        #['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3']
        return np.array([array[0], array[3], array[6], array[9], array[1], array[4], array[7], array[10], array[2], array[5], array[8], array[11]])
    def _compute_observation(self, command):
        """
        Computes the the observation vector for the policy

        Argument:
        command {np.ndarray} -- the robot command (v_x, v_y, w_z)

        Returns:
        np.ndarray -- The observation vector.

        """
        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        pos_IB, q_IB = self.robot.get_world_pose()

        R_IB = quat_to_rot_matrix(q_IB)
        R_BI = R_IB.transpose()
        lin_vel_b = np.matmul(R_BI, lin_vel_I)
        ang_vel_b = np.matmul(R_BI, ang_vel_I)
        gravity_b = np.matmul(R_BI, np.array([0.0, 0.0, -1.0]))

        obs = np.zeros(48)
        # Base lin vel
        obs[:3] = self._base_vel_lin_scale * lin_vel_b
        # Base ang vel
        obs[3:6] = self._base_vel_ang_scale * ang_vel_b
        # Gravity
        obs[6:9] = gravity_b
        # Command
        obs[9] = self._base_vel_lin_scale * command[0]
        obs[10] = self._base_vel_lin_scale * command[1]
        obs[11] = self._base_vel_ang_scale * command[2]

        # Joint states
        self.current_joint_pos = self.map_dofs_sim_to_gym(self.robot.get_joint_positions())
        self.current_joint_vel = self.map_dofs_sim_to_gym(self.robot.get_joint_velocities())
        
        #print(self.current_joint_pos)
        obs[12:24] = (self.current_joint_pos - self._default_joint_pos) * self._dof_pos_scale
        obs[24:36] = self.current_joint_vel * self._dof_vel_scale

        # Previous Action
        obs[36:48] = self._previous_action

        return np.clip(obs, -self.clip_observations, self.clip_observations)
    
    def _compute_recovery_observation(self):
        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        pos_IB, q_IB = self.robot.get_world_pose()

        R_IB = quat_to_rot_matrix(q_IB)
        R_BI = R_IB.transpose()
        lin_vel_b = np.matmul(R_BI, lin_vel_I)
        ang_vel_b = np.matmul(R_BI, ang_vel_I)
        gravity_b = np.matmul(R_BI, np.array([0.0, 0.0, -1.0]))

        obs = np.zeros(45)
        
        # Base lin vel
        obs[:3] = self._base_vel_lin_scale * lin_vel_b
        # Base ang vel
        obs[3:6] = self._base_vel_ang_scale * ang_vel_b
        # Gravity
        obs[6:9] = gravity_b

        self.dof_pos = self.robot.get_joint_positions()
        self.dof_vel = self.robot.get_joint_velocities()

        self.current_joint_pos = self.map_dofs_sim_to_gym(self.dof_pos)
        self.current_joint_vel = self.map_dofs_sim_to_gym(self.dof_vel)

        obs[9:21] = self.current_joint_pos * self._dof_pos_scale
        obs[21:33] = self.current_joint_vel * self._dof_vel_scale

        # Previous Action
        obs[33:45] = self._previous_action

        return np.clip(obs, -self.clip_observations, self.clip_observations)

    def compute_torques(self, actions):
        actions = np.clip(actions, -self.clip_actions, self.clip_actions)
        actions_scaled = actions * self._action_scale
        torques = self._stiffness*(actions_scaled + self._default_joint_pos - self.current_joint_pos) - self._damping*self.current_joint_vel  
        return np.clip(torques, -80.0, 80.0)
    
    def advance(self, dt, command):
        """
        Compute the desired torques and apply them to the articulation

        Argument:
        dt {float} -- Timestep update in the world.
        command {np.ndarray} -- the robot command (v_x, v_y, w_z)

        """
        if self._policy_counter % 4 == 0:
            obs = self._compute_observation(command)
            with torch.no_grad():
                obs = torch.from_numpy(obs).view(1, -1).float()
                self.action = self._policy(obs).detach().view(-1).numpy()
            self._previous_action = self.action.copy()

        current_joint_pos = self.robot.get_joint_positions()
        current_joint_vel = self.robot.get_joint_velocities()
        #print(self.robot.dof_names)
        
        #print(current_joint_pos, current_joint_vel)
        #print(self.robot.get_measured_joint_efforts())
        
        joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(self.action))

        #joint_torques = np.zeros((1, 16))
        #joint_pos = np.zeros((1, 12))
        #joint_vel = np.zeros((1, 4))
        self.robot.set_joint_efforts(joint_torques)
        #self.robot.set_joint_positions(joint_pos, np.arange(12))
        #self.robot.set_joint_velocities(joint_vel, np.arange(4)+12)
        self._policy_counter += 1
    
    def recover(self):
        if self._activate_recovery_counter>400:
            if self._recovery_counter % 4 == 0:
                obs = self._compute_recovery_observation()
                with torch.no_grad():
                    obs = torch.from_numpy(obs).view(1, -1).float()
                    self.action = self._policy_recovery(obs).detach().view(-1).numpy()
                self._previous_action = self.action.copy()
            joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(self.action))            
            self.robot.set_joint_efforts(joint_torques)
            self._recovery_counter += 1
        else:
            self.robot.set_joint_efforts(np.zeros(12))
        self._activate_recovery_counter += 1

    def initialize(self, physics_sim_view=None) -> None:
        """
        Initialize the articulation interface, set up drive mode
        """
        self.robot.initialize(physics_sim_view=physics_sim_view)
        self.robot.get_articulation_controller().set_effort_modes("force")
        self.robot.get_articulation_controller().switch_control_mode("effort")

    def post_reset(self) -> None:
        """
        Post reset articulation
        """
        self.robot.post_reset()
