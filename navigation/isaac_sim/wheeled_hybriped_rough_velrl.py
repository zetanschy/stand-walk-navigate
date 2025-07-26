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

from omni.isaac.lab.sensors import RayCaster, RayCasterCfg, patterns
from pxr import Gf
from omni.isaac.core.utils.extensions import enable_extension
import omni.replicator.core as rep
import omni.syntheticdata._syntheticdata as sd
import omni.graph.core as og
from omni.isaac.sensor import Camera

def publish_pointcloud_from_depth(camera: Camera, freq):
    # The following code will link the camera's render product and publish the data to the specified topic name.
    render_product = camera._render_product_path
    step_size = int(60/freq)
    topic_name = camera.name+"_pointcloud" # Set topic name to the camera's name
    queue_size = 1
    node_namespace = ""
    frame_id = camera.prim_path.split("/")[-1] # This matches what the TF tree is publishing.

    # Note, this pointcloud publisher will simply convert the Depth image to a pointcloud using the Camera intrinsics.
    # This pointcloud generation method does not support semantic labelled objects.
    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(
        sd.SensorType.DistanceToImagePlane.name
    )

    writer = rep.writers.get(rv + "ROS2PublishPointCloud")
    writer.initialize(
        frameId=frame_id,
        nodeNamespace=node_namespace,
        queueSize=queue_size,
        topicName=topic_name
    )
    writer.attach([render_product])

    # Set step input of the Isaac Simulation Gate nodes upstream of ROS publishers to control their execution rate
    gate_path = omni.syntheticdata.SyntheticData._get_node_path(
        rv + "IsaacSimulationGate", render_product
    )
    og.Controller.attribute(gate_path + ".inputs:step").set(step_size)

    return

def publish_rgb(camera: Camera, freq):
    # The following code will link the camera's render product and publish the data to the specified topic name.
    render_product = camera._render_product_path
    step_size = int(60/freq)
    topic_name = camera.name+"_rgb"
    queue_size = 1
    node_namespace = ""
    frame_id = camera.prim_path.split("/")[-1] # This matches what the TF tree is publishing.

    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.Rgb.name)
    writer = rep.writers.get(rv + "ROS2PublishImage")
    writer.initialize(
        frameId=frame_id,
        nodeNamespace=node_namespace,
        queueSize=queue_size,
        topicName=topic_name
    )
    writer.attach([render_product])

    # Set step input of the Isaac Simulation Gate nodes upstream of ROS publishers to control their execution rate
    gate_path = omni.syntheticdata.SyntheticData._get_node_path(
        rv + "IsaacSimulationGate", render_product
    )
    og.Controller.attribute(gate_path + ".inputs:step").set(step_size)

    return

class WheeledHybripedRough:
    def __init__(
        self,
        prim_path: str,
        name: str = "wheeled_hybriped",
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
        perception: Optional[bool] = False,
        gait: Optional[str] = "dog",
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
        self.locomotion_mode = None #0: Wheeled, 1: Legged
        self.recovery_mode = 0
        prim = get_prim_at_path(self._prim_path)
        self.use_height_info = perception
        self.gait = gait

        if not prim.IsValid():
            prim = define_prim(self._prim_path, "Xform")
            if usd_path:
                prim.GetReferences().AddReference(usd_path)
            else:
                asset_path = "/home/zetans/Desktop/rl_hybriped/assets/urdf/hybriped/urdf/hybriped_simplified_wo_limits_cylinder_wheeled/hybriped_simplified_wo_limits_cylinder_wheeled.usd"

                prim.GetReferences().AddReference(asset_path)

        self.robot = Articulation(prim_path=self._prim_path, name=name, position=position, orientation=orientation)

        if perception:
            #Ray tracer
            height_scanner = RayCasterCfg(
                prim_path="/World/wheeled_hybriped/quadruped/base_link",
                offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
                attach_yaw_only=True,
                debug_vis=True,
                pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
                #mesh_prim_paths=["/World/terrain/mesh"],
                #mesh_prim_paths=["/World/terrain/Flat"],
                #mesh_prim_paths=["/World/Warehouse/GroundPlane"],
                mesh_prim_paths=["/World/terrain/terrain"],
                #mesh_prim_paths=["/World/terrain/FrontStair"],

            )

            self.height_scanner = RayCaster(cfg=height_scanner)

        # Policy
        file_content = omni.client.read_file("/home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped/models/gait-"+gait+"_"+str("irregular" if perception else "regular")+"/policy.pt")[2]

        file = io.BytesIO(memoryview(file_content).tobytes())
        self._policy = torch.jit.load(file)

        #Recovery model
        file_content = omni.client.read_file("/home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped/models/recovery_behaviour/policy_1.pt")[2]
        file = io.BytesIO(memoryview(file_content).tobytes())
        self._policy_recovery = torch.jit.load(file)

        #Wheeled model
        file_content = omni.client.read_file("/home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped/models/wheeled/policy_1.pt")[2]
        file = io.BytesIO(memoryview(file_content).tobytes())
        self._policy_wheeled = torch.jit.load(file)

        # Policy Scales
        self._base_vel_lin_scale = 2
        self._base_vel_ang_scale = 0.25
        self._dof_pos_scale = 1.0
        self._dof_vel_scale = 0.05
        self._height_measurements_scale = 5.0
        
        self._action_scale = 0.5
        self._center_pos = self.map_dofs_sim_to_gym(np.array([0.0, 0.0, 0.0, 0.0, -0.35, 0.35, 0.35, -0.35, -0.75, 0.75, 0.75, -0.75]))
        self._gait_poses ={"dog": np.array([0.0, 0.0, 0.0, 0.0, 0.7, -0.7, -0.9, 0.9, 0.7, -0.7, -0.7, 0.7]), 
                           "rabbit": np.array([0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 1.2, -1.2, 0.7, -0.7, 2.2, -2.2])}
        self._default_joint_pos = self.map_dofs_sim_to_gym(self._gait_poses[gait])
        self._default_joint_pos_wheeled = self.map_dofs_sim_to_gym(np.concatenate([self._gait_poses[gait], np.array([0, 0, 0, 0])]), wheeled=True)
        self._previous_action = np.zeros(12)
        self._previous_action_wheeled = np.zeros(16)
        self._policy_counter = 0
        self._recovery_counter = 0
        self._wheeled_counter = 0
        self._activate_recovery_counter = 0

        self._stiffness = 100.0
        self._damping = 4.0

        self._stiffness_wheel = 0.1
        self._damping_wheel = 0.0

        self.current_joint_pos = np.zeros(12)
        self.current_joint_vel = np.zeros(12)

        self.current_wheel_pos = np.zeros(4)
        self.current_wheel_vel = np.zeros(4)

        self.clip_observations = 100.
        self.clip_actions = 100.
    
    def map_dofs_sim_to_gym(self, array, wheeled=False):
        if not wheeled:
            #['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3', 'l1_wheel', 'l2_wheel', 'l3_wheel', 'l4_wheel']
            # to
            #['l1_j1', 'l1_j2', 'l1_j3', 'l2_j1', 'l2_j2', 'l2_j3', 'l3_j1', 'l3_j2', 'l3_j3', 'l4_j1', 'l4_j2', 'l4_j3']
            return np.array([array[0], array[4], array[8], array[1], array[5], array[9], array[2], array[6], array[10], array[3], array[7], array[11]])
        else:
            #['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3', 'l1_wheel', 'l2_wheel', 'l3_wheel', 'l4_wheel']
            # to
            #['l1_j1', 'l1_j2', 'l1_j3', 'l1_wheel', 'l2_j1', 'l2_j2', 'l2_j3', 'l2_wheel', 'l3_j1', 'l3_j2', 'l3_j3', 'l3_wheel', 'l4_j1', 'l4_j2', 'l4_j3', 'l4_wheel']
            return np.array([array[0], array[4], array[8], array[12], array[1], array[5], array[9], array[13], array[2], array[6], array[10], array[14], array[3], array[7], array[11], array[15]])

    
    def map_dofs_gym_to_sim(self, array, wheeled=False):
        if not wheeled:
            #['l1_j1', 'l1_j2', 'l1_j3', 'l2_j1', 'l2_j2', 'l2_j3', 'l3_j1', 'l3_j2', 'l3_j3', 'l4_j1', 'l4_j2', 'l4_j3']
            # to
            #['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3']
            return np.array([array[0], array[3], array[6], array[9], array[1], array[4], array[7], array[10], array[2], array[5], array[8], array[11]])
        else:
            #['l1_j1', 'l1_j2', 'l1_j3', 'l1_wheel', 'l2_j1', 'l2_j2', 'l2_j3', 'l2_wheel', 'l3_j1', 'l3_j2', 'l3_j3', 'l3_wheel', 'l4_j1', 'l4_j2', 'l4_j3', 'l4_wheel']
            # to
            #['l1_j1', 'l2_j1', 'l3_j1', 'l4_j1', 'l1_j2', 'l2_j2', 'l3_j2', 'l4_j2', 'l1_j3', 'l2_j3', 'l3_j3', 'l4_j3', 'l1_wheel', 'l2_wheel', 'l3_wheel', 'l4_wheel']
            return np.array([array[0], array[4], array[8], array[12], array[1], array[5], array[9], array[13], array[2], array[6], array[10], array[14], array[3], array[7], array[11], array[15]])
    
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

        # Joint states
        self.last_wheel_vel = self.current_wheel_vel
        self.last_wheel_pos = self.current_wheel_pos

        self.dof_pos = self.robot.get_joint_positions()
        self.dof_vel = self.robot.get_joint_velocities()

        self.current_joint_pos = self.map_dofs_sim_to_gym(self.dof_pos)
        self.current_joint_vel = self.map_dofs_sim_to_gym(self.dof_vel)
        self.current_wheel_pos = self.dof_pos[-4:]
        self.current_wheel_vel = self.dof_vel[-4:]

        obs[9:21] = self.current_joint_pos * self._dof_pos_scale
        obs[21:33] = self.current_joint_vel * self._dof_vel_scale

        # Previous Action
        obs[33:45] = self._previous_action

        return np.clip(obs, -self.clip_observations, self.clip_observations)
    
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

        if self.use_height_info:
            obs = np.zeros(235)
        else:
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
        self.last_wheel_vel = self.current_wheel_vel
        self.last_wheel_pos = self.current_wheel_pos

        self.dof_pos = self.robot.get_joint_positions()
        self.dof_vel = self.robot.get_joint_velocities()

        self.current_joint_pos = self.map_dofs_sim_to_gym(self.dof_pos)
        self.current_joint_vel = self.map_dofs_sim_to_gym(self.dof_vel)
        self.current_wheel_pos = self.dof_pos[-4:]
        self.current_wheel_vel = self.dof_vel[-4:]

        obs[12:24] = (self.current_joint_pos - self._default_joint_pos) * self._dof_pos_scale
        obs[24:36] = self.current_joint_vel * self._dof_vel_scale

        # Previous Action
        obs[36:48] = self._previous_action

        if self.use_height_info:
            #Height data terrain
            height_data = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1) - self.height_scanner.data.ray_hits_w[..., 2] - 0.5
            ).clip(-1.0, 1.0)
            obs[48:235] = height_data.cpu().detach().numpy()*self._height_measurements_scale

        return np.clip(obs, -self.clip_observations, self.clip_observations)

    def _compute_observation_wheeled(self, command):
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

        if self.use_height_info:
            obs = np.zeros(235)
        else:
            obs = np.zeros(60)
        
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
        self.last_wheel_vel = self.current_wheel_vel
        self.last_wheel_pos = self.current_wheel_pos

        self.dof_pos = self.robot.get_joint_positions()
        self.dof_vel = self.robot.get_joint_velocities()

        self.current_joint_pos = self.map_dofs_sim_to_gym(self.dof_pos, wheeled=True)
        self.current_joint_vel = self.map_dofs_sim_to_gym(self.dof_vel, wheeled=True)
        self.current_wheel_pos = self.dof_pos[-4:]
        self.current_wheel_vel = self.dof_vel[-4:]

        obs[12:28] = (self.current_joint_pos - self._default_joint_pos_wheeled) * self._dof_pos_scale
        obs[28:44] = self.current_joint_vel * self._dof_vel_scale

        # Previous Action
        obs[44:60] = self._previous_action_wheeled

        if self.use_height_info:
            #Height data terrain
            height_data = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1) - self.height_scanner.data.ray_hits_w[..., 2] - 0.5
            ).clip(-1.0, 1.0)
            obs[60:235] = height_data.cpu().detach().numpy()*self._height_measurements_scale

        return np.clip(obs, -self.clip_observations, self.clip_observations)

    def compute_torques(self, actions, wheeled=False):
        actions = np.clip(actions, -self.clip_actions, self.clip_actions)
        actions_scaled = actions * self._action_scale
        if not wheeled:
            torques = self._stiffness*(actions_scaled + self._default_joint_pos - self.current_joint_pos) - self._damping*self.current_joint_vel  
            #print(torques)
        else:
            torques = self._stiffness*(actions_scaled + self._default_joint_pos_wheeled - self.current_joint_pos) - self._damping*self.current_joint_vel  
        return np.clip(torques, -30.0, 30.0)

    def compute_wheel_torques_vel_controller(self, actions, dt):
        actions = np.clip(actions, -self.clip_actions, self.clip_actions)
        actions_scaled = actions * self._action_scale
        torques = self._stiffness_wheel*(actions_scaled - self.current_joint_vel)# - self._damping_wheel*(self.current_joint_vel-self.last_wheel_vel)/dt
        return np.clip(torques, -80.0, 80.0)
    
    def compute_wheel_torques(self, target_vel):
        #torques = self._stiffness*(np.zeros(4) - self.current_wheel_pos) - self._damping*self.current_wheel_pos  
        torques = 0.4*(target_vel-self.current_wheel_vel)
        return np.clip(torques, -100.0, 100.0)
    
    def compute_wheel_torques_position(self):
        torques = 100*(np.zeros(4) - self.current_wheel_pos) - 0*self.current_wheel_vel  
        return np.clip(torques, -80.0, 80.0)
    
    def compute_vel_four_wheeled(self, command):
        '''L (float): Distance between the front and rear wheels (wheelbase) (m).
           W (float): Distance between the left and right wheels (track width) (m).'''
        v, w = command[0]*15, command[1]*30
        L = 0.5185
        W = 0.25

        v_fr = v - (L / 2) * w + (W / 2) * w
        v_fl = v + (L / 2) * w + (W / 2) * w
        v_rr = v - (L / 2) * w - (W / 2) * w
        v_rl = v + (L / 2) * w - (W / 2) * w
        # v_fl = v - (W / 2) * w
        # v_fr = v + (W / 2) * w
        # v_rl = v_fl
        # v_rr = v_fr

        return -np.array([v_fr, v_fl, v_rl, v_rr])


    def advance(self, dt, command):
        """
        Compute the desired torques and apply them to the articulation

        Argument:
        command {np.ndarray} -- the robot command (v_x, v_y, w_z)

        """
        if self.locomotion_mode:
            if self._policy_counter % 4 == 0:
                obs = self._compute_observation(command)
                with torch.no_grad():
                    obs = torch.from_numpy(obs).view(1, -1).float()
                    self.action = self._policy(obs).detach().view(-1).numpy()
                self._previous_action = self.action.copy()
            joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(self.action))
            wheel_torques = self.compute_wheel_torques(np.zeros(4))
            
            dof_torques = np.concatenate((joint_torques, wheel_torques))
            
            self.robot.set_joint_efforts(dof_torques)
            self._policy_counter += 1
        else:
            if self._wheeled_counter % 4 == 0:
                obs = self._compute_observation_wheeled(command)
                with torch.no_grad():
                    obs = torch.from_numpy(obs).view(1, -1).float()
                    self.action = self._policy_wheeled(obs).detach().view(-1).numpy()
                self._previous_action_wheeled = self.action.copy() 
            joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(self.action, wheeled=True), wheeled=True)[:-4]          
            
            targe_vel = self.compute_vel_four_wheeled(command[1:None:-1])
            wheel_torques = self.compute_wheel_torques(targe_vel)
            
            #wheel_torques = self.map_dofs_gym_to_sim(self.compute_wheel_torques_vel_controller(self.action, dt), wheeled=True)[-4:]
            dof_torques = np.concatenate((joint_torques, wheel_torques))
            self.robot.set_joint_efforts(dof_torques)
            self._wheeled_counter += 1

            # _ = self._compute_observation(command)
            # joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(np.zeros(12)))
            # targe_vel = self.compute_vel_four_wheeled(command[1:None:-1])
            # wheel_torques = self.compute_wheel_torques(targe_vel)
            
            # dof_torques = np.concatenate((joint_torques, wheel_torques))

            # self.robot.set_joint_efforts(dof_torques)
    
    def recover(self):
        if self._activate_recovery_counter>400:
            if self._recovery_counter % 4 == 0:
                obs = self._compute_recovery_observation()
                with torch.no_grad():
                    obs = torch.from_numpy(obs).view(1, -1).float()
                    self.action = self._policy_recovery(obs).detach().view(-1).numpy()
                self._previous_action = self.action.copy()
            joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(self.action))
            wheel_torques = np.zeros(4)#self.compute_wheel_torques(np.zeros(4))
            
            dof_torques = np.concatenate((joint_torques, wheel_torques))
            
            self.robot.set_joint_efforts(dof_torques)
            self._recovery_counter += 1
        else:
            self.robot.set_joint_efforts(np.zeros(16))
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
