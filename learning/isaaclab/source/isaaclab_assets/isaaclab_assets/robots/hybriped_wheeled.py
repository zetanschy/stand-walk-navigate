# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Unitree robots.

The following configurations are available:

* :obj:`UNITREE_A1_CFG`: Unitree A1 robot with DC motor model for the legs
* :obj:`UNITREE_GO1_CFG`: Unitree Go1 robot with actuator net model for the legs
* :obj:`UNITREE_GO2_CFG`: Unitree Go2 robot with DC motor model for the legs
* :obj:`H1_CFG`: H1 humanoid robot
* :obj:`H1_MINIMAL_CFG`: H1 humanoid robot with minimal collision bodies
* :obj:`G1_CFG`: G1 humanoid robot
* :obj:`G1_MINIMAL_CFG`: G1 humanoid robot with minimal collision bodies

Reference: https://github.com/unitreerobotics/unitree_ros
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ActuatorNetMLPCfg, DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

WHEELED_HYBRIPED_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"/home/zetans/Desktop/rl_hybriped/assets/urdf/final_paper/wheeled_legged/wheeled_legged.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.6),
        joint_pos={
            "l4_j1": 0.0,      # [rad]
            "l4_j2": -1.2,      # [rad]
            "l4_j3": -2.2,      # [rad]
            "l4_wheel": 0.0,

            "l3_j1": 0.0,      # [rad]
            "l3_j2": 1.2,      # [rad]
            "l3_j3": 2.2,      # [rad]
            "l3_wheel": 0.0,

            "l2_j1": 0.0,      # [rad]
            "l2_j2": -0.5,      # [rad]
            "l2_j3": -0.7,      # [rad]
            "l2_wheel": 0.0,

            "l1_j1": 0.0,      # [rad]
            "l1_j2": 0.5,      # [rad]
            "l1_j3": 0.7,      # [rad]
            "l1_wheel": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    # init_state=ArticulationCfg.InitialStateCfg(
    #     pos=(0.0, 0.0, 0.42),
    #     joint_pos={
    #         ".*L_hip_joint": 0.1,
    #         ".*R_hip_joint": -0.1,
    #         "F[L,R]_thigh_joint": 0.8,
    #         "R[L,R]_thigh_joint": 1.0,
    #         ".*_calf_joint": -1.5,
    #     },
    #     joint_vel={".*": 0.0},
    # ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=[".*_j1", ".*_j2", ".*_j3"],
            effort_limit=25, #80,
            saturation_effort=25, #80,
            velocity_limit=12.78, #30.0,
            stiffness=100.0,
            damping=4.0,
            friction=0.0,
        ),
        "wheels": DCMotorCfg(
            joint_names_expr=[".*_wheel"],
            effort_limit=6,
            saturation_effort=6,
            velocity_limit=41.89,
            stiffness=0.0,
            damping=0.7,
            friction=0.0,
            armature=0.01
        ),
    },

)