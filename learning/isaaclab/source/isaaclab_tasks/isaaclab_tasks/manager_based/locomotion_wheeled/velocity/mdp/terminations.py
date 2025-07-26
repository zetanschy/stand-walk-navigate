# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_out_of_bounds(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), distance_buffer: float = 3.0
) -> torch.Tensor:
    """Terminate when the actor move too close to the edge of the terrain.

    If the actor moves too close to the edge of the terrain, the termination is activated. The distance
    to the edge of the terrain is calculated based on the size of the terrain and the distance buffer.
    """
    if env.scene.cfg.terrain.terrain_type == "plane":
        return False  # we have infinite terrain because it is a plane
    elif env.scene.cfg.terrain.terrain_type == "generator":
        # obtain the size of the sub-terrains
        terrain_gen_cfg = env.scene.terrain.cfg.terrain_generator
        grid_width, grid_length = terrain_gen_cfg.size
        n_rows, n_cols = terrain_gen_cfg.num_rows, terrain_gen_cfg.num_cols
        border_width = terrain_gen_cfg.border_width
        # compute the size of the map
        map_width = n_rows * grid_width + 2 * border_width
        map_height = n_cols * grid_length + 2 * border_width

        # extract the used quantities (to enable type-hinting)
        asset: RigidObject = env.scene[asset_cfg.name]

        # check if the agent is out of bounds
        x_out_of_bounds = torch.abs(asset.data.root_pos_w[:, 0]) > 0.5 * map_width - distance_buffer
        y_out_of_bounds = torch.abs(asset.data.root_pos_w[:, 1]) > 0.5 * map_height - distance_buffer
        return torch.logical_or(x_out_of_bounds, y_out_of_bounds)
    else:
        raise ValueError("Received unsupported terrain type, must be either 'plane' or 'generator'.")

def standing_pose_reached(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,                          # e.g., SceneEntityCfg("contact_forces", body_names=".*FOOT")
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_height_target: float = 0.6,            # if None, tries to read from asset.cfg.init_state.pos[2]
    height_tol: float = 0.05,
) -> torch.Tensor:
    """
    Terminate when:
      (1) |base_z - base_height_target| < height_tol
      (2) exactly 4 feet are in contact (> contact_threshold)

    Returns a boolean tensor [num_envs].
    """
    asset = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w[:, 2]
    height_ok = torch.abs(z - base_height_target) < height_tol

    # --- Foot contacts from ContactSensor
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # print(contact_sensor.data.current_air_time[0])
    is_contact = torch.norm(contact_sensor._data.net_forces_w[:, sensor_cfg.body_ids], dim=-1) > contact_sensor.cfg.force_threshold
    feet_ok = (is_contact.sum(dim=1) == 4)

    return torch.logical_and(height_ok, feet_ok)

def standing_pose_reached_still(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,                          # e.g., SceneEntityCfg("contact_forces", body_names=".*FOOT")
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_height_target: float = 0.6,            # if None, tries to read from asset.cfg.init_state.pos[2]
    height_tol: float = 0.05,
) -> torch.Tensor:
    """
    Terminate when:
      (1) |base_z - base_height_target| < height_tol
      (2) exactly 4 feet are in contact (> contact_threshold)

    Returns a boolean tensor [num_envs].
    """
    asset = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w[:, 2]
    height_ok = torch.abs(z - base_height_target) < height_tol

    # --- Foot contacts from ContactSensor
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # print(contact_sensor.data.current_air_time[0])
    is_contact = torch.norm(contact_sensor._data.net_forces_w[:, sensor_cfg.body_ids], dim=-1) > contact_sensor.cfg.force_threshold
    feet_ok = (is_contact.sum(dim=1) == 4)

    lin_ok = torch.linalg.norm(asset.data.root_lin_vel_w, dim=1) < 0.2

    return height_ok & feet_ok & lin_ok

def standing_pose_reached_still_rough(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,                          # e.g., SceneEntityCfg("contact_forces", body_names=".*FOOT")
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    base_height_target: float = 0.6,            # if None, tries to read from asset.cfg.init_state.pos[2]
    height_tol: float = 0.2,
    vel_term: bool = True,
    orient_thresh: float=0.05,
    eval: bool = False
) -> torch.Tensor:
    """
    Terminate when:
      (1) |base_z - base_height_target| < height_tol
      (2) exactly 4 feet are in contact (> contact_threshold)

    Returns a boolean tensor [num_envs].
    """
    asset = env.scene[asset_cfg.name]

    # --- Foot contacts from ContactSensor
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # print(contact_sensor.data.current_air_time[0])
    is_contact = torch.norm(contact_sensor._data.net_forces_w[:, sensor_cfg.body_ids], dim=-1) > contact_sensor.cfg.force_threshold
    feet_ok = (is_contact.sum(dim=1) == 4)

    lin_ok = torch.linalg.norm(asset.data.root_lin_vel_w, dim=1) < 0.2

    z_direction = asset.data.projected_gravity_b[:, 2]
    z = asset.data.root_pos_w[:, 2]
    body_pos_w = asset.data.body_pos_w
    feet_pos_w = body_pos_w[:, -4:]
    feet_z     = feet_pos_w[..., 2]
    feet_z_masked = torch.where(is_contact, feet_z, torch.nan)
    mean_feet_z = torch.nanmean(feet_z_masked, dim=1) 
    clearance = z+z_direction*base_height_target-mean_feet_z
    height_ok = torch.isfinite(clearance) & (torch.abs(clearance) < height_tol)
    orient_ok = z_direction < (-1+orient_thresh)

    if vel_term:
        return height_ok & feet_ok & lin_ok
    else:
        return height_ok & feet_ok & orient_ok