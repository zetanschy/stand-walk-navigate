# Copyright (c) 2021-2023, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

from omni.isaac.lab.app import AppLauncher
import argparse

# add argparse arguments
parser = argparse.ArgumentParser(description="Tutorial on adding sensors on a robot.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# import carb
# from omni.isaac.core.utils.extensions import enable_extension
# from omni.isaac.core.utils.carb import set_carb_setting

# # settings interface
# carb_settings = carb.settings.get_settings()
# # set values
# set_carb_setting(carb_settings, "/app/livestream/enabled", True)
# set_carb_setting(carb_settings, "/app/window/drawMouse", True)
# set_carb_setting(carb_settings, "/app/livestream/proto", "ws")
# set_carb_setting(carb_settings, "/app/livestream/websocket/framerate_limit", 120)
# set_carb_setting(carb_settings, "/app/livestream/logLevel", "debug")
# set_carb_setting(carb_settings, "/ngx/enabled", False)
# # enable extensions for live stream
# enable_extension("omni.kit.livestream.native")
# enable_extension("omni.services.streaming.manager")

import carb
import numpy as np
import omni.appwindow  # Contains handle to keyboard
from omni.isaac.core import World
from omni.isaac.core.utils.prims import define_prim, get_prim_at_path
from omni.isaac.nucleus import get_assets_root_path
from hybriped.wheeled_hybriped_rough_velrl import *
from omni.isaac.sensor import Camera
from omni.isaac.lab.utils.timer import Timer
import omni.isaac.core.utils.numpy.rotations as rot_utils
import torch
# Enable ROS 2 bridge if not already enabled
enable_extension("omni.isaac.ros2_bridge")

class Hybriped_runner(object):
    def __init__(self, physics_dt, render_dt, perception, gait, fallen=False) -> None:
        """
        creates the simulation world with preset physics_dt and render_dt and creates an anymal robot inside the warehouse

        Argument:
        physics_dt {float} -- Physics downtime of the scene.
        render_dt {float} -- Render downtime of the scene.

        """
        self.physics_dt = physics_dt
        self._world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=render_dt)

        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")

        if not perception:
            # spawn warehouse scene
            prim = define_prim("/World/Warehouse", "Xform")
            asset_path = assets_root_path + "/Isaac/Environments/Simple_Warehouse/warehouse.usd"
            #asset_path = assets_root_path + "/Isaac/Environments/Hospital/hospital.usd"
        else:
            prim = define_prim("/World/terrain", "Xform")
            asset_path = "/home/zetans/Desktop/rl_hybriped/assets/usd/terrains/terrainv2.usd"
        
        # prim = define_prim("/World/Warehouse", "Xform")
        # asset_path = assets_root_path + "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
        
        prim.GetReferences().AddReference(asset_path)
        self.perception = perception

        if fallen:
            orientation = np.array([0, 1, 0, 0])
        else:
            orientation = None

        self.hybriped = WheeledHybripedRough(
            prim_path="/World/wheeled_hybriped",
            name="wheeled_hybriped",
            position=np.array([-0.5, 0, 0.75]),
            orientation=orientation,
            perception=perception,
            gait=gait
        )

        self._base_command = np.zeros(3)

        # bindings for keyboard to command
        self._input_keyboard_mapping = {
            # forward command
            "UP": [0.0, 1.0, 0.0],
            # back command
            "DOWN": [0.0, -1.0, 0.0],
            # left command
            "RIGHT": [1.0, 0.0, 0.0],
            # right command
            "LEFT": [-1.0, 0.0, 0.0],
            # yaw command (positive)
            "N": [0.0, 0.0, 1.0],
            # yaw command (negative)
            "M": [0.0, 0.0, -1.0]
        }
        self.transition_command = "X"
        self.recovery_command = "R"
        self.needs_reset = False
        self.first_step = True

    def setup(self) -> None:
        """
        Set up keyboard listener and add physics callback

        """
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._sub_keyboard_event)
        self._world.add_physics_callback("anymal_advance", callback_fn=self.on_physics_step)

    def on_physics_step(self, step_size) -> None:
        """
        Physics call back, initialize robot (first frame) and call robot advance function to compute and apply joint torque

        """
        if self.first_step:
            self.hybriped.initialize()
            self.first_step = False
        elif self.needs_reset:
            self._world.reset(True)
            self.needs_reset = False
            self.first_step = True
        else:
            if not self.hybriped.recovery_mode:
                #print(self._base_command)
                self.hybriped.advance(step_size, self._base_command)
            else:
                self.hybriped.recover()

    def run(self) -> None:
        """
        Step simulation based on rendering downtime

        """
        step_count = 0
        # change to sim running
        
        while simulation_app.is_running():

            if self.perception:
                if step_count % 250 == 0:
                    self.hybriped.height_scanner.reset()
                    step_count = 0

            self._world.step(render=True)
            
            if self.perception:
                # Update the ray-caster
                with Timer(
                    f"Ray-caster update with {4} x {self.hybriped.height_scanner.num_rays} rays with max height of"
                    f" {torch.max(self.hybriped.height_scanner.data.pos_w).item():.2f}"
                ):
                    self.hybriped.height_scanner.update(dt=self.physics_dt, force_recompute=True)

            if self._world.is_stopped():
                self.needs_reset = True
            step_count += 1
        return

    def _sub_keyboard_event(self, event, *args, **kwargs) -> bool:
        """
        Keyboard subscriber callback to when kit is updated.

        """
        # when a key is pressed for released  the command is adjusted w.r.t the key-mapping
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # on pressing, the command is incremented
            if self.hybriped.locomotion_mode:
                if event.input.name in self._input_keyboard_mapping:
                    self._base_command += np.array(self._input_keyboard_mapping[event.input.name])

            if event.input.name==self.transition_command:
                if self.hybriped.locomotion_mode is None:
                    self.hybriped.locomotion_mode = 0
                self.hybriped.locomotion_mode = 1-self.hybriped.locomotion_mode
            
            if event.input.name==self.recovery_command:
                self.hybriped.recovery_mode = 1-self.hybriped.recovery_mode

        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            # on release, the command is decremented
            if self.hybriped.locomotion_mode:
                if event.input.name in self._input_keyboard_mapping:
                    self._base_command -= np.array(self._input_keyboard_mapping[event.input.name])
        
        if not self.hybriped.locomotion_mode:
            if event.type == carb.input.KeyboardEventType.KEY_REPEAT:
                if event.input.name in self._input_keyboard_mapping:
                    self._base_command += np.array(self._input_keyboard_mapping[event.input.name])*0.1

        return True


def main():
    """
    Parse arguments and instantiate the ANYmal runner

    """

    physics_dt = 1 / 800.0 # (1/(200*decimation)) (1/200=0.005=dt -> isaac gym)
    render_dt = 1 / 60.0
    perception = True
    gait = "rabbit"
    fallen = False

    runner = Hybriped_runner(physics_dt=physics_dt, render_dt=render_dt, perception=perception, gait=gait, fallen=fallen)
    camera = Camera(
        prim_path="/World/wheeled_hybriped/quadruped/base_link/camera",
        position=np.array([-3.11, -1.87, 1.0]),
        frequency=20,
        resolution=(256, 256),
        orientation=rot_utils.euler_angles_to_quats(np.array([0, 0, 0]), degrees=True),
    )
    camera.initialize()
    simulation_app.update()
    camera.initialize()

    freq = 30
    
    
    simulation_app.update()
    runner.setup()
    simulation_app.update()
    runner._world.reset()
    simulation_app.update()
    #publish_rgb(camera, freq)
    publish_pointcloud_from_depth(camera, freq)
    runner.run()
    simulation_app.close()


if __name__ == "__main__":
    main()
