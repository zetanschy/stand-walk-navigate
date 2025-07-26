# Hybriped Isaac Sim launcher with optional odom USD
# Uses HybripedRunner from hybriped_lab_teleop_wheeled

import os
import argparse
import numpy as np
from isaacsim import SimulationApp

# Repo assets dir, resolved relative to this script's real path (handles the symlink that
# setup.sh creates in the Isaac Sim folder). Override with RL_HYBRIPED_ASSETS if needed.
ASSETS_DIR = os.environ.get(
    "RL_HYBRIPED_ASSETS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "assets"),
)
# -------------------- CLI Arguments --------------------
parser = argparse.ArgumentParser(description="Run Hybriped in Isaac Sim with optional odom USD.")
parser.add_argument("--odom", action="store_true", help="Use the USD with odom enabled")
args = parser.parse_args()

# -------------------- Config --------------------
PHYSICS_DT = 1.0 / 200.0
RENDER_DT = 1.0 / 60.0

CONFIG = {
    "renderer": "RayTracedLighting",
    "headless": False,
    "physics_dt": PHYSICS_DT,
    "sim_dt": RENDER_DT,
    "ros2_bridge": True
}

# -------------------- Launch Isaac Sim --------------------
simulation_app = SimulationApp(CONFIG)

# -------------------- Isaac Sim Imports --------------------
import carb
from omni.isaac.core import World
from omni.isaac.core.utils import prims, extensions, viewports
from omni.isaac.nucleus import get_assets_root_path
from hybriped_lab_wheeled import HybripedLab
import omni.appwindow

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class CmdVelSubscriber(Node):
    """ROS 2 node that listens to /cmd_vel and updates robot base command."""
    def __init__(self, runner):
        super().__init__("hybriped_cmdvel_subscriber")
        self.runner = runner
        self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)

    def cmd_vel_callback(self, msg: Twist):
        # Map geometry_msgs/Twist to [vx, vy, yaw_rate]
        self.runner._base_command = np.array([
            msg.linear.x,   # forward/backward
            msg.linear.y,   # left/right (if you support strafing)
            msg.angular.z   # yaw rate
        ], dtype=float)


class HybripedRunner:
    def __init__(self, physics_dt, render_dt):
        self._world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=render_dt,
        )

        # Camera view
        viewports.set_camera_view(
            eye=np.array([1.5, 1.5, 1.0]),
            target=np.array([0, 0, 0.5]),
        )

        # Attach robot interface
        self._robot = HybripedLab(
            prim_path="/World/hybriped",
            name="hybriped",
            position=np.array([0, 0, 0.05]),
            # orientation=np.array([0, 0, 1, 0])
        )

        self._base_command = np.zeros(3)
        self.needs_reset = False
        self.first_step = True

        # ROS 2
        rclpy.init()
        self._ros_node = CmdVelSubscriber(self)

    def setup(self):
        self._world.add_physics_callback("advance", self.on_physics_step)

    def on_physics_step(self, step_size):
        if self.first_step:
            self._robot.initialize()
            self.first_step = False
        elif self.needs_reset:
            self._world.reset(True)
            self.needs_reset = False
            self.first_step = True
        else:
            # Uses updated _base_command from /cmd_vel
            self._robot.advance(step_size, self._base_command)

        # Spin ROS2 node (non-blocking)
        rclpy.spin_once(self._ros_node, timeout_sec=0.0)

    def run(self):
        while simulation_app.is_running():
            self._world.step(render=True)
            if self._world.is_stopped():
                self.needs_reset = True

        # Cleanup
        self._ros_node.destroy_node()
        rclpy.shutdown()


# Enable ROS2 bridge explicitly
extensions.enable_extension("omni.isaac.ros2_bridge")

# -------------------- Choose USD --------------------
# HYBRIPED_USD_PATH = "/home/zetans/Desktop/rl_hybriped/assets/urdf/hybriped_realsense/final_v2_nvbloxWorking_lab_origin0_imu_corrected_wo_odom_wheeled.usd"
HYBRIPED_USD_PATH = os.path.join(ASSETS_DIR, "urdf/hybriped_realsense/wheeled_env_full_obstaclesv2.usd")

# -------------------- Main --------------------
def main():

    # Load chosen Hybriped USD
    prims.create_prim("/World", "Xform", usd_path=HYBRIPED_USD_PATH)

    # Camera view
    viewports.set_camera_view(
        eye=np.array([1.5, 1.5, 1.0]),
        target=np.array([0, 0, 0.5])
    )

    # ✅ Use your existing runner
    runner = HybripedRunner(PHYSICS_DT, RENDER_DT)

    simulation_app.update()
    runner.setup()
    simulation_app.update()
    runner._world.reset()
    simulation_app.update()

    runner.run()
    simulation_app.close()


if __name__ == "__main__":
    main()
