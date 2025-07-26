# Hybriped Isaac Sim launcher with keyboard control + X to toggle Recovery
# Uses HybripedLab and RecoveryLab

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
parser = argparse.ArgumentParser(description="Run Hybriped in Isaac Sim with keyboard control.")
parser.add_argument("--odom", action="store_true", help="Use the USD with odom enabled")  # kept for parity
args = parser.parse_args()

# -------------------- Config --------------------
PHYSICS_DT = 1.0 / 200.0
RENDER_DT  = 1.0 / 60.0

CONFIG = {
    "renderer": "RayTracedLighting",
    "headless": False,
    "physics_dt": PHYSICS_DT,
    "sim_dt": RENDER_DT,
    "ros2_bridge": False
}

# -------------------- Launch Isaac Sim --------------------
simulation_app = SimulationApp(CONFIG)

# -------------------- Isaac Sim Imports --------------------
import carb
import carb.input as cinput
import omni.appwindow
from omni.isaac.core import World
from omni.isaac.core.utils import prims, viewports, extensions
from omni.isaac.nucleus import get_assets_root_path
from hybriped_lab_wheeled import HybripedLab
from recovery_hybriped_lab_wheeled import RecoveryLab
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

extensions.enable_extension("omni.isaac.ros2_bridge")

# -------------------- Choose USD --------------------
HYBRIPED_USD_PATH = os.path.join(ASSETS_DIR, "urdf/hybriped_realsense/wheeled_env_full.usd")

# ==================== Follow Camera Helper ====================
def quat_rotate(q_wxyz, v_xyz):
    """Rotate vector v by quaternion q (w,x,y,z)."""
    w, x, y, z = q_wxyz
    v = np.array(v_xyz, dtype=float)
    qv = np.array([0.0, *v])
    # Hamilton product q * qv * q_conj
    def hmul(a, b):
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return np.array([
            aw*bw - ax*bx - ay*by - az*bz,
            aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw
        ])
    q_conj = np.array([w, -x, -y, -z])
    r = hmul(hmul(np.array([w, x, y, z]), qv), q_conj)
    return r[1:]

class FollowCamera:
    """
    Smooth third-person follow camera (Isaac Sim 4.2-friendly).
    - Computes desired 'eye' from target pose + body-frame offset
    - Looks at target + look_at_offset
    - Exponential smoothing for stability
    Toggle with 'C' (handled by runner).
    """
    def __init__(self, get_target_pose_fn, render_dt,
                 body_offset=np.array([-2.5, 0.0, 1.2]),
                 look_at_offset=np.array([0.0, 0.0, 0.5]),
                 smooth_tau=0.25):
        self._get_pose = get_target_pose_fn
        self._enabled = True
        self._body_offset = np.array(body_offset, dtype=float)
        self._look_at_offset = np.array(look_at_offset, dtype=float)
        self._alpha = 1.0 - np.exp(-render_dt / max(1e-6, smooth_tau))
        self._eye = None
        self._look = None

    def set_enabled(self, flag: bool):
        self._enabled = bool(flag)

    def enabled(self):
        return self._enabled

    def _desired_eye_look(self):
        pos_w, quat_wxyz = self._get_pose()  # pos (3,), quat (w,x,y,z)
        # offset in body frame, rotate into world:
        eye_w = pos_w + quat_rotate(quat_wxyz, self._body_offset)
        look_w = pos_w + self._look_at_offset
        return eye_w, look_w

    def update(self):
        if not self._enabled:
            return
        d_eye, d_look = self._desired_eye_look()
        if self._eye is None:
            self._eye = d_eye
            self._look = d_look
        else:
            self._eye = (1 - self._alpha) * self._eye + self._alpha * d_eye
            self._look = (1 - self._alpha) * self._look + self._alpha * d_look
        # Apply to active viewport camera
        viewports.set_camera_view(eye=self._eye, target=self._look)

# ==================== ROS 2: cmd_vel bridge ====================
class CmdVelSubscriber(Node):
    """ROS 2 node that listens to /cmd_vel and updates robot base command."""
    def __init__(self, runner):
        super().__init__("hybriped_cmdvel_subscriber")
        self.runner = runner
        self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)

    def cmd_vel_callback(self, msg: Twist):
        # Map geometry_msgs/Twist to [vx, vy, yaw_rate]
        self.runner._base_command = np.array([
            msg.linear.x,
            msg.linear.y,
            msg.angular.z
        ], dtype=float)

# ==================== Runner ====================
class HybripedRunner:
    def __init__(self, physics_dt, render_dt):
        self._world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=render_dt,
        )

        # Initial camera (will be overridden by FollowCamera each frame if enabled)
        viewports.set_camera_view(
            eye=np.array([1.5, 1.5, 1.0]),
            target=np.array([0.0, 0.0, 0.5]),
        )

        # Robot + recovery interfaces
        self._robot = HybripedLab(
            prim_path="/World/hybriped",
            name="hybriped",
            position=np.array([0.0, 0.0, 0.05]),
        )
        self.recovery = RecoveryLab(prim_path="/World/hybriped", name="hybriped", robot=self._robot.robot)

        # Follow camera: track robot base link pose
        def _get_robot_pose():
            # HybripedLab exposes .robot (Articulation); get_world_pose() -> (pos, quat_wxyz)
            p, q = self._robot.robot.get_world_pose()
            return np.array(p, dtype=float), np.array(q, dtype=float)

        self._follow_cam = FollowCamera(
            get_target_pose_fn=_get_robot_pose,
            render_dt=render_dt,
            body_offset=np.array([-3.5, 0.0, 1.3]),   # tweak to taste
            look_at_offset=np.array([0.0, 0.0, 0.5]),
            smooth_tau=0.22
        )

        # Command state (vx, vy, yaw_rate)
        self._base_command = np.zeros(3, dtype=float)

        # Modes
        self.recovery_mode = False
        self.needs_reset = False
        self.first_step  = True

        # Keyboard setup
        self._input_if = None
        self._keyboard = None
        self._kb_sub   = None
        self._setup_keyboard()

        # ROS 2
        rclpy.init()
        self._ros_node = CmdVelSubscriber(self)

    # -------------------- Keyboard --------------------
    def _setup_keyboard(self):
        try:
            appwin = omni.appwindow.get_default_app_window()
            self._input_if = cinput.acquire_input_interface()
            self._keyboard = appwin.get_keyboard()
            self._kb_sub   = self._input_if.subscribe_to_keyboard_events(
                self._keyboard, self._on_keyboard_event
            )
            carb.log_info(
                "Keyboard ready. 'X' toggles RECOVERY; 'C' toggles Follow Camera."
            )
        except Exception as e:
            carb.log_warn(f"Keyboard subscription failed: {e}")

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == cinput.KeyboardEventType.KEY_PRESS:
            key = getattr(event.input, "name", "")
            if key == "X":
                self.recovery_mode = not self.recovery_mode
                print(f"[Hybriped] Mode toggled → {'RECOVERY' if self.recovery_mode else 'DRIVE'}")
                return True
            if key == "C":
                self._follow_cam.set_enabled(not self._follow_cam.enabled())
                print(f"[Camera] Follow = {self._follow_cam.enabled()}")
                return True
        return True

    # -------------------- World loop --------------------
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
            if self.recovery_mode:
                self.recovery.advance(step_size)
            else:
                self._robot.advance(step_size, self._base_command)

        # Update follow camera once per physics step (cheap)
        self._follow_cam.update()

        # Spin ROS2 node (non-blocking)
        rclpy.spin_once(self._ros_node, timeout_sec=0.0)

    def run(self):
        while simulation_app.is_running():
            self._world.step(render=True)
            if self._world.is_stopped():
                self.needs_reset = True

        self._kb_sub = None

# -------------------- Main --------------------
def main():
    prims.create_prim("/World", "Xform", usd_path=HYBRIPED_USD_PATH)

    # Static camera view before the sim starts (follow cam takes over after first step)
    viewports.set_camera_view(
        eye=np.array([1.5, 1.5, 1.0]),
        target=np.array([0.0, 0.0, 0.5]),
    )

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
