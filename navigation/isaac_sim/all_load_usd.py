import sys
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

# ✅ Parse argument for 'odom'
parser = argparse.ArgumentParser(description="Launch Isaac Sim with or without odom USD.")
parser.add_argument("--odom", action="store_true", help="Use the USD with odom enabled")
args = parser.parse_args()

# ✅ Set simulation rates
PHYSICS_DT = 1.0 / 200
SIM_DT = 1.0 / 60

# ✅ Choose USD based on --odom flag
HYBRIPED_STAGE_PATH = "/World"
if args.odom:
    HYBRIPED_USD_PATH = os.path.join(ASSETS_DIR, "urdf/hybriped_realsense/final_v2_nvbloxWorking_lab_origin0_imu_corrected.usd")
else:
    HYBRIPED_USD_PATH = os.path.join(ASSETS_DIR, "urdf/hybriped_realsense/final_v2_nvbloxWorking_lab_origin0_imu_corrected_wo_odom.usd")

# ✅ Config
CONFIG = {
    "renderer": "RayTracedLighting",
    "headless": False,
    "physics_dt": PHYSICS_DT,
    "sim_dt": SIM_DT,
    "ros2_bridge": True
}

# ✅ Launch Isaac Sim
simulation_app = SimulationApp(CONFIG)

# Isaac Sim core imports
import carb
import omni.graph.core as og
import usdrt.Sdf
from pxr import Gf
from omni.isaac.core import SimulationContext
from omni.isaac.core.utils import extensions, prims, rotations, stage, viewports

# ✅ Explicitly enable ROS 2 bridge extension
extensions.enable_extension("omni.isaac.ros2_bridge")

# ✅ Initialize simulation context
simulation_app.update()
simulation_context = SimulationContext(physics_dt=PHYSICS_DT, rendering_dt=SIM_DT, stage_units_in_meters=1.0)

# ✅ Set camera view
viewports.set_camera_view(
    eye=np.array([1.5, 1.5, 1.0]),
    target=np.array([0, 0, 0.5])
)

# ✅ Load your robot USD
prims.create_prim(
    HYBRIPED_STAGE_PATH,
    "Xform",
    usd_path=HYBRIPED_USD_PATH,
)

simulation_app.update()

# ✅ Start simulation
simulation_context.initialize_physics()
simulation_context.play()

while simulation_app.is_running():
    simulation_context.step(render=True)

# ✅ Clean shutdown
simulation_context.stop()
simulation_app.close()
