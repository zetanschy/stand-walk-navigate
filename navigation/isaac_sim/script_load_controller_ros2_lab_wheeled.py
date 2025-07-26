import numpy as np
import sys

# Make sure we can import the Hybriped class
hybriped_path = "/home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped"
if hybriped_path not in sys.path:
    sys.path.append(hybriped_path)

from hybriped_lab_wheeled import HybripedLab
from omni.isaac.core import World

def setup(db: og.Database):
    # Called once at graph startup
    db.internal_state.hybriped = HybripedLab(prim_path="/World/wheeled_legged", position=np.array([0, 0.0, 0.1]))#, orientation=np.array([0.7071068, 0, 0, 0.7071068]))
    db.internal_state.initialized = False


def compute(db: og.Database):
    # Called every tick
    hybriped = db.internal_state.hybriped
    initialized = db.internal_state.initialized

    vx = db.inputs.linear_x
    vy = db.inputs.linear_y
    wz = db.inputs.angular_z
    
    if hybriped is not None:
        if not initialized:
            try:
                hybriped.initialize()
                db.internal_state.initialized = True
            except Exception as e:
                db.log_error(f"[Hybriped Init Error] {e}")
                return
        hybriped.advance(None, np.array([vx, vy, wz]))


def cleanup(db: og.Database):
    # Called on graph stop/reset
    db.internal_state.hybriped = None
    db.internal_state.initialized = False
