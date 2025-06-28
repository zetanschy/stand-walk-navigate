from scipy.spatial.transform import Rotation as R
import numpy as np

def setup(db: og.Database):
    pass

def cleanup(db: og.Database):
    pass

def compute(db: og.Database):
    quat_in = db.inputs.quat_in
    # Convert input quaternion to scipy format
    quat = [quat_in[0], quat_in[1], quat_in[2], quat_in[3]]

    # Original rotation
    r_orig = R.from_quat(quat)

    # Rotation offset: -90° around Z
    r_offset = R.from_euler('z', 90, degrees=True)
    
    # Combine: R_new = R_offset * R_orig
    r_new = r_offset * r_orig

    # Convert back to quaternion [x, y, z, w]
    q = r_new.as_quat()

    db.outputs.quat_out = q