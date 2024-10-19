from isaacgym import gymapi
from legged_gym.envs.hybriped.hybriped_flat_config import *
import numpy as np
from isaacgym import gymtorch

# Initialize Isaac Gym
wheeled = 0
gym = gymapi.acquire_gym()
config = HybripedCFlatCfg()

# Create a simulator
sim_params = gymapi.SimParams()
sim_params.dt = 0.005
sim_params.substeps = 1
sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
sim_params.physx.use_gpu = 1
sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)

# add ground plane
plane_params = gymapi.PlaneParams()
plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
plane_params.static_friction = config.terrain.static_friction
plane_params.dynamic_friction = config.terrain.dynamic_friction
plane_params.restitution = config.terrain.restitution
gym.add_ground(sim, plane_params)

# create viewer
viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
    print("*** Failed to create viewer")
    quit()

# Load the quadruped asset
asset_root = "assets/urdf/hybriped/urdf"
asset_file = "hybriped_simplified_limits_cylinder.urdf"  # Update with your URDF path

asset_options = gymapi.AssetOptions()
asset_options.use_mesh_materials = True
asset_options.density = 0.001
asset_options.angular_damping = 0.
asset_options.linear_damping = 0.
asset_options.max_angular_velocity = 1000.
asset_options.max_linear_velocity = 1000.
asset_options.armature = 0.
asset_options.thickness = 0.01

#asset_options.fix_base_link = True

quadruped_asset = gym.load_asset(sim, asset_root, asset_file, asset_options)

# Set environment properties
num_envs = 4
spacing = 2.0
envs = []
actors = []

# Control parameters
num_dofs = gym.get_asset_dof_count(quadruped_asset)
dof_states = np.zeros(num_dofs, dtype=gymapi.DofState.dtype)
dof_props = gym.get_asset_dof_properties(quadruped_asset)
dof_positions = dof_states['pos']

# Set the stiffness and damping for each DOF
dof_props['stiffness'][:] = [100.0 for _ in range(num_dofs)]  # Assign stiffness
dof_props['damping'][:] = [4.0 for _ in range(num_dofs)]      # Assign damping

# Get default DOF properties for the quadruped
dof_names = gym.get_asset_dof_names(quadruped_asset)
wheel_info = [(idx, name) for (idx, name) in enumerate(dof_names) if "wheel" in name]
leg_info = [(idx, name) for (idx, name) in enumerate(dof_names) if "wheel" not in name]
for idx, name in leg_info:
    dof_props['driveMode'][idx] = gymapi.DOF_MODE_POS
    dof_positions[idx] = config.init_state.default_joint_angles[name]
for idx, name in wheel_info:
    dof_props['driveMode'][idx] = gymapi.DOF_MODE_VEL  # Velocity mode
    dof_props['damping'][idx] = 15.0  # No damping for velocity control

for i in range(num_envs):
    # Create environment
    env = gym.create_env(sim, gymapi.Vec3(-spacing, 0.0, -spacing), gymapi.Vec3(spacing, spacing, spacing), 2)
    envs.append(env)
    
    # Add quadruped asset
    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(0.0, 0.0, 1.)
    pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
    quadruped_actor = gym.create_actor(env, quadruped_asset, pose, "quadruped", i, 1)
    actors.append(quadruped_actor)

    # Apply the DOF properties back to the actor
    gym.set_actor_dof_properties(env, quadruped_actor, dof_props)

    speeds = np.full(len(wheel_info), 2).astype('f')
    gym.set_actor_dof_velocity_targets(env, quadruped_actor, speeds)

# Run the simulation
while not gym.query_viewer_has_closed(viewer):
    gym.simulate(sim)
    gym.fetch_results(sim, True)
    for i in range(num_envs):
        gym.set_actor_dof_states(envs[i], actors[i], dof_states, gymapi.STATE_POS)
        gym.set_actor_dof_velocity_targets(envs[i], actors[i], speeds)
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)
    gym.sync_frame_time(sim)
    

print("Done")

gym.destroy_viewer(viewer)
gym.destroy_sim(sim)

