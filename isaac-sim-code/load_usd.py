import asyncio
import numpy as np
from omni.isaac.core.world import World
from omni.isaac.core.articulations import ArticulationView
from omni.isaac.core.utils.nucleus import get_assets_root_path
from omni.isaac.core.utils.stage import add_reference_to_stage

async def example():
    if World.instance():
        World.instance().clear_instance()
    world=World()
    await world.initialize_simulation_context_async()
    world.scene.add_default_ground_plane()

    # add franka articulations
    asset_path = get_assets_root_path() + "/Isaac/Robots/Franka/franka_alt_fingers.usd"
    add_reference_to_stage(usd_path=asset_path, prim_path="/World/Franka_1")
    add_reference_to_stage(usd_path=asset_path, prim_path="/World/Franka_2")

    # batch process articulations via an ArticulationView
    frankas_view = ArticulationView(prim_paths_expr="/World/Franka_[1-2]", name="frankas_view")
    world.scene.add(frankas_view)
    await world.reset_async()
    # set root body poses
    new_positions = np.array([[-1.0, 1.0, 0], [1.0, 1.0, 0]])
    frankas_view.set_world_poses(positions=new_positions)
    # set the joint positions for each articulation
    frankas_view.set_joint_positions(np.array([[1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
                                                    [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]]))
asyncio.ensure_future(example())
_ = self._compute_observation(command)
            joint_torques = self.map_dofs_gym_to_sim(self.compute_torques(np.zeros(12)))
            wheel_torques = self.compute_wheel_torques(np.zeros(4))
            
            dof_torques = np.concatenate((joint_torques, wheel_torques))

            self.robot.set_joint_efforts(dof_torques)