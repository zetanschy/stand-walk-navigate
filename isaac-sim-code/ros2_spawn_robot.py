from isaacsim import SimulationApp

# Launch Isaac Sim (set headless=True for CLI use)
simulation_app = SimulationApp({"headless": False})

import numpy as np
from omni.isaac.core import World
from omni.isaac.core.utils.prims import define_prim
from omni.isaac.nucleus import get_assets_root_path
from hybriped import Hybriped  # Make sure this is in your PYTHONPATH

def main():
    # Define physics and rendering time steps
    physics_dt = 1 / 800.0
    render_dt = 1 / 60.0

    # Create world
    world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=render_dt)

    # Load warehouse environment
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        raise RuntimeError("Nucleus asset path not found")

    warehouse_path = assets_root_path + "/Isaac/Environments/Simple_Warehouse/warehouse.usd"
    warehouse_prim = define_prim("/World/Warehouse", "Xform")
    warehouse_prim.GetReferences().AddReference(warehouse_path)

    # Spawn Hybriped robot
    hybriped = Hybriped(prim_path="/World/Hybriped", name="Hybriped", position=np.array([0.0, 0.0, 0.6]))

    first_step = True

    # Simulation loop
    while simulation_app.is_running():
        world.step(render=True)

        if world.is_playing():
            if first_step:
                hybriped.initialize()
                first_step = False
            hybriped.advance(physics_dt, np.zeros(3))  # Zero velocity by default

    simulation_app.close()

if __name__ == "__main__":
    main()
