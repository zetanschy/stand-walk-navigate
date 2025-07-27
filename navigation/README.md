# Navigation module — NAV2 + Isaac Sim

Autonomous navigation for the **Hybriped** robot: a trained locomotion policy drives the
robot in Isaac Sim while [NAV2](https://navigation.ros.org/) plans paths over an
[nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox) 3D reconstruction, with
visual-inertial odometry from
[Isaac ROS Visual SLAM](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam).
Everything ROS runs inside the Isaac ROS dev container.

This module contains **only the custom files** — the large NVIDIA Isaac ROS packages are
cloned by `setup.sh`, not vendored.

## Architecture

![Navigation architecture](../docs/media/Diagram.png)

The system is a closed perception → planning → control → simulation loop:

1. **Isaac Sim** simulates the robot in the warehouse and streams a **depth camera** feed.
2. **Visual SLAM** (`isaac_ros_visual_slam`) consumes the depth/stereo stream and the map
   server's **landmarks / pose-graph** to produce the robot's **localization** (odometry + pose).
3. **3D Reconstruction** (`nvblox`) fuses the same depth feed into a 3D voxel map, exposed to
   NAV2 as the **local costmap** (obstacles for local planning).
4. **Map server** provides the prebuilt occupancy map as NAV2's **global costmap**.
5. **NAV2** plans using global costmap + localization + local costmap and emits **velocity
   commands** (`/cmd_vel`: vx, vy, ωz).
6. **Locomotion policy** (the trained RL policy) takes the velocity command plus the robot's
   **observations** and outputs **joint torques** — turning a high-level velocity goal into
   the gaited leg/wheel motion that actually moves the wheeled-legged robot.
7. Those torques drive the robot in **Isaac Sim**, which produces the next observations and
   depth frame — closing the loop.

In short: NAV2 decides *where* to go; the RL locomotion policy decides *how* to move the body
to achieve the commanded velocity. This is what makes the stack work on a wheeled-legged robot
rather than a simple differential-drive base (hence the **Omni** motion model in `hybriped.yaml`).

## Layout

```
navigation/
├── setup.sh                   # clone NVIDIA repos + overlay custom files
├── docker/env.sh              # ISAAC_ROS_WS + `docker_thesis` alias
├── ros2_ws/src/
│   ├── carter_navigation/     # custom NAV2 package (launch, params, maps, rviz) — full copy
│   └── nvblox_overlay/        # files that belong INSIDE nvblox_examples_bringup:
│       └── nvblox_examples_bringup/config/
│           ├── navigation/hybriped.yaml          # Omni-drive NAV2 + MPPI tuned for Hybriped
│           └── map/{fabric,map_full}/{map.yaml,map.png}, full_warehouse_origin0.yaml
└── isaac_sim/                 # Isaac Sim USD-loading & ROS-bridge scripts (run OUTSIDE the container)
    ├── launch_nav.py / launch_nav_policy.py / launch_nav_recovery.py   # launchers you run
    ├── lab_wheeled.py, lab_recovery.py, lab_legged.py   # HybripedLab(wheeled/legged) / RecoveryLab classes
    ├── eval_nav.py, eval_plot.ipynb                  # nav trajectory eval + figures
    ├── controller_ros2.py                            # OmniGraph script-node controller (imports lab_legged)
    ├── robot_legged.py                               # legacy Hybriped robot class
    └── commands_reference.txt                        # nav command notes (odom / mapping / map-saving)
```

> **`controller_ros2.py` is loaded by a USD OmniGraph *script node* by exact filename.**
> It was renamed from `script_load_controller_ros2_lab.py`, so **update that USD's
> script-node path to `controller_ros2.py`** (and it imports `lab_legged`, formerly
> `hybriped_lab`). The launchers / eval / `lab_*` / `robot_legged` files are pure Python —
> imports are kept in sync, so those are safe.
>
> The earlier controllers `script_load_controller_ros2_lab_wheeled.py` and
> `script_quat_rot_ros2.py` were **removed** (backed up at
> `navigation/_removed_scripts_backup/`, and in git history).

`hybriped.yaml` uses an **Omni** (holonomic) motion model with an MPPI controller, so the
wheeled-legged robot can strafe — see the velocity/footprint settings inside it.

## Setup

```bash
./setup.sh                                  # clone NVIDIA pkgs + overlay custom config/maps
# add ISAAC_ROS_WS + alias to your shell:
echo "source $(pwd)/docker/env.sh" >> ~/.bashrc && source ~/.bashrc
# (point ISAAC_ROS_WS at this ros2_ws, or symlink it to ~/workspaces/isaac_ros-dev)
```

`setup.sh` also **symlinks** the `isaac_sim/` scripts into the Isaac Sim install's
`hybriped/` folder, so `./python.sh hybriped/launch_nav.py` runs **this repo's** copy —
the repo is the source of truth, the scripts are no longer maintained inside the Isaac Sim
folder. (`models/` and other data already in that folder are left untouched.) Override the
install location with `ISAAC_SIM_PATH=/path ./setup.sh`.

> The scripts reference trained policies and USDs by **absolute** paths
> (`.../isaac-sim-4.2.0/hybriped/models/...`, `/home/zetans/Desktop/rl_hybriped/assets/...`).
> Those stay external — keep `models/` in place and symlink the Desktop assets path at this
> repo's [`../assets/`](../assets) (see [../learning/README.md](../learning/README.md#asset-paths-known-caveat)).

## Running (full reference in [../docs/commands.md](../docs/commands.md))

```bash
# 1. Launch the dev container
docker_thesis            # = cd $ISAAC_ROS_WS && ./src/isaac_ros_common/scripts/run_dev.sh

# 2. Outside the container — start Isaac Sim with the robot + ROS 2 bridge
cd ~/.local/share/ov/pkg/isaac-sim-4.2.0 && ./python.sh hybriped/launch_nav.py

# 3. Inside the container — nvblox + VSLAM + occupancy map (localization working)
ros2 launch nvblox_examples_bringup isaac_sim_example.launch.py
ros2 launch nvblox_examples_bringup occupancy_map_server.launch.py \
  occupancy_map_yaml_file:=$ISAAC_ROS_WS/src/isaac_ros_nvblox/nvblox_examples/nvblox_examples_bringup/config/map/fabric/map.yaml
ros2 launch nvblox_examples_bringup isaac_sim_visual_slam.launch.py   # enable_imu_fusion:=True for IMU
```

`commands_reference.txt` documents the Isaac-GT-odometry variant, the mapping workflow
(global mapping config + teleop), and how to save occupancy / VSLAM-pointcloud maps.

## External (not in this repo)

- **NVIDIA packages** — `isaac_ros_common`, `isaac_ros_nvblox`, `isaac_ros_visual_slam`,
  `pointcloud_to_laserscan` (cloned by `setup.sh`; ~1.7 GB).
- **nvblox voxel DB** — `config/map/.../data.mdb` (~239 MB) and the VSLAM pointcloud DB:
  regenerate via the mapping workflow or copy from an existing workspace.
- **Robot / scene USDs** — loaded by the `isaac_sim/` scripts; see [../assets/](../assets)
  and the Isaac Sim install dir.
