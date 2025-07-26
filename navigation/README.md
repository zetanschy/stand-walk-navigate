# Navigation module — NAV2 + Isaac Sim

Autonomous navigation for the **Hybriped** robot: a trained locomotion policy drives the
robot in Isaac Sim while [NAV2](https://navigation.ros.org/) plans paths over an
[nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox) 3D reconstruction, with
visual-inertial odometry from
[Isaac ROS Visual SLAM](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam).
Everything ROS runs inside the Isaac ROS dev container.

This module contains **only the custom files** — the large NVIDIA Isaac ROS packages are
cloned by `setup.sh`, not vendored.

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
    ├── lab_wheeled.py, lab_recovery.py               # HybripedLab / RecoveryLab classes (imported by launchers)
    ├── eval_nav.py, eval_plot.ipynb                  # nav trajectory eval + figures
    ├── script_load_controller_ros2.py               # OmniGraph script-node controller loaded BY a USD
    ├── hybriped.py, hybriped_lab.py                 #   classes referenced from the USD / controller
    └── commands_reference.txt                        # nav command notes (odom / mapping / map-saving)
```

> **`script_load_controller_ros2.py`, `hybriped.py`, and `hybriped_lab.py` keep their
> original filenames on purpose** — a scene USD embeds an OmniGraph *script node* that loads
> the controller **by exact filename**, and it imports `hybriped.py`. The launchers / eval /
> `lab_*` classes are safe to rename (nothing references them by filename from a USD).
>
> The earlier controllers `script_load_controller_ros2_lab.py`,
> `script_load_controller_ros2_lab_wheeled.py`, and `script_quat_rot_ros2.py` were **removed**
> (their USD script-node references are being updated separately). They are backed up at
> `navigation/_removed_scripts_backup/` and remain in git history.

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
