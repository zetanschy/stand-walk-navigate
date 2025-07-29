# Stand, Walk, Navigate
### Recovery-Aware Visual Navigation on a Low-Cost Wheeled Quadruped

[![arXiv](https://img.shields.io/badge/arXiv-2510.23902-b31b1b.svg)](https://arxiv.org/abs/2510.23902)
IROS 2025 Workshop on Wheeled-Legged Robotics

Reinforcement-learning policies for locomotion and fall recovery on a low-cost
wheeled-legged robot, plus an autonomous-navigation stack (Nav2 + nvblox) that
drives the trained policy in Isaac Sim.

## Demo

| Locomotion | Navigation |
|:---:|:---:|
| <img src="docs/media/out_loco.gif" width="420"> | <img src="docs/media/nav.gif" width="420"> |
| RL velocity policy on rough terrain | NAV2 + nvblox in Isaac Sim |

## Architecture

NAV2 decides *where* to go; the trained RL locomotion policy decides *how* to move the
wheeled-legged body to hit the commanded velocity — in a closed perception → planning →
control → simulation loop. Full breakdown in [navigation/README.md](navigation/README.md#architecture).

![Navigation architecture](docs/media/Diagram.png)

## Modules

| Module | What it does | Built on |
|---|---|---|
| [`learning/`](learning/) | Train locomotion (velocity) and fall-recovery policies with PPO | [IsaacLab](https://github.com/isaac-sim/IsaacLab) + [robot_lab](https://github.com/fan-ziqi/robot_lab) + `rsl_rl` |
| [`navigation/`](navigation/) | NAV2 path planning over an nvblox map with VSLAM odometry, driving the trained policy in Isaac Sim | [Isaac ROS](https://github.com/NVIDIA-ISAAC-ROS) (nvblox, VSLAM) + ROS 2 Humble |

```
stand-walk-navigate/
├── learning/        # RL training overlays for IsaacLab + robot_lab + best_models/ (Git LFS)
├── navigation/      # Isaac ROS NAV2 workspace + Isaac Sim integration scripts
├── assets/          # URDF + meshes, USD robots and scenes, maps, CAD drawings (Git LFS)
└── docs/commands.md # full command reference for both modules
```

## Quick start

This repo holds custom code only — install each module onto its framework:

```bash
# Learning: overlay onto an IsaacLab checkout
ISAACLAB_PATH=/path/to/IsaacLab ./learning/install.sh

# Navigation: clone the NVIDIA Isaac ROS packages + overlay custom config
./navigation/setup.sh      # ISAAC_ROS_WS + `docker_thesis` alias
```

See each module's `README.md` for details, and [docs/commands.md](docs/commands.md) for the
full train / play / eval / navigation command reference.

## Main commands

The headline workflow (full reference in [docs/commands.md](docs/commands.md)):

```bash
# --- Simulation: load the robot in Isaac Sim with the ROS 2 bridge ---
cd ~/.local/share/ov/pkg/isaac-sim-4.2.0 && ./python.sh hybriped/launch_nav.py

# --- Train locomotion (velocity, robot_lab) — run from the robot_lab checkout ---
python scripts/rsl_rl/base/train.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"

# --- Train recovery (IsaacLab) — run from the IsaacLab checkout ---
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Flat-Wheeled-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"

# --- Play the best models (checkpoints in learning/best_models/ — see its README) ---
# Locomotion (robot_lab checkout):
python scripts/rsl_rl/base/rough_test_play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run 2025-09-06_11-37-51 --terrain-type stairs --direction up --num_envs 100 --cmd-speed 0.75
# Recovery (IsaacLab checkout):
python scripts/reinforcement_learning/rsl_rl/rough_recovery_play.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-LoadPoses-v0 --kit_args="--/physics/collisionApproximateCylinders=true" --num_envs=100 --load_run 2025-10-06_21-39-02

# --- Navigation (inside the `docker_thesis` dev container) ---
ros2 launch nvblox_examples_bringup isaac_sim_example.launch.py
ros2 launch nvblox_examples_bringup isaac_sim_visual_slam.launch.py   # enable_imu_fusion:=True for IMU
```

## Assets & Git LFS

Robot descriptions (`.usd`, `.stl`, `.obj`, `.dae`, textures, map images) live in
[`assets/`](assets/) and are tracked with **Git LFS** — install it before cloning:

```bash
git lfs install
git clone <repo-url>
```

## What lives outside this repo

To keep the repo small and reviewable, the following are **not** vendored (each module
README records where to get them):

- **Frameworks** — IsaacLab; NVIDIA `isaac_ros_nvblox`, `isaac_ros_visual_slam`,
  `isaac_ros_common`, `pointcloud_to_laserscan`; the Isaac Sim install.
- **Large generated data** — recovery pose datasets (`*collected_poses.json`, ~147 MB each)
  and nvblox voxel / VSLAM-pointcloud databases (`*.mdb`, ~239 MB).
