# rl_hybriped

Software for **Hybriped**, a wheeled-legged robot: reinforcement-learning policies for
locomotion and fall recovery, and an autonomous-navigation stack that drives a trained
policy in simulation. This repository is the single, consolidated home for the project's
**custom** code. The large third-party frameworks it depends on (IsaacLab, NVIDIA Isaac ROS,
Isaac Sim) stay external and are reconstructed by per-module setup scripts.

## Modules

| Module | What it does | Built on |
|---|---|---|
| [`learning/`](learning/) | Train locomotion (velocity) and fall-recovery policies with PPO | [IsaacLab](https://github.com/isaac-sim/IsaacLab) + [robot_lab](https://github.com/fan-ziqi/robot_lab) + `rsl_rl` |
| [`navigation/`](navigation/) | NAV2 path planning over an nvblox map with VSLAM odometry, driving the trained policy in Isaac Sim | [Isaac ROS](https://github.com/NVIDIA-ISAAC-ROS) (nvblox, VSLAM) + ROS 2 Humble |

```
rl_hybriped/
├── learning/        # RL training overlays for IsaacLab + robot_lab (custom code + patches)
├── navigation/      # Isaac ROS NAV2 workspace + Isaac Sim integration scripts
├── assets/          # shared robot descriptions: URDF, USD, meshes, maps (Git LFS)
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
cd ~/.local/share/ov/pkg/isaac-sim-4.2.0 && ./python.sh hybriped/all_load_usd.py

# --- Train locomotion (velocity, robot_lab) — run from the robot_lab checkout ---
python scripts/rsl_rl/base/train.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"

# --- Train recovery (IsaacLab) — run from the IsaacLab checkout ---
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Flat-Wheeled-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"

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

> The current asset files were converted to LFS pointers in this reorganization. The
> pre-reorg history still contains them as plain blobs; to shrink that, a one-time
> `git lfs migrate import` (history rewrite + force-push) can be run later.

## What lives outside this repo

To keep the repo small and reviewable, the following are **not** vendored (each module
README records where to get them):

- **Frameworks** — IsaacLab; NVIDIA `isaac_ros_nvblox`, `isaac_ros_visual_slam`,
  `isaac_ros_common`, `pointcloud_to_laserscan`; the Isaac Sim install.
- **Trained checkpoints**, `logs/`, `outputs/` — produced by training.
- **Large generated data** — recovery pose datasets (`*collected_poses.json`, ~147 MB each)
  and nvblox voxel / VSLAM-pointcloud databases (`*.mdb`, ~239 MB).

## Notes

- The `learning/` robot configs hard-code USD paths under
  `/home/zetans/Desktop/rl_hybriped/assets/` — see [learning/README.md](learning/README.md#asset-paths-known-caveat).
- The previous Isaac Gym version of this project was removed during consolidation; it
  remains recoverable from git history.
