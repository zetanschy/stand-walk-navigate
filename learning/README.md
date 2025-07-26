# Learning module — RL training

Reinforcement-learning policies for the **Hybriped** wheeled-legged robot: locomotion
(velocity tracking) and fall **recovery**, trained with `rsl_rl` (PPO).

This module is **custom code only** — it *overlays* onto two external frameworks rather than
vendoring them:

| Overlay | Framework | Provides |
|---|---|---|
| `isaaclab/` | [IsaacLab](https://github.com/isaac-sim/IsaacLab) | robot configs, recovery tasks, velocity tasks, recovery/eval scripts |
| `robot_lab/` | [robot_lab](https://github.com/fan-ziqi/robot_lab) (a fork, layered into IsaacLab) | the `RobotLab-*` velocity-locomotion tasks + terrain-eval scripts |

## Layout

```
learning/
├── install.sh                     # overlay BOTH targets (see Setup)
├── isaaclab/                      # → IsaacLab checkout
│   ├── source/                    # mirrors IsaacLab's source/ tree (custom files only)
│   │   ├── isaaclab_assets/.../robots/{hybriped.py, hybriped_wheeled.py}
│   │   └── isaaclab_tasks/.../manager_based/
│   │       ├── locomotion/velocity/config/hybriped/        # legged variant
│   │       └── locomotion_wheeled/                         # wheeled variant + recovery tasks
│   ├── scripts/rsl_rl/            # recovery_play, rough_recovery_play, collect_rough_init_poses,
│   │                             #   actor_critic_conv2d, on_policy_runner_conv2d
│   └── patches/isaaclab_upstream.patch      # edits to 13 stock IsaacLab files
└── robot_lab/                     # → robot_lab checkout
    ├── source/robot_lab/.../config/wheeled/hybriped/        # RobotLab Hybriped task
    ├── scripts/rsl_rl/base/       # eval, *_test_play, speed/constant-speed eval, terrain-gen, utils/
    └── patches/robot_lab_upstream.patch     # edits to 5 stock robot_lab files
```

Stock scripts with local edits (`train.py`, `play.py`, `rsl_rl_utils.py`, …) are **not**
duplicated — their changes are in the respective patch.

## Setup

```bash
git clone https://github.com/isaac-sim/IsaacLab          # if needed
git clone https://github.com/fan-ziqi/robot_lab IsaacLab/robot_lab   # for RobotLab-* tasks

ISAACLAB_PATH=/path/to/IsaacLab ./install.sh             # overlays both + applies patches
# ROBOT_LAB_PATH defaults to $ISAACLAB_PATH/robot_lab; override if elsewhere.
# add --symlink to keep edits in this repo live in the checkout.
```

**Dependency:** the robot_lab Hybriped task does `from isaaclab_assets import WHEELED_HYBRIPED_CFG`
— that symbol comes from the IsaacLab overlay (`hybriped_wheeled.py` + the robots `__init__.py`
patch), so install both. Tasks self-register via `gym.register` and IsaacLab/robot_lab's
recursive package import — no extra glue needed.

### Asset paths (known caveat)

`isaaclab/source/.../robots/hybriped.py` and `hybriped_wheeled.py` **hard-code** USD paths
under `/home/zetans/Desktop/rl_hybriped/assets/...`. Those files also live in this repo's
[`../assets/`](../assets). Per the project decision, code is **not modified** — point the
hard-coded path at the repo assets instead:

```bash
ln -s "$(git rev-parse --show-toplevel)/assets" /home/zetans/Desktop/rl_hybriped/assets
```

## Registered task IDs

**IsaacLab — wheeled** (`locomotion_wheeled`):
- `Isaac-Velocity-Flat-Wheeled-Hybriped-v0`, `Isaac-Velocity-Rough-Wheeled-Hybriped-v0`
- `Isaac-Velocity-Camera-Rough-Wheeled-Hybriped-v0` (vision)
- `Isaac-Recovery-Flat-Wheeled-Hybriped-v0`, `Isaac-Recovery-Rough-Wheeled-Hybriped-v0`
- `Isaac-Recovery-Rough-Wheeled-Hybriped-LoadPoses-v0` (pose-curriculum)
- each + a `-Play-v0` variant

**IsaacLab — legged** (`locomotion/velocity/config/hybriped`):
- `Isaac-Velocity-Flat-Hybriped-v0`, `Isaac-Velocity-Rough-Hybriped-v0` (+ `-Play-v0`)

**robot_lab** (`tasks/.../config/wheeled/hybriped`):
- `RobotLab-Isaac-Velocity-Flat-Hybriped-v0`, `RobotLab-Isaac-Velocity-Rough-Hybriped-v0`

## Commands

See [../docs/commands.md](../docs/commands.md) for the full reference. IsaacLab tasks run from
the IsaacLab checkout (`scripts/reinforcement_learning/rsl_rl/...`); RobotLab tasks run from the
robot_lab checkout (`scripts/rsl_rl/base/...`).

```bash
# Recovery (flat) — IsaacLab
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Flat-Wheeled-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"

# Pose curriculum — IsaacLab
python scripts/reinforcement_learning/rsl_rl/collect_rough_init_poses.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-v0 --num_envs=1000 --total_poses=100000 --headless
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-LoadPoses-v0 --kit_args="--/physics/collisionApproximateCylinders=true"

# Velocity locomotion + terrain eval — robot_lab
python scripts/rsl_rl/base/train.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"
python scripts/rsl_rl/base/rough_test_play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run <run> --terrain-type slope --direction down --num_envs 64 --cmd-speed 0.75 --num_eps 1000 --headless
```

## External (not in this repo)

- **Frameworks** — IsaacLab and robot_lab (clone URLs above).
- **Trained checkpoints / `logs/` / `outputs/`** — out of git. They live in each checkout's
  `logs/rsl_rl/` (e.g. robot_lab's `logs/rsl_rl/hybriped_rough/<run>`) and `outputs/`. The
  curated "best" policies were previously committed under the old `isaac-sim-code/models/`
  (recoverable from git history; also in `~/.local/share/ov/pkg/isaac-sim-4.2.0/hybriped/models/`).
- **Pose datasets** — `collected_poses.json`, `easier_collected_poses.json` (~147 MB each),
  produced by `collect_rough_init_poses.py`.
