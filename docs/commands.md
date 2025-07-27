# Command reference

Full command cheat-sheet for the Hybriped project, grouped by workflow. Paths are relative
to the relevant checkout (IsaacLab for learning; the Isaac ROS workspace / Isaac Sim install
for navigation).

---

## Learning — RL fall recovery & locomotion (run from the IsaacLab checkout)

### Flat recovery
```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Flat-Wheeled-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"
# Play
python scripts/reinforcement_learning/rsl_rl/play.py --task=Isaac-Recovery-Flat-Wheeled-Hybriped-v0 --num_envs=64 --load_run=2025-09-14_03-48-36
# Eval
python scripts/reinforcement_learning/rsl_rl/recovery_play.py --task=Isaac-Recovery-Flat-Wheeled-Hybriped-v0 --num_envs=100 --load_run=2025-09-14_03-48-36
```

### Rough recovery
```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-v0 --kit_args="--/physics/collisionApproximateCylinders=true"
# Eval
python scripts/reinforcement_learning/rsl_rl/recovery_play.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-v0 --num_envs=100
# Eval analysis
python scripts/reinforcement_learning/rsl_rl/rough_recovery_play.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-LoadPoses-v0 --kit_args="--/physics/collisionApproximateCylinders=true" --num_envs=100 --load_run 2025-10-06_21-39-02
```

### Pose-curriculum (collect → train)
```bash
# Collect rough init poses
python scripts/reinforcement_learning/rsl_rl/collect_rough_init_poses.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-v0 --num_envs=1000 --total_poses=100000 --headless
# Train on collected poses
python scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Recovery-Rough-Wheeled-Hybriped-LoadPoses-v0 --kit_args="--/physics/collisionApproximateCylinders=true"
```

### Terrains (locomotion velocity, RobotLab tasks)
```bash
# Train
python scripts/rsl_rl/base/train.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --headless --kit_args="--/physics/collisionApproximateCylinders=true"
# Test (keyboard)
python scripts/rsl_rl/base/play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run 2025-09-21_02-53-49_maxSpeed2 --keyboard
# Eval
python scripts/rsl_rl/base/test_play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run 2025-09-06_11-37-51 --terrain-type stairs --direction up --num_envs 100 --cmd-speed 0.75
# Terrain success eval
python scripts/rsl_rl/base/rough_test_play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run 2025-09-06_11-37-51 --terrain-type slope --direction down --num_envs 64 --cmd-speed 0.75 --num_eps 1000 --headless
```

### Flat (evaluation)
```bash
# Eval
python scripts/rsl_rl/base/test_play.py --task RobotLab-Isaac-Velocity-Flat-Hybriped-v0 --load_run 2025-09-05_22-26-53_torque25wheeladjustedandspeeds --terrain-type plane --num_envs 100 --cmd-speed 0.75
# Variable-speed evaluation
python scripts/rsl_rl/base/speed_test_play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run 2025-09-21_02-53-49_maxSpeed2 --terrain-type plane --num_envs 100 --cmd-axis w --cmd-min -2 --cmd-max 2 --num_eps 2000 --headless
# Constant-speed evaluation
python scripts/rsl_rl/base/constant_speed_test_play.py --task RobotLab-Isaac-Velocity-Rough-Hybriped-v0 --load_run 2025-09-06_11-37-51 --terrain-type plane --direction down --num_envs 4 --cmd-speed 1.75 --num_eps 10
```

> Note: the `scripts/rsl_rl/base/*` and `RobotLab-*` tasks come from the `robot_lab` extension
> (a separate project layered into IsaacLab), not from this repo's `learning/` overlay. See
> [../learning/README.md](../learning/README.md).

---

## Navigation — NAV2 with the trained locomotion policy

### Launch the dev container
```bash
cd $ISAAC_ROS_WS && ./src/isaac_ros_common/scripts/run_dev.sh
# or the alias:
docker_thesis
```

### Navigation with VSLAM odometry (localization working)
```bash
# Outside the container — Isaac Sim with robot + ROS 2 bridge
cd /home/zetans/.local/share/ov/pkg/isaac-sim-4.2.0
./python.sh hybriped/launch_nav.py
# Inside the container
ros2 launch nvblox_examples_bringup isaac_sim_example.launch.py
ros2 launch nvblox_examples_bringup occupancy_map_server.launch.py occupancy_map_yaml_file:=/workspaces/isaac_ros-dev/src/isaac_ros_nvblox/nvblox_examples/nvblox_examples_bringup/config/map/fabric/map.yaml
ros2 launch nvblox_examples_bringup isaac_sim_visual_slam.launch.py    # enable_imu_fusion:=True for IMU
# Visualization
rviz2 -d $(ros2 pkg prefix isaac_ros_visual_slam --share)/rviz/isaac_sim.cfg.rviz
```

### Navigation with Isaac ground-truth odometry
```bash
# Outside the container
./python.sh hybriped/launch_nav.py --odom
# Inside the container
ros2 launch nvblox_examples_bringup isaac_sim_example.launch.py
ros2 launch nvblox_examples_bringup occupancy_map_server.launch.py occupancy_map_yaml_file:=/workspaces/isaac_ros-dev/src/isaac_ros_nvblox/nvblox_examples/nvblox_examples_bringup/config/map/full_warehouse_origin0.yaml
```

### Mapping & map-saving
See [../navigation/isaac_sim/commands_reference.txt](../navigation/isaac_sim/commands_reference.txt)
for the global-mapping config switch, teleop-driven mapping, and saving occupancy /
VSLAM-pointcloud maps.
