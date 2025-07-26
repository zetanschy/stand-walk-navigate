#!/usr/bin/env bash
#
# setup.sh — assemble the Isaac ROS navigation workspace AND wire the Isaac Sim scripts.
#
# 1. Clones the stock NVIDIA Isaac ROS packages into ros2_ws/src (next to the custom
#    `carter_navigation` package), and overlays the custom NAV2 config + maps into
#    nvblox_examples_bringup.
# 2. Links the repo's isaac_sim/ scripts into the Isaac Sim install's `hybriped/` folder,
#    so `./python.sh hybriped/all_load_usd.py` runs THIS repo's code (the repo is the
#    source of truth — the scripts are no longer maintained in the Isaac Sim folder).
#
# The large NVIDIA repos and the Isaac Sim install are NOT vendored — clone/install separately.
# Targets ROS 2 Humble + Isaac Sim 4.2.0 (the versions this project was built against).
#
# Usage:
#   ./setup.sh                 # do both steps
#   ISAAC_SIM_PATH=/path ...   # override Isaac Sim install (default ~/.local/share/ov/pkg/isaac-sim-4.2.0)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/ros2_ws/src"
ISAAC_SIM_PATH="${ISAAC_SIM_PATH:-$HOME/.local/share/ov/pkg/isaac-sim-4.2.0}"
cd "$SRC"

clone() {  # clone <dir> <url>
  if [[ -d "$1/.git" ]]; then echo ">> $1 already present, skipping clone"; else
    echo ">> cloning $1"; git clone "$2" "$1"; fi
}

# --- stock NVIDIA Isaac ROS packages (external, not vendored) ---
clone isaac_ros_common        https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_common.git
clone isaac_ros_nvblox        https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox.git
clone isaac_ros_visual_slam   https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_visual_slam.git
clone pointcloud_to_laserscan https://github.com/ros-perception/pointcloud_to_laserscan.git

# --- overlay custom Hybriped files into nvblox_examples_bringup ---
BRINGUP="$SRC/isaac_ros_nvblox/nvblox_examples/nvblox_examples_bringup"
if [[ -d "$BRINGUP" ]]; then
  echo ">> overlaying custom nvblox config + maps"
  cp -av "$HERE/ros2_ws/src/nvblox_overlay/nvblox_examples_bringup/." "$BRINGUP/"
else
  echo "WARNING: $BRINGUP not found — overlay skipped. Check the nvblox clone layout." >&2
fi

# --- link Isaac Sim scripts into the install so `./python.sh hybriped/...` runs repo code ---
HYB_DST="$ISAAC_SIM_PATH/hybriped"
if [[ -d "$ISAAC_SIM_PATH" ]]; then
  echo ">> linking isaac_sim/ scripts into $HYB_DST (repo is the source of truth)"
  mkdir -p "$HYB_DST"
  # symlink each script/notebook; leaves existing models/ and other data in place.
  for f in "$HERE"/isaac_sim/*.py "$HERE"/isaac_sim/*.ipynb; do
    [[ -e "$f" ]] && ln -sfn "$f" "$HYB_DST/$(basename "$f")"
  done
  echo "   linked $(ls "$HERE"/isaac_sim/*.py "$HERE"/isaac_sim/*.ipynb 2>/dev/null | wc -l) files."
else
  echo ">> Isaac Sim not found at '$ISAAC_SIM_PATH' — skipping script linking."
  echo "   Or run directly:  cd $ISAAC_SIM_PATH && ./python.sh $HERE/isaac_sim/all_load_usd.py" >&2
fi

echo ">> NOTE: trained policies + USDs are referenced by ABSOLUTE paths inside the scripts"
echo "   (e.g. .../isaac-sim-4.2.0/hybriped/models/... and /home/zetans/Desktop/rl_hybriped/assets/...)."
echo "   Those stay external — keep models/ in $HYB_DST, and symlink Desktop assets to ../assets"
echo "   (see learning/README.md 'Asset paths')."
echo ">> NOTE: the nvblox voxel DB (config/map/.../data.mdb, ~239 MB) is NOT in this repo."
echo "   Regenerate it via the mapping workflow, or copy from your existing workspace."
echo ">> Build inside the dev container:  colcon build  (then source install/setup.bash)"
echo ">> Source navigation/docker/env.sh for ISAAC_ROS_WS + the 'docker_thesis' alias."
