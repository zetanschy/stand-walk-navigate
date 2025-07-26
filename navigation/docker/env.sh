# Hybriped Isaac ROS dev-container environment.
# Source this from ~/.bashrc, or copy the two lines below into it.
#
# Point ISAAC_ROS_WS at wherever you place navigation/ros2_ws (see navigation/setup.sh).
export ISAAC_ROS_WS=${ISAAC_ROS_WS:-$HOME/workspaces/isaac_ros-dev/}

# `docker_thesis` — launch the Isaac ROS dev container (stock isaac_ros_common run_dev.sh).
alias docker_thesis='cd $ISAAC_ROS_WS && ./src/isaac_ros_common/scripts/run_dev.sh'
