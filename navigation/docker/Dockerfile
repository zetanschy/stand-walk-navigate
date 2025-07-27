# Hybriped navigation — Isaac ROS dev container (custom layer)
#
# The real container this project runs is `isaac_ros_dev-x86_64:latest` (ROS 2 Humble,
# RMW=rmw_fastrtps_cpp, NVIDIA Isaac ROS base with CUDA). It is built locally by
# `isaac_ros_common/scripts/run_dev.sh`, which stacks NVIDIA's Dockerfile layers for the
# detected platform (x86_64). See image-info.txt for the recorded image id/metadata.
#
# This file records/declares the navigation ROS dependencies on top of that base, and can be
# wired into run_dev.sh as a custom layer (see README.md → "Using this as a build layer").
# It is NOT a from-scratch image — the heavy base comes from NVIDIA.

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ENV ROS_DISTRO=humble \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# Navigation stack dependencies (most are already present in the Isaac ROS base image;
# listed explicitly so the container's requirements are tracked and reproducible).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-isaac-ros-visual-slam \
        ros-humble-nav2-bringup \
        ros-humble-pointcloud-to-laserscan \
    && rm -rf /var/lib/apt/lists/*

# nvblox (isaac_ros_nvblox) + carter_navigation are built from source in the colcon
# workspace (navigation/ros2_ws), not installed here:
#   colcon build && source install/setup.bash
