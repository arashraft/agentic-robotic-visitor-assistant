#!/usr/bin/env bash
set -eo pipefail
sudo apt-get update
sudo apt-get install -y build-essential cmake libeigen3-dev python3-colcon-common-extensions python3-numpy python3-scipy python3-yaml python3-opencv python3-catkin-pkg ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-nav2-mppi-controller ros-humble-nav2-velocity-smoother ros-humble-xacro
printf 'Using the already installed ZED wrapper and Unitree SDK. No robot commands sent.\n'
