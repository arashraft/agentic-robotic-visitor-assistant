#!/usr/bin/env bash
# Source only. One consistent environment for every new demo process/client.
set +u
export AMENT_TRACE_SETUP_FILES="${AMENT_TRACE_SETUP_FILES:-}"
source /opt/ros/humble/setup.bash
source /mnt/nvme/ros_ws/go1_ws/install/setup.bash
source /mnt/nvme/venvs/go1_access/bin/activate
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export ROS_DOMAIN_ID=41
export ROS_LOCALHOST_ONLY=1
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
unset RMW_FASTRTPS_USE_QOS_FROM_XML
if [[ -d /opt/ros/humble/share/rmw_cyclonedds_cpp ]]; then
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI="file://$GO1_DEMO_ROOT/simple_demo/cyclonedds.xml"
else
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
fi
# Offline demo: reuse already installed inference assets.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Use the configuration copied into this demo, regardless of an older shell override.
export GO1_CONFIG="$GO1_DEMO_ROOT/config/system.yaml"
export GO1_DEMO_CONFIG="$GO1_DEMO_ROOT/simple_demo/config.json"
# SSH shells must reach the Jetson user's existing audio session.
if [[ -z "${XDG_RUNTIME_DIR:-}" && -d "/run/user/$(id -u)" ]]; then
    export XDG_RUNTIME_DIR="/run/user/$(id -u)"
fi
if [[ -z "${PULSE_SERVER:-}" && -S "${XDG_RUNTIME_DIR:-}/pulse/native" ]]; then
    export PULSE_SERVER="unix:$XDG_RUNTIME_DIR/pulse/native"
fi
