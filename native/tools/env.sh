#!/usr/bin/env bash
# Source this file from system bash, outside the perception virtual environment.
export PYTHONNOUSERSITE=1
unset VIRTUAL_ENV
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PATH=/usr/bin:/bin:/opt/ros/humble/bin:/usr/local/cuda/bin:$PATH
GO1_NAV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
source /mnt/nvme/ros_ws/go1_ws/install/setup.bash
if [[ -f "$GO1_NAV_ROOT/install/local_setup.bash" ]]; then
  source "$GO1_NAV_ROOT/install/local_setup.bash"
fi
export GO1_NAV_ROOT
export GO1_NAV_CONFIG="$GO1_NAV_ROOT/src/go1_navigation/config/navigation.yaml"
# Apply to the service, camera child, people workers, console and build tests.
# Keep this local to this project; do not remove shared-memory files belonging
# to other ROS processes. Fast DDS 2.6 supports this XML transport selection.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$GO1_NAV_ROOT/tools/fastdds_udp.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
export RMW_FASTRTPS_USE_QOS_FROM_XML=0
export GO1_DDS_PROFILE=GO1_UDP_V1
