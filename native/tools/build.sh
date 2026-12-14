#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$GO1_NAV_ROOT"
chmod 755 src/go1_navigation/scripts/zed_camera_supervisor.py
chmod 755 src/go1_navigation/scripts/zed_adapter.py src/go1_navigation/scripts/lease_bridge.py src/go1_navigation/scripts/nav_start.py src/go1_navigation/scripts/continuous_goal.py src/go1_navigation/scripts/set_goal.py src/go1_navigation/scripts/human_follow.py src/go1_navigation/scripts/people_mission.py src/go1_navigation/scripts/people_control.py
/usr/bin/python3 tools/configure.py
/usr/bin/python3 tools/preflight.py --build-only
colcon build --base-paths src --symlink-install --packages-select go1_navigation --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source "$GO1_NAV_ROOT/install/local_setup.bash"
/usr/bin/python3 tools/runtime_check.py
ctest --test-dir build/go1_navigation --output-on-failure --no-tests=error
/usr/bin/python3 tools/test_offline.py
/usr/bin/python3 tools/test_dds_transport_native.py
/usr/bin/python3 tools/test_adapter_native.py
/usr/bin/python3 tools/test_startup_native.py
/usr/bin/python3 tools/test_native.py
/usr/bin/python3 tools/test_follower_native.py
/usr/bin/python3 tools/test_arm_native.py
/usr/bin/python3 tools/test_recovery_native.py
/usr/bin/python3 tools/test_people_native.py
/usr/bin/python3 tools/verify_build.py --record
printf 'NATIVE BUILD COMPLETE: actual ROS/SDK compilation and installed runtime imports passed. No robot motion tested.\n'
