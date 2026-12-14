#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$GO1_NAV_ROOT"
/usr/bin/python3 tools/preflight.py
mkdir -p runs
export GO1_NAV_RUN_DIR="$GO1_NAV_ROOT/runs/$(date -u +%Y%m%d_%H%M%S)_$$"
mkdir -p "$GO1_NAV_RUN_DIR"
printf '%s\n' "$GO1_NAV_RUN_DIR" > runs/LATEST.txt
cp -r src/go1_navigation/config "$GO1_NAV_RUN_DIR/config"
cp BUILD_ID.txt "$GO1_NAV_RUN_DIR/BUILD_ID.txt"
/usr/bin/python3 tools/dds_transport.py "$GO1_NAV_RUN_DIR/ros_transport.json"
printf 'Navigation: start already standing. No walking until a laptop-leased goal. Ctrl+C stops then requests stand-down.\n'
printf 'Run evidence: %s\n' "$GO1_NAV_RUN_DIR"
ros2 launch go1_navigation navigation.launch.py enable_motors:=true "$@" 2>&1 | tee "$GO1_NAV_RUN_DIR/launch.log"
