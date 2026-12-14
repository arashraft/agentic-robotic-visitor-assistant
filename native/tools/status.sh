#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
timeout 6s ros2 topic echo /go1_nav5/motion_status std_msgs/msg/String --once --full-length
