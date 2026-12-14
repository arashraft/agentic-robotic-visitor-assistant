#!/usr/bin/env bash
set -eo pipefail
GO1_PACKAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISITOR_ROOT=/mnt/nvme/projects/go1_ros_people_v1
export PYTHONDONTWRITEBYTECODE=1
export GO1_FAST_PYTHON="${GO1_FAST_PYTHON:-/mnt/nvme/projects/go1_langgraph/go1_dialogue_reference_r2/.venv/bin/python}"
test -x "$GO1_FAST_PYTHON"
cd "$VISITOR_ROOT"
source "$VISITOR_ROOT/tools/env.sh"
mkdir -p runtime
exec 209>runtime/visitor_robot_launch.lock
flock -n 209 || { printf 'Another visitor launcher is active.\n'; exit 1; }
PEOPLE_PYTHON=/mnt/nvme/venvs/go1_people/bin/python
test -x "$PEOPLE_PYTHON"
TOKEN="$1"; DISTANCE="$2"; MODE="$3"; FACE_SOURCE="$4"; AVAILABLE="${5:-none}"
SOLO_MODE="${6:-normal}"; SOLO_NAME="${7:-Maya}"
[[ "$SOLO_MODE" == normal || "$SOLO_MODE" == solo ]]
[[ "$SOLO_NAME" =~ ^[A-Za-z][A-Za-z\ -]{0,39}$ ]]
[[ "$TOKEN" =~ ^[0-9a-f]{32}$ && "$DISTANCE" =~ ^[0-9]+([.][0-9]+)?$ ]]
[[ "$MODE" == move || "$MODE" == observe ]]
[[ "$FACE_SOURCE" == zed || "$FACE_SOURCE" == realsense ]]
[[ "$AVAILABLE" == none || "$AVAILABLE" == arash || "$AVAILABLE" == fallah || "$AVAILABLE" == both ]]
"$GO1_FAST_PYTHON" -B "$GO1_PACKAGE/integration_check.py" --source "$VISITOR_ROOT"
/usr/bin/python3 - <<'PY'
import socket
sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
try:sock.bind(('0.0.0.0',41001))
except OSError:raise SystemExit('Close the existing people/goal console before starting the visitor run.')
finally:sock.close()
PY
if [[ "$FACE_SOURCE" == realsense && ! -f config/realsense_extrinsics.json ]]; then
  printf 'RealSense calibration is missing; use FaceSource zed.\n'; exit 1
fi
# This is the existing managed service, including its native build verifier.
# Starting it does not grant a motion lease. The laptop round trip and native
# readiness/arm handshake are still required by RobotMission.
was_active=0
if systemctl is-active --quiet go1-people.service; then was_active=1; fi
old_run=""; if [[ -f runs/LATEST.txt ]]; then old_run="$(cat runs/LATEST.txt)"; fi
sudo /usr/bin/python3 "$VISITOR_ROOT/go1_nav_service.py" start
for n in $(seq 1 180); do
  if [[ -f runs/LATEST.txt ]]; then
    current_run="$(cat runs/LATEST.txt)"
    if [[ -d "$current_run" && ( "$was_active" == 1 || "$current_run" != "$old_run" ) ]]; then break; fi
  fi
  sleep .5
done
test -n "${current_run:-}" && test -d "$current_run"
if [[ "$was_active" == 0 && "$current_run" == "$old_run" ]]; then printf 'Navigation service did not create a new run. Inspect service logs.\n'; exit 1; fi
export GO1_NAV_RUN_DIR="$current_run"
"$PEOPLE_PYTHON" -m visitor_assistant_demo.cli --root "$VISITOR_ROOT" session --available "$AVAILABLE"
"$PEOPLE_PYTHON" -m visitor_assistant_demo.cli --root "$VISITOR_ROOT" roster
"$PEOPLE_PYTHON" src/go1_navigation/scripts/embedding_worker.py --models "$VISITOR_ROOT/models" --face-source "$FACE_SOURCE" --calibration "$VISITOR_ROOT/config/realsense_extrinsics.json" > "$GO1_NAV_RUN_DIR/embedding_worker.log" 2>&1 &
worker_pid=$!
cleanup() {
  trap - EXIT HUP TERM INT
  kill -INT "$worker_pid" 2>/dev/null || true
  for n in $(seq 1 30); do
    if ! kill -0 "$worker_pid" 2>/dev/null; then break; fi
    sleep .1
  done
  kill -TERM "$worker_pid" 2>/dev/null || true
  for n in $(seq 1 20); do
    if ! kill -0 "$worker_pid" 2>/dev/null; then break; fi
    sleep .1
  done
  kill -KILL "$worker_pid" 2>/dev/null || true
  wait "$worker_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' HUP TERM INT
extra=(); if [[ "$MODE" == observe ]]; then extra+=(--observe); fi
if [[ "$SOLO_MODE" == solo ]]; then extra+=(--solo-test --visitor-name "$SOLO_NAME"); fi
printf 'Navigation run: %s; candidate logs print below\n' "$GO1_NAV_RUN_DIR"
/usr/bin/python3 -B -u "$GO1_PACKAGE/robot_main.py" --token "$TOKEN" --distance "$DISTANCE" --clear-start "${extra[@]}" 2>&1 | tee "$GO1_NAV_RUN_DIR/fast_robot_console.log"
