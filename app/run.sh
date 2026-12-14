#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
umask 077
go1_fast_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
cd "$go1_fast_dir"
go1_fast_python="${GO1_FAST_PYTHON:-/mnt/nvme/projects/go1_langgraph/go1_dialogue_reference_r2/.venv/bin/python}"
[[ -x "$go1_fast_python" ]] || { echo 'Dialogue virtualenv missing. Set GO1_FAST_PYTHON to a Python with langgraph, httpx and PyYAML. Nothing installed or overwritten.'; exit 1; }
if [[ "${1:-}" == robot-check ]]; then
  shift
  exec /usr/bin/python3 -B "$go1_fast_dir/robot_check.py" "$@"
fi
if [[ "${1:-}" == collect ]]; then
  shift
  exec /usr/bin/python3 -B "$go1_fast_dir/collect_robot.py" "$@"
fi
if [[ "${1:-}" == test ]]; then
  exec "$go1_fast_python" -B -m unittest discover -s tests -v
fi
if [[ "${1:-}" == audio ]]; then
  shift
  exec "$go1_fast_python" -B -u audio_cli.py chat "$@"
fi
if [[ "${1:-}" == audio-check ]]; then
  shift
  exec "$go1_fast_python" -B -u audio_cli.py check "$@"
fi
exec "$go1_fast_python" -B -u cli.py "$@"
