#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$GO1_NAV_ROOT"
PEOPLE_ENV=/mnt/nvme/venvs/go1_people
if [[ ! -x "$PEOPLE_ENV/bin/python" ]]; then /usr/bin/python3 -m venv --system-site-packages "$PEOPLE_ENV"; fi
# CPU ORT is only the install-time numerical reference. Live inference is TRT.
"$PEOPLE_ENV/bin/python" -m pip install 'numpy==1.26.4' 'scipy==1.11.4' 'opencv-contrib-python==4.11.0.86' 'onnxruntime==1.20.1'
"$PEOPLE_ENV/bin/python" tools/setup_people_gpu.py
printf 'GPU SETUP COMPLETE. Models verified and warmed; no robot commands were sent.\n'
