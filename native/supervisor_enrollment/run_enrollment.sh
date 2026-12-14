#!/usr/bin/env bash
set -eo pipefail
GO1_ENROLL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GO1_ENROLL_ROOT/tools/env.sh"
export PYTHONPATH="$GO1_ENROLL_ROOT/src/go1_navigation/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec /mnt/nvme/venvs/go1_people/bin/python "$GO1_ENROLL_ROOT/supervisor_enrollment/enroll.py" --root "$GO1_ENROLL_ROOT" "$@"
