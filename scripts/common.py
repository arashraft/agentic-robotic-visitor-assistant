"""Jetson deployment paths and shared filesystem helpers.

These paths identify the installed components and their Python environments.
The source checkout itself can live anywhere.
"""

from pathlib import Path
import hashlib
import json
import subprocess

REPO = Path(__file__).resolve().parents[1]
LAYOUT = {
    'app': Path('/mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1'),
    'native': Path('/mnt/nvme/projects/go1_ros_people_v1'),
    'shared_audio': Path('/mnt/nvme/projects/go1_simple_demo'),
}
ENVS = {
    'dialogue': Path('/mnt/nvme/projects/go1_langgraph/go1_dialogue_reference_r2/.venv'),
    'audio': Path('/mnt/nvme/venvs/go1_access'),
    'people': Path('/mnt/nvme/venvs/go1_people'),
}
SDK = Path('/mnt/nvme/ros_ws/go1_ws/src/unitree_ros/utils/unitree_legged_sdk')
MODEL = 'qwen3:4b-instruct-2507-q4_K_M'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def run(argv, **kwargs):
    print('+', ' '.join(map(str, argv)), flush=True)
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def native_digest(root):
    # Same algorithm as native/tools/verify_build.py. This
    # computes evidence only; it never creates a successful build marker.
    h = hashlib.sha256()
    for folder in ('src', 'tools', 'tests'):
        for path in sorted((Path(root) / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                h.update(str(path.relative_to(root)).encode())
                h.update(path.read_bytes())
    return h.hexdigest()
