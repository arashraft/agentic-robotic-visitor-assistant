#!/usr/bin/python3
"""Validate installed interfaces without initializing ROS or sending commands."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

NODES = (
    'zed_adapter.py',
    'zed_camera_supervisor.py',
    'lease_bridge.py',
    'nav_start.py',
    'continuous_goal.py',
    'set_goal.py',
    'human_follow.py',
    'people_mission.py',
    'people_control.py',
)
SUPPORT = (
    'zed_startup.py',
    'runtime_link.py',
    'capture_pose.py',
    'operator_goal.py',
    'nav_common.py',
    'native_core.py',
    'nav_geometry.py',
    'mask_model.py',
    'motion_response.py',
    'route_choices.py',
    'follower_core.py',
    'follow_routes.py',
    'people_core.py',
    'embedding_geometry.py',
    'recognition_profile.py',
    'recognition_gallery.py',
    'appearance_memory.py',
    'people_policy.py',
    'people_directory.py',
    'model_lifecycle.py',
)


def run(root):
    from ament_index_python.packages import get_package_prefix

    prefix = root / 'install/go1_navigation'
    if Path(get_package_prefix('go1_navigation')).resolve() != prefix.resolve():
        raise RuntimeError('Wrong go1_navigation overlay; source Navigation tools/env.sh')
    lib = prefix / 'lib/go1_navigation'
    for name in ('go1_driver', 'live_world') + NODES:
        if not (lib / name).is_file() or not os.access(lib / name, os.R_OK | os.X_OK):
            raise RuntimeError('Missing/non-executable installed file: ' + str(lib / name))
    for name in SUPPORT + ('search_map.py', 'search_runtime.py', 'people_recovery.py'):
        if not (lib / name).is_file():
            raise RuntimeError('Missing installed support file: ' + str(lib / name))
    scripts = (lib / NODES[0]).resolve().parent
    sys.path.insert(0, str(scripts))
    for name in NODES:
        module = importlib.import_module(name[:-3])
        if Path(module.__file__).resolve().parent != scripts:
            raise RuntimeError('Wrong module imported ' + str(module.__file__))
    from zed_msgs.msg import Object, ObjectsStamped

    obj = Object()
    assert hasattr(obj, 'tracking_id') or hasattr(obj, 'label_id'), 'No ZED tracking ID field'
    assert all(
        hasattr(obj, n) for n in ('position', 'tracking_available', 'tracking_state', 'confidence')
    )
    assert hasattr(ObjectsStamped(), 'objects')
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import OccupancyGrid
    from rclpy.serialization import serialize_message, deserialize_message
    from nav2_msgs.msg import Costmap
    from nav_common import config
    from native_core import boundary_grid
    import numpy as np

    origin, grid = boundary_grid(np.eye(4), config()['boundary'])
    msg = OccupancyGrid()
    msg.data = grid.ravel().tolist()
    msg.info.width = grid.shape[1]
    msg.info.height = grid.shape[0]
    assert len(deserialize_message(serialize_message(msg), OccupancyGrid).data) == grid.size
    cost = Costmap()
    assert hasattr(cost, 'metadata') and hasattr(cost.metadata, 'size_x')
    twist = TwistStamped()
    twist.header.frame_id = 'base_link'
    twist.twist.linear.x = -0.08
    assert deserialize_message(serialize_message(twist), TwistStamped).twist.linear.x == -0.08
    result = subprocess.run(
        [str(lib / 'go1_driver'), '--build-info'],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    if result.stdout.strip() != 'GO1_NAV5_OMNI_DRIVER_1':
        raise RuntimeError('Wrong driver build: ' + result.stdout)
    print(
        'INSTALLED RUNTIME PASS: executable modes, actual ROS imports/serialization, overlay and driver identity. No SDK connection opened.'
    )


if __name__ == '__main__':
    run(Path(__file__).resolve().parents[1])
