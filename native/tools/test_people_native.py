#!/usr/bin/python3
"""Actual installed ROS image/object types and capture helpers; no publishers."""
from pathlib import Path
import json
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'install/go1_navigation/lib/go1_navigation'))
from rclpy.serialization import serialize_message, deserialize_message
from sensor_msgs.msg import Image, CameraInfo
from zed_msgs.msg import Object
from nav_msgs.msg import Path as NavPath
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import SetBool
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically
from embedding_geometry import box_of, image_array, camera_matrix
from follower_core import face_heading, boundary_contains
from nav_common import json_safe
from search_runtime import SearchNavigator
from nav2_msgs.action import FollowPath
from rclpy.time import Time
from types import SimpleNamespace


def main():
    obj = Object()
    points = [(100, 120), (400, 120), (400, 700), (100, 700)]
    for corner, (x, y) in zip(obj.bounding_box_2d.corners, points):
        corner.kp = [x, y]
    copied = deserialize_message(serialize_message(obj), Object)
    assert box_of(copied) == [100.0, 120.0, 400.0, 700.0]
    m = Image()
    m.height = 1
    m.width = 2
    m.encoding = 'bgra8'
    m.step = 8
    m.data = [1, 2, 3, 255, 4, 5, 6, 255]
    copied = deserialize_message(serialize_message(m), Image)
    assert image_array(copied).tolist() == [[[1, 2, 3], [4, 5, 6]]]
    c = CameraInfo()
    c.p = [500.0, 0.0, 320.0, 0.0, 0.0, 500.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert np.allclose(camera_matrix(c), [[500, 0, 320], [0, 500, 240], [0, 0, 1]])
    path = NavPath()
    path.header.frame_id = 'go1_odom'
    for x in (0.0, -0.1, -0.2):
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x = x
        path.poses.append(pose)
    path = face_heading(path, 0.3)
    copy = deserialize_message(serialize_message(path), NavPath)
    assert len(copy.poses) == 3 and copy.poses[2].pose.position.x == -0.2
    inside = boundary_contains(np.array([2.0, 0.0]), [-2.0, 5.0, -3.0, 3.0])
    assert type(inside) is bool and inside
    status = String(
        data=json.dumps(
            json_safe(
                dict(
                    inside_room=np.bool_(False),
                    xy=np.array([1.25, -0.5], dtype=np.float32),
                    count=np.int64(2),
                )
            ),
            allow_nan=False,
        )
    )
    decoded = json.loads(deserialize_message(serialize_message(status), String).data)
    assert (
        decoded['inside_room'] is False and decoded['count'] == 2 and decoded['xy'] == [1.25, -0.5]
    )
    request = SetParametersAtomically.Request()
    request.parameters = [
        Parameter(name='command', value=ParameterValue(type=4, string_value='FIND')),
        Parameter(name='person', value=ParameterValue(type=4, string_value='person_0001')),
    ]
    restored = deserialize_message(serialize_message(request), SetParametersAtomically.Request)
    assert restored.parameters[1].value.string_value == 'person_0001'
    warm = SetBool.Request()
    warm.data = True
    assert deserialize_message(serialize_message(warm), SetBool.Request).data is True
    print('NATIVE PEOPLE CONTROL PASS task and warmup service serialization.')
    # Exercise the actual new path construction against installed ROS message
    # setters/serialization, without initializing ROS or publishing anything.
    fixture = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: Time()))
    search_path = SearchNavigator.make_path(fixture, [(0.0, 0.0), (-0.3, 0.2)], 0.4)
    request = FollowPath.Goal()
    request.path = search_path
    request.controller_id = 'FollowHuman'
    request.goal_checker_id = 'human_checker'
    copied = deserialize_message(serialize_message(request), FollowPath.Goal)
    assert copied.path.header.frame_id == 'go1_odom' and len(copied.path.poses) >= 8
    assert copied.path.poses[-1].pose.position.x == -0.3
    assert all(abs(p.pose.orientation.z - np.sin(0.2)) < 1e-9 for p in copied.path.poses)
    print(
        'NATIVE MAP SEARCH PASS: fixed-heading slide, installed FollowPath message serialization; no motion publishers.'
    )
    print('NATIVE PEOPLE STATUS PASS: installed NumPy geometry and ROS String JSON round-trip.')
    print(
        'NATIVE PEOPLE PASS: installed ZED bbox schema, RGB stride, intrinsics and fixed-heading path serialization. No ROS publishers or motor commands.'
    )


if __name__ == '__main__':
    main()
