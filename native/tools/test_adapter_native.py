#!/usr/bin/python3
"""Installed adapter + actual DDS/TF, isolated topics; no SDK or motor nodes.

Startup floor/ROI validation is seeded for this test only. Exercise publication
of accepted 6-DoF camera TF and planar footprint TF, then outlier quarantine
and same-frame recovery. The real launch still validates its own floor/ROI.
"""
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid
from unittest.mock import patch

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener, StaticTransformBroadcaster, TransformException
from zed_msgs.msg import PosTrackStatus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'install/go1_navigation/lib/go1_navigation'))
from zed_adapter import Adapter, tf_message
from nav_common import config
from nav_geometry import matrix, quaternion, yaw_matrix
from native_core import WORLD, RAW, START, BODY, FOOT, navigation_footprint


def key(stamp):
    return int(stamp.sec) * 1000000000 + stamp.nanosec


def spin(executor, predicate, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.01)
        if predicate():
            return
    raise RuntimeError('ADAPTER NATIVE: timed out waiting for condition')


def settle(executor, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.01)


def main():
    cfg = config()
    namespace = '/go1_adapter_test_' + uuid.uuid4().hex[:10]
    topics = [
        '/tf',
        '/tf_static',
        cfg['zed_odom'],
        '/zed/zed_node/pose',
        '/zed/zed_node/pose/status',
        cfg['zed_roi_mask'],
        cfg['zed_roi_mask'] + '/compressed',
    ]
    topics += [
        '/go1_nav5/' + name
        for name in (
            'odom',
            'accepted_camera_pose',
            'perception_status',
            'boundary_map',
            'map_guard_status',
            'driver_status',
            'confirm_start_clear',
        )
    ]
    args = ['--ros-args', '-r', '__ns:=' + namespace]
    for topic in topics:
        args += ['-r', topic + ':=' + namespace + topic]
    rclpy.init(args=args)
    adapter = observer = executor = None
    try:
        with tempfile.TemporaryDirectory(prefix='go1_adapter_native_') as directory:
            with patch.dict(os.environ, GO1_NAV_RUN_DIR=directory):
                adapter = Adapter()
            observer = Node('capture_probe')
            executor = SingleThreadedExecutor()
            executor.add_node(adapter)
            executor.add_node(observer)
            listener_buffer = Buffer(cache_time=Duration(seconds=4.0))
            listener = TransformListener(listener_buffer, observer)
            static = StaticTransformBroadcaster(observer)
            link_body = np.eye(4)
            link_body[:3, 3] = [-0.19, 0.0, -0.104]
            link_left = np.eye(4)
            link_left[:3, 3] = [0.01, 0.06, 0.016]
            # Nonzero roll/pitch: losing 6-DoF motion must fail the test.
            roll, pitch = 0.07, -0.05
            cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
            raw_link = np.eye(4)
            raw_link[:3, :3] = yaw_matrix(0.2) @ np.array(
                [[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]]
            )
            raw_link[:3, 3] = [0.19, 0.0, 0.384]
            adapter.start = np.eye(4)
            adapter.world_raw = np.eye(4)
            adapter.origin_height = 0.28
            adapter.roi_ok = True
            stamp = observer.get_clock().now().to_msg()
            static.sendTransform(
                [
                    tf_message(WORLD, START, np.eye(4), stamp),
                    tf_message('zed_camera_link', BODY, link_body, stamp),
                    tf_message('zed_camera_link', 'zed_left_camera_frame', link_left, stamp),
                ]
            )
            raw_pub = observer.create_publisher(Odometry, cfg['zed_odom'], qos_profile_sensor_data)
            tracking_pub = observer.create_publisher(
                PosTrackStatus, '/zed/zed_node/pose/status', qos_profile_sensor_data
            )
            driver_pub = observer.create_publisher(String, '/go1_nav5/driver_status', 1)
            odometry = deque(maxlen=300)
            batches = deque(maxlen=300)
            camera_poses = deque(maxlen=300)
            observer.create_subscription(
                Odometry, '/go1_nav5/odom', odometry.append, qos_profile_sensor_data
            )
            observer.create_subscription(
                Odometry,
                '/go1_nav5/accepted_camera_pose',
                camera_poses.append,
                qos_profile_sensor_data,
            )
            observer.create_subscription(
                TFMessage, '/tf', lambda m: batches.append(m.transforms), qos_profile_sensor_data
            )
            scene = {'offset': 0.0, 'stationary': True}

            def capture():
                when = (observer.get_clock().now() - Duration(seconds=0.08)).to_msg()
                status = PosTrackStatus()
                status.odometry_status = PosTrackStatus.OK
                tracking_pub.publish(status)
                driver_pub.publish(
                    String(
                        data=json.dumps(
                            dict(
                                posture_ready=True,
                                body_stationary=scene['stationary'],
                                fault='',
                                vx_sent=0.0,
                                vy_sent=0.0,
                                wz_sent=0.0,
                            )
                        )
                    )
                )
                value = raw_link.copy()
                value[0, 3] += scene['offset']
                msg = Odometry()
                msg.header.frame_id = RAW
                msg.header.stamp = when
                msg.child_frame_id = 'zed_camera_link'
                p = msg.pose.pose.position
                p.x, p.y, p.z = map(float, value[:3, 3])
                q = msg.pose.pose.orientation
                q.x, q.y, q.z, q.w = map(float, quaternion(value))
                raw_pub.publish(msg)

            observer.create_timer(1.0 / 30.0, capture)
            spin(executor, lambda: len(odometry) >= 5 and len(batches) >= 5)

            def aligned(after=0):
                by_stamp = {
                    key(batch[0].header.stamp): batch for batch in batches if len(batch) == 3
                }
                poses_by_stamp = {key(m.header.stamp): m for m in camera_poses}
                for msg in reversed(odometry):
                    if key(msg.header.stamp) <= after:
                        continue
                    if (
                        key(msg.header.stamp) not in by_stamp
                        or key(msg.header.stamp) not in poses_by_stamp
                    ):
                        continue
                    accepted_pose = poses_by_stamp[key(msg.header.stamp)]
                    assert (
                        accepted_pose.header.frame_id == WORLD
                        and accepted_pose.child_frame_id == 'zed_camera_link'
                    )
                    np.testing.assert_allclose(
                        matrix(
                            accepted_pose.pose.pose.position, accepted_pose.pose.pose.orientation
                        ),
                        raw_link,
                        atol=1e-6,
                    )
                    try:
                        got = listener_buffer.lookup_transform(
                            WORLD, 'zed_left_camera_frame', Time.from_msg(msg.header.stamp)
                        )
                    except TransformException:
                        continue
                    np.testing.assert_allclose(
                        matrix(got.transform.translation, got.transform.rotation),
                        raw_link @ link_left,
                        atol=1e-6,
                    )
                    expected = navigation_footprint(raw_link @ link_body, 0.28, 'flat')
                    np.testing.assert_allclose(
                        matrix(msg.pose.pose.position, msg.pose.pose.orientation),
                        expected,
                        atol=1e-6,
                    )
                    batch = by_stamp[key(msg.header.stamp)]
                    assert {(t.header.frame_id, t.child_frame_id) for t in batch} == {
                        (RAW, 'zed_camera_link'),
                        (WORLD, FOOT),
                        (WORLD, RAW),
                    }
                    assert all(key(t.header.stamp) == key(msg.header.stamp) for t in batch)
                    return True
                return False

            spin(executor, aligned)
            print(
                'NATIVE ADAPTER PASS: camera pose handoff and footprint TF match accepted odometry; roll/pitch retained',
                flush=True,
            )
            scene['offset'] = 0.30
            spin(executor, lambda: adapter.odom_validator.hold)
            settle(executor, 0.2)
            accepted = key(odometry[-1].header.stamp)
            settle(executor, 0.5)
            assert adapter.fatal is None and adapter.odom_validator.hold
            assert key(odometry[-1].header.stamp) == accepted
            assert key(camera_poses[-1].header.stamp) == accepted
            assert all(key(t.header.stamp) <= accepted for batch in batches for t in batch)
            print(
                'NATIVE ADAPTER PASS: persistent offset publishes no camera TF/approved odometry and stays stopped beyond 250 ms',
                flush=True,
            )
            scene['stationary'] = False
            settle(executor, 0.2)  # moving feedback must arrive before the return poses
            scene['offset'] = 0.0
            settle(executor, 0.4)
            assert adapter.odom_validator.hold and adapter.fatal is None
            scene['stationary'] = True
            spin(
                executor,
                lambda: adapter.odom_validator.recoveries == 1 and not adapter.odom_validator.hold,
            )
            spin(executor, lambda: key(odometry[-1].header.stamp) > accepted)
            spin(executor, lambda: aligned(accepted))
            print(
                'NATIVE ADAPTER PASS: stopped same-frame recovery; no reset, origin shift or SDK connection',
                flush=True,
            )
            before = key(odometry[-1].header.stamp)
            scene['offset'] = 0.12
            spin(executor, lambda: adapter.odom_validator.hold)
            spin(
                executor,
                lambda: adapter.planar_recovery.count == 1 and not adapter.odom_validator.hold,
            )
            spin(executor, lambda: aligned(before))
            assert adapter.start.tolist() == np.eye(4).tolist() and adapter.origin_height == 0.28
            assert abs(adapter.odom_correction[0, 3] + 0.12) < 1e-6
            assert abs(odometry[-1].twist.twist.linear.x) < 0.001
            print(
                'NATIVE ADAPTER PASS: 12 cm stationary shift reconciled; same capture TF/pose, origin/floor retained',
                flush=True,
            )
    finally:
        if executor is not None:
            executor.shutdown()
        if adapter is not None:
            adapter.log.close()
            adapter.destroy_node()
        if observer is not None:
            observer.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
