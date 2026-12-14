#!/usr/bin/python3
"""Actual adapter startup over DDS with simulated camera services/data only.

All ZED, TF and Go1 endpoints are remapped to an isolated namespace. This does
not load the SDK, launch a camera or send any motor commands. Test deadlines
are shortened; production defaults stay at 20/8/25 seconds.
"""
import json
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
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from zed_msgs.msg import PosTrackStatus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'install/go1_navigation/lib/go1_navigation'))
from zed_adapter import Adapter, tf_message
from zed_startup import StartupRecovery
from nav_common import config, NS
from native_core import RAW, MAP, BODY
from mask_model import make_mask


def make_test_roi():
    # Preserve the calibrated 1920x1200 (1.6) aspect ratio at reduced size.
    # Derive the ROS layout from the actual mask so dimensions cannot diverge.
    mask = np.where(make_mask(320, 200) != 0, 0, 255).astype(np.uint8)
    roi = Image()
    roi.encoding = 'mono8'
    roi.height, roi.width = map(int, mask.shape)
    roi.step = int(mask.strides[0])
    roi.data = mask.tobytes()
    return roi


def run_case(reset_success, link_outage=False):
    cfg = config()
    namespace = '/go1_startup_test_' + uuid.uuid4().hex[:10]
    topics = [
        '/tf',
        '/tf_static',
        cfg['zed_odom'],
        '/zed/zed_node/pose',
        '/zed/zed_node/pose/status',
        cfg['zed_roi_mask'],
        cfg['zed_roi_mask'] + '/compressed',
        '/zed/zed_node/reset_pos_tracking',
    ]
    topics += [
        NS + n
        for n in (
            'odom',
            'accepted_camera_pose',
            'perception_status',
            'boundary_map',
            'map_guard_status',
            'driver_status',
            'confirm_start_clear',
            'camera_startup_status',
            'restart_startup_camera',
        )
    ]
    args = ['--ros-args', '-r', '__ns:=' + namespace, '-p', 'managed_camera_startup:=true']
    for topic in topics:
        args += ['-r', topic + ':=' + namespace + topic]
    rclpy.init(args=args)
    adapter = fixture = executor = None
    try:
        with (
            tempfile.TemporaryDirectory(prefix='go1_startup_native_') as directory,
            patch.dict(os.environ, GO1_NAV_RUN_DIR=directory),
            patch.object(StartupRecovery, 'WAIT_SECONDS', 1.0),
            patch.object(StartupRecovery, 'RESET_TIMEOUT', 1.0),
        ):
            adapter = Adapter()
            fixture = Node('synthetic_camera')
            executor = SingleThreadedExecutor()
            executor.add_node(adapter)
            executor.add_node(fixture)
            static = StaticTransformBroadcaster(fixture)
            link_body = np.eye(4)
            link_body[:3, 3] = [-0.19, 0.0, -0.104]
            static.sendTransform(
                tf_message('zed_camera_link', BODY, link_body, fixture.get_clock().now().to_msg())
            )
            pub = lambda typ, topic: fixture.create_publisher(typ, topic, qos_profile_sensor_data)
            raw_pub = pub(Odometry, cfg['zed_odom'])
            map_pub = pub(PoseStamped, '/zed/zed_node/pose')
            track_pub = pub(PosTrackStatus, '/zed/zed_node/pose/status')
            roi_pub = pub(Image, cfg['zed_roi_mask'])
            camera_pub = fixture.create_publisher(String, NS + 'camera_startup_status', 1)
            driver_pub = fixture.create_publisher(String, NS + 'driver_status', 1)
            health = {}
            outputs = []
            calls = dict(reset=0, restart=0)
            scene = dict(
                aligned=False, generation=1, phase='RUNNING', restart_at=None, publish=True
            )
            outage_since = None
            outage_observed = False

            def status(msg):
                health.update(json.loads(msg.data))

            fixture.create_subscription(String, NS + 'perception_status', status, 1)
            fixture.create_subscription(
                Odometry, NS + 'accepted_camera_pose', outputs.append, qos_profile_sensor_data
            )

            def reset(request, response):
                calls['reset'] += 1
                scene['aligned'] = reset_success
                response.success = reset_success
                response.message = 'synthetic result'
                return response

            def restart(request, response):
                assert health.get('floor_calibrated') is False
                assert health.get('startup_recovery', {}).get('stage') == 'RESTART_PENDING'
                calls['restart'] += 1
                scene['phase'] = 'STOPPING'
                scene['restart_at'] = time.monotonic() + 0.4
                response.success = True
                response.message = json.dumps(dict(generation=scene['generation'] + 1))
                return response

            fixture.create_service(Trigger, '/zed/zed_node/reset_pos_tracking', reset)
            fixture.create_service(Trigger, NS + 'restart_startup_camera', restart)
            roi = make_test_roi()

            def capture():
                nonlocal outage_since, outage_observed
                # Reproduce the archived cross-topic loss after camera discovery.
                # Timers continue but both supervisor/driver and camera vanish.
                if link_outage and adapter.odom_count >= 2 and outage_since is None:
                    outage_since = time.monotonic()
                if outage_since is not None and time.monotonic() - outage_since < 2.0:
                    if time.monotonic() - outage_since > 0.8:
                        assert adapter.start is None and not outputs
                        assert calls == dict(reset=0, restart=0), calls
                        assert adapter.startup.cause == 'WAITING_STARTUP_CAMERA_STATUS'
                        assert adapter.startup.bad_since is not None
                        outage_observed = True
                    return
                if scene['restart_at'] is not None and time.monotonic() >= scene['restart_at']:
                    scene.update(phase='RUNNING', generation=2, restart_at=None, aligned=True)
                camera_pub.publish(
                    String(
                        data=json.dumps(
                            dict(
                                phase=scene['phase'],
                                generation=scene['generation'],
                                restart_permitted=(health.get('startup_recovery') or {}).get(
                                    'stage'
                                )
                                == 'RESTART_PENDING',
                            )
                        )
                    )
                )
                driver_pub.publish(
                    String(
                        data=json.dumps(
                            dict(
                                posture_ready=True,
                                body_stationary=True,
                                fault='',
                                vx_sent=0.0,
                                vy_sent=0.0,
                                wz_sent=0.0,
                            )
                        )
                    )
                )
                if not scene['publish'] or scene['phase'] != 'RUNNING':
                    return
                stamp = (fixture.get_clock().now() - Duration(seconds=0.05)).to_msg()
                tracking = PosTrackStatus()
                tracking.odometry_status = PosTrackStatus.OK
                track_pub.publish(tracking)
                roi.header.stamp = stamp
                roi_pub.publish(roi)
                raw = Odometry()
                raw.header.frame_id = RAW
                raw.header.stamp = stamp
                raw.child_frame_id = 'zed_camera_link'
                raw.pose.pose.orientation.w = 1.0
                raw_pub.publish(raw)
                mapped = PoseStamped()
                mapped.header.frame_id = MAP
                mapped.header.stamp = stamp
                mapped.pose.orientation.w = 1.0
                mapped.pose.position.z = 0.384 if scene['aligned'] else 0.0
                map_pub.publish(mapped)

            fixture.create_timer(1.0 / 30.0, capture)
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline and adapter.start is None:
                executor.spin_once(timeout_sec=0.01)
                assert not outputs, 'Uncalibrated startup published accepted poses'
                assert not adapter.fatal, adapter.fatal
                assert not adapter.startup.error, adapter.startup.error
            assert adapter.start is not None, 'Startup did not calibrate: ' + str(health)
            assert adapter.roi_ok and abs(adapter.origin_height - 0.28) < 1e-6
            assert calls == dict(reset=1, restart=0 if reset_success else 1), calls
            # After origin commit, complete camera silence must not trigger an
            # SDK reset or change the run's coordinate system.
            origin = adapter.world_raw.copy()
            scene['publish'] = False
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.01)
            assert calls == dict(reset=1, restart=0 if reset_success else 1), calls
            np.testing.assert_array_equal(adapter.world_raw, origin)
            assert not health.get('frames_ready')
            if link_outage:
                assert outage_observed, 'Link loss was not exercised'
            print(
                'NATIVE STARTUP PASS '
                + (
                    'LINK_LOSS_RECOVERY'
                    if link_outage
                    else 'TRACKING_RESET' if reset_success else 'CAMERA_RESTART'
                )
                + ': held until fresh floor/ROI; origin immutable after commit; isolated simulated services',
                flush=True,
            )
    finally:
        if executor is not None:
            executor.shutdown()
        if adapter is not None:
            adapter.log.close()
            adapter.destroy_node()
        if fixture is not None:
            fixture.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    run_case(True)
    run_case(False)
    run_case(True, link_outage=True)
