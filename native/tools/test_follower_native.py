#!/usr/bin/python3
"""Real ROS messages + DDS + capture-time TF, isolated topics. No motors/camera."""
import json
import math
from pathlib import Path
import sys
import time
import uuid
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from zed_msgs.msg import Object, ObjectsStamped
from tf2_ros import Buffer, StaticTransformBroadcaster
from tf2_msgs.msg import TFMessage

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'install/go1_navigation/lib/go1_navigation'))
from human_follow import HumanFollower, stamp_ns
from capture_pose import AcceptedCameraPoses
from follower_core import TargetLock
from nav_geometry import matrix


class CaptureFixture(Node):
    def __init__(self):
        namespace = '/go1_follow_test_' + uuid.uuid4().hex[:8]
        super().__init__(
            'capture_fixture',
            namespace=namespace,
            cli_args=[
                '--ros-args',
                '-r',
                '/tf:=' + namespace + '/tf',
                '-r',
                '/tf_static:=' + namespace + '/tf_static',
            ],
        )
        self.cfg = dict(boundary=[-2.5, 2.5, -2.0, 2.0])
        self.lock = TargetLock()
        self.camera_poses = AcceptedCameraPoses()
        self.pending_objects = None
        self.object_queue = deque(maxlen=8)
        self.used_stamp = 0
        self.objects_seen = False
        self.people_age = self.object_frame = None
        self.object_messages = self.processed_objects = self.tf_waits = 0
        self.people_reason = ''
        self.last_process_ms = 0.0
        self.scene = 'target'
        self.approve_capture = True
        self.buffer = Buffer(cache_time=Duration(seconds=4.0))
        self.create_subscription(
            TFMessage,
            '/tf_static',
            lambda m: HumanFollower.static_tf(self, m),
            QoSProfile(
                depth=100,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.broadcaster = StaticTransformBroadcaster(self)
        tf = TransformStamped()
        tf.header.frame_id = 'go1_odom'
        tf.child_frame_id = 'test_camera'
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.transform.translation.x = 0.18
        tf.transform.translation.z = 0.50
        # Include pitch/roll to exercise actual 3D camera -> level map geometry.
        x, y, z = 0.06, -0.10, 0.22
        tf.transform.rotation.x = x
        tf.transform.rotation.y = y
        tf.transform.rotation.z = z
        tf.transform.rotation.w = math.sqrt(1 - x * x - y * y - z * z)
        self.expected = (
            matrix(tf.transform.translation, tf.transform.rotation) @ np.array([1.5, 0.0, 1.0, 1.0])
        )[:2]
        self.camera_transform = tf.transform
        rigid = TransformStamped()
        rigid.header.frame_id = 'zed_camera_link'
        rigid.child_frame_id = 'test_camera'
        rigid.transform.rotation.w = 1.0
        rigid.header.stamp = tf.header.stamp
        self.broadcaster.sendTransform(rigid)
        self.opub = self.create_publisher(ObjectsStamped, 'objects', qos_profile_sensor_data)
        self.apub = self.create_publisher(Odometry, 'approved', qos_profile_sensor_data)
        self.create_subscription(
            ObjectsStamped, 'objects', self.receive_objects, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, 'approved', self.receive_approved, qos_profile_sensor_data
        )
        self.create_timer(0.05, self.capture)
        self.create_timer(0.01, self.process)

    def receive_objects(self, msg):
        HumanFollower.objects(self, msg)

    def receive_approved(self, msg):
        HumanFollower.approve(self, msg)

    def process(self):
        HumanFollower.process_people(self)

    def ingest_people(self, ns, people, msg):
        HumanFollower.ingest_people(self, ns, people, msg)

    def capture(self):
        stamp = (self.get_clock().now() - Duration(seconds=0.08)).to_msg()
        msg = ObjectsStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = 'test_camera'
        for key, xyz in (
            [(17, [1.5, 0.0, 1.0])]
            if self.scene == 'target'
            else (
                [(17, [1.5, 0.0, 1.0]), (91, [1.0, -1.2, 1.0])]
                if self.scene == 'both'
                else [(91, [1.0, -1.2, 1.0])]
            )
        ):
            obj = Object()
            obj.label = 'Person'
            obj.confidence = 90.0
            obj.tracking_available = True
            obj.tracking_state = 1
            obj.position = xyz
            if hasattr(obj, 'tracking_id'):
                obj.tracking_id = key
            else:
                obj.label_id = key
            msg.objects.append(obj)
        od = Odometry()
        od.header.frame_id = 'go1_odom'
        od.child_frame_id = 'zed_camera_link'
        p = od.pose.pose.position
        t = self.camera_transform.translation
        p.x = t.x
        p.y = t.y
        p.z = t.z
        od.pose.pose.orientation = self.camera_transform.rotation
        ns = stamp_ns(stamp) + (0 if self.approve_capture else 1)
        od.header.stamp.sec, od.header.stamp.nanosec = divmod(ns, 1000000000)
        self.apub.publish(od)
        self.opub.publish(msg)


def spin(n, predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.01)
        if predicate():
            return
    raise RuntimeError(
        'Follower capture gate timed out: '
        + json.dumps(
            dict(reason=n.people_reason, processed=n.processed_objects, lock=n.lock.reason)
        )
    )


def main():
    rclpy.init()
    n = CaptureFixture()
    try:
        ready = lambda: n.lock.ready(n.get_clock().now().nanoseconds * 1e-9)
        spin(n, ready)
        assert n.lock.selected == '17'
        assert np.linalg.norm(np.array(n.lock.xy) - n.expected) < 1e-5
        print(
            'NATIVE FOLLOW PASS actual ZED message schema, accepted full 3D camera pose with NO dynamic camera TF',
            flush=True,
        )
        n.scene = 'both'
        count = n.processed_objects
        spin(n, lambda: n.processed_objects >= count + 5)
        assert n.lock.selected == '17' and ready()
        n.scene = 'other'
        spin(n, lambda: not ready())
        assert n.lock.selected == '17'
        n.scene = 'target'
        spin(n, ready)
        print(
            'NATIVE FOLLOW PASS first ID retained; loss stops; same-ID short reacquisition',
            flush=True,
        )
        n.scene = 'other'
        spin(n, lambda: not ready() and n.lock.reason == 'WAITING_SAME_TARGET')
        assert n.lock.selected == '17' and not ready()
        n.scene = 'target'
        spin(n, ready)
        assert n.lock.selected == '17'
        print(
            'NATIVE FOLLOW PASS long loss holds, same ID reconfirms without console restart',
            flush=True,
        )
        n.approve_capture = False
        spin(n, lambda: not ready())
        assert n.people_reason == 'WAITING_APPROVED_OBJECT_CAPTURE'
        print('NATIVE FOLLOW PASS unapproved capture cannot refresh target', flush=True)
        print(
            'NATIVE FOLLOW PASS: no robot, camera, SDK, lease, motor or navigation command publisher.',
            flush=True,
        )
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
