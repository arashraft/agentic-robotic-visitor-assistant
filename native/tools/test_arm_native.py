#!/usr/bin/python3
"""Arm reply/status ordering over isolated ROS DDS. No robot command publishers."""
import json
from pathlib import Path
import sys
import time
import types
import uuid
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
from std_srvs.srv import Trigger

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'install/go1_navigation/lib/go1_navigation'))
from operator_goal import Console
from lease_bridge import Bridge
from runtime_link import OperatorLink
from people_policy import MotionProfile


class Server(Node):
    def __init__(self, ns):
        super().__init__('arm_test_server', namespace=ns)
        self.operator_link = OperatorLink()
        self.armed = False
        self.arm_lease_id = None
        self.latch_reason = ''
        self.people_profile = MotionProfile()
        self.pose = (0.0, 0.0, 0.0)
        self.log = types.SimpleNamespace(write=lambda *a, **k: None)
        self.reason = 'DISARMED'
        self.check = lambda: ''
        self.sent = []
        self.send = self.sent.append
        self.pub = self.create_publisher(String, 'motion_status', 1)
        self.profile_received = 0
        self.create_subscription(String, 'people_motion_profile', self.profile, 1)
        self.create_service(Trigger, 'arm', self.arm)
        self.create_service(Trigger, 'stop', self.stop)
        self.previous = None

    def snapshot(self):
        return dict(
            status_stamp_ns=self.get_clock().now().nanoseconds,
            armed=self.armed,
            arm_protocol='ARM_ACK_V1',
            arm_lease_id=self.arm_lease_id,
            reason=self.reason,
        )

    def arm(self, request, response):
        self.previous = self.snapshot()  # generated after client request, BEFORE acceptance
        return Bridge.arm(self, request, response)

    def stop(self, request, response):
        return Bridge.stop(self, request, response)

    def publish(self, data):
        self.pub.publish(String(data=json.dumps(data)))

    def profile(self, msg):
        self.profile_received += 1
        Bridge.profile(self, msg)


class Client(Node):
    accept_arm_response = Console.accept_arm_response
    lease_state_matches = Console.lease_state_matches
    guard_arm_ready = Console.guard_arm_ready

    def __init__(self, ns):
        super().__init__('arm_test_client', namespace=ns)
        self.arm_lease_id = None
        self.arm_ack_ns = 0
        self.arm_confirmed = False
        self.guard_state = (-1e9, {})
        self.heart_ok = True
        self.guard_heartbeat_ready = lambda: self.heart_ok
        self.received = 0
        self.profile_pub = self.create_publisher(String, 'people_motion_profile', 1)
        self.create_subscription(String, 'motion_status', self.status, 1)
        self.arm = self.create_client(Trigger, 'arm')
        self.stop = self.create_client(Trigger, 'stop')

    def status(self, msg):
        self.received += 1
        Console.status(self, msg)


def main():
    rclpy.init()
    ns = '/go1_arm_test_' + uuid.uuid4().hex[:10]
    server = Server(ns)
    client = Client(ns)
    executor = SingleThreadedExecutor()
    executor.add_node(server)
    executor.add_node(client)

    def spin(predicate, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.01)
            if predicate():
                return
        raise RuntimeError('Arm DDS gate timed out')

    def deliver(data):
        count = client.received
        server.publish(data)
        spin(lambda: client.received > count)

    try:
        spin(
            lambda: client.arm.service_is_ready()
            and client.stop.service_is_ready()
            and server.pub.get_subscription_count() == 1
        )
        future = client.arm.call_async(Trigger.Request())
        spin(future.done)
        client.accept_arm_response(future.result())
        # Force the failing ordering regardless of how DDS scheduled the reply:
        # deliver a valid pre-arm status only AFTER the successful service reply.
        deliver(server.previous)
        assert not client.guard_arm_ready() and not client.arm_confirmed
        deliver(server.snapshot())
        client.heart_ok = False
        assert not client.guard_arm_ready()
        client.heart_ok = True
        assert client.guard_arm_ready()
        first = client.arm_lease_id
        print(
            'NATIVE ARM PASS delayed pre-arm DISARMED ignored; exact active lease + heartbeat required',
            flush=True,
        )
        spin(lambda: client.profile_pub.get_subscription_count() == 1)
        profile = dict(
            protocol='PEOPLE_SPEED_V1',
            lease_id=first,
            sequence=1,
            mode='SEARCH',
            linear=0.12,
            angular=0.30,
            stamp_ns=client.get_clock().now().nanoseconds,
        )

        def send_profile(value):
            previous = server.profile_received
            client.profile_pub.publish(String(data=json.dumps(value)))
            spin(lambda: server.profile_received > previous)

        send_profile(profile)
        assert server.people_profile.sequence == 1 and server.people_profile.linear == 0.12
        send_profile(dict(profile, sequence=2, lease_id='wrong', linear=0.6))
        assert server.people_profile.linear == 0.12
        send_profile(
            dict(
                profile,
                sequence=2,
                linear=0.6,
                stamp_ns=client.get_clock().now().nanoseconds - 1000000000,
            )
        )
        assert server.people_profile.linear == 0.12
        print(
            'NATIVE PEOPLE SPEED PASS fresh arm-bound profile; stale/other-session increases refused. No motor publisher.',
            flush=True,
        )
        future = client.stop.call_async(Trigger.Request())
        spin(future.done)
        deliver(server.snapshot())
        try:
            client.lease_state_matches(client.guard_state[1])
        except RuntimeError as exc:
            assert 'OPERATOR_STOP' in str(exc)
        else:
            raise AssertionError('Real disarm was ignored')
        assert server.sent[-1] == (0.0, 0.0, 0.0)
        future = client.arm.call_async(Trigger.Request())
        spin(future.done)
        client.accept_arm_response(future.result())
        assert client.arm_lease_id != first
        deliver(server.previous)
        assert not client.guard_arm_ready()
        deliver(server.snapshot())
        assert client.guard_arm_ready()
        print(
            'NATIVE ARM PASS stop retained identity; second session confirmed a new lease',
            flush=True,
        )
        print(
            'NATIVE ARM PASS: isolated service/status only; no camera, SDK, navigation or robot command publisher.',
            flush=True,
        )
    finally:
        executor.shutdown()
        client.destroy_node()
        server.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
