#!/usr/bin/python3
"""Installed recovery service over isolated DDS. No command publishers or SDK."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'install/go1_navigation/lib/go1_navigation'))
from lease_bridge import Bridge
from motion_response import MotionResponse, RecoveryBudget
from people_policy import MotionProfile


class Fixture(Node):
    recovery_budget = Bridge.recovery_budget
    recovery_settled = Bridge.recovery_settled
    recover_motion = Bridge.recover_motion

    def __init__(self, namespace):
        super().__init__('recovery_fixture', namespace=namespace)
        self.armed = True
        self.arm_lease_id = uuid.uuid4().hex
        self.latch_reason = ''
        self.hold_reason = 'NO_MOTION_RESPONSE'
        self.hold_detail = {}
        self.health = {}
        self.pose = (0, 0, 0)
        self.measured = (0, 0, 0)
        self.command = (0, 0, 0)
        self.command_time = -1e9
        self.response = MotionResponse()
        self.recovery = RecoveryBudget()
        self.recovery.failed(self.pose)
        self.people_profile = MotionProfile()
        self.people_profile.reset(self.arm_lease_id)
        self.people_profile.mode = 'SEARCH'
        self.people_profile.linear = 0.2
        self.people_profile.angular = 0.3
        self.log = SimpleNamespace(write=lambda *a, **k: None)
        self.issue = ''
        self.is_stopped = True
        self.create_service(SetParametersAtomically, 'recover_motion', self.recover_motion)
        self.create_timer(0.02, self.observe)

    def check(self):
        return self.issue

    def observe(self):
        now = time.monotonic()
        self.command_time = now
        self.health = {
            'driver_status': (
                now,
                dict(body_stationary=self.is_stopped, vx_sent=0, vy_sent=0, wz_sent=0),
            ),
            'map_guard_status': (now, dict(reason='MISSION_IDLE')),
        }
        self.recovery.settle(now, self.recovery_settled(now, self.issue))


def spin(executor, predicate, seconds=4.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.02)
        if predicate():
            return
    raise RuntimeError('Recovery fixture timeout')


def main():
    rclpy.init()
    ns = '/go1_recovery_test_' + uuid.uuid4().hex[:10]
    server = Fixture(ns)
    client = Node('client', namespace=ns)
    service = client.create_client(SetParametersAtomically, 'recover_motion')
    executor = SingleThreadedExecutor()
    executor.add_node(server)
    executor.add_node(client)

    def call(episode=None, lease=None):
        request = SetParametersAtomically.Request()
        request.parameters = [
            Parameter(
                name='lease_id',
                value=ParameterValue(type=4, string_value=lease or server.arm_lease_id),
            ),
            Parameter(
                name='episode',
                value=ParameterValue(
                    type=2, integer_value=server.recovery.episode if episode is None else episode
                ),
            ),
        ]
        future = service.call_async(request)
        spin(executor, future.done)
        return future.result().result

    try:
        spin(executor, service.service_is_ready)
        server.is_stopped = False
        server.observe()
        assert not call().successful
        server.is_stopped = True
        spin(
            executor,
            lambda: server.recovery.settled_since is not None
            and time.monotonic() - server.recovery.settled_since > 0.55,
        )
        assert not call(lease='wrong-lease').successful
        assert call().successful and server.hold_reason is None
        assert server.recovery.attempts == 1
        assert call().successful and server.recovery.attempts == 1
        server.hold_reason = 'NO_MOTION_RESPONSE'
        server.recovery.failed(server.pose)
        assert not call(episode=1).successful
        server.armed = False
        assert not call().successful
        print(
            'NATIVE RECOVERY PASS: actual service types, stopped dwell, same-lease retry, idempotent reply, old episode and operator stop rejected.'
        )
        print(
            'NATIVE RECOVERY PASS: isolated service only; no robot, camera, SDK or command publishers.'
        )
    finally:
        executor.shutdown()
        client.destroy_node()
        server.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
