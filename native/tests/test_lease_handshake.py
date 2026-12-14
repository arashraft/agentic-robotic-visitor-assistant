"""Actual Console/Bridge methods under controlled service/status ordering.

No ROS, SDK, camera or robot connection. Native DDS is a separate Jetson gate.
"""

import ast
import json
import math
import time
import types
import unittest
import uuid
from people_policy import MotionProfile
from runtime_link import OperatorLink
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts'


def load_class(name, extra=None):
    path = SCRIPTS / name
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    env = dict(
        Node=object, json=json, math=math, time=time, uuid=uuid, MotionResponse=lambda: object()
    )
    env.update(extra or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), env)
    return env[node.name]


Console = load_class('operator_goal.py')
Bridge = load_class('lease_bridge.py')
LEASE = 'a' * 32


def armed_state(**values):
    data = dict(
        armed=True,
        arm_protocol='ARM_ACK_V1',
        arm_lease_id=LEASE,
        status_stamp_ns=220,
        reason='MISSION_IDLE',
    )
    data.update(values)
    return data


def console():
    n = Console.__new__(Console)
    n.arm_request_ns = 100
    n.arm_lease_id = None
    n.arm_ack_ns = 0
    n.arm_confirmed = False
    n.guard_state = (time.monotonic(), dict(armed=False, status_stamp_ns=150, reason='DISARMED'))
    n.guard_heartbeat_ready = lambda: True
    n.accept_arm_response(
        types.SimpleNamespace(
            success=True,
            message=json.dumps(dict(protocol='ARM_ACK_V1', lease_id=LEASE, acknowledged_ns=200)),
        )
    )
    return n


class HandshakeTests(unittest.TestCase):
    def test_reproduces_recorded_prearm_status_after_request_timestamp(self):
        n = console()
        self.assertGreater(n.guard_state[1]['status_stamp_ns'], n.arm_request_ns)
        self.assertFalse(n.guard_arm_ready())
        self.assertFalse(n.arm_confirmed)
        n.status(types.SimpleNamespace(data=json.dumps(armed_state())))
        self.assertTrue(n.guard_arm_ready())
        self.assertTrue(n.arm_confirmed)

    def test_old_session_cannot_confirm_new_arm(self):
        n = console()
        n.guard_state = (time.monotonic(), armed_state(arm_lease_id='b' * 32, status_stamp_ns=180))
        self.assertFalse(n.guard_arm_ready())

    def test_disarm_after_acceptance_before_first_armed_status_is_not_ignored(self):
        n = console()
        n.guard_state = (time.monotonic(), armed_state(armed=False, reason='LAPTOP_HEARTBEAT_LOST'))
        with self.assertRaisesRegex(RuntimeError, 'LAPTOP_HEARTBEAT_LOST'):
            n.guard_arm_ready()
        self.assertFalse(n.arm_confirmed)

    def test_supervisor_restart_or_other_arm_is_not_silently_adopted(self):
        for lease in (None, 'b' * 32):
            n = console()
            n.guard_state = (time.monotonic(), armed_state(arm_lease_id=lease))
            with self.assertRaisesRegex(RuntimeError, 'LEASE_ID_CHANGED'):
                n.guard_arm_ready()

    def test_after_confirmation_operator_stop_is_fatal(self):
        n = console()
        n.guard_state = (time.monotonic(), armed_state())
        self.assertTrue(n.guard_arm_ready())
        with self.assertRaisesRegex(RuntimeError, 'OPERATOR_STOP'):
            n.lease_state_matches(armed_state(armed=False, reason='OPERATOR_STOP'))

    def test_after_confirmation_old_lease_cannot_be_used(self):
        n = console()
        n.guard_state = (time.monotonic(), armed_state())
        n.guard_arm_ready()
        with self.assertRaisesRegex(RuntimeError, 'LEASE_ID_CHANGED'):
            n.lease_state_matches(armed_state(arm_lease_id='b' * 32, status_stamp_ns=150))

    def test_older_status_cannot_replace_newer_status(self):
        n = console()
        n.status(types.SimpleNamespace(data=json.dumps(armed_state())))
        n.status(types.SimpleNamespace(data=json.dumps(dict(armed=False, status_stamp_ns=150))))
        self.assertTrue(n.guard_state[1]['armed'])

    def test_fresh_matching_status_and_current_heartbeat_both_required(self):
        n = console()
        n.guard_state = (time.monotonic() - 1.0, armed_state())
        self.assertFalse(n.guard_arm_ready())
        n.guard_state = (time.monotonic(), armed_state())
        n.guard_heartbeat_ready = lambda: False
        self.assertFalse(n.guard_arm_ready())
        self.assertFalse(n.arm_confirmed)

    def test_failed_or_old_protocol_response_cannot_start(self):
        for success, message in [
            (False, 'LAPTOP_HEARTBEAT_LOST'),
            (True, 'ARMED'),
            (True, '[]'),
            (True, '{}'),
        ]:
            n = console()
            with self.assertRaises(RuntimeError):
                n.accept_arm_response(types.SimpleNamespace(success=success, message=message))

    def test_bridge_mints_new_id_and_preserves_it_on_stop(self):
        b = Bridge.__new__(Bridge)
        b.people_profile = MotionProfile()
        b.latch_reason = ''
        b.check = lambda: ''
        b.armed = False
        b.operator_link = OperatorLink()
        b.log = types.SimpleNamespace(write=lambda *a, **k: None)
        b.pose = (0, 0, 0)
        b.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=200)
        )
        b.sent = []
        b.send = b.sent.append
        one = b.arm(None, types.SimpleNamespace())
        first = json.loads(one.message)
        self.assertTrue(one.success)
        self.assertTrue(b.armed)
        self.assertEqual(first['lease_id'], b.arm_lease_id)
        b.stop(None, types.SimpleNamespace())
        self.assertFalse(b.armed)
        self.assertEqual(b.arm_lease_id, first['lease_id'])
        self.assertEqual(b.sent[-1], (0, 0, 0))
        two = b.arm(None, types.SimpleNamespace())
        self.assertNotEqual(json.loads(two.message)['lease_id'], first['lease_id'])

    def test_refused_arm_does_not_mint_or_reset_lease(self):
        b = Bridge.__new__(Bridge)
        b.latch_reason = ''
        b.check = lambda: 'LAPTOP_HEARTBEAT_LOST'
        b.armed = False
        b.operator_link = OperatorLink()
        b.arm_lease_id = 'old'
        b.armed = False
        b.log = types.SimpleNamespace(write=lambda *a, **k: None)
        r = b.arm(None, types.SimpleNamespace())
        self.assertFalse(r.success)
        self.assertEqual(b.arm_lease_id, 'old')
        self.assertFalse(b.armed)


class MissionStartupTests(unittest.TestCase):
    def test_mission_cannot_start_between_arm_reply_and_matching_status(self):
        from test_mission import Mission, fixture, ns, done

        n = fixture()
        n.arm_lease_id = None
        n.started = False
        n.alive = True
        n.stop_reason = ''
        n.stage = 'WAITING_FOR_READINESS'
        n.cfg.update(speed=0.6, side_speed=0.3, yaw_speed=0.9)
        n.emit = lambda *a, **k: None
        n.ready = lambda: True
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=100)
        )
        n.guard_state = (
            time.monotonic(),
            dict(armed=False, status_stamp_ns=150, reason='DISARMED'),
        )
        n.guard_heartbeat_ready = lambda: True
        n.signals = []
        n.publish_permit = n.signals.append
        n.plan_client = n.follow_client = n.spin_client = types.SimpleNamespace(
            server_is_ready=lambda: True
        )
        n.clear_client = types.SimpleNamespace(
            service_is_ready=lambda: True,
            call_async=lambda req: done(types.SimpleNamespace(success=True)),
        )
        n.arm = types.SimpleNamespace(
            call_async=lambda req: done(
                types.SimpleNamespace(
                    success=True,
                    message=json.dumps(
                        dict(protocol='ARM_ACK_V1', lease_id=LEASE, acknowledged_ns=200)
                    ),
                )
            )
        )
        del n.lease_state_matches  # use actual inherited Console method in this integration
        events = []

        def event(name, **values):
            self.assertTrue(n.arm_confirmed)
            events.append(name)
            n.alive = False

        n.event = event

        def spin(predicate, timeout):
            self.assertFalse(n.started)
            if n.stage == 'WAITING_ARM_CONFIRMATION':
                self.assertFalse(predicate())
                self.assertFalse(n.arm_confirmed)
                self.assertEqual(n.signals, [False])
                n.guard_state = (time.monotonic(), armed_state())
                self.assertTrue(predicate())
            else:
                n.map_msg = object()
                self.assertTrue(predicate())

        n.spin_until = spin
        old = ns.get('Trigger')
        ns['Trigger'] = types.SimpleNamespace(Request=lambda: None)
        try:
            with self.assertRaisesRegex(RuntimeError, 'Operator stopped'):
                n.run()
        finally:
            if old is None:
                ns.pop('Trigger', None)
            else:
                ns['Trigger'] = old
        self.assertEqual(events, ['SESSION_ARMED'])
        self.assertTrue(n.started)
