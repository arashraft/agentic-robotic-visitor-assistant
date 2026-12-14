"""Recorded stop conditions through actual bridge and mission recovery methods."""

from concurrent.futures import Future
from contextlib import contextmanager
import math
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch
import yaml
from motion_response import MotionResponse, RecoveryBudget
from people_policy import MotionProfile
from people_recovery import PeopleRecovery
from runtime_link import OperatorLink
import test_resilient_link
from test_lease_handshake import Console
from test_people import people_fixture, People
from test_mission import done


def request(lease, episode):
    return types.SimpleNamespace(
        parameters=[
            types.SimpleNamespace(
                name='lease_id', value=types.SimpleNamespace(type=4, string_value=lease)
            ),
            types.SimpleNamespace(
                name='episode', value=types.SimpleNamespace(type=2, integer_value=episode)
            ),
        ]
    )


@contextmanager
def messages():
    modules = {
        'rcl_interfaces.msg': types.SimpleNamespace(
            Parameter=types.SimpleNamespace, ParameterValue=types.SimpleNamespace
        ),
        'rcl_interfaces.srv': types.SimpleNamespace(
            SetParametersAtomically=types.SimpleNamespace(Request=types.SimpleNamespace)
        ),
    }
    with patch.dict(sys.modules, modules):
        yield


class BudgetTests(unittest.TestCase):
    def test_two_retries_then_real_translation_required(self):
        b = RecoveryBudget()
        for episode in (1, 2):
            b.failed((0, 0, 0))
            b.settle(10, True)
            self.assertEqual(b.refusal(episode, 10.4), 'RECOVERY_WAIT_STOPPED')
            self.assertEqual(b.refusal(episode, 10.6), '')
            b.release()
        b.failed((0, 0, 0))
        b.settle(20, True)
        self.assertEqual(b.refusal(3, 21), 'RECOVERY_ATTEMPTS_EXHAUSTED')
        for yaw in range(100):
            b.progress((0.1, 0, yaw))
        self.assertEqual(b.attempts, 2)
        b.progress((0.31, 0, 0))
        self.assertEqual(b.attempts, 0)
        self.assertEqual(b.refusal(3, 21), '')

    def test_settling_must_be_continuous_and_episode_must_match(self):
        b = RecoveryBudget()
        b.failed((0, 0, 0))
        b.settle(10, True)
        b.settle(10.4, False)
        b.settle(10.5, True)
        self.assertEqual(b.refusal(1, 10.8), 'RECOVERY_WAIT_STOPPED')
        self.assertEqual(b.refusal(0, 11.2), 'RECOVERY_EPISODE_CHANGED')

    def test_recorded_small_diagonal_still_triggers_response_stop(self):
        r = MotionResponse()
        result = None
        for i in range(1, 190):
            result = r.update(i * 0.02, (0, 0, 0), 0.0623433, -0.102534, -0.00625469)
        self.assertEqual(result, 'NO_MOTION_RESPONSE')
        self.assertGreaterEqual(r.status()['commanded_travel_m'], 0.35)

    def test_obstacle_zero_is_not_a_drive_failure(self):
        r = MotionResponse()
        for i in range(1000):
            self.assertIsNone(r.update(i * 0.02, (0, 0, 0), 0, 0, 0))
        self.assertIsNone(r.fault)


class LinkTests(unittest.TestCase):
    def test_recorded_5_7_second_gap_stops_then_reconfirms_without_rearming(self):
        cfg = yaml.safe_load(
            (
                Path(__file__).resolve().parents[1] / 'src/go1_navigation/config/navigation.yaml'
            ).read_text()
        )
        r = OperatorLink(
            cfg['heartbeat_max_age'], cfg['heartbeat_resume_grace'], cfg['heartbeat_reconfirm_s']
        )
        for i in range(25):
            r.observe(i * 0.05)
        self.assertTrue(r.status(1.2)['motion_ok'])
        self.assertFalse(r.status(1.81)['motion_ok'])
        for i in range(19):
            r.observe(6.902447569 + i * 0.05)
            self.assertFalse(r.status(6.902447569 + i * 0.05)['motion_ok'])
        for i in range(19, 24):
            r.observe(6.902447569 + i * 0.05)
        self.assertTrue(r.status(8.052447569)['motion_ok'])
        self.assertFalse(r.requires_resume)

    def test_outage_above_ten_seconds_still_needs_explicit_resume(self):
        r = OperatorLink(0.6, 10.0, 1.0)
        for i in range(25):
            r.observe(i * 0.05)
        for i in range(25):
            r.observe(12.0 + i * 0.05)
        self.assertEqual(r.status(13.2)['state'], 'LINK_RESUME_REQUIRED')
        self.assertTrue(r.resume(13.2))


class BridgeRetryTests(unittest.TestCase):
    def make(self):
        b, tick, clock = test_resilient_link.BridgeIntegration().fixture()
        b.people_profile = MotionProfile()
        b.people_profile.reset(b.arm_lease_id)
        b.people_profile.mode = 'SEARCH'
        b.people_profile.linear = 0.2
        b.people_profile.angular = 0.3
        b.command = (0.0, 0.0, 0.0)
        b.hold_reason = 'NO_MOTION_RESPONSE'
        b.recovery.failed((0, 0, 0))

        def step(t):
            clock.now = t
            b.command_time = t
            b.pose_stamp = t
            b.operator_link.observe(t)
            b.health = {
                k: (t, v)
                for k, v in dict(
                    driver_status=dict(
                        posture_ready=True, body_stationary=True, vx_sent=0, vy_sent=0, wz_sent=0
                    ),
                    perception_status={'ok': True},
                    map_guard_status={'ok': True, 'reason': 'MISSION_IDLE'},
                    nav_status={'ok': True},
                ).items()
            }
            b.tick()

        for i in range(1, 14):
            step(0.4 + i * 0.05)
        return b, step, clock

    def call(self, b, episode=None, lease=None):
        return b.recover_motion(
            request(
                b.arm_lease_id if lease is None else lease,
                b.recovery.episode if episode is None else episode,
            ),
            types.SimpleNamespace(result=types.SimpleNamespace()),
        ).result

    def test_stopped_ack_is_same_lease_and_zero_no_permission(self):
        b, step, c = self.make()
        lease = b.arm_lease_id
        before = b.outputs[:]
        self.assertTrue(self.call(b).successful)
        self.assertIsNone(b.hold_reason)
        self.assertEqual(b.arm_lease_id, lease)
        self.assertEqual(b.outputs, before)
        self.assertEqual(b.command, (0, 0, 0))
        self.assertLess(b.command_time, -100)
        self.assertEqual(b.recovery.attempts, 1)
        self.assertTrue(self.call(b).successful)
        self.assertEqual(b.recovery.attempts, 1)

    def test_no_late_request_may_clear_another_episode(self):
        b, step, c = self.make()
        self.assertTrue(self.call(b).successful)
        b.hold_reason = 'NO_MOTION_RESPONSE'
        b.recovery.failed((0, 0, 0))
        self.assertFalse(self.call(b, episode=1).successful)
        self.assertEqual(b.hold_reason, 'NO_MOTION_RESPONSE')

    def test_guards_faults_link_and_operator_stop_are_not_bypassed(self):
        for change in (
            'lease',
            'stale',
            'moving',
            'mode',
            'stop',
            'driver_fault',
            'other_hold',
            'link',
        ):
            with self.subTest(change=change):
                b, step, c = self.make()
                if change == 'lease':
                    result = self.call(b, lease='different')
                else:
                    if change == 'stale':
                        b.health['perception_status'] = (-100, {'ok': True})
                    elif change == 'moving':
                        b.measured = (0.08, 0, 0)
                    elif change == 'mode':
                        b.people_profile.mode = 'APPROACH'
                    elif change == 'stop':
                        b.armed = False
                    elif change == 'driver_fault':
                        b.health['driver_status'][1]['fault'] = 'TELEMETRY_FAULT'
                    elif change == 'other_hold':
                        b.hold_reason = 'INVALID_RESPONSE_INPUT'
                    elif change == 'link':
                        b.operator_link.requires_resume = True
                    result = self.call(b)
                self.assertFalse(result.successful)
                self.assertIsNotNone(b.hold_reason)

    def test_clearing_a_fault_does_not_bypass_wait_for_settled(self):
        b, step, c = self.make()
        b.measured = (0, 0, 0.2)
        self.assertFalse(self.call(b).successful)
        b.measured = (0, 0, 0)
        step(1.1)
        self.assertEqual(self.call(b).reason, 'RECOVERY_WAIT_STOPPED')


class MissionTests(unittest.TestCase):
    def make(self):
        n = people_fixture()
        n.alive = True
        n.mode = 'SEARCH'
        n.events = []
        n.event = lambda event, **kw: n.events.append((event, kw))
        n.next_person = types.MethodType(People.next_person, n)
        n.recovery = PeopleRecovery()
        n.lease_state_matches = types.MethodType(Console.lease_state_matches, n)
        n.guard_state = (
            100.0,
            dict(
                armed=True,
                arm_protocol='ARM_ACK_V1',
                arm_lease_id=n.arm_lease_id,
                pose=[0, 0, 0],
                operator_link={'motion_ok': True},
                hold_reason=None,
                blocking={'sensor_ok': True, 'reason': 'CLEAR'},
            ),
        )
        n.requests = []
        n.reply = Future()
        n.recover_client = types.SimpleNamespace(
            service_is_ready=lambda: True,
            call_async=lambda req: (n.requests.append(req) or n.reply),
        )
        return n, n.recovery, n.guard_state[1]

    def hold(self, n, s):
        s.update(
            hold_reason='NO_MOTION_RESPONSE',
            motion_recovery=dict(protocol='CENTER_RECOVERY_V1', episode=1, remaining=2),
        )

    def test_collision_causes_center_return_and_discards_old_capture(self):
        n, r, s = self.make()
        n.mode = 'FOLLOW'
        n.moving = True
        n.waiting_capture = {'request_id': 'old'}
        s['blocking']['reason'] = 'BRAKING_ENVELOPE_BLOCKED'
        r.tick(n, 100, s)
        n.guard_state = (101.05, s)
        r.tick(n, 101.05, s)
        self.assertTrue(r.active)
        self.assertTrue(n.search_nav.center.due)
        self.assertEqual(n.mode, 'SEARCH')
        self.assertIsNone(n.waiting_capture)
        self.assertTrue(n.replacing)
        self.assertFalse(n.signals[-1])

    def test_no_motion_recovery_waits_for_action_terminal_then_correlated_ack(self):
        n, r, s = self.make()
        self.hold(n, s)
        n.cancel_old = lambda: False
        self.assertTrue(r.tick(n, 100, s))
        self.assertFalse(n.requests)
        self.assertTrue(r.active)
        n.cancel_old = lambda: True
        n.guard_state = (100.1, s)
        with messages():
            self.assertTrue(r.tick(n, 100.1, s))
        self.assertEqual(n.requests[0].parameters[1].value.integer_value, 1)
        self.assertEqual(n.requests[0].parameters[0].value.string_value, n.arm_lease_id)
        n.reply.set_result(
            types.SimpleNamespace(
                result=types.SimpleNamespace(successful=True, reason='RECOVERY_ACKNOWLEDGED')
            )
        )
        s['hold_reason'] = None
        n.guard_state = (100.2, s)
        self.assertFalse(r.tick(n, 100.2, s))
        self.assertTrue(r.active)
        self.assertTrue(n.search_nav.center.due)
        self.assertFalse(n.signals[-1])

    def test_budget_exhaustion_keeps_process_alive_without_retry_spam(self):
        n, r, s = self.make()
        self.hold(n, s)
        s['motion_recovery']['remaining'] = 0
        n.cancel_old = lambda: True
        self.assertTrue(r.tick(n, 100, s))
        self.assertTrue(n.alive)
        self.assertFalse(n.requests)
        self.assertEqual(n.stage, 'RECOVERY_WAIT_OPERATOR_NO_RESPONSE')

    def test_link_loss_and_hard_fault_are_not_treated_as_obstacles(self):
        for fault in ('link', 'driver', 'paused', 'intent'):
            n, r, s = self.make()
            self.hold(n, s)
            if fault == 'link':
                s['operator_link']['motion_ok'] = False
            elif fault == 'driver':
                s['latched_fault'] = 'DRIVER_FAULT'
            elif fault == 'paused':
                n.paused = True
            elif fault == 'intent':
                n.intent.set('HOLD')
            with messages():
                r.tick(n, 100, s)
            self.assertFalse(n.requests)
            self.assertNotIn(True, n.signals)

    def test_center_recovery_not_preempted_by_visible_person(self):
        n, r, s = self.make()
        r.begin(n, 100, 'BLOCKED')
        n.lock.selected = 'new-person'
        called = []
        n.search_tick = lambda *a: called.append(1)
        self.assertTrue(r.search(n, 100, s, [0, 0, 0]))
        self.assertTrue(r.active)
        self.assertEqual(called, [1])
        n.search_nav.center.due = False
        self.assertTrue(r.search(n, 101, s, [1.5, 0, 0]))
        self.assertFalse(r.active)
        self.assertIsNone(n.lock.selected)
        self.assertEqual(n.events[-1][0], 'RECOVERY_COMPLETE_SEARCH_RESUMED')

    def test_service_timeout_retries_same_episode_without_unbounded_future_queue(self):
        n, r, s = self.make()
        self.hold(n, s)
        n.cancel_old = lambda: True
        with messages():
            r.tick(n, 100, s)
        n.guard_state = (103.1, s)
        r.tick(n, 103.1, s)
        self.assertTrue(n.reply.cancelled())
        self.assertIsNone(r.future)
        self.assertEqual(len(n.requests), 1)
        self.assertFalse(n.signals[-1])


if __name__ == '__main__':
    unittest.main()
