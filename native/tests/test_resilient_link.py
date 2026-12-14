"""Packet-delay and actual bridge/mission regression tests, no ROS/motors."""

from concurrent.futures import Future
import math
import time
import types
import unittest
from runtime_link import ChallengeReceiver, OperatorLink
from motion_response import MotionResponse
from test_lease_handshake import load_class, LEASE
from test_mission import fixture, done, ns as mission_ns


class RoundTrips(unittest.TestCase):
    def test_initial_packet_only_issues_challenge(self):
        r = ChallengeReceiver('a')
        ok, reply = r.receive(b'a:1:', ('host', 1), 0.0)
        self.assertFalse(ok)
        self.assertTrue(reply.startswith(b'a:Q:'))
        nonce = reply.decode().split(':')[2]
        self.assertTrue(r.receive(('a:2:' + nonce).encode(), ('host', 1), 0.05)[0])

    def test_replay_delayed_or_other_peer_echo_cannot_refresh(self):
        r = ChallengeReceiver('a')
        _, reply = r.receive(b'a:1:', ('host', 1), 0.0)
        nonce = reply.decode().split(':')[2]
        packet = ('a:2:' + nonce).encode()
        self.assertFalse(r.receive(packet, ('host', 2), 0.02)[0])
        self.assertTrue(r.receive(packet, ('host', 1), 0.05)[0])
        self.assertFalse(r.receive(packet, ('host', 1), 0.06)[0])
        self.assertFalse(r.receive(('a:100:' + nonce).encode(), ('host', 1), 0.4)[0])

    def test_bad_packets_do_not_issue_token_challenges(self):
        r = ChallengeReceiver('a')
        for p in (b'b:1:', b'a:x:', b'a:-1:', b'a:1', b'\xff', b'a:1:x:y'):
            self.assertEqual(r.receive(p, ('h', 1), 0.0), (False, None))

    def test_link_diagnostics_keep_expiry_and_replay_checks(self):
        r = ChallengeReceiver('a')
        _, reply = r.receive(b'a:1:', ('h', 1), 0.0)
        nonce = reply.decode().split(':')[2]
        self.assertTrue(r.receive(('a:2:' + nonce).encode(), ('h', 1), 0.10)[0])
        self.assertAlmostEqual(r.diagnostics()['last_challenge_age_s'], 0.10)
        self.assertFalse(r.receive(('a:2:' + nonce).encode(), ('h', 1), 0.11)[0])
        self.assertFalse(r.receive(('a:3:' + nonce).encode(), ('h', 1), 0.3)[0])
        self.assertEqual(r.diagnostics()['rejection_reasons']['OLD_SEQUENCE'], 1)


class LinkTiming(unittest.TestCase):
    def warmed(self):
        r = OperatorLink()
        for i in range(7):
            r.observe(i * 0.05)
        self.assertTrue(r.status(0.30)['motion_ok'])
        return r

    def test_brief_jitter_scales_then_recovers_without_disarm(self):
        r = self.warmed()
        self.assertLess(r.status(0.65)['scale'], 1.0)
        self.assertGreater(r.status(0.65)['scale'], 0.0)
        r.observe(0.7)
        self.assertTrue(r.status(0.7)['motion_ok'])

    def test_half_second_plus_gap_pauses_and_reconfirms(self):
        r = self.warmed()
        self.assertEqual(r.status(1.0)['state'], 'LINK_PAUSED')
        r.observe(1.0)
        self.assertFalse(r.status(1.0)['motion_ok'])
        for i in range(1, 7):
            r.observe(1.0 + i * 0.05)
        self.assertTrue(r.status(1.3)['motion_ok'])
        self.assertFalse(r.requires_resume)

    def test_long_gap_cannot_be_hidden_by_next_arriving_packet(self):
        r = self.warmed()
        # No intervening status call: receipt itself must detect the outage.
        for i in range(7):
            r.observe(4.0 + i * 0.05)
        self.assertEqual(r.status(4.3)['state'], 'LINK_RESUME_REQUIRED')
        self.assertTrue(r.resume(4.3))
        self.assertTrue(r.status(4.3)['motion_ok'])

    def test_resume_refused_with_no_or_unconfirmed_link(self):
        r = self.warmed()
        self.assertFalse(r.resume(4.0))
        r.observe(4.0)
        self.assertFalse(r.resume(4.0))

    def test_operator_link_does_not_trust_backwards_clock_or_nan_receipt(self):
        r = self.warmed()
        r.observe(float('nan'))
        r.observe(-1.0)
        self.assertAlmostEqual(r.last, 0.30)


class BridgeIntegration(unittest.TestCase):
    def fixture(self):
        clock = types.SimpleNamespace(now=0.0)
        C = load_class(
            'lease_bridge.py',
            dict(
                time=types.SimpleNamespace(monotonic=lambda: clock.now),
                MotionResponse=MotionResponse,
                NS='/test/',
                publish_json=lambda pub, data: pub.append(data),
            ),
        )
        b = C.__new__(C)
        b.cfg = {'odom_max_age': 0.3}
        b.operator_link = OperatorLink()
        b.armed = True
        b.arm_lease_id = LEASE
        b.latch_reason = ''
        b.hold_reason = b.hold_detail = b.fault_detail = None
        b.command = (0.4, 0.2, 0.6)
        b.planned_command = b.command
        b.command_time = b.heartbeat_time = 0.0
        b.people_profile = types.SimpleNamespace(apply=lambda c: c, status=lambda: {})
        b.pose = (0.0, 0.0, 0.0)
        b.pose_stamp = 0.0
        b.measured = (0.0, 0.0, 0.0)
        b.response = MotionResponse()
        b.last_tick = 0.0
        b.last_status = -1e9
        b.last_reason = None
        b.last_reason_log = -1e9
        b.nav_warning = None
        b.heartbeat_stamp = 0
        b.accepted = b.rejected = 0
        b.velocity_samples = {}
        b.reason = 'CLEAR'
        b.health = {}
        b.outputs = []
        b.send = b.outputs.append
        b.status_pub = []
        b.log = types.SimpleNamespace(write=lambda *a, **k: None)
        b.get_logger = lambda: types.SimpleNamespace(info=lambda *a: None)
        b.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=int(clock.now * 1e9))
        )
        b.count_publishers = lambda topic: 1

        def tick(t, packet=False):
            clock.now = t
            b.command_time = t
            b.pose_stamp = t
            b.health = {
                k: (t, v)
                for k, v in dict(
                    driver_status={'posture_ready': True},
                    perception_status={'ok': True},
                    map_guard_status={'ok': True, 'reason': 'CLEAR'},
                    nav_status={'ok': True},
                ).items()
            }
            if packet:
                stamp = types.SimpleNamespace(sec=int(t), nanosec=round((t - int(t)) * 1e9))
                b.heartbeat(types.SimpleNamespace(stamp=stamp, frame_id='laptop_live_v2'))
            b.tick()

        # stamp_s is supplied at the ROS boundary, not replaced in production.
        C.heartbeat.__globals__['stamp_s'] = lambda s: s.sec + s.nanosec * 1e-9
        for i in range(1, 9):
            tick(i * 0.05, True)
        return b, tick, clock

    def test_pause_outputs_zero_retains_lease_then_recovers(self):
        b, tick, c = self.fixture()
        self.assertEqual(b.outputs[-1], b.command)
        for t in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            tick(t)
        scale = b.outputs[-1][0] / b.command[0]
        self.assertTrue(0 < scale < 1)
        self.assertAlmostEqual(b.outputs[-1][2] / b.command[2], scale)
        tick(1.01)
        self.assertEqual(b.outputs[-1], (0, 0, 0))
        self.assertTrue(b.armed)
        self.assertEqual(b.arm_lease_id, LEASE)
        for i in range(7):
            tick(1.1 + i * 0.05, True)
        self.assertEqual(b.outputs[-1], b.command)
        self.assertTrue(b.armed)

    def test_long_outage_needs_explicit_resume_same_identity(self):
        b, tick, c = self.fixture()
        for i in range(7):
            tick(4.0 + i * 0.05, True)
        self.assertEqual(b.outputs[-1], (0, 0, 0))
        self.assertTrue(b.armed)
        self.assertTrue(b.resume_link(None, types.SimpleNamespace()).success)
        tick(4.32)
        self.assertEqual(b.outputs[-1], b.command)
        self.assertEqual(b.arm_lease_id, LEASE)

    def test_stop_cannot_be_undone_by_heartbeat_or_link_resume(self):
        b, tick, c = self.fixture()
        b.stop(None, types.SimpleNamespace())
        for i in range(7):
            tick(4.0 + i * 0.05, True)
        self.assertFalse(b.resume_link(None, types.SimpleNamespace()).success)
        tick(4.32)
        self.assertEqual(b.outputs[-1], (0, 0, 0))
        self.assertFalse(b.armed)

    def test_legacy_header_never_refreshes_v2_link(self):
        b, tick, c = self.fixture()
        c.now = 0.5
        before = b.accepted
        b.heartbeat(
            types.SimpleNamespace(
                frame_id='laptop_live', stamp=types.SimpleNamespace(sec=0, nanosec=500000000)
            )
        )
        self.assertEqual(b.accepted, before)
        self.assertEqual(b.rejected, 1)


class MissionRecovery(unittest.TestCase):
    def fixture(self):
        n = fixture()
        n.alive = True
        n.started = True
        n.events = []
        n.signals = []
        n.event = lambda event, **kw: n.events.append((event, kw))
        n.publish_permit = n.signals.append
        n.guard_state = (10.0, dict(armed=True, arm_lease_id=LEASE, pose=[0, 0, 0]))
        n.progress_time = n.target_started = 5.0
        return n

    def test_short_link_pause_keeps_action_and_person_deadline(self):
        n = self.fixture()
        s = n.guard_state[1]
        s['operator_link'] = {'motion_ok': False, 'state': 'LINK_PAUSED'}
        old_target = n.target
        n.pending_path = (1, object(), False, 'GLOBAL_ROUTE')
        old_rev = n.revision
        self.assertTrue(n.runtime_hold(s, 10.0))
        self.assertFalse(n.signals[-1])
        self.assertEqual(n.revision, old_rev + 1)
        self.assertIsNone(n.pending_path)
        s['operator_link'] = {'motion_ok': True}
        n.guard_state = (10.25, s)
        self.assertFalse(n.runtime_hold(s, 10.25))
        self.assertEqual(n.target, old_target)
        self.assertAlmostEqual(n.target_started, 5.25)
        self.assertTrue(n.alive)

    def test_long_pause_cancels_once_ignores_old_plan_and_retains_destination(self):
        n = self.fixture()
        calls = []
        n.goal_handle = types.SimpleNamespace(
            cancel_goal_async=lambda: (calls.append(1) or Future())
        )
        s = n.guard_state[1]
        s['reason'] = 'PAUSED_ODOM_STALE'
        n.runtime_hold(s, 10.0)
        n.guard_state = (10.7, s)
        n.runtime_hold(s, 10.7)
        n.guard_state = (10.8, s)
        n.runtime_hold(s, 10.8)
        self.assertEqual(calls, [1])
        n.plan_result = done(
            types.SimpleNamespace(
                status=4, result=types.SimpleNamespace(path=types.SimpleNamespace(poses=[1, 2]))
            )
        )
        n.poll_actions()
        self.assertIsNone(n.pending_path)
        self.assertTrue(n.alive)
        self.assertEqual(n.target, (1.0, 0.0))
        self.assertTrue(n.replacing)

    def test_follow_acceptance_after_short_pause_is_not_stranded(self):
        n = self.fixture()
        n.moving = False
        n.follow_send = Future()
        s = n.guard_state[1]
        s['operator_link'] = {'motion_ok': False, 'state': 'LINK_PAUSED'}
        n.runtime_hold(s, 10.0)
        s['operator_link'] = {'motion_ok': True}
        n.guard_state = (10.2, s)
        self.assertFalse(n.runtime_hold(s, 10.2))
        handle = types.SimpleNamespace(accepted=True, get_result_async=lambda: Future())
        n.follow_send.set_result(handle)
        n.poll_actions()
        self.assertIs(n.goal_handle, handle)
        self.assertTrue(n.moving)

    def test_goal_change_during_pause_cannot_revive_previous_action(self):
        n = self.fixture()
        n.moving = False
        n.follow_send = Future()
        s = n.guard_state[1]
        s['operator_link'] = {'motion_ok': False, 'state': 'LINK_PAUSED'}
        n.runtime_hold(s, 10.0)
        req = types.SimpleNamespace(
            parameters=[
                types.SimpleNamespace(name=k, value=types.SimpleNamespace(type=3, double_value=v))
                for k, v in [('x', 1.5), ('y', 1.0)]
            ]
        )
        n.set_goal(req, types.SimpleNamespace(result=types.SimpleNamespace()))
        handle = types.SimpleNamespace(accepted=True, get_result_async=lambda: Future())
        n.follow_send.set_result(handle)
        n.poll_actions()
        self.assertFalse(n.moving)
        self.assertTrue(n.replacing)
        self.assertEqual(n.target, (1.5, 1.0))

    def test_explicit_stop_stays_held_without_auto_arm(self):
        n = self.fixture()
        s = n.guard_state[1]
        s['armed'] = False
        for t in (10.0, 10.1, 10.2):
            n.guard_state = (t, s)
            self.assertTrue(n.runtime_hold(s, t))
        self.assertEqual(n.stage, 'DISARMED_RESTART_CONSOLE')
        self.assertTrue(n.alive)
        self.assertNotIn(True, n.signals)

    def test_resume_does_not_claim_bridge_ack_before_future_completes(self):
        n = self.fixture()
        s = n.guard_state[1]
        s['operator_link'] = {
            'requires_resume': True,
            'motion_ok': False,
            'state': 'LINK_RESUME_REQUIRED',
        }
        f = Future()
        n.link_resume_client = types.SimpleNamespace(
            service_is_ready=lambda: True, call_async=lambda req: f
        )
        old = mission_ns.get('Trigger')
        mission_ns['Trigger'] = types.SimpleNamespace(Request=lambda: None)
        try:
            response = n.resume_goal(None, types.SimpleNamespace())
            self.assertTrue(response.success)
            self.assertTrue(n.paused)
            self.assertTrue(n.runtime_hold(s, 10.0))
            f.set_result(types.SimpleNamespace(success=False, message='not fresh'))
            self.assertTrue(n.runtime_hold(s, 10.1))
            self.assertTrue(n.paused)
        finally:
            if old is None:
                mission_ns.pop('Trigger', None)
            else:
                mission_ns['Trigger'] = old

    def test_hard_fault_keeps_process_alive_but_cannot_resume(self):
        n = self.fixture()
        s = n.guard_state[1]
        s['latched_fault'] = 'INVALID_ODOM'
        self.assertTrue(n.runtime_hold(s, 10.0))
        self.assertTrue(n.alive)
        self.assertFalse(n.resume_goal(None, types.SimpleNamespace()).success)
