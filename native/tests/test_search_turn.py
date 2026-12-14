"""Regression for recorded tiny-yaw retries and profiling after prediction."""

import math
import time
import types
import unittest
from people_policy import SearchPattern, SearchTurnWatch, MotionProfile, DEFAULTS
from test_lease_handshake import load_class
from test_people import people_fixture


def twist():
    return types.SimpleNamespace(
        linear=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )


def stamped():
    return types.SimpleNamespace(header=types.SimpleNamespace(), twist=twist())


class ProfileBeforeGuard(unittest.TestCase):
    def fixture(self):
        cls = load_class('lease_bridge.py', dict(TwistStamped=stamped))
        b = cls.__new__(cls)
        b.people_profile = MotionProfile()
        b.people_profile.reset('test')
        b.people_profile.angular = 0.3
        b.people_profile.linear = 0.12
        b.armed = True
        b.latch_reason = ''
        b.velocity_samples = {}
        self.messages = []
        self.faults = []
        b.profiled_pub = types.SimpleNamespace(publish=self.messages.append)
        b.latch = self.faults.append
        b.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(to_msg=lambda: 'source-receipt')
        )
        return b

    def test_actual_bridge_callback_limits_before_publishing_guard_input(self):
        b = self.fixture()
        m = twist()
        m.angular.z = 0.9
        b.smoothed(m)
        self.assertAlmostEqual(self.messages[-1].twist.angular.z, 0.3)
        self.assertEqual(self.messages[-1].header.frame_id, 'base_link')
        self.assertEqual(self.messages[-1].header.stamp, 'source-receipt')
        self.assertEqual(b.velocity_samples['smoothed'][1], (0, 0, 0.9))
        self.assertEqual(b.velocity_samples['profiled'][1], (0, 0, 0.3))

    def test_all_axes_keep_curvature_and_final_cap_never_amplifies(self):
        b = self.fixture()
        m = twist()
        m.linear.x = 0.5
        m.linear.y = 0.2
        m.angular.z = 0.9
        b.smoothed(m)
        v = b.velocity_samples['profiled'][1]
        self.assertLessEqual(math.hypot(*v[:2]), 0.120001)
        self.assertAlmostEqual(v[0] / 0.5, v[1] / 0.2)
        self.assertAlmostEqual(v[1] / 0.2, v[2] / 0.9)
        for before, after in zip(v, b.people_profile.apply(v)):
            self.assertAlmostEqual(after, before)
            self.assertLessEqual(abs(after), abs(before))

    def test_disarmed_and_hold_profiles_output_zero(self):
        b = self.fixture()
        m = twist()
        m.angular.z = 0.9
        b.armed = False
        b.smoothed(m)
        self.assertEqual(self.messages[-1].twist.angular.z, 0)
        b.armed = True
        b.people_profile.angular = 0
        b.people_profile.linear = 0
        b.smoothed(m)
        self.assertEqual(self.messages[-1].twist.angular.z, 0)

    def test_invalid_upstream_cannot_be_hidden_by_speed_cap(self):
        b = self.fixture()
        for x in (float('nan'), 1.0, -0.4):
            m = twist()
            m.linear.x = x
            b.smoothed(m)
        m = twist()
        m.linear.z = 0.1
        b.smoothed(m)
        self.assertEqual(len(self.faults), 4)
        self.assertEqual(self.messages, [])


class TurnRecovery(unittest.TestCase):
    def test_recorded_tiny_yaw_without_real_progress_triggers_recovery(self):
        w = SearchTurnWatch(10, 0, -1.05, 0.3)
        for t in (10.0, 10.5, 11.0, 11.5):
            self.assertIsNone(w.observe(t, 0.001, 'CLEAR_REDUCED'))
        self.assertEqual(w.observe(12.01, 0.001, 'CLEAR_REDUCED'), 'NO_YAW_PROGRESS')

    def test_true_progress_at_reduced_speed_does_not_trigger_false_stall(self):
        w = SearchTurnWatch(0, 0, 1.05, 0.3)
        for i in range(1, 31):
            self.assertIsNone(w.observe(i * 0.25, i * 0.25 * 0.13, 'CLEAR_REDUCED'))

    def test_yaw_wrap_and_short_link_hold_preserve_progress(self):
        w = SearchTurnWatch(0, 3.0, 1.0, 0.3)
        self.assertIsNone(w.observe(1, -3.0, 'CLEAR'))
        w.pause(4)
        self.assertIsNone(w.observe(5.2, -2.95, 'CLEAR'))
        self.assertEqual(w.observe(7.3, -2.95, 'CLEAR'), 'NO_YAW_PROGRESS')

    def test_continuous_collision_stops_before_two_second_progress_timeout(self):
        w = SearchTurnWatch(0, 0, 1.0, 0.3)
        self.assertIsNone(w.observe(0.1, 0, 'BRAKING_ENVELOPE_BLOCKED'))
        self.assertEqual(w.observe(0.71, 0, 'BRAKING_ENVELOPE_BLOCKED'), 'COLLISION_BLOCKED')

    def test_opposite_heading_then_one_early_planned_viewpoint(self):
        s = SearchPattern(dict(DEFAULTS))
        s.restart(10)
        s.index = 1
        s.blocked(11, (0, 0, 0), 1.05)
        # Passing the already-faced zero heading must not request the blocked left turn.
        for t in (13, 15):
            a = s.turn((0, 0, 0), t)
            if a is not None:
                self.assertLess(a, 0)
        s.blocked(16, (0, 0, 0), -1.05)
        # Both directions are temporarily suppressed, not retried each tick.
        self.assertIsNone(s.turn((0, 0, 0), 18))
        self.assertIsNotNone(s.reposition_due)
        xy = s.reposition((0, 0, 0), [-1, 4, -2, 2], 20, 0.6)
        self.assertIsNotNone(xy)
        self.assertLessEqual(math.dist(xy, (0, 0)), 0.51)
        self.assertIsNone(s.reposition((0, 0, 0), [-1, 4, -2, 2], 21, 0.6))

    def test_actual_mission_cancels_once_and_stays_alive_for_recovery(self):
        n = people_fixture()
        now = time.monotonic()
        n.mode = 'SEARCH'
        n.scan_pending = True
        n.scan_watch = SearchTurnWatch(now - 2.1, 0, -1.05, 0.3)
        n.scan_started = now - 2.1
        n.goal_handle = object()
        n.guard_state[1]['blocking'] = {'reason': 'CLEAR_REDUCED'}
        n.guard_state[1]['permitted'] = [0, 0, -0.05625]
        n.search_tick(now, n.guard_state[1], [0, 0, 0])
        self.assertFalse(n.scan_pending)
        self.assertTrue(n.replacing)
        self.assertFalse(n.signals[-1])
        self.assertGreater(n.search.dwell_until, now)

    def test_blocked_near_front_boundary_can_request_inward_viewpoint(self):
        s = SearchPattern(dict(DEFAULTS))
        s.restart(10)
        s.blocked(11, (3.25, 0, 0), 1.0)
        s.blocked(13, (3.25, 0, 0), -1.0)
        xy = s.reposition((3.25, 0, 0), [-1, 4, -2, 2], 15, 0.6)
        self.assertIsNotNone(xy)
        self.assertLess(xy[0], 3.25)
        self.assertLessEqual(math.dist(xy, (3.25, 0)), 0.51)


if __name__ == '__main__':
    unittest.main()
