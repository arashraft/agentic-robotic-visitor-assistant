import math
import unittest
import numpy as np
from native_core import OdomValidator, PlanarRecovery
from test_odom_recovery import pose


class SmallShift(unittest.TestCase):
    def run_shift(self, p, stationary=True, recovery=None):
        v = OdomValidator()
        r = recovery or PlanarRecovery()
        v.evaluate(10.0, pose(), 0.0)
        result = None
        for i in range(1, 61):
            t = i / 30.0
            v.evaluate(10.0 + t, p, t, recovery_stationary=stationary)
            if v.hold:
                result = r.consider(v, 10.0 + t, p, t, stationary)
            if result is not None:
                break
        return v, r, result

    def test_small_stationary_shift_can_rejoin_without_changing_floor_or_tilt(self):
        p = pose(x=0.12, y=0.01, yaw=0.10, roll=0.02, pitch=-0.02)
        v, r, correction = self.run_shift(p)
        self.assertIsNotNone(correction)
        accepted = correction @ p
        np.testing.assert_allclose(accepted[:2, 3], [0, 0], atol=1e-9)
        self.assertAlmostEqual(math.atan2(accepted[1, 0], accepted[0, 0]), 0.0)
        self.assertAlmostEqual(accepted[2, 3], p[2, 3])
        np.testing.assert_allclose(accepted[2, :], p[2, :], atol=1e-9)
        self.assertTrue(v.hold)  # strict validator is never weakened implicitly
        self.assertEqual(r.count, 1)
        self.assertGreaterEqual(r.last['samples'], 6)

    def test_moving_feedback_never_authorizes_continuity_shift(self):
        _, r, c = self.run_shift(pose(x=0.12), False)
        self.assertIsNone(c)
        self.assertEqual(r.count, 0)

    def test_large_shift_vertical_jump_or_tilt_stays_held(self):
        for p in (pose(x=0.151), pose(yaw=0.3), pose(z=0.4), pose(x=0.12, roll=0.12)):
            v, r, c = self.run_shift(p)
            self.assertIsNone(c)
            self.assertTrue(v.hold)
            self.assertEqual(r.count, 0)

    def test_repeated_corrections_cannot_drift_without_limit(self):
        _, r, c = self.run_shift(pose(x=0.14))
        self.assertIsNotNone(c)
        _, r, c = self.run_shift(pose(x=0.14), recovery=r)
        self.assertIsNone(c)
        self.assertEqual(r.reason, 'RECOVERY_BUDGET_EXHAUSTED')

    def test_unstable_offset_never_confirms(self):
        v = OdomValidator()
        r = PlanarRecovery()
        v.evaluate(10.0, pose(), 0.0)
        for i in range(1, 91):
            t = i / 30.0
            p = pose(x=0.12 if i % 2 else -0.12)
            v.evaluate(10.0 + t, p, t, True)
            self.assertIsNone(r.consider(v, 10.0 + t, p, t, True))
        self.assertEqual(r.count, 0)

    def test_duplicate_timestamps_do_not_count_or_age_into_recovery(self):
        v = OdomValidator()
        r = PlanarRecovery()
        v.evaluate(10.0, pose(), 0.0)
        p = pose(x=0.12)
        v.evaluate(10.03, p, 0.03)
        for i in range(100):
            self.assertIsNone(r.consider(v, 10.03, p, i * 0.05, True))
        self.assertEqual(len(r.samples), 1)
        self.assertEqual(r.count, 0)

    def test_stop_feedback_interruption_restarts_dwell(self):
        v = OdomValidator()
        r = PlanarRecovery()
        v.evaluate(10.0, pose(), 0.0)
        p = pose(x=0.12)
        for i in range(1, 30):
            t = i / 30.0
            v.evaluate(10.0 + t, p, t, True)
            self.assertIsNone(r.consider(v, 10.0 + t, p, t, i != 15))
        self.assertEqual(r.count, 0)

    def test_large_real_rotation_and_bounce_do_not_activate_recovery(self):
        v = OdomValidator()
        r = PlanarRecovery()
        for i in range(90):
            t = i / 30.0
            p = pose(
                x=0.4 * t,
                yaw=0.9 * t,
                z=0.28 + 0.03 * math.sin(12 * t),
                roll=0.06 * math.cos(12 * t),
            )
            self.assertEqual(v.evaluate(10.0 + t, p, t), 'ACCEPT')
            self.assertIsNone(r.consider(v, 10.0 + t, p, t, False))
        self.assertEqual(r.count, 0)
