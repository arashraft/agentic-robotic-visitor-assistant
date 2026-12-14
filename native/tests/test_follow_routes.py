import math
import unittest
import numpy as np
from native_core import boundary_grid
from follow_routes import choose_follow


class FollowRouteTests(unittest.TestCase):
    def setUp(self):
        self.bounds = (-1.0, 4.0, -2.0, 2.0)
        self.origin, self.grid = boundary_grid(np.eye(4), self.bounds, clear_room=True)
        self.radius = math.hypot(0.44, 0.34) + 0.03

    def choose(self, person=(3.0, 0.0), pose=(0.0, 0.0, 0.0), **kw):
        return choose_follow(
            self.grid.ravel(),
            self.grid.shape,
            0.05,
            self.origin,
            pose,
            person,
            2.0,
            self.radius,
            self.bounds,
            **kw,
        )

    def box(self, xmin, xmax, ymin, ymax, value=100):
        yy, xx = np.indices(self.grid.shape)
        x = self.origin[0] + (xx + 0.5) * 0.05
        y = self.origin[1] + (yy + 0.5) * 0.05
        self.grid[(x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)] = value

    def assert_inside(self, a):
        x, y = a['candidate']
        self.assertGreaterEqual(min(x + 1, 4 - x, y + 2, 2 - y), self.radius)

    def test_person_ahead_selects_standoff_inside_room(self):
        a = self.choose()
        self.assert_inside(a)
        self.assertEqual(a['state'], 'FOLLOW_VIEW')
        self.assertLess(abs(math.dist(a['candidate'], (3, 0)) - 2.0), 0.08)

    def test_target_beyond_boundary_chooses_nearest_inside(self):
        a = self.choose((6, 0))
        self.assert_inside(a)
        self.assertGreater(a['candidate'][0], 3.2)
        self.assertLess(a['candidate'][0], 4.0 - self.radius)

    def test_best_reachable_is_hold_not_terminal_failure(self):
        a = self.choose((6, 0))
        p = a['candidate']
        b = self.choose((6, 0), (*p, 0.0))
        self.assertIsNone(b['candidate'])
        self.assertEqual(b['state'], 'HOLD_BEST_REACHABLE_VIEW')
        c = self.choose((1, 1), (*p, 0.0))
        self.assertIsNotNone(c['candidate'])

    def test_box_at_ideal_goal_selects_another_view(self):
        self.box(0.8, 1.2, -0.3, 0.3)
        a = self.choose()
        self.assert_inside(a)
        x, y = a['candidate']
        self.assertTrue(x < 0.3 or abs(y) > 0.85)

    def test_never_selects_across_disconnected_wall(self):
        self.box(1.1, 1.2, -2.0, 2.0)
        a = self.choose((4, 0))
        self.assertIsNotNone(a['candidate'])
        self.assertLess(a['candidate'][0], 0.5)

    def test_reposition_is_short_and_footprint_safe(self):
        a = self.choose(reposition=True)
        self.assert_inside(a)
        self.assertEqual(a['state'], 'REPOSITION_VIEW')
        self.assertGreaterEqual(math.hypot(*a['candidate']), 0.30)
        self.assertLessEqual(math.hypot(*a['candidate']), 0.90)

    def test_blocked_candidates_temporarily_avoided(self):
        a = self.choose(reposition=True)
        b = self.choose(reposition=True, avoided=(a['candidate'],))
        self.assertGreater(math.dist(a['candidate'], b['candidate']), 0.25)

    def test_no_safe_space_returns_wait_without_fabricating_motion(self):
        self.grid[:] = 100
        a = self.choose(reposition=True)
        self.assertIsNone(a['candidate'])
        self.assertEqual(a['state'], 'WAIT_FOOTPRINT_CLEARANCE')

    def test_obstacle_clearing_immediately_changes_choice(self):
        self.box(0.8, 1.2, -0.3, 0.3)
        a = self.choose()
        self.box(0.8, 1.2, -0.3, 0.3, 0)
        b = self.choose()
        self.assertLess(math.dist(b['candidate'], (1, 0)), math.dist(a['candidate'], (1, 0)))

    def test_outer_band_remains_usable_despite_soft_margin(self):
        a = self.choose((6, 0), soft_margin=1.0)
        self.assertGreater(a['candidate'][0], 3.0)
        self.assert_inside(a)
