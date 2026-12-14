import math
import unittest
import numpy as np
from route_choices import choose, validate_goal
from motion_response import MotionResponse


class Routes(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((120, 140), np.int8)
        self.grid[:10] = 100
        self.grid[-10:] = 100
        self.grid[:, :10] = 100
        self.grid[:, -10:] = 100

    def pick(self, target, **kw):
        return choose(
            self.grid.ravel(), self.grid.shape, 0.05, (-3.5, -3.0), (0, 0, 0), target, 0.56, **kw
        )

    def test_global_route_persists_around_box(self):
        self.grid[53:67, 86:94] = 100
        answer = self.pick((2.0, 0.0))
        self.assertEqual(answer['state'], 'GLOBAL_ROUTE')
        self.assertEqual(answer['candidate'], (2.0, 0.0))

    def test_blocked_destination_uses_reachable_nearby(self):
        self.grid[53:67, 100:108] = 100
        a = self.pick((1.7, 0.0))
        self.assertEqual(a['state'], 'NEAR_REACHABLE_GOAL')
        self.assertLess(math.dist(a['candidate'], (1.7, 0)), 1.1)
        self.grid[53:67, 100:108] = 0
        self.assertEqual(self.pick((1.7, 0.0))['state'], 'GLOBAL_ROUTE')

    def test_no_route_through_wall(self):
        self.grid[:, 87:90] = 100
        a = self.pick((2.0, 0.0))
        self.assertLess(a['candidate'][0], 0.3)

    def test_boxed_in_waits(self):
        self.grid[55:65, 65:75] = 100
        a = self.pick((1.0, 0.0))
        self.assertIsNone(a['candidate'])
        self.assertEqual(a['state'], 'WAIT_FOOTPRINT_BLOCKED')

    def test_escape_is_reachable_and_bounded(self):
        a = self.pick((2.0, 0.0), escape=True)
        self.assertEqual(a['state'], 'ESCAPE_WAYPOINT')
        self.assertGreaterEqual(math.hypot(*a['candidate']), 0.55)
        self.assertLessEqual(math.hypot(*a['candidate']), 1.5)

    def test_boundary_validation(self):
        c = {'boundary': [-2.5, 2.5, -2.0, 2.0], 'max_goal_distance': 20.0}
        validate_goal(2.4, 1.9, c)
        for xy in ((3, 0), (0, float('nan'))):
            with self.assertRaises(ValueError):
                validate_goal(*xy, c)

    def test_side_response_and_deadline(self):
        r = MotionResponse()
        for i in range(200):
            self.assertIsNone(r.update(i * 0.02, (0, i * 0.004, 0), 0, 0.2, 0))
        r = MotionResponse()
        for i in range(200):
            fault = r.update(i * 0.02, (0, 0, 0), 0, 0.2, 0)
        self.assertEqual(fault, 'NO_MOTION_RESPONSE')


class BoundaryGoalRegression(unittest.TestCase):
    def setUp(self):
        # Actual configured 5 x 4 m room inside a 7 x 6 m grid.
        self.grid = np.full((120, 140), 100, np.int8)
        self.grid[20:100, 20:120] = 0
        self.radius = math.hypot(0.44, 0.34) + 0.03

    def at(self, x, y, target):
        return choose(
            self.grid.ravel(), self.grid.shape, 0.05, (-3.5, -3.0), (x, y, 0), target, self.radius
        )

    def test_logged_boundary_goal_does_not_reject_small_remaining_approach(self):
        a = self.at(1.674, -0.051, (2.0, 0.0))
        self.assertEqual(a['state'], 'NEAR_REACHABLE_GOAL')
        self.assertGreater(a['candidate'][0], 1.8)
        # Reaching within waypoint tolerance also meets the actual goal tolerance.
        self.assertLess(math.dist(a['candidate'], (2.0, 0.0)) + 0.10, 0.30)

    def test_logged_upper_boundary_goal_selects_toward_goal_not_side_escape(self):
        a = self.at(1.660, 0.908, (2.0, 1.0))
        self.assertEqual(a['state'], 'NEAR_REACHABLE_GOAL')
        self.assertGreater(a['candidate'][1], 0.95)

    def test_reached_substitute_waits_until_map_changes(self):
        target = (2.4, 0.0)
        a = self.at(0, 0, target)
        x, y = a['candidate']
        self.assertEqual(self.at(x, y, target)['state'], 'WAIT_NEAR_REACHABLE_GOAL')

    def test_reopened_destination_returns_global_route(self):
        target = (1.0, 0.0)
        self.grid[55:65, 87:95] = 100
        a = self.at(0, 0, target)
        self.grid[55:65, 87:95] = 0
        self.assertEqual(self.at(0, 0, target)['state'], 'GLOBAL_ROUTE')
