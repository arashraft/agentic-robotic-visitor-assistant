import math
import unittest
import numpy as np
from native_core import navigation_footprint, planar_twist, boundary_grid
from nav_geometry import yaw_matrix


class Frames(unittest.TestCase):
    def test_bounce_does_not_move_navigation_floor(self):
        for h in (0.20, 0.28, 0.36):
            body = np.eye(4)
            body[:3, 3] = [0.7, -0.1, h]
            pitch = 0.12
            roll = -0.08
            ry = np.array(
                [
                    [math.cos(pitch), 0, math.sin(pitch)],
                    [0, 1, 0],
                    [-math.sin(pitch), 0, math.cos(pitch)],
                ]
            )
            rx = np.array(
                [
                    [1, 0, 0],
                    [0, math.cos(roll), -math.sin(roll)],
                    [0, math.sin(roll), math.cos(roll)],
                ]
            )
            body[:3, :3] = yaw_matrix(0.5) @ ry @ rx
            foot = navigation_footprint(body, 0.28, 'flat')
            np.testing.assert_allclose(foot[:3, 3], [0.7, -0.1, 0], atol=1e-10)
            np.testing.assert_allclose(foot[:3, :3], yaw_matrix(0.5), atol=1e-10)

    def test_world_heading_and_body_lateral_velocity(self):
        old = np.eye(4)
        old[:3, :3] = yaw_matrix(math.pi / 2)
        new = old.copy()
        new[0, 3] = -0.03
        vx, vy, w = planar_twist(old, new, 0.1)
        self.assertAlmostEqual(vx, 0.0)
        self.assertAlmostEqual(vy, 0.3)
        self.assertAlmostEqual(w, 0.0)

    def test_room_prior_boundary_does_not_clear(self):
        origin, g = boundary_grid(np.eye(4), [-2.5, 2.5, -2, 2], clear_room=True)

        def at(x, y):
            return g[int((y - origin[1]) / 0.05), int((x - origin[0]) / 0.05)]

        self.assertEqual(at(0, 0), 0)
        self.assertEqual(at(2.55, 0), 100)
        self.assertEqual(at(0, 2.05), 100)
