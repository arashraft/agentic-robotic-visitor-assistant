import unittest
from types import SimpleNamespace as N
import numpy as np
from capture_pose import AcceptedCameraPoses


def pose_message(ns=10000000000, xyz=(0.18, 0.0, 0.45), q=(0.06, -0.1, 0.22, None)):
    q = list(q)
    if q[3] is None:
        q[3] = float(np.sqrt(1 - np.dot(q[:3], q[:3])))
    return N(
        header=N(frame_id='go1_odom', stamp=N(sec=ns // 1000000000, nanosec=ns % 1000000000)),
        child_frame_id='zed_camera_link',
        pose=N(pose=N(position=N(**dict(zip('xyz', xyz))), orientation=N(**dict(zip('xyzw', q))))),
    )


class CameraPoseTests(unittest.TestCase):
    def test_full_rotation_and_translation_survive(self):
        poses = AcceptedCameraPoses()
        poses.add(pose_message())
        transform = poses.get(10000000000)
        np.testing.assert_allclose(transform[:3, 3], [0.18, 0.0, 0.45])
        self.assertGreater(abs(transform[2, 0]), 0.1)
        self.assertGreater(abs(transform[2, 1]), 0.05)
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12)

    def test_exact_stamp_no_interpolation_or_rewrite(self):
        poses = AcceptedCameraPoses()
        poses.add(pose_message())
        self.assertIsNone(poses.get(10000000001))
        poses.add(pose_message(10000000002))
        self.assertIsNone(poses.get(10000000001))

    def test_wrong_frame_nonfinite_and_invalid_quaternion_rejected(self):
        for kind in ('parent', 'child', 'nan', 'rotation', 'stamp'):
            m = pose_message()
            poses = AcceptedCameraPoses()
            if kind == 'parent':
                m.header.frame_id = 'zed_odom_raw'
            if kind == 'child':
                m.child_frame_id = 'go1_base_footprint'
            if kind == 'nan':
                m.pose.pose.position.z = float('nan')
            if kind == 'rotation':
                m.pose.pose.orientation.w = 2.0
            if kind == 'stamp':
                m.header.stamp.sec = -1
            with self.assertRaises(ValueError):
                poses.add(m)
            self.assertFalse(poses.poses)

    def test_out_of_order_bounded_and_duplicate_immutable(self):
        poses = AcceptedCameraPoses()
        for i in range(150, 0, -1):
            poses.add(pose_message(10000000000 + i))
        self.assertEqual(len(poses.poses), 120)
        self.assertIsNone(poses.get(10000000001))
        before = poses.get(10000000150).copy()
        poses.add(pose_message(10000000150, xyz=(9, 9, 9)))
        np.testing.assert_array_equal(poses.get(10000000150), before)
