import math
import unittest
import numpy as np
from native_core import OdomValidator, metrics, PlanarRecovery
from nav_geometry import yaw_matrix


def pose(x=0.0, y=0.0, z=0.28, yaw=0.0, roll=0.0, pitch=0.0):
    c, s = math.cos, math.sin
    rx = np.array([[1, 0, 0], [0, c(roll), -s(roll)], [0, s(roll), c(roll)]])
    ry = np.array([[c(pitch), 0, s(pitch)], [0, 1, 0], [-s(pitch), 0, c(pitch)]])
    m = np.eye(4)
    m[:3, :3] = yaw_matrix(yaw) @ ry @ rx
    m[:3, 3] = x, y, z
    return m


class OdomRecovery(unittest.TestCase):
    def test_fast_arc_with_body_bounce_stays_continuous(self):
        v = OdomValidator()
        for i in range(180):
            t = i / 30.0
            p = pose(
                x=0.6 * math.sin(0.9 * t) / 0.9,
                y=0.6 * (1 - math.cos(0.9 * t)) / 0.9,
                z=0.28 + 0.04 * math.sin(16 * t),
                yaw=0.9 * t,
                roll=0.08 * math.sin(16 * t),
                pitch=0.08 * math.cos(16 * t),
            )
            self.assertEqual(v.evaluate(100 + t, p, t), 'ACCEPT')

    def test_yaw_wrap_is_small_rotation(self):
        d = metrics(1, pose(yaw=math.pi - 0.01), 1.033, pose(yaw=-math.pi + 0.01))
        self.assertAlmostEqual(d['rotation_rad'], 0.02)
        self.assertAlmostEqual(d['yaw_rad'], 0.02)

    def test_outlier_never_published_three_returns_recover_same_origin(self):
        v = OdomValidator()
        v.evaluate(10.0, pose(), 0.0)
        self.assertEqual(v.evaluate(10.033, pose(x=1.0), 0.033), 'HOLD')
        np.testing.assert_allclose(v.body, pose())
        self.assertEqual(v.evaluate(10.066, pose(x=0.01), 0.066, recovery_stationary=True), 'HOLD')
        self.assertEqual(v.evaluate(10.099, pose(x=0.015), 0.099, recovery_stationary=True), 'HOLD')
        self.assertEqual(
            v.evaluate(10.132, pose(x=0.02), 0.132, recovery_stationary=True), 'RECOVERED'
        )
        self.assertEqual(v.recoveries, 1)
        self.assertAlmostEqual(v.body[0, 3], 0.02)
        self.assertAlmostEqual(v.last_detail['translation_m'], 1.0)

    def test_persistent_shift_cannot_age_into_acceptance(self):
        for shifted in (pose(x=0.12), pose(yaw=0.3), pose(z=0.5)):
            v = OdomValidator()
            v.evaluate(10.0, pose(), 0.0)
            for i in range(1, 301):
                result = v.evaluate(10 + i / 30.0, shifted, i / 30.0, recovery_stationary=True)
                self.assertNotIn(result, ('ACCEPT', 'RECOVERED'))
            self.assertIsNone(v.fatal)
            self.assertTrue(v.hold)
            self.assertEqual(v.reason, 'ODOM_HOLD_NEEDS_RELOCALIZATION')
            np.testing.assert_allclose(v.body, pose())

    def test_silence_during_quarantine_stays_stopped_without_killing_session(self):
        v = OdomValidator()
        v.evaluate(10.0, pose(), 0.0)
        v.evaluate(10.033, pose(x=2), 0.033)
        self.assertIsNone(v.poll(0.29))
        self.assertTrue(v.hold)
        self.assertIsNone(v.poll(60.0))
        self.assertTrue(v.hold)
        self.assertEqual(v.reason, 'ODOM_HOLD_NEEDS_RELOCALIZATION')

    def test_duplicate_good_frames_do_not_satisfy_recovery(self):
        v = OdomValidator()
        v.evaluate(10.0, pose(), 0.0)
        v.evaluate(10.033, pose(x=1), 0.033)
        self.assertEqual(v.evaluate(10.066, pose(), 0.066, recovery_stationary=True), 'HOLD')
        for i in range(5):
            self.assertEqual(v.evaluate(10.066, pose(), 0.08 + i * 0.01), 'SKIP')
        self.assertEqual(v.good, 1)

    def test_gap_no_longer_bypasses_jump_validation(self):
        v = OdomValidator()
        v.evaluate(10.0, pose(), 0.0)
        self.assertEqual(v.evaluate(11.0, pose(x=5), 1.0), 'HOLD')
        self.assertEqual(v.last_detail['rejection_reason'], 'CAPTURE_GAP')
        np.testing.assert_allclose(v.body, pose())

    def test_invalid_pose_never_accepted(self):
        v = OdomValidator()
        p = pose()
        p[0, 3] = float('nan')
        self.assertEqual(v.evaluate(10, p, 0), 'FAULT')

    def test_diagnostic_separates_vertical_and_planar_delta(self):
        d = metrics(1, pose(), 1.033, pose(z=0.4, roll=0.3))
        self.assertAlmostEqual(d['xy_m'], 0)
        self.assertAlmostEqual(d['z_m'], 0.12)
        self.assertAlmostEqual(d['rotation_rad'], 0.3)
        self.assertAlmostEqual(d['yaw_rad'], 0)


# Run the actual adapter tick with ROS publications replaced by collectors.
# This verifies rejected captures never publish an approved odometry stamp.
import ast
import types
from pathlib import Path
from native_core import WORLD, MAP, RAW, START, BODY, FOOT, navigation_footprint, planar_twist
from nav_geometry import matrix, quaternion


class FakeOdometry:
    def __init__(self):
        xyz = lambda: types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
        q = lambda: types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        self.header = types.SimpleNamespace(frame_id='', stamp=None)
        self.child_frame_id = ''
        self.pose = types.SimpleNamespace(
            pose=types.SimpleNamespace(position=xyz(), orientation=q())
        )
        self.twist = types.SimpleNamespace(twist=types.SimpleNamespace(linear=xyz(), angular=xyz()))


class AdapterQuarantine(unittest.TestCase):
    def execute(self, sequence):
        path = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts/zed_adapter.py'
        cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
        c = types.SimpleNamespace(now=0.0)
        ns = dict(
            Node=object,
            np=np,
            math=math,
            time=types.SimpleNamespace(monotonic=lambda: c.now),
            PosTrackStatus=types.SimpleNamespace(OK=0),
            stamp_s=lambda s: s.sec + s.nanosec * 1e-9,
            OdomValidator=OdomValidator,
            PlanarRecovery=PlanarRecovery,
            matrix=matrix,
            quaternion=quaternion,
            navigation_footprint=navigation_footprint,
            planar_twist=planar_twist,
            WORLD=WORLD,
            RAW=RAW,
            MAP=MAP,
            START=START,
            BODY=BODY,
            FOOT=FOOT,
            Odometry=FakeOdometry,
            tf_message=lambda *a: a,
        )
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), ns)
        n = ns['Adapter'].__new__(ns['Adapter'])
        n.odom_validator = OdomValidator()
        n.fatal = None
        n.roi_ok = True
        n.roi_sub = None
        n.roi_wakeup_sub = None
        n.cfg = {'odom_max_age': 0.3, 'terrain_profile': 'flat'}
        n.odometry_status = 0
        n.lookup = lambda *a: np.eye(4)
        n.map_samples = {}
        n.start = np.eye(4)
        n.world_raw = np.eye(4)
        n.odom_correction = np.eye(4)
        n.planar_recovery = PlanarRecovery()
        n.raw_samples = {}
        n.previous_stamp = None
        n.previous = None
        n.origin_height = 0.28
        n.publish_map_correction = lambda key: None
        published = []
        events = []
        reports = []
        transforms = []
        camera_poses = []
        n.driver_status = dict(
            posture_ready=True,
            body_stationary=True,
            fault='',
            vx_sent=0.0,
            vy_sent=0.0,
            wz_sent=0.0,
        )
        n.pub = types.SimpleNamespace(publish=lambda msg: published.append(msg.header.stamp))
        n.camera_pose_pub = types.SimpleNamespace(publish=camera_poses.append)
        n.log = types.SimpleNamespace(write=lambda name, **kw: events.append((name, kw)))
        n.broadcaster = types.SimpleNamespace(sendTransform=transforms.append)
        n.report = lambda: reports.append((n.odom_validator.hold, n.fatal))
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=int((10 + c.now + 0.08) * 1e9))
        )
        for t, x in sequence:
            c.now = t
            n.tracking_time = t
            n.driver_time = t
            m = FakeOdometry()
            m.header.frame_id = RAW
            m.child_frame_id = 'zed_camera_link'
            m.header.stamp = types.SimpleNamespace(sec=10, nanosec=round(t * 1e9))
            m.pose.pose.position.x = x
            m.pose.pose.position.z = 0.28
            n.pending = m
            n.tick()
        return n, published, events, reports, transforms, camera_poses

    def test_published_stamps_skip_outlier_and_all_unconfirmed_returns(self):
        n, published, events, reports, transforms, camera_poses = self.execute(
            [(0, 0), (0.033, 1), (0.066, 0.01), (0.099, 0.015), (0.132, 0.02)]
        )
        self.assertIsNone(n.fatal)
        self.assertEqual([s.nanosec for s in published], [0, 132000000])
        self.assertIn((True, None), reports)
        self.assertEqual(
            [e[0] for e in events], ['ODOM_SAMPLE_REJECTED', 'ODOM_RECOVERED_SAME_FRAME']
        )
        np.testing.assert_allclose(n.world_raw, np.eye(4))
        self.assertEqual(len(transforms), 2)
        self.assertEqual([m.header.stamp.nanosec for m in camera_poses], [0, 132000000])
        self.assertTrue(
            all(
                m.header.frame_id == WORLD and m.child_frame_id == 'zed_camera_link'
                for m in camera_poses
            )
        )
        self.assertAlmostEqual(camera_poses[-1].pose.pose.position.x, 0.02)
        self.assertAlmostEqual(camera_poses[-1].pose.pose.position.z, 0.28)
        for batch, stamp in zip(transforms, published):
            self.assertEqual(len(batch), 3)
            self.assertEqual(batch[0][:2], (RAW, 'zed_camera_link'))
            self.assertEqual(batch[1][:2], (WORLD, FOOT))
            self.assertEqual(batch[2][:2], (WORLD, RAW))
            np.testing.assert_allclose(batch[2][2], np.eye(4))
            self.assertIs(batch[0][3], stamp)
            self.assertIs(batch[1][3], stamp)
            self.assertAlmostEqual(batch[0][2][2, 3], 0.28)
            self.assertAlmostEqual(batch[1][2][2, 3], 0.0)

    def test_actual_adapter_recovers_small_offset_with_coherent_raw_edge(self):
        timeline = [(0, 0)] + [(i / 30.0, 0.12) for i in range(1, 30)]
        n, stamps, events, reports, batches, cameras = self.execute(timeline)
        self.assertIsNone(n.fatal)
        self.assertFalse(n.odom_validator.hold)
        self.assertEqual(n.planar_recovery.count, 1)
        self.assertIn('ODOM_SMALL_SHIFT_RECOVERED', [e[0] for e in events])
        self.assertGreater(len(stamps), 2)
        self.assertAlmostEqual(n.odom_correction[0, 3], -0.12)
        self.assertAlmostEqual(cameras[-1].pose.pose.position.x, 0.0)
        for batch, camera in zip(batches, cameras):
            raw_link, foot, world_raw = (item[2] for item in batch)
            composed = world_raw @ raw_link
            actual = matrix(camera.pose.pose.position, camera.pose.pose.orientation)
            np.testing.assert_allclose(composed, actual, atol=1e-9)
            np.testing.assert_allclose(foot[:2, 3], actual[:2, 3], atol=1e-9)
        self.assertAlmostEqual(n.origin_height, 0.28)
        np.testing.assert_allclose(n.start, np.eye(4))

    def test_slam_correction_uses_accepted_pose_of_its_capture(self):
        n, stamps, events, reports, batches, cameras = self.execute(
            [(0, 0)] + [(i / 30.0, 0.12) for i in range(1, 25)]
        )
        n.last_map_key = -1
        # The callback's matched world camera matrix must be used, even after
        # a later continuity correction. Never apply today's correction twice.
        key = next(reversed(n.raw_samples))
        accepted = n.raw_samples[key].copy()
        mapped = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=stamps[-1]),
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=2.0, y=3.0, z=0.28),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        )
        n.map_samples[key] = mapped
        del n.publish_map_correction
        n.publish_map_correction(key)
        parent, child, value, stamp = batches[-1]
        self.assertEqual((parent, child), (MAP, WORLD))
        np.testing.assert_allclose(
            value @ accepted, matrix(mapped.pose.position, mapped.pose.orientation)
        )
