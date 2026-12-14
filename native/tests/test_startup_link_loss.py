"""Oct 8 failure: timers alive, camera/driver messages stop, wait timer erased."""

import json
from types import SimpleNamespace as N
import unittest

from test_zed_startup import load_ros_class, driver
from zed_startup import StartupRecovery, stationary_driver


class StartupLinkLossTests(unittest.TestCase):
    def fixture(self):
        clock = N(now=0.0)
        cls = load_ros_class(
            'zed_adapter.py',
            'Adapter',
            json=json,
            time=N(monotonic=lambda: clock.now),
            stationary_driver=stationary_driver,
            PosTrackStatus=N(OK=0),
            Trigger=N(Request=lambda: object()),
        )
        n = cls.__new__(cls)
        n.startup = StartupRecovery()
        n.startup.observe_camera(1, True, 0.0)
        n.start = None
        n.camera_status = dict(phase='RUNNING', generation=1, restart_permitted=False)
        n.camera_status_time = n.driver_time = 0.0
        n.driver_status = driver()
        n.reset_future = n.restart_future = None
        n.tracking_time = -1e9
        n.raw_stamp = -1e9
        n.odometry_status = 0
        n.cfg = dict(odom_max_age=0.3)
        n.reason = 'WAITING_FRESH_ZED_TRACKING_STATUS'
        n.sdk_map_body_z = n.sdk_map_stamp = None
        n.get_clock = lambda: N(now=lambda: N(nanoseconds=int(clock.now * 1e9)))
        n.get_logger = lambda: N(warning=lambda *a: None)
        n.log = N(write=lambda *a, **kw: None)
        n.report = lambda: None
        calls = []
        n.reset_client = N(
            service_is_ready=lambda: True,
            call_async=lambda r: (calls.append('reset') or N(done=lambda: False)),
        )
        n.restart_client = N(
            service_is_ready=lambda: True, call_async=lambda r: calls.append('restart')
        )
        return n, clock, calls

    def test_fourteen_minute_recorded_silence_keeps_cause_without_unsafe_reset(self):
        n, c, calls = self.fixture()
        self.assertFalse(n.startup_tick())
        for t in (0.7, 5.0, 20.0, 60.0, 858.0):
            c.now = t
            self.assertTrue(n.startup_tick())
            self.assertEqual(n.reason, 'WAITING_STARTUP_CAMERA_STATUS')
            self.assertEqual(n.startup.cause, 'WAITING_STARTUP_CAMERA_STATUS')
            self.assertEqual(n.startup.status(t)['wait_s'], t)
        self.assertFalse(calls)
        detail = n.startup_inputs(c.now)
        self.assertEqual(detail['camera_status_age_s'], 858.0)
        self.assertFalse(detail['driver_stationary'])

    def test_fresh_driver_alone_cannot_reset_unobserved_camera(self):
        n, c, calls = self.fixture()
        n.startup_tick()
        c.now = 40.0
        n.driver_time = 40.0
        self.assertTrue(n.startup_tick())
        self.assertFalse(calls)
        # Status callbacks recovering at the same generation allow the existing
        # camera-silence recovery to proceed, with its original elapsed wait.
        n.camera_status_time = 40.0
        self.assertTrue(n.startup_tick())
        self.assertEqual(calls, ['reset'])
        self.assertEqual(n.startup.stage, 'RESET_PENDING')

    def test_fresh_camera_alone_cannot_reset_with_cached_driver_posture(self):
        n, c, calls = self.fixture()
        n.startup_tick()
        c.now = 40.0
        n.camera_status_time = 40.0
        n.startup_tick()
        self.assertFalse(calls)
        self.assertEqual(n.startup.cause, 'WAITING_FRESH_ZED_TRACKING_STATUS')
        self.assertFalse(n.startup_inputs(40.0)['driver_stationary'])

    def test_recovered_healthy_stream_clears_pending_camera_silence(self):
        n, c, calls = self.fixture()
        n.startup_tick()
        c.now = 30.0
        n.startup_tick()
        n.camera_status_time = n.driver_time = n.tracking_time = n.raw_stamp = 30.0
        n.reason = 'SETTLING_STANDING_POSE'
        self.assertFalse(n.startup_tick())
        self.assertIsNone(n.startup.bad_since)
        self.assertFalse(calls)

    def test_post_commit_transport_silence_never_resets_camera_or_origin(self):
        n, c, calls = self.fixture()
        n.start = object()
        original = n.start
        c.now = 858.0
        self.assertFalse(n.startup_tick())
        self.assertIs(n.start, original)
        self.assertTrue(n.startup.ready)
        self.assertFalse(calls)
