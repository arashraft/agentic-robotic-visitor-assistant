import ast
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
import numpy as np

from zed_startup import CameraProcess, StartupRecovery, stationary_driver


def driver(**changes):
    return dict(
        posture_ready=True,
        body_stationary=True,
        fault='',
        vx_sent=0.0,
        vy_sent=0.0,
        wz_sent=0.0,
        **changes,
    )


class StartupPolicyTests(unittest.TestCase):
    def ready_camera(self):
        p = StartupRecovery()
        self.assertTrue(p.observe_camera(1, True, 0.0))
        return p

    def test_healthy_start_never_retried_and_committed_origin_is_immutable(self):
        p = self.ready_camera()
        for t in range(16):
            self.assertIsNone(p.step(t, True, 'WAITING_FLOOR'))
        p.step(16.0, True, None)
        p.commit()
        for t in (30.0, 100.0, 1000.0):
            self.assertIsNone(p.step(t, True, 'NO_DATA'))
            self.assertFalse(p.observe_camera(2, True, t))
        self.assertEqual(p.generation, 1)
        self.assertFalse(p.blocking)

    def test_recorded_stall_resets_and_waits_for_validation(self):
        p = self.ready_camera()
        p.step(8.0, True, 'WAITING_ZED_FLOOR_ALIGNMENT')
        # Tracking stops following gravity realignment; changing error text must
        # not restart the watchdog each time and prevent recovery indefinitely.
        self.assertIsNone(p.step(10.0, True, 'WAITING_FRESH_ZED_TRACKING_STATUS'))
        self.assertEqual(p.step(28.0, True, 'WAITING_FRESH_ZED_TRACKING_STATUS'), 'RESET_TRACKING')
        with self.assertRaises(RuntimeError):
            p.commit()
        self.assertTrue(p.reset_done(True, 29.0))
        self.assertFalse(p.ready)
        p.step(30.0, True, None)
        p.commit()
        self.assertTrue(p.ready)

    def test_reset_timeout_requires_old_process_exit_even_if_late_response(self):
        p = self.ready_camera()
        p.step(0.0, True, 'NO_DATA')
        p.step(20.0, True, 'NO_DATA')
        self.assertEqual(p.step(28.0, True, 'NO_DATA'), 'RESTART_CAMERA')
        self.assertFalse(p.reset_done(True, 29.0))
        self.assertTrue(p.blocking)
        p.restart_done(True, 2)
        self.assertFalse(p.observe_camera(1, True, 30.0))
        self.assertFalse(p.observe_camera(2, False, 30.0))
        self.assertTrue(p.observe_camera(2, True, 31.0))
        self.assertFalse(p.blocking)

    def test_retry_budget_finite_and_never_resets_while_driver_moving(self):
        p = self.ready_camera()
        p.step(0.0, False, 'NO_DATA')
        self.assertIsNone(p.step(100.0, False, 'NO_DATA'))
        for generation in (1, 2, 3):
            self.assertEqual(p.step(100.0 * generation, True, 'NO_DATA'), 'RESET_TRACKING')
            p.reset_done(False, 100.0 * generation)
            action = p.step(100.0 * generation + 1, True, 'NO_DATA')
            if generation < 3:
                self.assertEqual(action, 'RESTART_CAMERA')
                p.restart_done(True, generation + 1)
                p.observe_camera(generation + 1, True, 100.0 * generation + 2)
                p.step(100.0 * generation + 3, True, 'NO_DATA')
            else:
                self.assertIsNone(action)
        self.assertEqual(p.error, 'STARTUP_RECOVERY_EXHAUSTED')
        self.assertTrue(p.blocking)

    def test_incomplete_restart_remains_held(self):
        p = self.ready_camera()
        p.step(0.0, True, 'NO_DATA')
        p.step(20.0, True, 'NO_DATA')
        p.reset_done(False, 21.0)
        p.step(21.0, True, 'NO_DATA')
        p.restart_done(True, 2)
        p.step(47.0, True, None)
        self.assertEqual(p.error, 'CAMERA_RESTART_TIMEOUT')
        with self.assertRaises(RuntimeError):
            p.commit()

    def test_fresh_stationary_driver_requires_zero_commands_and_no_fault(self):
        d = driver()
        self.assertTrue(stationary_driver(d, 0.1))
        for field, value in [
            ('posture_ready', False),
            ('body_stationary', False),
            ('fault', 'FAULT'),
            ('vx_sent', 0.1),
            ('vy_sent', -0.1),
            ('wz_sent', 0.2),
            ('vx_sent', float('nan')),
        ]:
            self.assertFalse(stationary_driver({**d, field: value}, 0.1))
        self.assertFalse(stationary_driver(d, 0.31))
        self.assertFalse(stationary_driver(d, -0.1))


SCRIPTS = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts'


def load_ros_class(file, name, **symbols):
    cls = next(
        n
        for n in ast.parse((SCRIPTS / file).read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    ns = dict(Node=object, **symbols)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(SCRIPTS / file), 'exec'), ns)
    return ns[name]


class StartupTransportTests(unittest.TestCase):
    def supervisor(self):
        clock = N(now=0.0)
        cls = load_ros_class(
            'zed_camera_supervisor.py',
            'CameraSupervisor',
            json=json,
            time=N(monotonic=lambda: clock.now),
            stationary_driver=stationary_driver,
            StartupRecovery=StartupRecovery,
            publish_json=lambda *a: None,
        )
        node = cls.__new__(cls)
        node.committed = False
        node.error = None
        node.phase = 'RUNNING'
        node.generation = 1
        node.restarts = 0
        node.driver_status = driver()
        node.driver_time = 0.0
        node.health_time = 0.0
        node.health = dict(
            floor_calibrated=False, startup_recovery=dict(stage='RESTART_PENDING', generation=1)
        )
        node.child = N(stop=lambda now: None)
        node.journal = N(write=lambda *a, **kw: None)
        return node, clock

    def test_restart_service_rejects_unheld_or_calibrated_or_stale_requests(self):
        node, clock = self.supervisor()
        result = node.restart(None, N())
        self.assertTrue(result.success)
        self.assertEqual(json.loads(result.message)['generation'], 2)
        self.assertEqual(node.phase, 'STOPPING')
        for condition in ('committed', 'not_held', 'stale', 'moving', 'old_generation'):
            node, clock = self.supervisor()
            if condition == 'committed':
                node.committed = True
            if condition == 'not_held':
                node.health['startup_recovery']['stage'] = 'OBSERVING'
            if condition == 'stale':
                clock.now = 2.0
            if condition == 'moving':
                node.driver_status['vy_sent'] = 0.3
            if condition == 'old_generation':
                node.health['startup_recovery']['generation'] = 0
            self.assertFalse(node.restart(None, N()).success)

    def test_origin_latches_even_if_later_health_packet_disagrees(self):
        node, clock = self.supervisor()
        node.perception(N(data='{"floor_calibrated":true}'))
        node.perception(N(data='{"floor_calibrated":false}'))
        self.assertTrue(node.committed)
        self.assertFalse(node.restart(None, N()).success)

    def test_first_launch_waits_for_continuously_settled_driver(self):
        node, clock = self.supervisor()
        node.phase = 'WAITING_SETTLED_DRIVER'
        node.stable_since = None
        node.last_report = -1e9
        node.previous_state = None
        node.status_pub = None
        node.get_logger = lambda: N(info=lambda *a: None)
        launches = []
        node.launch_camera = lambda: launches.append(clock.now)
        for t, stationary in [(0, True), (0.5, False), (0.6, True), (1.5, True)]:
            clock.now = t
            node.driver_time = t
            node.driver_status['body_stationary'] = stationary
            node.tick()
        self.assertFalse(launches)
        clock.now = 1.7
        node.driver_time = 1.7
        node.tick()
        self.assertEqual(launches, [1.7])

    def test_adapter_discards_pre_reset_captures_and_cannot_reset_run_origin(self):
        cls = load_ros_class(
            'zed_adapter.py', 'Adapter', stamp_s=lambda s: s.sec + s.nanosec * 1e-9
        )
        node = cls.__new__(cls)
        node.start = None
        node.pending = object()
        node.raw_stamp = 10.0
        node.map_samples = {1: object()}
        node.raw_samples = {1: object()}
        node.odom_count = 0
        node.get_clock = lambda: N(now=lambda: N(nanoseconds=20000000000))
        node.roi_ok = True
        node.reset_startup_samples(False)
        self.assertTrue(node.roi_ok)
        self.assertIsNone(node.sdk_map_body_z)
        old = N(header=N(stamp=N(sec=19, nanosec=0)))
        node.receive(old)
        self.assertIsNone(node.pending)
        fresh = N(header=N(stamp=N(sec=20, nanosec=1)))
        node.receive(fresh)
        self.assertIs(node.pending, fresh)
        node.start = object()
        with self.assertRaises(RuntimeError):
            node.reset_startup_samples(False)

    def test_real_adapter_waits_for_restart_ack_and_invalidates_late_sdk_response(self):
        clock = N(now=0.0)
        cls = load_ros_class(
            'zed_adapter.py',
            'Adapter',
            np=np,
            json=json,
            time=N(monotonic=lambda: clock.now),
            stationary_driver=stationary_driver,
            PosTrackStatus=N(OK=0),
            Trigger=N(Request=lambda: object()),
            QoSProfile=lambda **kw: None,
            ReliabilityPolicy=N(BEST_EFFORT=0),
            Image=object,
            CompressedImage=object,
        )
        n = cls.__new__(cls)
        n.startup = StartupRecovery()
        n.start = None
        n.startup_barrier = -1e9
        n.camera_status = dict(phase='RUNNING', generation=1, restart_permitted=False)
        n.camera_status_time = 0.0
        n.reset_future = n.restart_future = None
        n.driver_status = driver()
        n.driver_time = 0.0
        n.map_samples = {}
        n.raw_samples = {}
        n.sdk_map_body_z = -0.12
        n.sdk_map_stamp = 0.0
        n.cfg = dict(odom_max_age=0.3, zed_roi_mask='/isolated/roi')
        n.roi_sub = n.roi_wakeup_sub = None
        n.roi_wakeup_topic = '/isolated/roi/compressed'
        n.create_subscription = lambda *a: object()
        n.get_clock = lambda: N(now=lambda: N(nanoseconds=int(clock.now * 1e9)))
        n.get_logger = lambda: N(warning=lambda *a: None)
        n.log = N(write=lambda *a, **kw: None)
        n.report = lambda: None
        requests = []
        done = N(reset=False)
        future = N(done=lambda: done.reset, result=lambda: N(success=True))
        n.reset_client = N(
            service_is_ready=lambda: True,
            call_async=lambda request: (requests.append('reset') or future),
            remove_pending_request=lambda f: requests.append('remove_pending'),
        )
        n.restart_client = N(
            service_is_ready=lambda: True,
            call_async=lambda request: (
                requests.append('restart')
                or N(done=lambda: True, result=lambda: N(success=True, message='{"generation":2}'))
            ),
        )

        def tick(t):
            clock.now = t
            n.driver_time = t
            n.camera_status_time = t
            return n.startup_tick()

        self.assertFalse(tick(0.0))
        self.assertTrue(tick(20.0))
        self.assertEqual(requests, ['reset'])
        self.assertTrue(tick(28.0))
        self.assertEqual(requests, ['reset'])
        done.reset = True  # old SDK call finally answers; cannot release interlock
        self.assertTrue(tick(28.1))
        self.assertEqual(n.startup.stage, 'RESTART_PENDING')
        n.camera_status['restart_permitted'] = True
        self.assertTrue(tick(28.2))
        self.assertEqual(requests, ['reset', 'restart'])
        self.assertTrue(tick(28.3))
        self.assertEqual(n.startup.stage, 'WAIT_RESTART')
        n.pending = object()
        n.map_samples = {123: object()}
        n.raw_stamp = 29.0
        n.camera_status.update(generation=2, restart_permitted=False)
        self.assertFalse(tick(30.0))
        self.assertIsNone(n.pending)
        self.assertEqual(n.map_samples, {})
        self.assertFalse(n.roi_ok)
        self.assertAlmostEqual(n.startup_barrier, 30.0)
        self.assertIsNone(n.reset_future)
        self.assertNotIn('remove_pending', requests)  # already-completed future
        n.start = np.eye(4)
        self.assertFalse(tick(31.0))
        self.assertFalse(tick(100.0))
        self.assertEqual(requests, ['reset', 'restart'])


class OwnedCameraProcessTests(unittest.TestCase):
    def test_only_owned_group_is_signaled_and_escalation_is_bounded(self):
        p = CameraProcess(['unused'])
        p.process = N(pid=12345)
        p._members_alive = lambda: True
        with patch('zed_startup.os.killpg') as kill:
            p.stop(0.0)
            p.stop(1.0)
            p.stopped(7.0)
            p.stopped(8.0)
            p.stopped(10.0)
            p.stopped(12.0)
            self.assertEqual(
                kill.call_args_list,
                [((12345, signal.SIGINT),), ((12345, signal.SIGTERM),), ((12345, signal.SIGKILL),)],
            )
        p.process = None

    def test_actual_child_group_cleanup_and_restart_without_foreign_signals(self):
        own_stat = Path('/proc/' + str(os.getpid()) + '/stat')
        if (
            os.environ.get('CODEX_PRIMARY_RUNTIME_ROOT')
            or not own_stat.exists()
            or '(caas-prefix-tra)' in own_stat.read_text()
        ):
            self.skipTest(
                'Host uses synthetic /proc entries that remain alive after waitpid; real process-group test runs on Jetson'
            )
        # This child and its grandchild are inert Python processes, never ROS or
        # the SDK. Both ignore INT/TERM to exercise bounded kill escalation.
        code = (
            'import os,signal,time,pathlib,sys; '
            'signal.signal(signal.SIGINT,signal.SIG_IGN); '
            'signal.signal(signal.SIGTERM,signal.SIG_IGN); '
            'pid=os.fork(); '
            'pathlib.Path(sys.argv[1]+str(os.getpid())).write_text(str(os.getpgrp())); '
            'time.sleep(30)'
        )
        with tempfile.TemporaryDirectory() as tmp:
            owner = CameraProcess([sys.executable, '-c', code, tmp + '/pid_'])
            owner.start()
            first = owner.process.pid
            try:
                end = time.monotonic() + 3.0
                while len(list(Path(tmp).glob('pid_*'))) < 2 and time.monotonic() < end:
                    time.sleep(0.01)
                members = list(Path(tmp).glob('pid_*'))
                self.assertEqual(len(members), 2)
                self.assertTrue(all(int(p.read_text()) == first for p in members))
                with self.assertRaises(RuntimeError):
                    owner.start()
                self.assertFalse(owner.leader_exited())
                owner.stop(0.0)
                self.assertFalse(owner.stopped(7.1))
                owner.stopped(10.1)
                end = time.monotonic() + 3.0
                while not owner.stopped(10.2) and time.monotonic() < end:
                    time.sleep(0.01)
                self.assertIsNone(owner.process)
                owner.command = [sys.executable, '-c', 'pass']
                owner.start()
                self.assertNotEqual(owner.process.pid, first)
            finally:
                owner.stop(0.0)
                owner.send(signal.SIGKILL)
                end = time.monotonic() + 3.0
                while not owner.stopped(11.0) and time.monotonic() < end:
                    time.sleep(0.01)
                self.assertIsNone(owner.process)


if __name__ == '__main__':
    unittest.main()
