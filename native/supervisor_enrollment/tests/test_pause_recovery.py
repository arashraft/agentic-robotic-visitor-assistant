"""Readiness loss after front capture must not replay the name/audio loop."""

import ast
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import enroll
from core import CaptureInterrupted, Continuity
from voice_client import Voice


class ReadinessTests(unittest.TestCase):
    def make_node(self, healthy_at):
        # Run the real ROS client's methods with a deterministic clock; imports
        # of installed ROS types/DDS are separately covered by test_ros_native.py.
        clock = SimpleNamespace(t=10.0)
        clock.monotonic = lambda: clock.t
        tree = ast.parse((HERE / 'capture_ros.py').read_text())
        nodes = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            and n.name in ('stationary_status', 'CaptureNode')
        ]
        scope = dict(
            Node=object,
            time=clock,
            math=math,
            threading=threading,
            Continuity=Continuity,
            CaptureInterrupted=CaptureInterrupted,
            json=json,
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'capture_ros.py', 'exec'), scope)
        node = scope['CaptureNode'].__new__(scope['CaptureNode'])
        node.mu = threading.RLock()
        node.failure = None
        node.first_hold = None
        node.continuity = Continuity()
        node.replies = {}
        node.box_scale = 1.0
        node.camera_info = object()
        node.model_key = 'test'
        node.worker = dict(state='WARM', model_key='test')
        node.driver = dict(
            body_stationary=True,
            posture_ready=False,
            fault='',
            mode=1,
            phase=3,
            state_age_s=0.01,
            vx_sent=0.0,
            vy_sent=0.0,
            wz_sent=0.0,
            readiness_reason='TELEMETRY_RECOVERING_AT_ZERO',
        )
        node.get_clock = lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(nanoseconds=int(clock.t * 1e9))
        )

        def update(dt=0.0):
            clock.t += dt
            node.guard_received = node.driver_received = node.worker_received = clock.t
            node.guard = dict(armed=False, status_stamp_ns=int(clock.t * 1e9))
            node.driver['posture_ready'] = healthy_at(clock.t)

        clock.sleep = update
        update()
        return node, clock

    def test_recovery_requires_stable_readiness(self):
        node, clock = self.make_node(lambda t: 10.2 <= t < 10.7 or t >= 11.2)
        with redirect_stdout(io.StringIO()):
            node.wait_ready(seconds=5.0, stable_seconds=1.0)
        self.assertGreaterEqual(clock.t, 12.2)
        self.assertLess(clock.t, 12.5)

    def test_persistent_fault_does_not_pass_and_logs_reason(self):
        node, clock = self.make_node(lambda t: False)
        node.driver['fault'] = 'REPEATED_ROBOT_TELEMETRY_GAPS'
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaisesRegex(RuntimeError, 'readiness timeout'):
            node.wait_ready(seconds=3.0)
        self.assertIn('REPEATED_ROBOT_TELEMETRY_GAPS', out.getvalue())
        self.assertIn('"mode": 1', out.getvalue())
        self.assertNotIn('ENROLLMENT_READY_CHECK: READY', out.getvalue())

    def test_recovery_wait_has_no_deadline_but_is_interruptible(self):
        node, clock = self.make_node(lambda t: False)
        sleep = clock.sleep

        def interrupt(dt):
            if clock.t >= 145.0:
                raise KeyboardInterrupt()
            sleep(dt)

        clock.sleep = interrupt
        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            node.wait_ready(seconds=None)

    def test_first_hold_evidence_survives_recovery_until_transaction_reset(self):
        node, clock = self.make_node(lambda t: t > 11.0)
        node.continuity.lock('person', clock.t)
        node.monitor()
        self.assertEqual(
            node.first_hold['driver']['readiness_reason'], 'TELEMETRY_RECOVERING_AT_ZERO'
        )
        clock.sleep(1.2)
        with self.assertRaises(CaptureInterrupted):
            node.check()
        self.assertFalse(node.first_hold['driver']['posture_ready'])
        node.reset()
        node.check()
        self.assertIsNone(node.first_hold)


class RegistrationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'runs').mkdir()
        (self.root / 'runs/LATEST.txt').write_text('same-camera-run')
        self.logs = self.root / 'runs'
        self.node = Mock(first_hold={'reason': 'WAIT_READY_STANDING_ROBOT'})
        self.node.snapshot.return_value = dict(driver=dict(posture_ready=False, mode=1))
        self.node.check.return_value = None
        self.roster = Mock()
        self.roster.require.return_value = dict(name='Arash')
        self.voice = Mock()
        self.voice.say.side_effect = lambda text, check=lambda: None: check()

    def run_loop(self):
        enroll.registration_loop(
            self.voice, self.node, Mock(), self.roster, 'same-camera-run', self.root, self.logs
        )

    def test_persistent_hold_after_front_never_restarts_name_or_speech(self):
        self.node.wait_ready.side_effect = [None, KeyboardInterrupt()]
        with (
            patch.object(enroll, 'resolve_spoken_name', return_value='arash') as name,
            patch.object(
                enroll, 'capture_views', side_effect=CaptureInterrupted('WAIT_READY_STANDING_ROBOT')
            ),
            patch.object(enroll, 'commit') as save,
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.run_loop()
        self.assertEqual(name.call_count, 1)
        self.assertEqual(self.voice.say.call_count, 1)  # Only the pre-capture positioning prompt.
        save.assert_not_called()
        event = json.loads((self.logs / 'events.jsonl').read_text())
        self.assertTrue(event['transaction_discarded'])
        self.assertEqual(event['first_hold']['reason'], 'WAIT_READY_STANDING_ROBOT')
        self.node.wait_ready.assert_called_with(seconds=None, stable_seconds=1.0)

    def test_recovery_allows_one_new_transaction_without_old_pose_reuse(self):
        with (
            patch.object(enroll, 'resolve_spoken_name', side_effect=['arash', None]) as name,
            patch.object(
                enroll, 'capture_views', side_effect=CaptureInterrupted('WAIT_READY_STANDING_ROBOT')
            ) as capture,
            patch.object(enroll, 'commit') as save,
            redirect_stdout(io.StringIO()),
        ):
            self.run_loop()
        self.assertEqual(name.call_count, 2)
        self.assertEqual(capture.call_count, 1)
        self.assertEqual(self.node.wait_ready.call_count, 2)
        save.assert_not_called()
        self.assertIn('not saved', self.voice.say.call_args.args[0])

    def test_success_retained_if_readiness_lost_before_next_person(self):
        self.node.wait_ready.side_effect = [None, KeyboardInterrupt()]
        poses = [dict(label='front', face_samples=3)]
        with (
            patch.object(enroll, 'resolve_spoken_name', return_value='arash'),
            patch.object(enroll, 'capture_views', return_value=poses),
            patch.object(
                enroll, 'association', return_value=dict(person='person_0001', reports=[])
            ),
            patch.object(enroll, 'yes_no', return_value=True),
            patch.object(enroll, 'commit', return_value=dict(person='person_0001')) as save,
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.run_loop()
        save.assert_called_once()
        self.assertEqual(
            json.loads((self.logs / 'registered.jsonl').read_text())['person'], 'person_0001'
        )
        self.assertFalse((self.logs / 'events.jsonl').exists())
        self.assertFalse(any('not saved' in c.args[0] for c in self.voice.say.call_args_list))


class SpeechSubmissionTests(unittest.TestCase):
    def test_known_hold_prevents_audio_request_and_name_print(self):
        voice = Voice.__new__(Voice)
        voice.process = Mock()
        out = io.StringIO()
        check = Mock(side_effect=CaptureInterrupted('WAIT_READY_STANDING_ROBOT'))
        with redirect_stdout(out), self.assertRaises(CaptureInterrupted):
            voice.say('Please say your name', check=check)
        voice.process.stdin.write.assert_not_called()
        self.assertEqual(out.getvalue(), '')
        with self.assertRaises(CaptureInterrupted):
            voice.call('listen', check=check)
        voice.process.stdin.write.assert_not_called()


if __name__ == '__main__':
    unittest.main()
