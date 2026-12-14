"""Captured regressions: no-face deadlock, revisit and startup race.

Actual policy/mission/worker methods; model and transport doubles are limited
at their interfaces. No ROS, SDK or physical robot connection.
"""

import ast
from collections import deque
from concurrent.futures import Future
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch
import numpy as np
import cv2
from model_lifecycle import ModelLifecycle
from people_core import VisitBook, normalized
from recognition_gallery import RecognitionGallery
from recognition_profile import PROFILES
from embedding_geometry import crop_box, owners, image_array, camera_matrix, project
from test_people import People, people_fixture, env
from test_mission import Mission, fixture, ns as mission_globals, done

SCRIPTS = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts'


def vector(size):
    return normalized(np.arange(1, size + 1))


class EnrollmentTests(unittest.TestCase):
    def test_body_only_is_saved_and_loaded_without_claiming_face_capture(self):
        with tempfile.TemporaryDirectory() as d:
            book = VisitBook(d, model_key='models-a')
            r = book.commit_body(
                '7', (1.8, 0), 10, [vector(768)] * 3, {'face_reason': 'FACE_TOO_SMALL'}
            )
            self.assertEqual(r['enrollment'], 'BODY_ONLY_PROVISIONAL')
            self.assertFalse(r['identity_verified'])
            self.assertIsNone(book.records[0]['face'])
            loaded = VisitBook(d, model_key='models-a')
            self.assertEqual(len(loaded.records), 1)
            self.assertTrue(loaded.eligible('7', (1.8, 0), 10))  # Never reload SDK ID binding
            self.assertEqual(len(VisitBook(d, model_key='different-model').records), 0)
            loaded.records[0]['created'] = time.time() - 7201
            self.assertIsNone(loaded.body_candidate(vector(768))['index'])

    def test_three_probe_frames_suppress_revisit_but_one_frame_or_duplicates_do_not(self):
        with tempfile.TemporaryDirectory() as d:
            b = VisitBook(d)
            b.commit_body('old', (1.8, 0), 1, [vector(768)] * 3, {})
            self.assertFalse(b.revisit('new', (1.8, 0), 10, vector(768))['confirmed'])
            self.assertFalse(b.revisit('new', (1.8, 0), 10, vector(768))['confirmed'])
            self.assertFalse(b.revisit('new', (1.8, 0), 10.3, vector(768))['confirmed'])
            r = b.revisit('new', (1.8, 0), 10.7, vector(768))
            self.assertTrue(r['confirmed'])
            self.assertFalse(b.eligible('new', (1.8, 0), 10.8))
            self.assertEqual(len(b.records), 1)

    def test_weak_face_does_not_veto_but_ambiguous_body_still_needs_help(self):
        with tempfile.TemporaryDirectory() as d:
            b = VisitBook(d)
            b.commit('old', (1.8, 0), 1, [vector(128)] * 3, [vector(768)] * 3, {})
            for t in (10, 10.3, 10.7):
                r = b.revisit('new', (2, 0), t, vector(768), -vector(128))
                self.assertEqual(r['reason'], 'PROVISIONAL_BODY_MATCH')
            self.assertTrue(r['confirmed'])
            self.assertFalse(r['face_supports_body'])
            b.commit_body('other', (2, 1), 1, [vector(768)] * 3, {})
            self.assertIsNone(b.body_candidate(vector(768))['index'])

    def test_one_record_cannot_be_assigned_to_two_concurrent_visible_people(self):
        with tempfile.TemporaryDirectory() as d:
            b = VisitBook(d)
            b.commit_body('a', (2, 0), 10, [vector(768)] * 3, {})
            r = b.revisit('b', (2, 1), 10.1, vector(768))
            self.assertFalse(r['confirmed'])
            self.assertEqual(r['reason'], 'RECORD_ALREADY_VISIBLE_ON_OTHER_TRACK')

    def test_paired_face_body_gallery_survives_restart_and_ignores_corrupt_record(self):
        with tempfile.TemporaryDirectory() as d:
            b = VisitBook(d)
            b.commit('a', (2, 0), 10, [vector(128)] * 3, [vector(768)] * 3, {})
            (Path(d) / 'person_0002.npz').write_bytes(b'bad')
            loaded = VisitBook(d)
            self.assertEqual(loaded.match(vector(128), vector(768)), 0)
            self.assertEqual(len(loaded.load_errors), 1)
            loaded.commit_body('b', (2, 1), 11, [-vector(768)] * 3, {})
            self.assertTrue((Path(d) / 'person_0003.npz').exists())

    def test_recorded_small_face_errors_can_complete_body_capture_once(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.next_person = types.MethodType(People.next_person, n)
        n.capture_since = time.monotonic() - 5
        with tempfile.TemporaryDirectory() as d:
            n.book = RecognitionGallery(d, "legacy", 768, 128, dict(PROFILES["legacy"]))
            for i in range(3):
                stamp = 10200000000 + i * 300000000
                n.waiting_capture = dict(
                    request_id=str(i),
                    target_id='7',
                    stamp_ns=stamp,
                    submitted=time.monotonic(),
                    appearance_epoch=n.appearance.epoch,
                )
                payload = dict(
                    request_id=str(i),
                    target_id='7',
                    stamp_ns=stamp,
                    image_stamp_ns=stamp,
                    face_stamp_s=stamp * 1e-9,
                    face=None,
                    body=vector(768).tolist(),
                    ok=True,
                    face_reason='FACE_TOO_SMALL',
                    metrics={'face_pixels': [24, 32]},
                )
                n.embedding_result(types.SimpleNamespace(data=json.dumps(payload)))
            self.assertEqual(len(n.book.records), 1)
            self.assertEqual(n.mode, 'SEARCH')
            self.assertIsNone(n.book.records[0]['face'])
            self.assertFalse(n.book.eligible('7', (2, 0), 10.3))

    def test_later_sdk_track_is_recognized_before_another_enrollment(self):
        n = people_fixture()
        n.mode = 'FOLLOW'
        n.model_key = 'm'
        n.next_person = types.MethodType(People.next_person, n)
        n.lock.ready = lambda t: True
        with tempfile.TemporaryDirectory() as d:
            n.book = RecognitionGallery(d, 'm', 768, 128, dict(PROFILES['legacy']))
            n.book.commit_body('old', (2, 0), 1, [vector(768)] * 3, {})
            for i, stamp in enumerate((10000000000, 10300000000, 10700000000)):
                n.waiting_probe = dict(
                    request_id=str(i),
                    target_id='7',
                    stamp_ns=stamp,
                    submitted=time.monotonic(),
                    appearance_epoch=n.appearance.epoch,
                )
                n.embedding_result(
                    types.SimpleNamespace(
                        data=json.dumps(
                            dict(
                                request_id=str(i),
                                target_id='7',
                                stamp_ns=stamp,
                                body=vector(768).tolist(),
                                face=None,
                                model_key='m',
                                image_stamp_ns=stamp,
                                ok=True,
                            )
                        )
                    )
                )
            self.assertEqual(n.mode, 'SEARCH')
            self.assertEqual(len(n.book.records), 1)
            self.assertFalse(n.book.eligible('7', (2, 0), 10.8))
            self.assertFalse(n.signals[-1])

    def test_body_fallback_waits_face_opportunity_and_motion_invalidates_samples(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.capture_since = time.monotonic()
        n.body_samples = [vector(768)] * 3
        self.assertFalse(n.finish_capture(time.monotonic() + 3.9))
        n.can_capture = lambda now: False
        n.capture_tick(time.monotonic(), n.guard_state[1])
        self.assertFalse(n.body_samples)
        self.assertEqual(n.mode, 'FOLLOW')

    def test_native_face_body_fields_validation_rejects_wrong_dimensions(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.waiting_capture = dict(
            request_id='a',
            target_id='7',
            stamp_ns=1,
            submitted=time.monotonic(),
            appearance_epoch=n.appearance.epoch,
        )
        n.embedding_result(
            types.SimpleNamespace(
                data=json.dumps(
                    dict(
                        request_id='a',
                        target_id='7',
                        stamp_ns=1,
                        image_stamp_ns=1,
                        face=None,
                        body=[1, 2],
                        ok=True,
                    )
                )
            )
        )
        self.assertEqual(n.body_samples, [])
        self.assertTrue(n.capture_reason.startswith('INVALID_EMBEDDING'))

    def test_capture_cancels_path_only_once_then_keeps_still_for_samples(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        calls = []
        n.cancel_old = lambda: (calls.append(1) or True)
        n.settled_since = time.monotonic()
        n.capture_tick(time.monotonic(), n.guard_state[1])
        n.capture_tick(time.monotonic() + 0.1, n.guard_state[1])
        self.assertEqual(calls, [1])
        self.assertFalse(n.signals[-1])
        self.assertEqual(n.stage, 'SETTLING_FOR_EMBEDDING')


class ArmRaceTests(unittest.TestCase):
    def node(self, replies):
        n = fixture()
        n.started = False
        n.arm_lease_id = None
        n.alive = True
        n.ready = lambda: True
        n.guard_heartbeat_ready = lambda: True
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=100)
        )
        n.emit = lambda *a, **kw: None
        n.arm_calls = []

        def arm(req):
            n.arm_calls.append(req)
            return done(replies.pop(0))

        n.arm = types.SimpleNamespace(call_async=arm)
        n.accepted = []
        n.accept_arm_response = lambda r: n.accepted.append(r)
        n.spin_until = lambda predicate, timeout: None
        return n

    def test_recorded_depth_stale_refusal_retries_before_initial_arm(self):
        replies = [
            types.SimpleNamespace(success=False, message='PERCEPTION: DEPTH_STALE'),
            types.SimpleNamespace(success=True, message='ok'),
        ]
        n = self.node(replies)
        with patch.dict(mission_globals, Trigger=types.SimpleNamespace(Request=lambda: None)):
            n.arm_when_ready()
        self.assertEqual(len(n.arm_calls), 2)
        self.assertEqual(len(n.accepted), 1)
        self.assertFalse(n.started)

    def test_existing_lease_is_never_rearmed(self):
        n = self.node([])
        n.arm_lease_id = 'old'
        with self.assertRaisesRegex(RuntimeError, 'INITIAL_ARM_ONLY'):
            n.arm_when_ready()
        self.assertFalse(n.arm_calls)

    def test_heartbeat_and_driver_fault_refusals_are_not_retryable(self):
        for reason in (
            'LAPTOP_HEARTBEAT_LOST',
            'DRIVER_FAULT: BATTERY_OUTSIDE_TEST_RANGE',
            'OPERATOR_STOP',
        ):
            n = self.node([types.SimpleNamespace(success=False, message=reason)])

            def reject(r):
                raise RuntimeError(r.message)

            n.accept_arm_response = reject
            with patch.dict(mission_globals, Trigger=types.SimpleNamespace(Request=lambda: None)):
                with self.assertRaisesRegex(RuntimeError, reason):
                    n.arm_when_ready()
            self.assertEqual(len(n.arm_calls), 1)


# Execute actual Worker methods, replacing ROS and neural model interfaces.
tree = ast.parse((SCRIPTS / 'embedding_worker.py').read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
worker_env = dict(
    Node=object,
    json=json,
    time=time,
    np=np,
    cv2=cv2,
    crop_box=crop_box,
    owners=owners,
    image_array=image_array,
    camera_matrix=camera_matrix,
    project=project,
    ns=lambda s: int(s.sec) * 1000000000 + s.nanosec,
    String=types.SimpleNamespace,
)
exec(
    compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPTS / 'embedding_worker.py'), 'exec'),
    worker_env,
)
Worker = worker_env['Worker']


def image_message(stamp=10000000000):
    return types.SimpleNamespace(
        encoding='bgr8',
        height=240,
        width=320,
        step=960,
        data=bytes(240 * 960),
        header=types.SimpleNamespace(
            stamp=types.SimpleNamespace(sec=stamp // 1000000000, nanosec=stamp % 1000000000),
            frame_id='optical',
        ),
    )


class WorkerTests(unittest.TestCase):
    def test_small_or_absent_face_preserves_body_with_quality_diagnostics(self):
        w = Worker.__new__(Worker)
        w.real = None
        w.a = types.SimpleNamespace(face_source='zed')
        row = np.array([100, 10, 24, 30] + [105, 20] * 5 + [0.99])

        def bad_face(*a):
            raise ValueError('DEGENERATE_FACE_LANDMARKS')

        w.models = types.SimpleNamespace(
            body=lambda im: vector(768),
            faces_in_box=lambda *a: [row],
            face_with_metrics=bad_face,
            manifest={},
            model_key='m',
        )
        req = dict(
            request_id='a',
            target_id='7',
            stamp_ns=10000000000,
            box_scale=1.0,
            boxes=[dict(id='7', box=[80, 0, 200, 235])],
        )
        r = w.infer(req, image_message(), None)
        self.assertTrue(r['ok'])
        self.assertIsNone(r['face'])
        self.assertEqual(len(r['body']), 768)
        self.assertEqual(r['face_reason'], 'OPTIONAL_FACE_UNAVAILABLE: DEGENERATE_FACE_LANDMARKS')
        self.assertEqual(r['metrics']['face_pixels'], [24, 30])
        w.models.faces_in_box = lambda *a: []
        r = w.infer(req, image_message(), None)
        self.assertTrue(r['ok'])
        self.assertEqual(r['face_reason'], 'NO_UNIQUE_ASSOCIATED_FACE')

    def test_body_overlap_rejects_capture_instead_of_enrolling_two_people(self):
        w = Worker.__new__(Worker)
        w.real = None
        w.a = types.SimpleNamespace(face_source='zed')
        w.models = types.SimpleNamespace(body=lambda im: vector(768))
        req = dict(
            request_id='a',
            target_id='7',
            stamp_ns=10000000000,
            box_scale=1.0,
            boxes=[dict(id='7', box=[80, 0, 200, 235]), dict(id='8', box=[100, 0, 220, 235])],
        )
        with self.assertRaisesRegex(ValueError, 'TARGET_BODY_OCCLUDED'):
            w.infer(req, image_message(), None)

    def test_rgb_arrival_race_waits_but_never_pairs_wrong_capture_time(self):
        w = Worker.__new__(Worker)
        w.ready = True
        w.lifecycle = ModelLifecycle()
        w.lifecycle.state = 'WARM'
        w.future = None
        w.pending_image = None
        w.images = deque([image_message(9800000000)])
        w.info = types.SimpleNamespace(
            width=320, height=240, header=types.SimpleNamespace(frame_id='optical')
        )
        w.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=10100000000)
        )
        sent = []
        w.result = types.SimpleNamespace(publish=sent.append)
        jobs = []
        w.pool = types.SimpleNamespace(submit=lambda *args: (jobs.append(args) or Future()))
        req = dict(protocol='CAPTURE_V2', request_id='a', stamp_ns=10000000000)
        w.receive(types.SimpleNamespace(data=json.dumps(req)))
        self.assertFalse(jobs)
        self.assertFalse(sent)
        self.assertIsNotNone(w.pending_image)
        w.images.append(image_message())
        w.dispatch_image()
        self.assertEqual(len(jobs), 1)
        self.assertIsNone(w.pending_image)
        w.future = None
        w.pending_image = (req, time.monotonic() - 1)
        w.images = deque([image_message(9800000000)])
        w.dispatch_image()
        self.assertEqual(json.loads(sent[-1].data)['reason'], 'RGB_OBJECT_TIME_MISMATCH')


if __name__ == '__main__':
    unittest.main()
