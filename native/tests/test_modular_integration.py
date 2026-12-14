"""Production mission/worker methods with transport/model boundaries replaced."""

from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
import numpy as np
from appearance_memory import AppearanceMemory
from model_lifecycle import ModelLifecycle, WarmDemand
from people_directory import PeopleDirectory
from recognition_gallery import RecognitionGallery
from recognition_profile import PROFILES
from test_people import People, people_fixture, env
from test_people_reliability import Worker, worker_env


def vector(angle, n=768):
    v = np.zeros(n, np.float32)
    v[0] = math.cos(angle)
    v[1] = math.sin(angle)
    return v


class MissionIntegration(unittest.TestCase):
    def node(self):
        n = people_fixture()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        n.book = RecognitionGallery(tmp.name, 'm', 768, 128, dict(PROFILES['legacy']))
        n.directory = PeopleDirectory(tmp.name)
        n.model_key = 'm'
        n.events = []
        n.event = lambda name, **kw: n.events.append((name, kw))
        n.next_person = types.MethodType(People.next_person, n)
        n.lock.ready = lambda stamp: True
        return n

    def test_actual_close_capture_backfills_unrecognized_approach_pose(self):
        n = self.node()
        n.book.commit_body('old', (2, 0), 1, [vector(0)] * 3, {})
        for t, angle in ((10, 1.2), (10.4, 1.2), (10.8, 0.7), (11.2, 0.7), (11.6, 0.2), (12, 0.2)):
            n.appearance.observe('7', t, (2, 0), True)
            n.appearance.add(
                dict(stamp_ns=round(t * 1e9), image_stamp_ns=round(t * 1e9), body=vector(angle)),
                dict(appearance_epoch=n.appearance.epoch, target_id='7'),
                recognized=angle < 0.3,
            )
        n.mode = 'CAPTURE'
        n.capture_since = time.monotonic() - 5
        for i in range(3):
            stamp = round((12.3 + 0.3 * i) * 1e9)
            n.lock.last_seen = stamp * 1e-9
            n.appearance.observe('7', stamp * 1e-9, (2, 0), True)
            n.waiting_capture = dict(
                request_id=str(i),
                target_id='7',
                stamp_ns=stamp,
                submitted=time.monotonic(),
                appearance_epoch=n.appearance.epoch,
            )
            result = dict(
                request_id=str(i),
                target_id='7',
                stamp_ns=stamp,
                image_stamp_ns=stamp,
                model_key='m',
                body=vector(0.1).tolist(),
                face=None,
                ok=True,
            )
            n.embedding_result(types.SimpleNamespace(data=json.dumps(result)))
        self.assertEqual(n.mode, 'SEARCH')
        self.assertEqual(len(n.book.records), 1)
        self.assertEqual(n.book.recognition_candidate(vector(1.2))['index'], 0)
        self.assertTrue(
            any(name == 'GALLERY_POSE_UPDATE' and kw['added'] > 0 for name, kw in n.events)
        )

    def test_far_ambiguity_keeps_approaching_instead_of_creating_or_skipping(self):
        n = self.node()
        n.book.commit_body('old', (2, 0), 1, [vector(0)] * 3, {})
        for i, t in enumerate((10, 10.4, 10.8)):
            stamp = round(t * 1e9)
            n.appearance.observe('7', t, (2, 0), True)
            n.waiting_probe = dict(
                request_id=str(i),
                target_id='7',
                stamp_ns=stamp,
                submitted=time.monotonic(),
                appearance_epoch=n.appearance.epoch,
            )
            result = dict(
                request_id=str(i),
                stamp_ns=stamp,
                image_stamp_ns=stamp,
                body=vector(0.65).tolist(),
                face=None,
                model_key='m',
                ok=True,
            )
            n.embedding_result(types.SimpleNamespace(data=json.dumps(result)))
        self.assertEqual(n.mode, 'FOLLOW')
        self.assertEqual(len(n.book.records), 1)
        self.assertTrue(n.appearance.needs_learning())
        self.assertFalse(n.book.cooldowns)

    def test_find_known_person_finishes_in_hold_and_does_not_enroll_an_unknown(self):
        n = self.node()
        n.book.commit_body('old', (2, 0), 1, [vector(0)] * 3, {})
        n.intent.set('FIND', 'person_0001')
        n.mode = 'CAPTURE'
        n.capture_since = time.monotonic() - 5
        n.body_samples = [vector(1.5)] * 3
        n.lock.last_seen = 10
        self.assertTrue(n.finish_capture(time.monotonic()))
        self.assertEqual(len(n.book.records), 1)
        self.assertEqual(n.intent.task, 'FIND')
        self.assertEqual(n.mode, 'SEARCH')
        n.mode = 'CAPTURE'
        n.lock.selected = 'new'
        n.lock.xy = (2, 0)
        n.lock.last_seen = 20
        n.body_samples = [vector(0)] * 3
        n.capture_since = time.monotonic() - 5
        self.assertTrue(n.finish_capture(time.monotonic()))
        self.assertEqual(n.intent.task, 'HOLD')
        self.assertEqual(n.intent.outcome['person'], 'person_0001')
        self.assertFalse(n.signals[-1])

    def test_profile_must_be_acknowledged_before_actual_mission_permission(self):
        n = self.node()
        n.mode = 'SEARCH'
        n.arm_lease_id = 'a' * 32
        n.alive = True
        n.profile_sequence = 0
        n.profile_signature = None
        messages = []
        n.profile_pub = types.SimpleNamespace(publish=messages.append)
        output = []
        transport = types.SimpleNamespace(publish_permit=lambda node, allow: output.append(allow))
        with patch.dict(env, ContinuousConsole=transport, String=types.SimpleNamespace):
            People.publish_permit(n, True)
            self.assertFalse(output[-1])
            sent = json.loads(messages[-1].data)
            n.guard_state = (
                time.monotonic(),
                dict(
                    people_motion_profile={
                        k: v for k, v in sent.items() if k not in ('protocol', 'stamp_ns')
                    }
                ),
            )
            People.publish_permit(n, True)
            self.assertTrue(output[-1])
            n.mode = 'FOLLOW'
            People.publish_permit(n, True)
            self.assertFalse(output[-1])
            self.assertEqual(json.loads(messages[-1].data)['linear'], 0.60)

    def test_new_task_invalidates_prior_actions_and_pose_history(self):
        n = self.node()
        n.appearance.observe('7', 10, (2, 0), True)
        n.appearance.add(
            dict(stamp_ns=10000000000, image_stamp_ns=10000000000, body=vector(1.2)),
            dict(target_id='7', appearance_epoch=n.appearance.epoch),
        )
        n.pending_path = ('old path',)
        revision = n.revision
        request = types.SimpleNamespace(
            parameters=[
                types.SimpleNamespace(
                    name='command', value=types.SimpleNamespace(type=4, string_value='HOLD')
                )
            ]
        )
        response = types.SimpleNamespace(result=types.SimpleNamespace())
        n.control_request(request, response)
        self.assertTrue(response.result.successful)
        self.assertEqual(n.intent.task, 'HOLD')
        self.assertIsNone(n.pending_path)
        self.assertGreater(n.revision, revision)
        self.assertFalse(n.appearance.samples)
        self.assertTrue(n.replacing)
        self.assertFalse(n.signals[-1])

    def test_pause_discards_partial_capture_and_late_result(self):
        n = self.node()
        n.mode = 'CAPTURE'
        n.started = True
        n.paused = True
        n.pending_objects = None
        n.process_people = lambda: None
        n.mission_status = lambda ros: None
        n.a.observe = False
        n.body_samples = [vector(0)] * 2
        n.waiting_capture = {'request_id': 'late'}
        n.tick()
        self.assertFalse(n.body_samples)
        self.assertIsNone(n.waiting_capture)
        self.assertEqual(n.mode, 'FOLLOW')
        n.embedding_result(types.SimpleNamespace(data=json.dumps(dict(ok=True, request_id='late'))))
        self.assertFalse(n.book.records)
        self.assertFalse(n.signals[-1])

    def test_mission_never_requests_idle_unload_in_hold_or_pause(self):
        n = self.node()
        n.warm_demand = WarmDemand(n.behavior['model_idle_s'])
        n.model_requested = None
        n.model_future = None
        n.model_request_at = 0.0
        requests = []

        def send(request):
            requests.append(request.data)
            future = Future()
            future.set_result(types.SimpleNamespace(success=True))
            return future

        n.model_client = types.SimpleNamespace(service_is_ready=lambda: True, call_async=send)
        with patch.dict(env, SetBool=types.SimpleNamespace(Request=types.SimpleNamespace)):
            People.model_tick(n, 100)
            People.model_tick(n, 101)
            n.intent.set('HOLD')
            for stamp in (102, 148, 4000, 86400 * 30):
                People.model_tick(n, stamp)
            n.intent.set('DISCOVER')
            n.paused = True
            People.model_tick(n, 86400 * 31)
            n.paused = False
            People.model_tick(n, 86400 * 31 + 1)
        self.assertEqual(requests, [True])
        self.assertIsNone(n.model_future)


class WorkerLifecycleTests(unittest.TestCase):
    def test_actual_worker_drains_before_cooling_and_warms_on_same_owner_thread(self):
        w = Worker.__new__(Worker)
        w.lifecycle = ModelLifecycle()
        w.future = None
        w.future_kind = None
        w.pending_image = None
        w.request = None
        w.models = None
        w.real = None
        w.ready = False
        w.error = None
        w.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(w.pool.shutdown)
        w.result = types.SimpleNamespace(publish=lambda message: None)
        w.get_logger = lambda: types.SimpleNamespace(info=lambda *a: None, error=lambda *a: None)
        events = []

        def load():
            events.append(('load', threading.get_ident()))
            return 'WARM'

        def unload():
            events.append(('unload', threading.get_ident()))
            return 'COLD'

        w.load = load
        w.unload = unload
        w.drive_lifecycle()
        w.future.result(timeout=2)
        w.poll()
        self.assertTrue(w.ready)
        gate = threading.Event()
        w.future_kind = 'INFER'
        w.request = {'request_id': 'old'}
        w.future = w.pool.submit(lambda: (gate.wait(2) and dict(ok=True, request_id='old')))
        response = types.SimpleNamespace()
        w.enable(types.SimpleNamespace(data=False), response)
        self.assertTrue(response.success)
        self.assertEqual(len(events), 1)
        self.assertFalse(w.lifecycle.accepts_requests)
        gate.set()
        w.future.result(timeout=2)
        with patch.dict(worker_env, String=types.SimpleNamespace):
            w.poll()
        w.future.result(timeout=2)
        w.poll()
        self.assertEqual(w.lifecycle.state, 'COLD')
        self.assertFalse(w.ready)
        w.enable(types.SimpleNamespace(data=True), response)
        w.future.result(timeout=2)
        w.poll()
        self.assertTrue(w.ready)
        self.assertEqual([x[0] for x in events], ['load', 'unload', 'load'])
        self.assertEqual(len({x[1] for x in events}), 1)


if __name__ == '__main__':
    unittest.main()
