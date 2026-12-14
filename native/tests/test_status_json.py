"""Regression for the 2026-10-06 PERSON_SELECTED -> NumPy bool JSON crash.

Exercise actual acquisition, mission ticks, status methods and journal encoding;
only ROS transports are replaced. No camera, robot or motor commands.
"""

from collections import deque
from concurrent.futures import Future
import json
import math
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
from follower_core import boundary_contains, TargetLock, FollowGeometry
from nav_common import json_safe, Journal
from capture_pose import AcceptedCameraPoses
from test_capture_pose import pose_message
from test_follower import ns as follower_globals
from test_people import People, people_fixture, env as people_globals


class StatusJSONTests(unittest.TestCase):
    def setUp(self):
        for namespace in (follower_globals, people_globals):
            context = patch.dict(
                namespace, json=json, json_safe=json_safe, String=types.SimpleNamespace
            )
            context.start()
            self.addCleanup(context.stop)

    def node(self):
        n = people_fixture()
        n.cfg.update(boundary=[-2.0, 5.0, -3.0, 3.0], soft_boundary=[-1.0, 4.0, -2.0, 2.0])
        n.stage = 'FACING_TARGET'
        n.book.records = []
        n.book.eligible = lambda *a: True
        n.embedding_state = dict(state='WARM', error=None)
        n.embedding_received = time.monotonic()
        n.target_started = time.monotonic()
        n.mission_diag_time = n.last_diagnostic = -math.inf
        n.last_mission_key = n.last_follow_stage = None
        n.last_follow_log = 0.0
        n.people_reason = 'READY'
        n.people_age = 0.10
        n.used_stamp = 10100000000
        n.object_queue = deque(maxlen=8)
        n.tf_waits = 0
        n.object_frame = 'zed_left_camera_frame'
        n.object_messages = n.processed_objects = 0
        n.last_process_ms = n.last_plan_ms = 0.0
        n.box_scale = 0.5
        n.people_report = dict(
            observations=[
                dict(id='7', inside_room=np.bool_(True)),
                dict(id='8', inside_room=np.bool_(False)),
            ]
        )
        n.last_selection = dict(
            candidate=np.array([1.25, -0.50], dtype=np.float32),
            reachable_cells=np.int64(123),
            clear=np.bool_(True),
        )
        n.messages = []
        n.text_lines = []
        n.journal_lines = []
        n.mission_pub = n.follow_status = types.SimpleNamespace(publish=n.messages.append)
        n.emit = lambda text, **kw: n.text_lines.append(text)
        n.journal = types.SimpleNamespace(
            write=lambda event, **kw: n.journal_lines.append(
                json.dumps(dict(event=event, **kw), allow_nan=False)
            )
        )
        return n

    def assert_sinks(self, n):
        data = json.loads(n.messages[-1].data)
        self.assertIs(data['detections']['observations'][0]['inside_room'], True)
        self.assertIs(data['detections']['observations'][1]['inside_room'], False)
        self.assertEqual(data['route']['candidate'], [1.25, -0.50])
        self.assertEqual(data['route']['reachable_cells'], 123)
        self.assertIs(data['route']['clear'], True)
        self.assertEqual(json.loads(n.text_lines[-1].split(' ', 1)[1]), data)
        saved = json.loads(n.journal_lines[-1])
        saved.pop('event')
        self.assertEqual(saved, data)

    def test_boundary_result_is_builtin_bool_without_changing_membership(self):
        for dtype in (float, np.float32, np.float64):
            for xy, expected in [
                ((0.0, 0.0), True),
                ((5.0, 3.0), True),
                ((5.01, 0.0), False),
                ((0.0, -3.01), False),
            ]:
                with self.subTest(dtype=dtype, xy=xy):
                    result = boundary_contains(np.array(xy, dtype=dtype), [-2.0, 5.0, -3.0, 3.0])
                    self.assertIs(type(result), bool)
                    self.assertIs(result, expected)

    def test_json_preserves_boolean_number_and_array_types(self):
        value = dict(
            yes=np.bool_(True),
            no=np.bool_(False),
            count=np.int64(7),
            point=(np.float32(1.25), np.float64(-0.5)),
            bits=np.array([True, False]),
            scalar=np.array(False),
            invalid=[np.float32(np.nan), np.inf, -np.inf],
        )
        result = json.loads(json.dumps(json_safe(value), allow_nan=False))
        self.assertEqual(
            result,
            dict(
                yes=True,
                no=False,
                count=7,
                point=[1.25, -0.5],
                bits=[True, False],
                scalar=False,
                invalid=[None] * 3,
            ),
        )
        self.assertIs(type(result['no']), bool)
        self.assertIs(type(result['count']), int)

    def test_unknown_objects_are_not_silently_stringified(self):
        with self.assertRaises(TypeError):
            json.dumps(json_safe(dict(bad=object())), allow_nan=False)

    def test_people_status_encodes_nested_numpy_values_to_all_sinks(self):
        n = self.node()
        n.mission_status(10.2)
        self.assert_sinks(n)

    def test_standalone_follower_encodes_nested_numpy_values_to_all_sinks(self):
        n = self.node()
        n.publish_follow_status(10.2)
        self.assert_sinks(n)

    def test_real_person_acquisition_and_search_to_follow_tick_can_publish(self):
        n = self.node()
        n.lock = TargetLock()
        n.used_stamp = 0
        n.object_queue = deque(maxlen=8)
        n.camera_poses = AcceptedCameraPoses()
        n.buffer = types.SimpleNamespace(
            lookup_transform=lambda *a: types.SimpleNamespace(
                transform=types.SimpleNamespace(translation=None, rotation=None)
            )
        )
        n.lock_before = None
        for stamp in (10000000000, 10080000000, 10160000000):
            msg = types.SimpleNamespace(
                header=types.SimpleNamespace(
                    frame_id='zed_left_camera_frame',
                    stamp=types.SimpleNamespace(
                        sec=stamp // 1000000000, nanosec=stamp % 1000000000
                    ),
                ),
                objects=[
                    types.SimpleNamespace(
                        label='Person',
                        sublabel='',
                        tracking_available=True,
                        tracking_state=1,
                        confidence=99.0,
                        position=np.array([0.0, 2.0, 1.0]),
                        label_id=7,
                    )
                ],
            )
            n.get_clock = lambda s=stamp: types.SimpleNamespace(
                now=lambda: types.SimpleNamespace(nanoseconds=s + 20000000)
            )
            n.camera_poses.add(pose_message(stamp, xyz=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0)))
            n.objects(msg)
            n.process_people()
        self.assertEqual(n.lock.selected, '7')
        self.assertTrue(n.lock.ready(10.18))
        n.last_selection = None
        n.mode = 'SEARCH'
        n.started = n.alive = True
        n.a.distance = 1.8
        n.geometry = FollowGeometry(1.8)
        n.can_capture = lambda now: False
        sent = []
        n.spin_client = types.SimpleNamespace(
            send_goal_async=lambda goal: (sent.append(goal) or Future())
        )
        n.tick()
        self.assertEqual(n.mode, 'FOLLOW')
        n.zero_since = time.monotonic() - 0.2
        n.mission_diag_time = -math.inf
        n.tick()
        self.assertEqual(n.stage, 'FACING_TARGET')
        self.assertEqual(len(sent), 1)
        self.assertAlmostEqual(sent[0].target_yaw, math.pi / 2)
        self.assertFalse(n.signals[-1])  # no permit before action acknowledgement
        data = json.loads(n.messages[-1].data)
        self.assertEqual(data['mode'], 'FOLLOW')
        self.assertEqual(data['target_id'], '7')
        self.assertIs(data['detections']['selected_observation']['inside_room'], True)

    def test_false_boundary_diagnostic_does_not_become_truthy_text(self):
        n = self.node()
        n.people_report = dict(
            observations=[dict(id='8', inside_room=np.bool_(False), result='OUTSIDE_ROOM')]
        )
        n.mission_status(10.2)
        obs = json.loads(n.messages[-1].data)['detections']['observations'][0]
        self.assertIs(obs['inside_room'], False)
        self.assertEqual(obs['result'], 'OUTSIDE_ROOM')

    def test_control_fault_is_not_masked_by_status_serialization_in_finally(self):
        n = self.node()
        n.started = n.alive = True
        n.pending_objects = None
        n.guard_state[1]['latched_fault'] = 'LAPTOP_HEARTBEAT_LOST'
        n.tick()
        self.assertTrue(n.alive)
        self.assertEqual(n.stage, 'LAPTOP_HEARTBEAT_LOST')
        self.assertFalse(n.signals[-1])
        self.assertTrue(n.messages)

    def test_journal_accepts_numpy_boolean_without_stringifying(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict('os.environ', GO1_NAV_RUN_DIR=directory):
                journal = Journal('numpy_status')
                try:
                    journal.write('DETECTION', inside_room=np.bool_(False), count=np.int64(2))
                    data = json.loads((journal.directory / 'numpy_status.jsonl').read_text())
                    self.assertIs(data['inside_room'], False)
                    self.assertEqual(data['count'], 2)
                finally:
                    journal.close()


if __name__ == '__main__':
    unittest.main()
