import ast
from collections import deque
from concurrent.futures import Future
import json
import math
from pathlib import Path
import tempfile
import time
import types
import unittest
import uuid
import numpy as np
from appearance_memory import AppearanceMemory
from people_policy import MissionIntent, SearchPattern, DEFAULTS
from people_directory import PeopleDirectory
from recognition_gallery import RecognitionGallery
from recognition_profile import PROFILES
from people_core import VisitBook, normalized, capture_ready, next_roam, roam_points
from embedding_geometry import owners, project, validate_transform, image_array, box_of
from follower_core import TargetLock, FollowGeometry, track_id
from follow_routes import choose_follow, choose_rectangle_reposition
from native_core import boundary_grid
from test_follower import Follower, follower_fixture, ns as follower_ns
from test_mission import Mission, SpinGoal, done


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.book = VisitBook(self.temp.name)
        self.face = normalized(np.arange(1, 129))
        self.body = normalized(np.arange(1, 769))

    def tearDown(self):
        self.temp.cleanup()

    def save(self, key='1', face=None, body=None, stamp=10):
        return self.book.commit(
            key,
            (2, 0),
            stamp,
            [self.face if face is None else face] * 3,
            [self.body if body is None else body] * 3,
            {'source': 'test'},
        )

    def test_complete_capture_saves_both_modalities_and_rejects_duplicate(self):
        self.assertTrue(self.save()['new_record'])
        self.assertFalse(self.save('new_track', stamp=14)['new_record'])
        self.assertEqual(len(self.book.records), 1)
        saved = np.load(next(Path(self.temp.name).glob('*.npz')), allow_pickle=False)
        self.assertEqual(saved['face'].shape, (128,))
        self.assertEqual(saved['body'].shape, (768,))

    def test_visited_id_expires_after_gap_or_impossible_jump(self):
        self.save()
        self.assertFalse(self.book.eligible('1', (2.1, 0), 10.1))
        self.assertTrue(self.book.eligible('1', (2.1, 0), 14.0))
        self.save()
        self.assertTrue(self.book.eligible('1', (-2, 0), 10.1))

    def test_weak_face_does_not_override_strong_body_revisit(self):
        self.save()
        self.assertFalse(self.save('2', face=-self.face, stamp=14)['new_record'])

    def test_ambiguous_face_match_is_not_merged(self):
        self.save()
        self.book.records.append(dict(name='other', face=self.face, body=self.body))
        self.assertIsNone(self.book.match(self.face, self.body))

    def test_incomplete_or_inconsistent_body_burst_cannot_mark_visited(self):
        with self.assertRaises(ValueError):
            self.book.commit('1', (0, 0), 10, [self.face] * 2, [self.body] * 2, {})
        with self.assertRaises(ValueError):
            self.book.commit(
                '1', (0, 0), 10, [self.face] * 3, [self.body, self.body, -self.body], {}
            )
        self.assertFalse(self.book.records)
        self.assertFalse(self.book.bindings)

    def test_cooldown_is_temporary_not_success(self):
        self.book.defer('1', 10)
        self.assertFalse(self.book.eligible('1', (1, 0), 20))
        self.assertTrue(self.book.eligible('1', (1, 0), 41))
        self.assertFalse(self.book.records)


class GeometryTests(unittest.TestCase):
    def test_association_rejects_overlapping_body_boxes(self):
        boxes = [dict(id='1', box=[10, 10, 100, 200]), dict(id='2', box=[20, 20, 120, 200])]
        self.assertEqual(owners(50, 50, boxes), ['1', '2'])
        self.assertEqual(owners(50, 180, boxes), [])

    def test_optical_transform_projects_translation_and_tilt(self):
        a = 0.2
        c, s = math.cos(a), math.sin(a)
        t = np.eye(4)
        t[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
        t[1, 3] = -0.2
        k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        q = project([0, 0, 2], validate_transform(t), k)
        self.assertAlmostEqual(q[0], 320)
        self.assertLess(q[1], 100)
        with self.assertRaises(ValueError):
            validate_transform(np.zeros((4, 4)))

    def test_image_stride_and_color_are_preserved(self):
        m = types.SimpleNamespace(
            encoding='rgba8',
            width=1,
            height=2,
            step=6,
            data=bytes([1, 2, 3, 255, 0, 0, 4, 5, 6, 255, 0, 0]),
        )
        a = image_array(m)
        self.assertEqual(a.tolist(), [[[3, 2, 1]], [[6, 5, 4]]])

    def test_capture_requires_stop_heading_and_stationary_person(self):
        f = dict(mode='HOLDING_DISTANCE', yaw_error=0.1)
        self.assertTrue(capture_ready(f, [0, 0], 0, 0.1, 0.1))
        self.assertFalse(capture_ready(f, [0.1, 0], 0, 0.1, 0.1))
        self.assertFalse(capture_ready(f, [0, 0], 0.2, 0.1, 0.1))
        self.assertFalse(capture_ready(f, [0, 0], 0, 0.5, 0.1))
        self.assertFalse(capture_ready(f, [0, 0], 0, 0.1, 0.4))


class DistanceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.bounds = (-2.0, 5.0, -3.0, 3.0)
        self.origin, self.grid = boundary_grid(np.eye(4), self.bounds, clear_room=True)
        self.radius = math.hypot(0.44, 0.34) + 0.03

    def mark(self, x0, x1, y0, y1):
        yy, xx = np.indices(self.grid.shape)
        x = self.origin[0] + (xx + 0.5) * 0.05
        y = self.origin[1] + (yy + 0.5) * 0.05
        self.grid[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = 100

    def route(self, person=(1.2, 0)):
        return choose_follow(
            self.grid.ravel(),
            self.grid.shape,
            0.05,
            self.origin,
            (0, 0, 0),
            person,
            2.0,
            self.radius,
            self.bounds,
            reposition=True,
            soft_bounds=(-1, 4, -2, 2),
            rectangle=(0.44, 0.34),
        )

    def test_near_person_selects_distance_increasing_backward_step(self):
        r = self.route()
        self.assertIsNotNone(r['candidate'])
        self.assertLess(r['candidate'][0], 0)
        self.assertGreater(math.dist(r['candidate'], (1.2, 0)), 1.3)

    def test_backward_obstacle_selects_side_instead(self):
        self.mark(-1.5, -0.7, -0.4, 0.4)
        r = self.route()
        self.assertIsNotNone(r['candidate'])
        self.assertGreater(abs(r['candidate'][1]), 0.25)

    def test_circle_overlap_can_retreat_when_rectangle_is_clear(self):
        self.mark(0.52, 0.58, -0.15, 0.15)
        r = self.route((0.8, 0))
        self.assertEqual(r['state'], 'DIRECT_REPOSITION')
        self.assertLess(r['candidate'][0], 0)
        self.assertLessEqual(math.dist(r['candidate'], (0, 0)), 0.751)

    def test_actual_footprint_collision_cannot_be_escaped_by_ignoring_it(self):
        self.mark(0.3, 0.4, -0.1, 0.1)
        r = self.route()
        self.assertIsNone(r['candidate'])
        self.assertEqual(r['state'], 'WAIT_ACTUAL_FOOTPRINT_CLEARANCE')

    def test_swept_rectangle_cannot_cross_thin_wall_or_hard_boundary(self):
        self.grid[:] = 100
        yy, xx = np.indices(self.grid.shape)
        x = self.origin[0] + (xx + 0.5) * 0.05
        y = self.origin[1] + (yy + 0.5) * 0.05
        self.grid[(abs(x) < 0.51) & (abs(y) < 0.41)] = 0
        r = self.route()
        self.assertIsNone(r['candidate'])

    def test_close_distance_requests_reposition_before_turn(self):
        n = follower_fixture()
        n.geometry = FollowGeometry(2)
        n.follow_state = n.geometry.update((0, 0, 0), (0, 1.2))
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertTrue(n.reposition_requested)
        self.assertFalse(n.signals[-1])

    def test_canceled_old_search_turn_cannot_trigger_person_reposition(self):
        n = follower_fixture()
        n.revision = 3
        n.follow_revision = 2
        n.follow_kind = 'TURN'
        n.replacing = True
        n.follow_result = done(types.SimpleNamespace(status=5))
        n.poll_actions()
        self.assertFalse(n.reposition_requested)


path = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts/people_mission.py'
tree = ast.parse(path.read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
env = dict(
    HumanFollower=Follower,
    ContinuousConsole=Mission,
    time=time,
    math=math,
    json=json,
    uuid=uuid,
    Spin=types.SimpleNamespace(Goal=SpinGoal),
    next_roam=next_roam,
    track_id=track_id,
    box_of=box_of,
)
exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), env)
People = env['PeopleMission']


def people_fixture():
    n = People.__new__(People)
    n.__dict__.update(follower_fixture().__dict__)
    n.cfg.update(soft_boundary=[-1, 4, -2, 2], boundary=[-2, 5, -3, 3])
    n.mode = 'FOLLOW'
    n.search_phase = 'SCAN'
    n.scan_remaining = 1
    n.scan_pending = False
    n.scan_blocked = None
    n.scan_watch = None
    n.clear_capture()
    n.target_history = deque()
    n.capture_reason = None
    n.capture_retry_at = 0.0
    n.last_sample_stamp = 0
    n.event = lambda *a, **kw: None
    n.get_clock = lambda: types.SimpleNamespace(
        now=lambda: types.SimpleNamespace(nanoseconds=10000000000)
    )
    n.lost_since = None
    n.settled_since = None
    n.book = types.SimpleNamespace(defer=lambda *a: None, directory=Path('/test/gallery'))
    n.waiting_probe = None
    n.revisit_status = None
    n.probe_at = 0.0
    n.model_key = None
    n.behavior = dict(DEFAULTS)
    n.intent = MissionIntent()
    n.search = SearchPattern(n.behavior)
    n.search.restart(time.monotonic())
    n.appearance = AppearanceMemory(768, 128)
    n.confirmed_person = None
    n.learn_after_approach = False
    n.directory = types.SimpleNamespace(seen=lambda *a: None)
    n.model_tick = lambda now: None
    n.was_inactive = False
    n.model_future = None
    n.model_control_error = None
    n.profile_ack = False
    n.book.bindings = {}
    n.book.probes = {}
    n.search_points = roam_points((-1, 4, -2, 2))
    n.search_used = {}
    n.search_started = time.monotonic()
    n.search_phase = 'SCAN'
    n.can_capture = lambda now: True
    n.next_person = lambda *a, **kw: None
    return n


class MissionSafetyTests(unittest.TestCase):
    def test_visited_person_still_causes_ambiguity_during_new_acquisition(self):
        lock = TargetLock()
        for t in (10.0, 10.08, 10.16):
            lock.ingest(
                t,
                [dict(id='new', xy=(2, 0)), dict(id='visited', xy=(2, 0.2))],
                eligible_ids={'new'},
            )
        self.assertEqual(lock.selected, 'new')
        self.assertFalse(lock.ready(10.2))
        self.assertEqual(lock.reason, 'TARGET_AMBIGUOUS')

    def test_three_distinct_results_save_then_search_and_ignore_late_reply(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.next_person = types.MethodType(People.next_person, n)
        face = normalized(np.arange(1, 129)).tolist()
        body = normalized(np.arange(1, 769)).tolist()
        with tempfile.TemporaryDirectory() as directory:
            n.book = RecognitionGallery(directory, 'legacy', 768, 128, dict(PROFILES['legacy']))
            for i in range(3):
                stamp = 10200000000 + i * 100000000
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
                    face=face,
                    body=body,
                    ok=True,
                    source='test',
                )
                n.embedding_result(types.SimpleNamespace(data=json.dumps(payload)))
            self.assertEqual(len(n.book.records), 1)
            self.assertEqual(n.mode, 'SEARCH')
            self.assertIsNone(n.lock.selected)
            self.assertFalse(n.signals[-1])
            self.assertFalse(n.book.eligible('7', (2, 0), 10.3))
            n.embedding_result(types.SimpleNamespace(data=json.dumps(payload)))
            self.assertEqual(len(n.book.records), 1)

    def test_repeated_camera_frame_cannot_satisfy_three_capture_requirement(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.capture_metadata = [dict(image_stamp_ns=1, face_stamp_s=1.0)]
        n.waiting_capture = dict(
            request_id='x',
            target_id='7',
            stamp_ns=2,
            submitted=time.monotonic(),
            appearance_epoch=n.appearance.epoch,
        )
        n.embedding_result(
            types.SimpleNamespace(
                data=json.dumps(
                    dict(
                        request_id='x',
                        target_id='7',
                        stamp_ns=2,
                        image_stamp_ns=1,
                        face_stamp_s=1.0,
                        ok=True,
                    )
                )
            )
        )
        self.assertFalse(n.face_samples)

    def test_visited_binding_is_refreshed_while_following_another_person(self):
        n = people_fixture()
        n.mode = 'FOLLOW'
        seen = []
        n.book.eligible = lambda key, xy, stamp: (seen.append(key) or False)
        n.ingest_people(
            10400000000,
            [dict(id='7', xy=(2, 0)), dict(id='8', xy=(3, 1))],
            types.SimpleNamespace(objects=[]),
        )
        self.assertEqual(seen, ['7', '8'])
        self.assertEqual(n.lock.selected, '7')

    def test_late_embedding_from_old_person_is_ignored(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.waiting_capture = dict(request_id='new', target_id='7')
        n.embedding_result(types.SimpleNamespace(data=json.dumps(dict(request_id='old', ok=True))))
        self.assertEqual(n.face_samples, [])
        self.assertIsNotNone(n.waiting_capture)

    def test_motion_interrupt_discards_entire_capture_burst(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.face_samples = [1, 2]
        n.body_samples = [1, 2]
        n.waiting_capture = {'request_id': 'old'}
        n.can_capture = lambda now: False
        n.capture_tick(time.monotonic(), n.guard_state[1])
        self.assertEqual(n.mode, 'FOLLOW')
        self.assertFalse(n.face_samples)
        self.assertIsNone(n.waiting_capture)
        self.assertFalse(n.signals[-1])

    def test_mode_switch_invalidates_inflight_path(self):
        n = people_fixture()
        n.pending_path = ('old',)
        old = n.revision
        n.change_mode('SEARCH', 'NEXT')
        self.assertGreater(n.revision, old)
        self.assertIsNone(n.pending_path)
        self.assertTrue(n.replacing)
        self.assertFalse(n.signals[-1])

    def test_search_never_spins_while_old_action_is_canceling(self):
        n = people_fixture()
        n.mode = 'SEARCH'
        n.replacing = True
        n.goal_handle = types.SimpleNamespace(cancel_goal_async=lambda: Future())
        sent = []
        n.spin_client = types.SimpleNamespace(send_goal_async=lambda g: sent.append(g))
        n.search_tick(time.monotonic(), n.guard_state[1], [0, 0, 0])
        self.assertFalse(sent)
        self.assertFalse(n.signals[-1])

    def test_blocked_scan_waits_without_ending_session(self):
        n = people_fixture()
        n.mode = 'SEARCH'
        n.scan_pending = True
        n.scan_started = time.monotonic() - 10
        n.goal_handle = object()
        n.search_tick(time.monotonic(), n.guard_state[1], [0, 0, 0])
        self.assertFalse(n.scan_pending)
        self.assertGreater(n.search.dwell_until, time.monotonic())
        self.assertTrue(n.replacing)

    def test_request_timeout_is_retryable_not_a_visit(self):
        n = people_fixture()
        n.mode = 'CAPTURE'
        n.cancel_old = lambda: True
        n.settled_since = time.monotonic() - 2
        n.capture_since = time.monotonic() - 2
        n.waiting_capture = {'submitted': time.monotonic() - 6}
        n.capture_tick(time.monotonic(), n.guard_state[1])
        self.assertIsNone(n.waiting_capture)
        self.assertEqual(n.capture_reason, 'EMBEDDING_REQUEST_TIMEOUT')
        self.assertEqual(n.mode, 'CAPTURE')

    def test_search_points_are_inside_soft_region(self):
        points = roam_points((-1, 4, -2, 2))
        used = {}
        for i in range(8):
            p = next_roam((0, 0, 0), points, used, i)
            self.assertTrue(-1 < p[0] < 4 and -2 < p[1] < 2)


if __name__ == '__main__':
    unittest.main()
