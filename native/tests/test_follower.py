import ast
import math
import time
import types
import unittest
from pathlib import Path
from concurrent.futures import Future
from collections import deque
import numpy as np
from capture_pose import AcceptedCameraPoses
from test_capture_pose import pose_message
from follower_core import (
    TargetLock,
    FollowGeometry,
    track_id,
    face_person,
    face_heading,
    plan_is_current,
    boundary_contains,
    wrap,
)
from test_mission import Mission, fixture as mission_fixture, done, FollowGoal, SpinGoal


def person(key='7', xy=(2.0, 0.0)):
    return dict(id=key, xy=xy)


def acquired():
    lock = TargetLock()
    for stamp in (10.0, 10.08, 10.16):
        lock.ingest(stamp, [person()])
    assert lock.ready(10.2), lock.reason
    return lock


class LockTests(unittest.TestCase):
    def test_confirm_then_lock(self):
        lock = acquired()
        self.assertEqual(lock.selected, '7')

    def test_first_observation_wins_not_nearest(self):
        lock = TargetLock()
        lock.ingest(10.0, [person('old')])
        for t in (10.08, 10.16, 10.24):
            lock.ingest(t, [person('new', (1.0, 0.0)), person('old', (3.0, 0.0))])
        self.assertEqual(lock.selected, 'old')

    def test_first_in_frame_breaks_simultaneous_tie(self):
        lock = TargetLock()
        for t in (10.0, 10.08, 10.16):
            lock.ingest(t, [person('8', (3.0, 0.0)), person('1')])
        self.assertEqual(lock.selected, '8')

    def test_does_not_switch_when_closer_person_enters(self):
        lock = acquired()
        lock.ingest(10.24, [person('3', (1.0, 1.0)), person('7')])
        self.assertEqual(lock.selected, '7')
        self.assertTrue(lock.ready(10.3))

    def test_disappearance_stops_immediately_on_processed_message(self):
        lock = acquired()
        lock.ingest(10.24, [person('other')])
        self.assertFalse(lock.ready(10.25))
        self.assertEqual(lock.selected, '7')

    def test_stale_stream_stops(self):
        lock = acquired()
        self.assertFalse(lock.ready(10.7))
        self.assertEqual(lock.reason, 'TARGET_STALE')

    def test_short_loss_same_id_requires_three_observations(self):
        lock = acquired()
        lock.ingest(10.24, [])
        lock.ingest(10.32, [person()])
        self.assertFalse(lock.ready(10.33))
        lock.ingest(10.40, [person()])
        lock.ingest(10.48, [person()])
        self.assertTrue(lock.ready(10.5))

    def test_long_loss_waits_then_reconfirms_same_id(self):
        lock = acquired()
        self.assertFalse(lock.ready(12.0))
        self.assertEqual(lock.reason, 'WAITING_SAME_TARGET')
        for t in (12.0, 12.10, 12.20, 12.30):
            lock.ingest(t, [person()])
            self.assertFalse(lock.ready(t + 0.01))
        lock.ingest(12.40, [person()])
        self.assertTrue(lock.ready(12.41))
        self.assertEqual(lock.selected, '7')

    def test_long_loss_never_selects_different_id_even_at_same_position(self):
        lock = acquired()
        for t in (12.0, 13.0, 14.0, 15.0, 16.0):
            lock.ingest(t, [person('different')])
            self.assertFalse(lock.ready(t + 0.01))
        self.assertEqual(lock.selected, '7')

    def test_long_loss_far_same_id_does_not_relocate_lock(self):
        lock = acquired()
        old = lock.xy
        for t in (12.0, 12.1, 12.2, 12.3, 12.4):
            lock.ingest(t, [person(xy=(-3.0, 0.0))])
            self.assertFalse(lock.ready(t + 0.01))
        self.assertEqual(lock.xy, old)

    def test_stream_pause_without_timer_tick_still_requires_reconfirmation(self):
        lock = acquired()
        lock.ingest(30.0, [person()])
        self.assertFalse(lock.ready(30.01))
        for t in (30.1, 30.2, 30.3, 30.4):
            lock.ingest(t, [person()])
        self.assertTrue(lock.ready(30.41))

    def test_crossing_is_ambiguous_and_never_switches(self):
        lock = acquired()
        lock.ingest(10.24, [person(), person('3', (2.0, 0.3))])
        self.assertFalse(lock.ready(10.25))
        self.assertEqual(lock.reason, 'TARGET_AMBIGUOUS')
        self.assertEqual(lock.selected, '7')

    def test_id_position_jump_stops(self):
        lock = acquired()
        lock.ingest(10.24, [person(xy=(-2.0, 0.0))])
        self.assertFalse(lock.ready(10.25))
        self.assertEqual(lock.reason, 'TARGET_POSITION_JUMP')

    def test_duplicates_out_of_order_cannot_confirm(self):
        lock = TargetLock()
        for t in (10.0, 10.0, 9.0):
            lock.ingest(t, [person()])
        self.assertIsNone(lock.selected)

    def test_duplicate_ids_rejected(self):
        lock = acquired()
        lock.ingest(10.24, [person(), person(xy=(-2.0, 0.0))])
        self.assertFalse(lock.ready(10.25))

    def test_explicit_release_allows_different_person(self):
        lock = acquired()
        lock.reset()
        for t in (11.0, 11.08, 11.16):
            lock.ingest(t, [person('9')])
        self.assertEqual(lock.selected, '9')

    def test_legacy_and_new_id(self):
        self.assertEqual(track_id(types.SimpleNamespace(label_id=42)), '42')
        self.assertEqual(track_id(types.SimpleNamespace(label_id=0, tracking_id=55)), '55')
        self.assertIsNone(track_id(types.SimpleNamespace(label_id=-1)))


class GeometryTests(unittest.TestCase):
    def test_standoff_and_heading(self):
        g = FollowGeometry(1.5)
        s = g.update((0.0, 0.0, 0.0), (3.0, 0.0))
        self.assertEqual(s['mode'], 'FOLLOWING')
        self.assertEqual(s['goal'], (1.5, 0.0))
        self.assertEqual(s['yaw'], 0.0)

    def test_distance_hold_and_retreat_have_separate_hysteresis(self):
        g = FollowGeometry(1.5)
        self.assertEqual(g.update((0, 0, 0), (3, 0))['mode'], 'FOLLOWING')
        for d in (1.60, 1.70):
            self.assertEqual(g.update((0, 0, 0), (d, 0))['mode'], 'HOLDING_DISTANCE')
        for d in (0.8, 1.2, 1.3):
            self.assertEqual(g.update((0, 0, 0), (d, 0))['mode'], 'RECOVER_DISTANCE')
        self.assertEqual(g.update((0, 0, 0), (1.4, 0))['mode'], 'HOLDING_DISTANCE')
        self.assertEqual(g.update((0, 0, 0), (1.85, 0))['mode'], 'FOLLOWING')

    def test_turn_at_distance(self):
        g = FollowGeometry(1.5)
        for y in (1.5, -1.5):
            s = g.update((0, 0, 0), (0, y))
            self.assertEqual(s['mode'], 'FACING_TARGET')
            self.assertAlmostEqual(s['yaw_error'], math.copysign(math.pi / 2, y))

    def test_yaw_wrap(self):
        self.assertAlmostEqual(wrap(-math.pi + 0.05 - (math.pi - 0.05)), 0.10)

    def test_plan_current_only_for_small_recent_updates(self):
        self.assertTrue(plan_is_current((1, 0), (1.1, 0), 0.1))
        self.assertFalse(plan_is_current((1, 0), (2, 0), 0.1))
        self.assertFalse(plan_is_current((1, 0), (1, 0), 1.2))

    def test_face_orientation_for_all_poses(self):
        poses = [
            types.SimpleNamespace(
                pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=x, y=0.0), orientation=types.SimpleNamespace()
                )
            )
            for x in (0, 1)
        ]
        path = face_person(types.SimpleNamespace(poses=poses), (2, 1))
        for x, p in zip((0, 1), path.poses):
            self.assertAlmostEqual(
                2 * math.atan2(p.pose.orientation.z, p.pose.orientation.w), math.atan2(1, 2 - x)
            )


# Load the actual subclass with ROS transports replaced by tiny test doubles.
path = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts/human_follow.py'
tree = ast.parse(path.read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
ns = dict(
    ContinuousConsole=Mission,
    time=time,
    math=math,
    plan_is_current=plan_is_current,
    face_person=face_person,
    face_heading=face_heading,
    wrap=wrap,
    FollowPath=types.SimpleNamespace(Goal=FollowGoal),
    Spin=types.SimpleNamespace(Goal=SpinGoal),
    np=np,
    track_id=track_id,
    boundary_contains=boundary_contains,
    stamp_ns=lambda s: s.sec * 1000000000 + s.nanosec,
    Time=types.SimpleNamespace(from_msg=lambda x: x),
    matrix=lambda t, q: np.eye(4),
    TransformException=ValueError,
)
ns['deque'] = deque
exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
Follower = ns['HumanFollower']


def follower_fixture():
    base = mission_fixture()
    n = Follower.__new__(Follower)
    n.__dict__.update(base.__dict__)
    n.cfg.update(footprint_half_length=0.4, footprint_half_width=0.3, footprint_padding=0.04)
    n.a = types.SimpleNamespace(observe=False)
    n.hold_active = False
    n.lock = acquired()
    n.used_stamp = 0
    n.object_queue = deque(maxlen=8)
    n.geometry = FollowGeometry()
    n.follow_state = n.geometry.update((0, 0, 0), (2, 0))
    n.target = n.follow_state['goal']
    n.active_target = n.target
    n.active_until = time.monotonic() + 1
    n.pending_meta = None
    n.reposition_requested = False
    n.reposition_goal = None
    n.reposition_deadline = 0.0
    n.soft_reposition_after = 0.0
    n.plan_context = {}
    n.active_context = {}
    n.failed_views = []
    n.last_selection = None
    n.blocked_since = None
    n.plan_target = n.choice_target = n.target
    n.plan_created = time.monotonic()
    n.turn_end_yaw = 0.0
    n.turn_retry_after = 0.0
    n.arm_request_ns = 0
    n.guard_state = (time.monotonic(), dict(pose=[0, 0, 0], armed=True))
    n.next_plan = time.monotonic() + 100
    n.path_serial = 0
    n.signals = []
    n.publish_permit = n.signals.append
    n.follow_client = types.SimpleNamespace(send_goal_async=lambda g: Future())
    return n


class ControlTests(unittest.TestCase):
    def test_missing_target_revokes_permit_and_cancels(self):
        n = follower_fixture()
        calls = []
        n.goal_handle = types.SimpleNamespace(
            cancel_goal_async=lambda: (calls.append(1) or Future())
        )
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], False)
        self.assertFalse(n.signals[-1])
        self.assertEqual(calls, [1])
        self.assertIsNone(n.pending_path)

    def test_loss_invalidates_inflight_plan_once(self):
        n = follower_fixture()
        n.enter_hold('LOST')
        n.enter_hold('LOST')
        self.assertEqual(n.revision, 2)
        n.plan_result = done(
            types.SimpleNamespace(
                status=4, result=types.SimpleNamespace(path=types.SimpleNamespace(poses=[1, 2]))
            )
        )
        n.poll_actions()
        self.assertIsNone(n.pending_path)

    def test_small_person_update_keeps_session_and_preempts_path(self):
        n = follower_fixture()
        sent = []
        n.follow_client = types.SimpleNamespace(
            send_goal_async=lambda g: (sent.append(g) or Future())
        )
        n.pending_path = (1, types.SimpleNamespace(poses=[]), False, 'GLOBAL_ROUTE')
        n.pending_meta = (tuple(n.target), time.monotonic(), {})
        n.goal_handle = object()
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertEqual(n.revision, 1)
        self.assertFalse(n.replacing)
        self.assertEqual(sent[0].controller_id, 'FollowHuman')
        self.assertTrue(n.signals[-1])

    def test_heading_only_uses_native_spin(self):
        n = follower_fixture()
        sent = []
        n.moving = False
        n.follow_state = n.geometry.update((0, 0, 0), (0, 1.5))
        n.spin_client = types.SimpleNamespace(
            send_goal_async=lambda g: (sent.append(g) or Future())
        )
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertAlmostEqual(sent[0].target_yaw, math.pi / 2)
        self.assertFalse(n.signals[-1])

    def test_holding_distance_is_not_terminal_arrival(self):
        n = follower_fixture()
        n.follow_state = n.geometry.update((0, 0, 0), (1.5, 0))
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertEqual(n.stage, 'HOLDING_DISTANCE')
        self.assertIsNone(n.completion)
        self.assertFalse(n.signals[-1])

    def test_no_path_wait_retains_person(self):
        n = follower_fixture()
        n.plan_failed('NO_VALID_PATH')
        self.assertFalse(n.escape)
        self.assertEqual(n.lock.selected, '7')
        self.assertFalse(n.signals[-1])

    def test_target_moved_far_stops_old_path(self):
        n = follower_fixture()
        n.active_target = (-1, 0)
        n.goal_handle = types.SimpleNamespace(cancel_goal_async=lambda: Future())
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertFalse(n.signals[-1])
        self.assertEqual(n.stage, 'REPLACING_WAIT_OLD_PATH_STOP')

    def test_lost_lease_holds_without_rearming_or_losing_person(self):
        n = follower_fixture()
        n.guard_state[1].update(armed=False, status_stamp_ns=10, reason='LAPTOP_HEARTBEAT_LOST')
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertEqual(n.stage, 'DISARMED_RESTART_CONSOLE')
        self.assertFalse(n.signals[-1])
        self.assertEqual(n.lock.selected, '7')

    def test_observe_can_never_permit(self):
        n = follower_fixture()
        n.a.observe = True
        n.permit_motion(True)
        self.assertEqual(n.signals, [False])

    def test_stale_completed_plan_not_dispatched(self):
        n = follower_fixture()
        sent = []
        n.follow_client = types.SimpleNamespace(send_goal_async=lambda g: sent.append(g))
        n.pending_path = (1, types.SimpleNamespace(poses=[]), False, 'GLOBAL_ROUTE')
        n.pending_meta = (tuple(n.target), time.monotonic() - 2.0, {})
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertEqual(sent, [])

    def test_two_inflight_plans_do_not_mix_metadata(self):
        n = follower_fixture()
        n.plan_result = done(
            types.SimpleNamespace(
                status=4, result=types.SimpleNamespace(path=types.SimpleNamespace(poses=[1, 2]))
            )
        )
        n.poll_actions()
        old = n.pending_meta
        n.plan_target = (2, 2)
        n.plan_created += 0.5
        self.assertEqual(n.pending_meta, old)

    def test_failed_spin_retries_after_delay_without_escape(self):
        n = follower_fixture()
        n.follow_kind = 'TURN'
        n.follow_result = done(types.SimpleNamespace(status=6))
        now = time.monotonic()
        n.poll_actions()
        self.assertFalse(n.escape)
        self.assertGreaterEqual(n.turn_retry_after, now + 0.49)

    def test_distance_hold_does_not_churn_revisions(self):
        n = follower_fixture()
        n.follow_state = n.geometry.update((0, 0, 0), (1.5, 0))
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        revision = n.revision
        for _ in range(4):
            n.zero_since = time.monotonic() - 0.2
            n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertEqual(n.revision, revision)


class CaptureTests(unittest.TestCase):
    def fixture(self, approved=True):
        n = follower_fixture()
        n.object_frame = None
        n.people_age = None
        n.pending_objects = types.SimpleNamespace(
            header=types.SimpleNamespace(
                frame_id='camera', stamp=types.SimpleNamespace(sec=10, nanosec=0)
            ),
            objects=[],
        )
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=10100000000)
        )
        n.camera_poses = AcceptedCameraPoses()
        if approved:
            n.camera_poses.add(pose_message(q=(0.0, 0.0, 0.0, 1.0), xyz=(0.0, 0.0, 0.0)))
        n.buffer = types.SimpleNamespace(
            lookup_transform=lambda *a: types.SimpleNamespace(
                transform=types.SimpleNamespace(translation=None, rotation=None)
            )
        )
        n.processed_objects = 0
        n.tf_waits = 0
        n.used_stamp = 0
        n.people_report = None
        n.object_queue = deque([n.pending_objects], maxlen=8)
        return n

    def test_person_projection_uses_full_accepted_pose_without_dynamic_world_tf(self):
        n = self.fixture()
        n.lock.reset()
        n.camera_poses = AcceptedCameraPoses()
        n.camera_poses.add(pose_message())
        n.pending_objects.objects = [
            types.SimpleNamespace(
                label='Person',
                sublabel='',
                tracking_available=True,
                tracking_state=1,
                confidence=99.0,
                position=[1.5, 0.0, 1.0],
                label_id=7,
            )
        ]

        def lookup(target, source, stamp):
            self.assertEqual(target, 'zed_camera_link')
            return types.SimpleNamespace(
                transform=types.SimpleNamespace(translation=None, rotation=None)
            )

        n.buffer.lookup_transform = lookup
        n.process_people()
        expected = n.camera_poses.get(10000000000) @ np.array([1.5, 0.0, 1.0, 1.0])
        self.assertEqual(
            n.people_report['observations'][0]['world_xy'], [round(v, 3) for v in expected[:2]]
        )
        self.assertEqual(n.processed_objects, 1)

    def test_raw_unapproved_pose_cannot_move_person(self):
        n = self.fixture(False)
        n.process_people()
        self.assertEqual(n.processed_objects, 0)
        self.assertEqual(n.people_reason, 'WAITING_APPROVED_OBJECT_CAPTURE')

    def test_empty_capture_marks_target_missing(self):
        n = self.fixture()
        n.lock.last_frame = 9.0
        n.process_people()
        self.assertFalse(n.lock.visible)
        self.assertEqual(n.processed_objects, 1)

    def test_capture_delay_never_changes_stamp_to_now(self):
        n = self.fixture()
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=11000000000)
        )
        n.process_people()
        self.assertEqual(n.processed_objects, 0)
        self.assertIsNone(n.pending_objects)

    def test_predicted_searching_objects_cannot_refresh_lock(self):
        n = self.fixture()
        n.lock.last_frame = 9.0
        n.pending_objects.objects = [
            types.SimpleNamespace(
                label='Person',
                sublabel='',
                tracking_available=True,
                tracking_state=2,
                confidence=99.0,
                position=[2.0, 0.0, 1.0],
                label_id=7,
            )
        ]
        last = n.lock.last_seen
        n.process_people()
        self.assertEqual(n.lock.last_seen, last)
        self.assertFalse(n.lock.visible)

    def test_new_unapproved_capture_cannot_starve_aligned_capture(self):
        n = self.fixture()
        newer = types.SimpleNamespace(
            header=types.SimpleNamespace(
                frame_id='camera', stamp=types.SimpleNamespace(sec=10, nanosec=50000000)
            ),
            objects=[],
        )
        n.object_queue.append(newer)
        n.pending_objects = newer
        n.process_people()
        self.assertEqual(n.used_stamp, 10000000000)
        self.assertEqual(n.processed_objects, 1)
        self.assertIs(n.pending_objects, newer)

    def test_latest_missing_rigid_frame_falls_back_to_fresh_approved_capture(self):
        n = self.fixture()
        newer = types.SimpleNamespace(
            header=types.SimpleNamespace(
                frame_id='camera', stamp=types.SimpleNamespace(sec=10, nanosec=50000000)
            ),
            objects=[],
        )
        n.object_queue.append(newer)
        n.pending_objects = newer
        newer.header.frame_id = 'unknown_camera'
        n.camera_poses.add(pose_message(10050000000, q=(0.0, 0.0, 0.0, 1.0), xyz=(0.0, 0.0, 0.0)))

        def lookup(target, source, stamp):
            self.assertEqual(target, 'zed_camera_link')
            if source == 'unknown_camera':
                raise ValueError('missing rigid extrinsic')
            return types.SimpleNamespace(
                transform=types.SimpleNamespace(translation=None, rotation=None)
            )

        n.buffer.lookup_transform = lookup
        n.process_people()
        self.assertEqual(n.used_stamp, 10000000000)
        self.assertEqual(n.tf_waits, 1)

    def test_new_acquisition_outside_room_has_explicit_rejection_reason(self):
        n = self.fixture()
        n.lock.reset()
        n.pending_objects.objects = [
            types.SimpleNamespace(
                label='Person',
                sublabel='',
                tracking_available=True,
                tracking_state=1,
                confidence=99.0,
                position=[2.7, 0.0, 1.0],
                label_id=7,
            )
        ]
        n.process_people()
        self.assertEqual(n.people_report['observations'][0]['result'], 'OUTSIDE_ROOM')
        self.assertEqual(n.people_report['accepted_ids'], [])

    def test_new_room_accepts_person_three_meters_ahead(self):
        n = self.fixture()
        n.cfg['boundary'] = [-1.0, 4.0, -2.0, 2.0]
        n.lock.last_frame = 9.0
        n.pending_objects.objects = [
            types.SimpleNamespace(
                label='Person',
                sublabel='',
                tracking_available=True,
                tracking_state=1,
                confidence=99.0,
                position=[3.0, 0.0, 1.0],
                label_id=7,
            )
        ]
        n.process_people()
        self.assertEqual(n.people_report['accepted_ids'], ['7'])
        self.assertEqual(n.people_report['selected_observation']['result'], 'ACCEPTED')

    def test_rejected_tracking_and_confidence_are_reported_separately(self):
        n = self.fixture()
        n.lock.last_frame = 9.0
        n.pending_objects.objects = [
            types.SimpleNamespace(
                label='Person',
                sublabel='',
                tracking_available=True,
                tracking_state=state,
                confidence=confidence,
                position=[2.0, 0.0, 1.0],
                label_id=key,
            )
            for key, state, confidence in [(7, 2, 99.0), (8, 1, 40.0)]
        ]
        n.process_people()
        self.assertEqual(
            n.people_report['rejected'], {'TRACK_NOT_OBSERVED': 1, 'LOW_CONFIDENCE': 1}
        )
        self.assertFalse(n.lock.visible)

    def test_locked_person_outside_room_retained_without_expanding_boundary(self):
        n = self.fixture()
        n.lock.last_frame = 9.0
        original = list(n.cfg['boundary'])
        n.pending_objects.objects = [
            types.SimpleNamespace(
                label='Person',
                sublabel='',
                tracking_available=True,
                tracking_state=1,
                confidence=99.0,
                position=[2.7, 0.0, 1.0],
                label_id=7,
            )
        ]
        n.process_people()
        self.assertEqual(n.people_report['selected_observation']['result'], 'ACCEPTED')
        self.assertFalse(n.people_report['selected_observation']['inside_room'])
        self.assertEqual(n.cfg['boundary'], original)


class RepositionTests(unittest.TestCase):
    def test_blocked_turn_requests_reposition_without_releasing_target(self):
        n = follower_fixture()
        n.follow_kind = 'TURN'
        n.goal_handle = types.SimpleNamespace(cancel_goal_async=lambda: Future())
        n.turn_end_yaw = 1.0
        n.follow_state = dict(
            mode='FACING_TARGET', goal=(0, 0), yaw=1.0, yaw_error=1.0, distance=2.0
        )
        n.guard_state[1]['blocking'] = {'reason': 'PATH_BLOCKED'}
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertTrue(n.reposition_requested)
        self.assertFalse(n.signals[-1])
        self.assertEqual(n.lock.selected, '7')

    def test_reposition_path_holds_heading_uses_existing_guarded_action(self):
        n = follower_fixture()
        n.reposition_requested = True
        sent = []
        n.moving = False
        n.follow_client = types.SimpleNamespace(
            send_goal_async=lambda g: (sent.append(g) or Future())
        )
        path = types.SimpleNamespace(
            poses=[
                types.SimpleNamespace(
                    pose=types.SimpleNamespace(orientation=types.SimpleNamespace())
                )
            ]
        )
        n.pending_path = (1, path, False, 'REPOSITION_VIEW')
        n.pending_meta = (
            tuple(n.target),
            time.monotonic(),
            dict(reposition=True, yaw=0.4, candidate=(0, 0.5)),
        )
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0.4], True)
        self.assertEqual(sent[0].controller_id, 'FollowHuman')
        self.assertAlmostEqual(
            2 * math.atan2(path.poses[0].pose.orientation.z, path.poses[0].pose.orientation.w), 0.4
        )
        self.assertEqual(n.reposition_goal, (0, 0.5))
        self.assertFalse(n.signals[-1])

    def test_reposition_completion_keeps_session_and_target(self):
        n = follower_fixture()
        n.reposition_requested = True
        n.reposition_goal = (0, 0.5)
        n.reposition_deadline = time.monotonic() + 5.0
        n.active_context = {'yaw': 0.0}
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0.5, 0], True)
        self.assertFalse(n.reposition_requested)
        self.assertEqual(n.lock.selected, '7')
        self.assertIsNone(n.completion)
        self.assertFalse(n.signals[-1])

    def test_person_loss_cancels_reposition_immediately(self):
        n = follower_fixture()
        n.reposition_requested = True
        n.reposition_goal = (0, 0.5)
        n.goal_handle = types.SimpleNamespace(cancel_goal_async=lambda: Future())
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], False)
        self.assertFalse(n.reposition_requested)
        self.assertIsNone(n.reposition_goal)
        self.assertFalse(n.signals[-1])

    def test_soft_edge_requests_interior_position(self):
        n = follower_fixture()
        n.cfg['boundary'] = [-1.0, 4.0, -2.0, 2.0]
        pose = (3.3, 0.0, math.pi / 2)
        n.follow_state = n.geometry.update(pose, (3.3, 1.5))
        n.control_tick(time.monotonic(), n.guard_state[1], pose, True)
        self.assertTrue(n.reposition_requested)
        self.assertFalse(n.signals[-1])

    def test_best_reachable_wait_keeps_session_available_for_new_observation(self):
        n = follower_fixture()
        n.moving = False
        n.choice_revision = n.revision
        n.choice_future = done(
            dict(state='HOLD_BEST_REACHABLE_VIEW', candidate=None, nearest=(0, 0))
        )
        n.control_tick(time.monotonic(), n.guard_state[1], [0, 0, 0], True)
        self.assertEqual(n.stage, 'HOLD_BEST_REACHABLE_VIEW')
        self.assertEqual(n.lock.selected, '7')
        self.assertIsNone(n.completion)
        self.assertFalse(n.signals[-1])
