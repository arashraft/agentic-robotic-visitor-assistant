"""No robot commands: actual search geometry and async policy regressions."""

from concurrent.futures import Future
from contextlib import contextmanager
import sys
import math
import time
import types
import unittest
from unittest.mock import patch
import numpy as np
from native_core import boundary_grid
from follower_core import wrap
from people_policy import DEFAULTS
from search_map import CenterReturn, SearchMap, decide, validate_path, in_box, center_box
from search_runtime import SearchNavigator
from test_people import people_fixture
from test_mission import done


SOFT = (-1, 4, -2, 2)
HARD = (-2, 5, -3, 3)
RECT = (0.44, 0.34)
BOX = center_box(SOFT, 0.65)


@contextmanager
def ros_messages():
    class Pose:
        def __init__(self):
            self.header = types.SimpleNamespace(frame_id='')
            self.pose = types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0),
                orientation=types.SimpleNamespace(z=0.0, w=1.0),
            )

    class Path:
        def __init__(self):
            self.header = types.SimpleNamespace(frame_id='')
            self.poses = []

    class Plan:
        def __init__(self):
            self.goal = Pose()

    class Spin:
        def __init__(self):
            self.time_allowance = types.SimpleNamespace(sec=0)

    modules = {
        'nav2_msgs.action': types.SimpleNamespace(
            ComputePathToPose=types.SimpleNamespace(Goal=Plan),
            Spin=types.SimpleNamespace(Goal=Spin),
            FollowPath=types.SimpleNamespace(Goal=types.SimpleNamespace),
        ),
        'geometry_msgs.msg': types.SimpleNamespace(PoseStamped=Pose),
        'nav_msgs.msg': types.SimpleNamespace(Path=Path),
    }
    with patch.dict(sys.modules, modules):
        yield


class MapTests(unittest.TestCase):
    def setUp(self):
        self.origin, self.grid = boundary_grid(np.eye(4), HARD, clear_room=True)

    def mark(self, x0, x1, y0, y1, value=100):
        rows, cols = np.indices(self.grid.shape)
        x = self.origin[0] + (cols + 0.5) * 0.05
        y = self.origin[1] + (rows + 0.5) * 0.05
        self.grid[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = value

    def args(self, pose):
        return (self.grid.ravel(), self.grid.shape, 0.05, self.origin, pose, SOFT, HARD, RECT)

    def choose(self, pose=(0, 0, 0), center=True, preferred=1.0, **kwargs):
        return decide(*self.args(pose), BOX, center, preferred, **kwargs)

    def test_periodic_destination_is_inside_middle_box(self):
        s = self.choose()
        self.assertIsNotNone(s['candidate'])
        self.assertTrue(in_box(s['candidate'], BOX))

    def test_rear_buffer_can_return_without_old_half_meter_endpoint_failure(self):
        for x in (-1.0, -1.1, -1.3):
            with self.subTest(x=x):
                s = self.choose((x, 0, 0))
                self.assertIsNotNone(s['candidate'])
                self.assertGreater(s['candidate'][0], x)

    def test_occupied_center_uses_other_clear_reachable_point(self):
        self.mark(1.35, 1.65, -0.1, 0.1)
        s = self.choose()
        self.assertIsNotNone(s['candidate'])
        self.assertGreater(math.dist(s['candidate'], (1.5, 0)), 0.6)
        m = SearchMap(*self.args((0, 0, 0)))
        self.assertTrue(m.footprint_clear((*s['candidate'], 0)))

    def test_unreachable_center_cannot_jump_across_wall(self):
        self.mark(0.6, 0.8, -3, 3)
        s = self.choose()
        if s['candidate'] is not None:
            self.assertLess(s['candidate'][0], 0.6)
        self.assertNotEqual(s.get('state'), 'CENTERED')

    def test_fixed_heading_slide_escapes_circle_overlap_not_body_overlap(self):
        self.mark(-1.3, -1.2, 0.50, 0.56)
        s = self.choose((-1.3, 0, 0))
        self.assertEqual(s['state'], 'SEARCH_INWARD_SLIDE')
        self.assertGreater(s['candidate'][0], -1.3)
        self.assertTrue(validate_path(*self.args((-1.3, 0, 0)), s['direct_points'], 0))
        self.mark(-1.35, -1.25, -0.1, 0.1)
        s = self.choose((-1.3, 0, 0))
        self.assertIsNone(s['candidate'])
        self.assertEqual(s['state'], 'SEARCH_WAIT_FOOTPRINT_CLEAR')

    def test_unknown_cells_are_not_assumed_free(self):
        self.grid[:] = -1
        s = self.choose()
        self.assertIsNone(s['candidate'])

    def test_path_checks_thin_wall_not_only_endpoint(self):
        self.mark(0.70, 0.76, -0.4, 0.4)
        self.assertFalse(validate_path(*self.args((0, 0, 0)), [(0, 0), (1.5, 0)], 0))

    def test_search_path_cannot_tour_boundary_then_return(self):
        self.assertFalse(validate_path(*self.args((0, 0, 0)), [(0, 0), (-1, 0), (1.5, 0)], 0))

    def test_reentry_does_not_allow_outward_motion(self):
        self.assertTrue(validate_path(*self.args((-1.3, 0, 0)), [(-1.3, 0), (-0.3, 0)], 0))
        self.assertFalse(
            validate_path(*self.args((-1.3, 0, 0)), [(-1.3, 0), (-1.45, 0), (-0.3, 0)], 0)
        )

    def test_hard_boundary_and_corner_sweep_are_preserved(self):
        m = SearchMap(*self.args((-1.55, 0, 0)))
        self.assertIsNone(m.turn(1.0, widen=False))
        self.assertFalse(validate_path(*self.args((0, 0, 0)), [(0, 0), (5, 0)], 0))

    def test_alternate_turn_direction_avoids_corner_obstacle(self):
        self.mark(0.42, 0.48, 0.42, 0.48)
        m = SearchMap(*self.args((0, 0, 0)))
        self.assertTrue(m.footprint_clear((0, 0, 0)))
        angle = m.turn(1.0, widen=True)
        self.assertIsNotNone(angle)
        self.assertLess(angle, 0)
        self.assertLessEqual(abs(angle), math.pi / 3)

    def test_blocked_direction_is_not_retried(self):
        s = self.choose(center=False, blocked=(1,))
        self.assertLess(s['angle'], 0)

    def test_center_align_does_not_choose_unrelated_heading(self):
        s = self.choose((1.5, 0, 0.4))
        self.assertEqual(s['state'], 'SEARCH_CENTER_ALIGN')
        self.assertAlmostEqual(s['angle'], -0.4)

    def test_blocked_turn_inside_center_box_can_slide_away_from_exact_center(self):
        self.mark(2.04, 2.10, -0.1, 0.1)
        s = self.choose((1.5, 0, math.pi / 2), blocked=(1, -1))
        self.assertEqual(s['state'], 'SEARCH_INWARD_SLIDE')
        self.assertTrue(in_box(s['candidate'], BOX))
        self.assertGreater(math.dist(s['candidate'], (1.5, 0)), 0.2)
        self.assertTrue(
            validate_path(*self.args((1.5, 0, math.pi / 2)), s['direct_points'], math.pi / 2)
        )

    def test_sticky_reachable_goal_avoids_endpoint_churn(self):
        s = self.choose()
        p = s['candidate']
        s2 = self.choose((0.2, 0, 0), sticky=p)
        self.assertEqual(s2['candidate'], p)

    def test_short_goal_does_not_change_just_before_arrival(self):
        s = self.choose((1.30, 0, 0), center=False, preferred=None, sticky=(1.475, 0))
        self.assertEqual(s['candidate'], [1.475, 0])

    def test_rectangle_only_slide_keeps_destination_while_moving(self):
        self.mark(-1.3, -1.2, 0.50, 0.56)
        s = self.choose((-1.3, 0, 0))
        p = s['candidate']
        s2 = self.choose((-1.29, 0, 0), sticky=p)
        self.assertEqual(s2['candidate'], p)

    def test_failed_candidate_gets_bounded_cooldown_alternative(self):
        p = self.choose()['candidate']
        s = self.choose(avoided=(p,))
        self.assertIsNotNone(s['candidate'])
        self.assertGreater(math.dist(p, s['candidate']), 0.3)


class CenterTests(unittest.TestCase):
    def make(self):
        return CenterReturn(dict(DEFAULTS), SOFT, RECT)

    def test_initial_pose_is_not_edge_and_search_clock_triggers_return(self):
        c = self.make()
        self.assertFalse(c.tick(0, (0, 0, 0)))
        for t in np.arange(0.1, 46, 0.1):
            c.tick(float(t), (0, 0, 0))
        self.assertTrue(c.due)
        self.assertEqual(c.reason, 'PERIODIC_CENTER_RETURN')

    def test_proactive_return_before_soft_edge_and_latches_until_forward(self):
        c = self.make()
        self.assertTrue(c.tick(0, (-0.25, 0, 0)))
        self.assertFalse(c.complete((1.5, 0, 1)))
        self.assertTrue(c.due)
        self.assertFalse(c.complete((0, 0, 0)))
        self.assertTrue(c.complete((1.5, 0, 0.1)))
        self.assertFalse(c.due)
        self.assertEqual(c.elapsed, 0)

    def test_following_and_paused_time_do_not_advance_search_timer(self):
        c = self.make()
        c.tick(0, (0, 0, 0))
        c.suspend()
        c.tick(100, (0, 0, 0))
        self.assertEqual(c.elapsed, 0)
        self.assertFalse(c.due)

    def test_two_blocked_turns_trigger_interior_return(self):
        c = self.make()
        self.assertTrue(c.tick(0, (0, 0, 0), True))
        self.assertEqual(c.reason, 'BLOCKED_SEARCH')

    def test_bad_center_config_fails_not_leaks_past_boundary(self):
        with self.assertRaises(ValueError):
            CenterReturn(dict(DEFAULTS), (-0.5, 0.5, -0.5, 0.5), RECT)


class RuntimeTests(unittest.TestCase):
    def make(self):
        n = people_fixture()
        n.mode = 'SEARCH'
        n.map_msg = None
        n.path_serial = 0
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(
                nanoseconds=10000000000, to_msg=lambda: types.SimpleNamespace(sec=10, nanosec=0)
            )
        )
        nav = SearchNavigator(n)
        n.search_nav = nav
        return n, nav

    def map_for(self, n, stamp=9.9):
        origin, grid = boundary_grid(np.eye(4), HARD, clear_room=True)
        n.map_msg = types.SimpleNamespace(
            data=grid.ravel(),
            header=types.SimpleNamespace(
                stamp=types.SimpleNamespace(sec=int(stamp), nanosec=int((stamp % 1) * 1e9))
            ),
            info=types.SimpleNamespace(
                height=grid.shape[0],
                width=grid.shape[1],
                resolution=0.05,
                origin=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=origin[0], y=origin[1])
                ),
            ),
        )
        n.map_time = time.monotonic()

    def test_snapshot_rejects_old_capture_even_with_recent_receipt(self):
        n, nav = self.make()
        self.map_for(n, 8.0)
        self.assertIsNone(nav.snapshot(n, (0, 0, 0)))
        self.map_for(n, 9.9)
        self.assertIsNotNone(nav.snapshot(n, (0, 0, 0)))

    def test_actual_plan_request_then_checked_path_dispatch(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.center.due = True
        sent = []
        n.plan_client = types.SimpleNamespace(
            send_goal_async=lambda g: (sent.append(g) or Future())
        )
        n.follow_client = types.SimpleNamespace(
            send_goal_async=lambda g: (sent.append(g) or Future())
        )
        selection = dict(state='SEARCH_CENTER_ROUTE', candidate=[1.5, 0])
        with ros_messages():
            nav.request_plan(n, (0, 0, 0.4), now, selection)
            self.assertEqual(sent[0].planner_id, 'GridBased')
            self.assertEqual(sent[0].goal.header.frame_id, 'go1_odom')
            self.assertEqual(nav.phase, 'TRAVEL')
            self.assertTrue(nav.goal_is_center)
            points = [(0, 0), (1.5, 0)]
            nav.dispatch(n, now, points)
            self.assertEqual(sent[1].controller_id, 'FollowHuman')
            self.assertEqual(sent[1].goal_checker_id, 'human_checker')
            self.assertEqual(sent[1].path.poses[-1].pose.position.x, 1.5)
            self.assertTrue(
                all(abs(p.pose.orientation.z - math.sin(0.2)) < 1e-9 for p in sent[1].path.poses)
            )

    def test_actual_spin_uses_map_choice_not_higher_speed(self):
        n, nav = self.make()
        sent = []
        nav.selection = dict(state='SEARCH_MAP_TURN')
        n.spin_client = types.SimpleNamespace(
            send_goal_async=lambda g: (sent.append(g) or Future())
        )
        with ros_messages():
            nav.spin(n, (0, 0, 0), time.monotonic(), -1.0)
        self.assertEqual(sent[0].target_yaw, -1.0)
        self.assertTrue(n.scan_pending)
        self.assertFalse(n.signals[-1])
        self.assertEqual(n.behavior['search_yaw_speed'], 0.3)

    def test_pending_search_job_does_not_queue_more_jobs(self):
        n, nav = self.make()
        self.map_for(n)
        submitted = []
        n.pool = types.SimpleNamespace(submit=lambda *args: (submitted.append(args) or Future()))
        args = (BOX, True, None, (), (), None, 0.5)
        self.assertTrue(nav.submit(n, (0, 0, 0), time.monotonic(), 'DECIDE', args))
        self.assertFalse(nav.submit(n, (0, 0, 0), time.monotonic(), 'DECIDE', args))
        self.assertEqual(len(submitted), 1)

    def test_direct_slide_does_not_starve_pending_path_validation(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.center.due = True
        with ros_messages():
            nav.request_plan(
                n,
                (-1.3, 0, 0),
                now,
                dict(
                    state='SEARCH_INWARD_SLIDE',
                    candidate=[-0.8, 0],
                    direct_points=[(-1.3, 0), (-0.8, 0)],
                ),
            )
        self.assertIsNotNone(n.pending_path)
        nav.submit = lambda *a: self.fail('selection starved path validation')
        nav.select(n, (-1.3, 0, 0), now + 2.0)

    def test_changed_destination_cancels_before_new_action(self):
        n, nav = self.make()
        nav.goal = (1.5, 0)
        nav.phase = 'TRAVEL'
        n.goal_handle = object()
        with ros_messages():
            nav.request_plan(
                n,
                (0, 0, 0),
                time.monotonic(),
                dict(state='SEARCH_CENTER_ROUTE', candidate=[1.5, 0.5]),
            )
        self.assertTrue(n.replacing)
        self.assertIsNotNone(n.goal_handle)
        self.assertIsNone(n.follow_send)

    def test_casual_viewpoint_is_preempted_when_near_edge(self):
        n, nav = self.make()
        nav.goal = (-0.3, 0.5)
        nav.phase = 'TRAVEL'
        nav.goal_is_center = False
        nav.tick(n, time.monotonic(), n.guard_state[1], (-0.3, 0, 0))
        self.assertEqual(nav.last_failure, 'SEARCH_RECENTER_PRIORITY')
        self.assertTrue(n.replacing)

    def test_map_worker_result_after_person_selection_is_discarded(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.future = done(dict(state='SEARCH_MAP_TURN', angle=1.0, candidate=None))
        nav.job = dict(
            kind='DECIDE', pose=(0, 0, 0), revision=n.revision, started=now, map_time=now
        )
        n.mode = 'FOLLOW'
        nav.poll(n, (0, 0, 0), now)
        self.assertIsNone(nav.future)
        self.assertIsNone(nav.selection)

    def test_stale_or_pose_shifted_result_cannot_request_action(self):
        for age, pose in ((1.0, (0, 0, 0)), (0.0, (0.3, 0, 0)), (0.0, (0, 0, 0.3))):
            n, nav = self.make()
            now = time.monotonic()
            nav.future = done(dict(state='SEARCH_MAP_TURN', angle=1.0, candidate=None))
            nav.job = dict(
                kind='DECIDE', pose=(0, 0, 0), revision=n.revision, started=now, map_time=now - age
            )
            nav.poll(n, pose, now)
            self.assertIsNone(nav.selection)

    def test_worker_failure_stops_but_keeps_session(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.future = Future()
        nav.future.set_exception(ValueError('bad map'))
        nav.job = dict(
            kind='DECIDE', pose=(0, 0, 0), revision=n.revision, started=now, map_time=now
        )
        nav.poll(n, (0, 0, 0), now)
        self.assertTrue(n.replacing)
        self.assertFalse(n.signals[-1])
        self.assertEqual(nav.last_failure, 'SEARCH_MAP_WORKER_ERROR')

    def test_rejected_search_plan_does_not_abort_mission(self):
        n, nav = self.make()
        nav.goal = (1.5, 0)
        nav.phase = 'TRAVEL'
        nav.plan_failed(n, 'NO_VALID_PATH')
        self.assertEqual(nav.phase, 'SCAN')
        self.assertEqual(len(nav.avoided), 1)
        self.assertTrue(n.replacing)
        self.assertIsNone(n.action_error)

    def test_long_center_trip_not_cut_off_at_eight_seconds(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.phase = 'TRAVEL'
        nav.goal = (1.5, 0)
        nav.goal_is_center = True
        nav.center.due = True
        nav.center.last = now
        nav.progress = (0.5, 0, 0)
        nav.progress_at = now - 0.2
        n.search_started = now - 20
        n.moving = True
        nav.retry_at = now + 2
        n.replacing = False
        nav.tick(n, now, n.guard_state[1], [0.51, 0, 0])
        self.assertEqual(nav.phase, 'TRAVEL')
        self.assertFalse(n.replacing)

    def test_no_progress_reselects_instead_of_disarming(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.phase = 'TRAVEL'
        nav.goal = (1.5, 0)
        nav.goal_is_center = True
        nav.center.due = True
        nav.progress = (0, 0, 0)
        nav.progress_at = now - 5
        nav.tick(n, now, n.guard_state[1], [0, 0, 0])
        self.assertEqual(nav.last_failure, 'SEARCH_NO_PROGRESS_RESELECT')
        self.assertTrue(n.replacing)
        self.assertIsNone(n.action_error)

    def test_invalid_path_stops_and_does_not_dispatch(self):
        n, nav = self.make()
        now = time.monotonic()
        nav.future = done(False)
        nav.job = dict(
            kind='VALIDATE',
            pose=(0, 0, 0),
            revision=n.revision,
            started=now,
            map_time=now,
            extra=([(0, 0), (1, 0)], 0),
        )
        nav.poll(n, (0, 0, 0), now)
        self.assertTrue(n.replacing)
        self.assertIsNone(n.follow_send)

    def test_person_acquisition_suspends_search_not_changes_follow_policy(self):
        n, nav = self.make()
        n.change_mode('FOLLOW', 'PERSON_SELECTED')
        self.assertTrue(nav.suspended)
        self.assertEqual(n.mode, 'FOLLOW')
        self.assertIsNone(n.pending_path)

    def test_center_completion_does_not_claim_exact_goal_required(self):
        n, nav = self.make()
        nav.center.due = True
        now = time.monotonic()
        nav.tick(n, now, n.guard_state[1], [1.2, 0.3, 0])
        self.assertEqual(nav.last_failure, 'SEARCH_CENTERED_FORWARD')
        self.assertFalse(nav.center.due)

    def test_end_to_end_async_center_return_and_forward_alignment(self):
        # Real scheduler + pure map code, fake Nav2 actions and kinematics.
        # This catches result/cancel/validation deadlocks; NOT robot dynamics.
        n, nav = self.make()
        clock = [100.0]
        pose = [-1.1, 0, 0.5]
        events = []
        active = [None]
        n.event = lambda name, **kw: events.append(name)
        n.pool = types.SimpleNamespace(submit=lambda fn, *a: done(fn(*a)))
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(
                nanoseconds=10000000000, to_msg=lambda: types.SimpleNamespace(sec=10, nanosec=0)
            )
        )

        class Handle:
            accepted = True

            def __init__(self, kind, goal):
                self.kind = kind
                self.goal = goal
                self.result = Future()

            def get_result_async(self):
                return self.result

            def cancel_goal_async(self):
                if not self.result.done():
                    self.result.set_result(types.SimpleNamespace(status=5))
                return done(types.SimpleNamespace())

        def plan(goal):
            h = Handle('PLAN', goal)
            path = nav.make_path(
                n, [pose[:2], (goal.goal.pose.position.x, goal.goal.pose.position.y)], pose[2]
            )
            h.result.set_result(
                types.SimpleNamespace(status=4, result=types.SimpleNamespace(path=path))
            )
            return done(h)

        def action(kind, goal):
            if active[0] is not None:
                active[0].cancel_goal_async()
            h = Handle(kind, goal)
            if kind == 'TURN':
                h.target = wrap(pose[2] + goal.target_yaw)
            active[0] = h
            return done(h)

        n.plan_client = types.SimpleNamespace(send_goal_async=plan)
        n.follow_client = types.SimpleNamespace(send_goal_async=lambda g: action('PATH', g))
        n.spin_client = types.SimpleNamespace(send_goal_async=lambda g: action('TURN', g))
        with ros_messages(), patch('time.monotonic', side_effect=lambda: clock[0]):
            for _ in range(1500):
                clock[0] += 0.05
                self.map_for(n)
                n.guard_state = (clock[0], dict(pose=list(pose), armed=True))
                nav.tick(n, clock[0], n.guard_state[1], pose)
                h = active[0]
                if h is not None and not h.result.done() and n.moving and n.signals[-1]:
                    if h.kind == 'PATH':
                        end = h.goal.path.poses[-1].pose.position
                        dx = end.x - pose[0]
                        dy = end.y - pose[1]
                        d = math.hypot(dx, dy)
                        if d < 0.10:
                            h.result.set_result(types.SimpleNamespace(status=4))
                        else:
                            pose[0] += 0.006 * dx / d
                            pose[1] += 0.006 * dy / d
                    else:
                        error = wrap(h.target - pose[2])
                        if abs(error) < 0.03:
                            h.result.set_result(types.SimpleNamespace(status=4))
                        else:
                            pose[2] = wrap(pose[2] + math.copysign(0.015, error))
                if 'SEARCH_CENTERED_FORWARD' in events:
                    break
        self.assertIn('SEARCH_CENTERED_FORWARD', events, (pose, nav.status(), n.stage, events[-8:]))
        self.assertTrue(in_box(pose, BOX))
        self.assertLess(abs(pose[2]), 0.15)
        self.assertIsNone(n.action_error)


if __name__ == '__main__':
    unittest.main()
