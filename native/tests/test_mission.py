"""Exercise asynchronous mission transitions without importing ROS on the host.
AST loading uses the actual methods, with transport objects replaced by fakes.
Native ROS/plugin tests remain a separate Jetson gate.
"""

import ast
import math
import time
import types
import unittest
from pathlib import Path
from concurrent.futures import Future
from route_choices import validate_goal
from test_lease_handshake import Console, LEASE


class Dummy:
    pass


class PoseGoal:
    def __init__(self):
        self.pose = Dummy()
        self.pose.position = Dummy()
        self.pose.orientation = Dummy()
        self.header = Dummy()


class PlanGoal:
    def __init__(self):
        self.goal = PoseGoal()


class FollowGoal:
    pass


class SpinGoal:
    def __init__(self):
        self.time_allowance = Dummy()


path = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts/continuous_goal.py'
tree = ast.parse(path.read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
ns = dict(
    Console=Console,
    math=math,
    time=time,
    validate_goal=validate_goal,
    ComputePathToPose=types.SimpleNamespace(Goal=PlanGoal),
    FollowPath=types.SimpleNamespace(Goal=FollowGoal),
    Spin=types.SimpleNamespace(Goal=SpinGoal),
)
exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
Mission = ns['ContinuousConsole']


def done(value):
    f = Future()
    f.set_result(value)
    return f


def fixture():
    n = Mission.__new__(Mission)
    n.cfg = {
        'boundary': [-2.5, 2.5, -2.0, 2.0],
        'max_goal_distance': 20.0,
        'goal_tolerance': 0.3,
        'replan_interval': 0.4,
    }
    n.target = (1.0, 0.0)
    n.revision = 1
    n.paused = False
    n.escape = False
    n.visited = []
    n.moving = True
    n.replacing = False
    n.pending_path = None
    n.choice_future = None
    n.plan_send = None
    n.plan_result = None
    n.plan_handle = None
    n.plan_revision = 1
    n.plan_escape = False
    n.plan_route = 'GLOBAL_ROUTE'
    n.choice_escape = False
    n.plan_start = time.monotonic()
    n.follow_send = None
    n.follow_result = None
    n.goal_handle = None
    n.follow_revision = 1
    n.follow_started = time.monotonic()
    n.cancel_future = None
    n.cancel_started = 0.0
    n.zero_since = None
    n.action_error = None
    n.follow_kind = 'PATH'
    n.last_candidate = (1.0, 0.0)
    n.route_state = 'GLOBAL_ROUTE'
    n.next_plan = 0.0
    n.publish_permit = lambda b: None
    n.event = lambda *a, **kw: None
    n.guard_state = (time.monotonic(), {})
    n.completion = None
    n.nearest_ready = None
    n.choice_started = time.monotonic()
    n.map_time = time.monotonic()
    n.arm_lease_id = LEASE
    n.arm_ack_ns = 1
    n.arm_confirmed = True
    n.link_resume_future = None
    n.link_resume_started = 0.0
    n.runtime_reason = None
    n.runtime_since = None
    n.runtime_canceled = False
    # Mission tests exercise other state transitions; handshake cases use the
    # actual method and real identity fields in test_lease_handshake.
    n.lease_state_matches = lambda state: Console.lease_state_matches(
        n, dict(arm_protocol='ARM_ACK_V1', arm_lease_id=LEASE, **state)
    )
    return n


class MissionTransitions(unittest.TestCase):
    def test_new_goal_invalidates_old_planner_result(self):
        n = fixture()
        n.revision = 2
        n.plan_result = done(
            types.SimpleNamespace(
                status=4, result=types.SimpleNamespace(path=types.SimpleNamespace(poses=[1, 2]))
            )
        )
        n.poll_actions()
        self.assertIsNone(n.pending_path)

    def test_replans_do_not_reset_progress_timer(self):
        n = fixture()
        n.progress_time = 123.0
        h = types.SimpleNamespace(accepted=True, get_result_async=lambda: Future())
        n.follow_send = done(h)
        n.poll_actions()
        self.assertEqual(n.progress_time, 123.0)

    def test_cancel_ack_is_not_terminal_action(self):
        n = fixture()
        calls = []
        n.goal_handle = types.SimpleNamespace(
            cancel_goal_async=lambda: (calls.append('cancel') or done(Dummy()))
        )
        self.assertFalse(n.cancel_old())
        self.assertFalse(n.cancel_old())
        self.assertEqual(calls, ['cancel'])
        n.follow_result = done(types.SimpleNamespace(status=5))
        n.poll_actions()
        self.assertIsNone(n.goal_handle)
        n.zero_since = time.monotonic() - 0.2
        self.assertTrue(n.cancel_old())

    def test_zero_from_idle_smoother_can_resume(self):
        n = fixture()
        n.guard_state = (
            time.monotonic(),
            {'velocity_chain': {'smoothed': {'age_s': 8.0, 'velocity': [0, 0, 0]}}},
        )
        n.zero_since = time.monotonic() - 0.2
        self.assertTrue(n.cancel_old())

    def test_nonzero_smoother_cannot_resume(self):
        n = fixture()
        n.guard_state = (
            time.monotonic(),
            {'velocity_chain': {'smoothed': {'age_s': 0.05, 'velocity': [0.3, 0, 0]}}},
        )
        n.zero_since = time.monotonic() - 0.2
        self.assertFalse(n.cancel_old())

    def test_plan_failure_retains_target_requests_alternate(self):
        n = fixture()
        n.plan_failed('BLOCKED')
        self.assertEqual(n.target, (1.0, 0.0))
        self.assertTrue(n.escape)

    def test_goal_replacement_stops_permission_immediately(self):
        n = fixture()
        signals = []
        n.publish_permit = signals.append
        req = types.SimpleNamespace(
            parameters=[
                types.SimpleNamespace(name=k, value=types.SimpleNamespace(type=3, double_value=v))
                for k, v in [('x', 1.5), ('y', 1.0)]
            ]
        )
        response = types.SimpleNamespace(result=Dummy())
        n.set_goal(req, response)
        self.assertTrue(response.result.successful)
        self.assertEqual(n.revision, 2)
        self.assertEqual(n.target, (1.5, 1.0))
        self.assertTrue(n.replacing)
        self.assertFalse(n.moving)
        self.assertEqual(signals, [False])

    def test_rejected_preemption_keeps_previous_result_for_cancellation(self):
        n = fixture()
        old = Future()
        n.goal_handle = Dummy()
        n.follow_result = old
        n.follow_send = done(types.SimpleNamespace(accepted=False))
        n.poll_actions()
        self.assertIs(n.follow_result, old)
        self.assertIsNotNone(n.goal_handle)
        self.assertFalse(n.moving)

    def test_destination_behind_requests_native_spin(self):
        n = fixture()
        n.target = (-1.0, 0.0)
        n.started = True
        n.alive = True
        n.turn_revision = 0
        n.path_serial = 0
        n.arm_request_ns = 0
        n.progress_pose = None
        n.progress_time = time.monotonic()
        n.guard_state = (time.monotonic(), {'pose': [0, 0, 0], 'armed': True})
        n.next_plan = time.monotonic() + 100
        requests = []
        n.spin_client = types.SimpleNamespace(
            send_goal_async=lambda goal: (requests.append(goal) or Future())
        )
        n.tick()
        self.assertEqual(n.follow_kind, 'TURN')
        self.assertAlmostEqual(abs(requests[0].target_yaw), math.pi)
        self.assertFalse(n.moving)

    def test_global_path_result_does_not_override_escape_choice(self):
        n = fixture()
        n.escape = True
        n.plan_escape = False
        n.plan_result = done(
            types.SimpleNamespace(
                status=4, result=types.SimpleNamespace(path=types.SimpleNamespace(poses=[1, 2]))
            )
        )
        n.poll_actions()
        self.assertIsNone(n.pending_path)

    def test_intentional_blocked_wait_does_not_trigger_escape(self):
        n = fixture()
        n.started = True
        n.alive = True
        n.turn_revision = 1
        n.path_serial = 0
        n.arm_request_ns = 0
        n.route_state = 'WAIT_NEAR_REACHABLE_GOAL'
        n.moving = False
        n.progress_pose = (0, 0, 0)
        n.progress_time = time.monotonic() - 20
        n.guard_state = (time.monotonic(), {'pose': [0, 0, 0], 'armed': True})
        n.next_plan = time.monotonic() + 100
        n.tick()
        self.assertFalse(n.escape)
        self.assertFalse(n.moving)

    def test_substitute_path_uses_tighter_checker(self):
        n = fixture()
        n.started = True
        n.alive = True
        n.turn_revision = 1
        n.path_serial = 0
        n.arm_request_ns = 0
        n.progress_pose = (0, 0, 0)
        n.progress_time = time.monotonic()
        n.guard_state = (time.monotonic(), {'pose': [0, 0, 0], 'armed': True})
        n.pending_path = (1, Dummy(), False, 'NEAR_REACHABLE_GOAL')
        n.next_plan = time.monotonic() + 100
        sent = []
        n.follow_client = types.SimpleNamespace(
            send_goal_async=lambda goal: (sent.append(goal) or Future())
        )
        n.tick()
        self.assertEqual(sent[0].goal_checker_id, 'waypoint_checker')

    def test_global_path_keeps_original_arrival_tolerance(self):
        n = fixture()
        n.started = True
        n.alive = True
        n.turn_revision = 1
        n.path_serial = 0
        n.arm_request_ns = 0
        n.progress_pose = (0, 0, 0)
        n.progress_time = time.monotonic()
        n.guard_state = (time.monotonic(), {'pose': [0, 0, 0], 'armed': True})
        n.pending_path = (1, Dummy(), False, 'GLOBAL_ROUTE')
        n.next_plan = time.monotonic() + 100
        sent = []
        n.follow_client = types.SimpleNamespace(
            send_goal_async=lambda goal: (sent.append(goal) or Future())
        )
        n.tick()
        self.assertEqual(sent[0].goal_checker_id, 'goal_checker')


class TerminalArrival(unittest.TestCase):
    def ready(self):
        n = fixture()
        n.started = True
        n.alive = True
        n.arm_request_ns = 0
        n.turn_revision = 1
        n.guard_state = (time.monotonic(), {'pose': [0, 0, 0], 'armed': True})
        n.next_plan = time.monotonic() + 100
        n.progress_pose = (0, 0, 0)
        n.progress_time = time.monotonic()
        return n

    def test_nearest_completes_and_does_not_restart_on_map_or_pose_change(self):
        n = self.ready()
        n.nearest_ready = (1, (0.02, 0), time.monotonic())
        events = []
        n.event = lambda name, **kw: events.append(name)
        n.tick()
        self.assertEqual(n.completion['status'], 'ARRIVED_NEAREST_REACHABLE')
        self.assertEqual(n.completion['remaining_distance_m'], 1.0)
        n.guard_state = (time.monotonic(), {'pose': [-0.5, 0, 0], 'armed': True})
        n.tick()
        self.assertFalse(n.moving)
        self.assertIsNone(n.pending_path)
        self.assertEqual(events, ['ARRIVED_NEAREST_REACHABLE'])

    def test_exact_arrival_latches(self):
        n = self.ready()
        n.target = (0.1, 0)
        n.tick()
        self.assertEqual(n.completion['status'], 'ARRIVED')

    def test_distant_or_old_nearest_is_not_success(self):
        for point, age in [((0.3, 0), 0), ((0, 0), 2)]:
            n = self.ready()
            n.route_state = 'WAIT_NEAR_REACHABLE_GOAL'
            n.nearest_ready = (1, point, time.monotonic() - age)
            n.tick()
            self.assertIsNone(n.completion)

    def test_fault_is_not_approximate_success(self):
        n = self.ready()
        n.nearest_ready = (1, (0, 0), time.monotonic())
        n.guard_state[1]['latched_fault'] = 'COLLISION'
        n.tick()
        self.assertEqual(n.stage, 'COLLISION')
        self.assertIsNone(n.completion)
        self.assertTrue(n.alive)

    def test_blocked_footprint_is_not_success(self):
        n = self.ready()
        n.route_state = 'WAIT_FOOTPRINT_BLOCKED'
        n.tick()
        self.assertIsNone(n.completion)

    def test_new_goal_clears_completed_request(self):
        n = self.ready()
        n.finish_goal('ARRIVED_NEAREST_REACHABLE', [0, 0, 0], (0, 0))
        req = types.SimpleNamespace(
            parameters=[
                types.SimpleNamespace(name=k, value=types.SimpleNamespace(type=3, double_value=v))
                for k, v in [('x', 1.5), ('y', 1.0)]
            ]
        )
        response = types.SimpleNamespace(result=Dummy())
        n.set_goal(req, response)
        self.assertTrue(response.result.successful)
        self.assertIsNone(n.completion)
        self.assertEqual(n.revision, 2)

    def test_late_planner_result_cannot_restart_completed_request(self):
        n = self.ready()
        n.finish_goal('ARRIVED_NEAREST_REACHABLE', [0, 0, 0], (0, 0))
        n.plan_result = done(
            types.SimpleNamespace(
                status=4, result=types.SimpleNamespace(path=types.SimpleNamespace(poses=[1, 2]))
            )
        )
        n.tick()
        self.assertIsNone(n.pending_path)
        self.assertFalse(n.moving)

    def test_selection_consumed_as_terminal_only_with_fresh_pose(self):
        n = self.ready()
        n.choice_revision = 1
        n.choice_future = done(
            {'state': 'WAIT_NEAR_REACHABLE_GOAL', 'candidate': None, 'nearest': (0.02, 0)}
        )
        n.tick()
        self.assertEqual(n.stage, 'ARRIVED_NEAREST_REACHABLE')

    def test_completion_cancels_active_path(self):
        n = self.ready()
        calls = []
        n.goal_handle = types.SimpleNamespace(
            cancel_goal_async=lambda: (calls.append('cancel') or done(Dummy()))
        )
        n.nearest_ready = (1, (0, 0), time.monotonic())
        n.tick()
        n.tick()
        self.assertEqual(calls, ['cancel'])
        self.assertFalse(n.moving)

    def test_completed_session_still_rejects_lost_lease(self):
        n = self.ready()
        n.finish_goal('ARRIVED', [1, 0, 0])
        n.guard_state[1].update(armed=False, status_stamp_ns=10, reason='LAPTOP_HEARTBEAT_LOST')
        signals = []
        n.publish_permit = signals.append
        n.tick()
        self.assertEqual(n.stage, 'DISARMED_RESTART_CONSOLE')
        self.assertFalse(signals[-1])
