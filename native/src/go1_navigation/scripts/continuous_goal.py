#!/usr/bin/python3
"""One leased session. Latest goal wins; asynchronous planning and path following.
No motion is generated here: Nav2 MPPI -> smoother -> swept guard -> lease -> SDK.
"""
import argparse
import math
import signal
import time
from concurrent.futures import ThreadPoolExecutor
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav2_msgs.action import ComputePathToPose, FollowPath, Spin
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool
from rcl_interfaces.srv import SetParametersAtomically
from std_srvs.srv import Trigger
from nav_common import NS, config
from operator_goal import Console
from route_choices import choose, validate_goal


class ContinuousConsole(Console):
    def __init__(self, args):
        super().__init__(args)
        self.cfg = config()
        self.target = (args.x, args.y)
        self.revision = 1
        self.path_serial = 0
        self.plan_client = ActionClient(self, ComputePathToPose, NS + 'compute_path_to_pose')
        self.follow_client = ActionClient(self, FollowPath, NS + 'follow_path')
        self.spin_client = ActionClient(self, Spin, NS + 'spin')
        self.follow_kind = 'PATH'
        self.turn_revision = 0
        self.turn_blocked_since = None
        self.clear_client = self.create_client(Trigger, NS + 'confirm_start_clear')
        self.link_resume_client = self.create_client(Trigger, NS + 'resume_operator_link')
        self.link_resume_future = None
        self.link_resume_started = 0.0
        self.runtime_reason = None
        self.runtime_since = None
        self.runtime_canceled = False
        self.permit_pub = self.create_publisher(Bool, NS + 'mission_permit', 1)
        durable = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, NS + 'world_map', self.map_received, durable)
        self.create_service(SetParametersAtomically, NS + 'set_goal', self.set_goal)
        self.create_service(Trigger, NS + 'pause_goal', self.pause_goal)
        self.create_service(Trigger, NS + 'resume_goal', self.resume_goal)
        self.map_msg = None
        self.map_time = -1e9
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.choice_future = None
        self.choice_revision = 0
        self.choice_escape = False
        self.plan_escape = False
        self.plan_send = None
        self.plan_handle = None
        self.plan_result = None
        self.follow_send = None
        self.follow_result = None
        self.cancel_future = None
        self.cancel_started = 0.0
        self.zero_since = None
        self.follow_started = 0.0
        self.plan_revision = 0
        self.plan_start = 0.0
        self.follow_revision = 0
        self.pending_path = None
        self.started = False
        self.paused = False
        self.moving = False
        self.replacing = False
        self.action_error = None
        self.next_plan = 0.0
        self.last_plan_ms = None
        self.last_candidate = None
        self.route_state = 'INITIAL'
        self.last_event = None
        self.escape = False
        self.escape_until = 0.0
        self.visited = []
        self.progress_pose = None
        self.progress_time = time.monotonic()
        self.blocked_since = None
        self.completion = None
        self.nearest_ready = None
        self.choice_started = 0.0
        self.create_timer(0.05, self.tick)

    def map_received(self, msg):
        if (
            msg.header.frame_id != 'go1_odom'
            or msg.info.resolution <= 0
            or len(msg.data) != msg.info.width * msg.info.height
        ):
            self.action_error = 'INVALID_WORLD_MAP'
            return
        self.map_msg = msg
        self.map_time = time.monotonic()

    def event(self, name, **kw):
        if name != 'ARRIVED' or name != self.last_event:
            self.journal.write(name, goal=self.target, revision=self.revision, **kw)
        if name != self.last_event or kw.get('error'):
            self.emit(name + ': ' + str(kw), flush=True)
        self.last_event = name

    def set_goal(self, request, response):
        try:
            values = {p.name: p.value.double_value for p in request.parameters if p.value.type == 3}
            if set(values) != {'x', 'y'} or len(request.parameters) != 2:
                raise ValueError('Exactly x and y doubles required')
            validate_goal(values['x'], values['y'], self.cfg)
            self.completion = None
            self.nearest_ready = None
            self.target = (values['x'], values['y'])
            self.revision += 1
            self.paused = False
            self.escape = False
            self.visited = []
            self.next_plan = 0.0
            self.progress_pose = None
            self.pending_path = None
            self.replacing = True
            self.moving = False
            self.publish_permit(False)
            self.event('GOAL_REPLACED')
            response.result.successful = True
            response.result.reason = (
                'Accepted revision %d; canceling old path, planning latest destination'
                % self.revision
            )
        except (ValueError, TypeError) as exc:
            response.result.successful = False
            response.result.reason = str(exc)
        return response

    def pause_goal(self, request, response):
        self.paused = True
        self.moving = False
        self.replacing = True
        self.publish_permit(False)
        response.success = True
        response.message = 'Paused. Destination retained; --resume resumes this session.'
        return response

    def resume_goal(self, request, response):
        state = self.guard_state[1]
        if state.get('latched_fault') or state.get('hold_reason'):
            response.success = False
            response.message = 'Driver/no-response hold needs inspection; resume refused'
            return response
        if state.get('armed') is False or state.get('arm_lease_id') != self.arm_lease_id:
            response.success = False
            response.message = 'Arm identity lost; restart the laptop console'
            return response
        if state.get('operator_link', {}).get('requires_resume'):
            if not self.link_resume_client.service_is_ready():
                response.success = False
                response.message = 'Link resume service is unavailable'
                return response
            if self.link_resume_future is None:
                self.link_resume_future = self.link_resume_client.call_async(Trigger.Request())
                self.link_resume_started = time.monotonic()
            self.paused = True
            self.publish_permit(False)
            response.success = True
            response.message = 'Link resume requested; waiting for bridge acknowledgement'
            return response
        self.commit_resume()
        response.success = True
        response.message = 'Resuming retained destination'
        return response

    def commit_resume(self):
        self.completion = None
        self.nearest_ready = None
        self.paused = False
        self.revision += 1
        self.moving = False
        self.replacing = True
        self.next_plan = 0.0
        self.progress_pose = None

    def runtime_hold(self, state, now):
        """Keep the mission/identity warm through transport or localization holds.

        Brief pauses inhibit motion without churning actions. Longer pauses
        cancel once, invalidate old plans and replan when health returns.
        Operator stop, arm changes and real faults never automatically rearm.
        """
        future = self.link_resume_future
        if future is not None and future.done():
            self.link_resume_future = None
            try:
                response = future.result()
                if response.success:
                    self.commit_resume()
                    self.event('LINK_RESUME_ACKNOWLEDGED')
                else:
                    self.event('LINK_RESUME_REFUSED', error=response.message)
            except Exception as exc:
                self.event('LINK_RESUME_REFUSED', error=str(exc))
        elif future is not None and now - self.link_resume_started > 3.0:
            self.link_resume_future = None
            self.event('LINK_RESUME_REFUSED', error='Service timeout; still paused')
        # An action server may answer after a bounded wait. Keep accepting its
        # terminal reply; recover only once that exact outstanding action ends.
        done = (
            (self.action_error == 'FOLLOW_ACCEPT_TIMEOUT' and self.follow_send is None)
            or (
                self.action_error == 'FOLLOW_CANCEL_TIMEOUT'
                and self.goal_handle is None
                and self.follow_send is None
            )
            or (
                self.action_error == 'PLANNER_RESPONSE_TIMEOUT'
                and self.plan_send is None
                and self.plan_result is None
            )
        )
        if done:
            self.event('ACTION_SERVER_RECOVERED', error=self.action_error)
            self.action_error = None
        reason = self.action_error or state.get('latched_fault')
        if not reason and now - self.guard_state[0] > 0.4:
            reason = 'WAITING_SUPERVISOR_STATUS'
        if not reason and state.get('armed') is False:
            reason = 'DISARMED_RESTART_CONSOLE'
        if not reason and state.get('arm_lease_id') not in (None, self.arm_lease_id):
            reason = 'ARM_CHANGED_RESTART_CONSOLE'
        if not reason and state.get('hold_reason'):
            reason = 'HOLD_' + state['hold_reason']
        link = state.get('operator_link', {})
        if not reason and link.get('motion_ok') is False:
            reason = link['state']
        if not reason and self.link_resume_future is not None:
            reason = 'WAITING_LINK_RESUME_ACK'
        if not reason and str(state.get('reason', '')).startswith('PAUSED_'):
            reason = state['reason']
        if not reason and state.get('blocking', {}).get('sensor_ok') is False:
            reason = 'WAITING_' + state['blocking'].get('sensor_reason', 'SENSOR')
        if not reason and state.get('pose') is None:
            reason = 'WAITING_ROBOT_POSE'
        if reason:
            if self.runtime_since is None:
                self.runtime_since = now
                self.runtime_canceled = False
                # Invalidate asynchronous planning before it can finish during
                # a pause. Preserve the target, gallery and selected person.
                previous_revision = self.revision
                self.revision += 1
                self.pending_path = None
                self.nearest_ready = None
                # A brief pause still owns the same already-submitted action.
                # Its late acceptance must not leave moving=False forever.
                # Replacing/canceled actions never get this revision transfer.
                if self.follow_revision == previous_revision and not self.replacing:
                    self.follow_revision = self.revision
                self.event('RUNTIME_PAUSE', reason=reason)
            self.runtime_reason = reason
            self.publish_permit(False)
            if now - self.runtime_since >= 0.60 or self.action_error or state.get('latched_fault'):
                self.moving = False
                self.replacing = True
                self.runtime_canceled = True
                self.cancel_old()
            self.stage = reason
            return True
        if self.runtime_since is not None:
            duration = now - self.runtime_since
            self.event(
                'RUNTIME_RECOVERED',
                from_reason=self.runtime_reason,
                pause_seconds=round(duration, 3),
            )
            # Mission timeouts measure active work, not a link/localization hold.
            for name in (
                'target_started',
                'lost_since',
                'progress_time',
                'scan_started',
                'search_started',
            ):
                value = getattr(self, name, None)
                if value is not None:
                    setattr(self, name, value + duration)
            watch = getattr(self, 'scan_watch', None)
            if watch is not None:
                watch.pause(duration)
            self.runtime_since = None
            self.runtime_reason = None
            self.next_plan = 0.0
            self.pending_path = None
            if self.runtime_canceled:
                self.replacing = True
        return False

    def publish_permit(self, allow):
        self.permit_pub.publish(Bool(data=bool(allow and self.alive)))

    def cancel_old(self):
        # A cancel reply acknowledges the request; only the terminal action
        # result proves the old controller loop has stopped publishing.
        self.stage = 'REPLACING_WAIT_OLD_PATH_STOP'
        if self.follow_send is not None:
            return False
        if self.goal_handle is not None:
            if self.cancel_future is None:
                self.cancel_future = self.goal_handle.cancel_goal_async()
                self.cancel_started = time.monotonic()
            if time.monotonic() - self.cancel_started > 2.0:
                self.action_error = 'FOLLOW_CANCEL_TIMEOUT'
            return False
        self.cancel_future = None
        sample = self.guard_state[1].get('velocity_chain', {}).get('smoothed', {})
        velocity = sample.get('velocity')
        # No previous path: no smoother output is expected at initial startup.
        zero = velocity is None or max(map(abs, velocity)) < 0.01
        if not zero:
            self.zero_since = None
            return False
        if self.zero_since is None:
            self.zero_since = time.monotonic()
        if time.monotonic() - self.zero_since < 0.10:
            return False
        self.zero_since = None
        return True

    def poll_actions(self):
        now = time.monotonic()
        if self.follow_send is not None and now - self.follow_started > 2.0:
            self.action_error = 'FOLLOW_ACCEPT_TIMEOUT'
        if self.follow_send is not None and self.follow_send.done():
            h = self.follow_send.result()
            self.follow_send = None
            if h is None or not h.accepted:
                self.moving = False
                self.next_plan = now + 0.2
                self.event('FOLLOW_REJECTED')
                return
            self.goal_handle = h
            self.follow_result = h.get_result_async()
            if self.follow_revision == self.revision and not self.replacing and not self.paused:
                self.moving = True
        if self.follow_result is not None and self.follow_result.done():
            result = self.follow_result.result()
            self.follow_result = None
            self.goal_handle = None
            self.moving = False
            self.next_plan = now + 0.1
            self.event(self.follow_kind + '_FINISHED', status=result.status)
            if self.follow_kind == 'TURN' and result.status != 4:
                self.escape = True
                self.escape_until = now + 3.0
            self.follow_kind = 'PATH'
            # Internal path completion/abort never destroys the global target.
        if self.plan_send is not None and self.plan_send.done():
            h = self.plan_send.result()
            self.plan_send = None
            if h is not None and h.accepted:
                self.plan_handle = h
                self.plan_result = h.get_result_async()
            else:
                self.plan_failed('REJECTED')
        if self.plan_result is not None and self.plan_result.done():
            reply = self.plan_result.result()
            self.plan_result = None
            self.plan_handle = None
            self.last_plan_ms = (now - self.plan_start) * 1000
            if self.plan_revision != self.revision or self.plan_escape != self.escape:
                return
            if reply.status == 4 and len(reply.result.path.poses) >= 2:
                self.pending_path = (
                    self.plan_revision,
                    reply.result.path,
                    self.plan_escape,
                    self.plan_route,
                )
                self.event(
                    'PATH_READY',
                    planner_ms=round(self.last_plan_ms, 1),
                    route=self.route_state,
                    candidate=self.last_candidate,
                )
            else:
                self.plan_failed('NO_VALID_PATH')
        if (
            self.plan_send is not None or self.plan_result is not None
        ) and now - self.plan_start > 2.0:
            if self.plan_handle is not None:
                self.plan_handle.cancel_goal_async()
            # Stop using actions whose completion cannot be correlated; do not
            # fire a queue of speculative requests at an unresponsive server.
            self.action_error = 'PLANNER_RESPONSE_TIMEOUT'

    def plan_failed(self, reason):
        if self.plan_revision != self.revision:
            return
        self.event('REPLAN', error=reason)
        self.escape = True
        self.escape_until = time.monotonic() + 2.0
        self.next_plan = time.monotonic() + 0.2
        if self.last_candidate:
            self.visited.append(self.last_candidate)
            self.visited = self.visited[-6:]

    def start_choice(self, pose):
        m = self.map_msg
        if m is None or time.monotonic() - self.map_time > 0.7:
            return
        radius = (
            math.hypot(
                self.cfg['footprint_half_length'] + self.cfg['footprint_padding'],
                self.cfg['footprint_half_width'] + self.cfg['footprint_padding'],
            )
            + 0.03
        )
        self.choice_started = time.monotonic()
        self.choice_revision = self.revision
        self.choice_escape = self.escape
        self.choice_future = self.pool.submit(
            choose,
            list(m.data),
            (m.info.height, m.info.width),
            m.info.resolution,
            (m.info.origin.position.x, m.info.origin.position.y),
            tuple(pose),
            self.target,
            radius,
            self.escape,
            tuple(self.visited),
        )

    def poll_choice(self):
        if self.choice_future is None or not self.choice_future.done():
            return
        selection = self.choice_future.result()
        self.choice_future = None
        if (
            self.choice_revision != self.revision
            or self.choice_escape != self.escape
            or self.paused
            or self.completion is not None
        ):
            return
        self.nearest_ready = None
        if selection['state'] == 'WAIT_NEAR_REACHABLE_GOAL' and not self.escape:
            self.nearest_ready = (self.revision, selection['nearest'], self.choice_started)
        was_waiting = self.route_state.startswith('WAIT_')
        self.route_state = selection['state']
        candidate = selection['candidate']
        self.last_candidate = candidate
        if was_waiting and candidate is not None:
            self.progress_pose = None
            self.progress_time = time.monotonic()
        if candidate is None:
            self.moving = False
            self.publish_permit(False)
            if self.goal_handle is not None:
                self.replacing = True
            self.progress_time = time.monotonic()
            self.event(self.route_state)
            self.next_plan = time.monotonic() + 0.3
            return
        goal = ComputePathToPose.Goal()
        goal.planner_id = 'GridBased'
        goal.use_start = False
        goal.goal.header.frame_id = 'go1_odom'
        goal.goal.header.stamp = self.get_clock().now().to_msg()
        goal.goal.pose.position.x, goal.goal.pose.position.y = map(float, candidate)
        goal.goal.pose.orientation.w = 1.0
        self.plan_revision = self.revision
        self.plan_escape = self.escape
        self.plan_route = self.route_state
        self.plan_start = time.monotonic()
        self.plan_send = self.plan_client.send_goal_async(goal)
        self.next_plan = time.monotonic() + self.cfg['replan_interval']

    def finish_goal(self, status, pose, nearest=None):
        # Completion belongs to this explicit request revision, not a map frame.
        self.completion = dict(
            revision=self.revision,
            status=status,
            requested_goal=list(self.target),
            reached_pose=list(pose),
            selected_point=list(nearest) if nearest is not None else list(self.target),
            remaining_distance_m=round(math.dist(pose[:2], self.target), 3),
        )
        self.moving = False
        self.pending_path = None
        self.nearest_ready = None
        self.publish_permit(False)
        self.replacing = True
        self.event(status, **{k: v for k, v in self.completion.items() if k != 'revision'})

    def hold_completed(self):
        self.moving = False
        self.pending_path = None
        self.publish_permit(False)
        if self.replacing and self.cancel_old():
            self.replacing = False
        self.stage = self.completion['status']

    def tick(self):
        if not self.started:
            return
        self.poll_actions()
        self.poll_choice()
        state = self.guard_state[1]
        pose = state.get('pose')
        now = time.monotonic()
        if self.runtime_hold(state, now):
            return
        if not self.lease_state_matches(state):
            self.moving = False
            self.publish_permit(False)
            self.stage = 'WAITING_ARM_CONFIRMATION'
            return
        if state.get('hold_reason'):
            self.moving = False
            self.publish_permit(False)
            self.stage = 'HOLD_' + state['hold_reason']
            return
        if self.completion is not None:
            self.hold_completed()
            return
        if not self.paused and pose is not None and now - self.guard_state[0] <= 0.4:
            distance = math.dist(pose[:2], self.target)
            if distance <= self.cfg['goal_tolerance']:
                self.finish_goal('ARRIVED', pose)
                self.hold_completed()
                return
            if self.nearest_ready is not None:
                revision, nearest, selected_at = self.nearest_ready
                self.nearest_ready = None
                if (
                    revision == self.revision
                    and now - selected_at <= 0.7
                    and now - self.map_time <= 0.7
                    and math.dist(pose[:2], nearest) <= 0.10
                ):
                    self.finish_goal('ARRIVED_NEAREST_REACHABLE', pose, nearest)
                    self.hold_completed()
                    return
        if self.replacing:
            self.publish_permit(False)
            if (
                not self.paused
                and pose is not None
                and math.dist(pose[:2], self.target) > self.cfg['goal_tolerance']
                and now >= self.next_plan
                and self.choice_future is None
                and self.plan_send is None
                and self.plan_result is None
                and self.pending_path is None
            ):
                self.start_choice(pose)
            if not self.cancel_old():
                return
            self.replacing = False
            self.next_plan = 0.0
        if self.paused:
            self.stage = 'PAUSED_BY_OPERATOR'
            self.publish_permit(False)
            return
        if pose is None or now - self.guard_state[0] > 0.4:
            self.publish_permit(False)
            return
        distance = math.dist(pose[:2], self.target)
        if self.follow_kind == 'TURN' and (
            self.follow_send is not None or self.goal_handle is not None
        ):
            self.stage = 'ORIENTING_TO_NEW_GOAL'
            blocked = state.get('blocking', {}).get('reason') in (
                'PATH_BLOCKED',
                'BRAKING_ENVELOPE_BLOCKED',
            )
            if blocked:
                if self.turn_blocked_since is None:
                    self.turn_blocked_since = now
                if now - self.turn_blocked_since > 0.8:
                    self.replacing = True
                    self.moving = False
                    self.escape = True
                    self.escape_until = now + 3.0
                    self.pending_path = None
                    self.next_plan = 0.0
                    self.event('TURN_BLOCKED_SELECT_ALTERNATE')
            else:
                self.turn_blocked_since = None
            self.publish_permit(self.moving)
            return
        if (
            self.turn_revision != self.revision
            and self.goal_handle is None
            and self.follow_send is None
        ):
            self.turn_revision = self.revision
            angle = math.atan2(self.target[1] - pose[1], self.target[0] - pose[0]) - pose[2]
            angle = math.atan2(math.sin(angle), math.cos(angle))
            if abs(angle) > 1.75 and distance > 0.65 and not self.escape:
                goal = Spin.Goal()
                goal.target_yaw = float(angle)
                goal.time_allowance.sec = 10
                self.follow_kind = 'TURN'
                self.follow_revision = self.revision
                self.follow_started = now
                self.moving = False
                self.turn_blocked_since = None
                self.follow_send = self.spin_client.send_goal_async(goal)
                self.publish_permit(False)
                self.event('TURN_REQUESTED', angle_rad=angle)
                return
        if (
            self.progress_pose is None
            or math.dist(pose[:2], self.progress_pose[:2]) > 0.08
            or abs(
                math.atan2(
                    math.sin(pose[2] - self.progress_pose[2]),
                    math.cos(pose[2] - self.progress_pose[2]),
                )
            )
            > 0.12
        ):
            self.progress_pose = tuple(pose)
            self.progress_time = now
            self.blocked_since = None
        # When the guard or planner cannot make progress, request an alternate
        # reachable waypoint. Do not disable collision checks or lose the goal.
        if (
            now - self.progress_time > 1.5
            and not self.escape
            and not self.route_state.startswith('WAIT_')
        ):
            self.escape = True
            self.escape_until = now + 3.0
            self.pending_path = None
            self.next_plan = 0.0
            self.event('SELECTING_ALTERNATE')
            if self.last_candidate:
                self.visited.append(self.last_candidate)
                self.visited = self.visited[-6:]
        if self.escape and now > self.escape_until:
            self.escape = False
            self.progress_time = now
            self.next_plan = 0.0
            self.pending_path = None
        if (
            self.pending_path is not None
            and self.follow_send is None
            and self.cancel_future is None
        ):
            revision, path, escape, route = self.pending_path
            self.pending_path = None
            if revision == self.revision and escape == self.escape:
                # FollowPath preemption is native and nonblocking. Retain the
                # last valid path during ordinary replans; no disarm/re-arm.
                goal = FollowPath.Goal()
                goal.path = path
                goal.controller_id = 'FollowPath'
                goal.goal_checker_id = (
                    'goal_checker' if route == 'GLOBAL_ROUTE' else 'waypoint_checker'
                )
                self.follow_revision = revision
                self.path_serial += 1
                self.follow_started = now
                self.follow_send = self.follow_client.send_goal_async(goal)
        if (
            self.choice_future is None
            and self.plan_send is None
            and self.plan_result is None
            and now >= self.next_plan
        ):
            self.start_choice(pose)
        self.stage = self.route_state if not self.moving else 'GOAL_ACTIVE'
        self.publish_permit(self.moving)

    def arm_when_ready(self, timeout=30.0):
        # Retry only the initial readiness-to-arm race. Never re-arm a lost
        # lease, heartbeat, operator stop, driver fault or changed protocol.
        if self.started or self.arm_lease_id is not None:
            raise RuntimeError('INITIAL_ARM_ONLY')
        deadline = time.monotonic() + timeout
        last_reason = None
        transient = {
            'PERCEPTION: DEPTH_STALE',
            'PERCEPTION: ODOM_STALE',
            'LINK_RECONFIRMING',
            'LINK_PAUSED',
            'WAITING_LAPTOP_LINK',
            'DEPTH_STALE',
            'ODOM_STALE',
            'WAITING_TWO_FRESH_CAPTURES',
            'WAITING_FRESH_CAPTURE',
            'MAP_GUARD_EXECUTOR_STALE',
            'DRIVER_NOT_READY',
            'NAV2_NOT_ACTIVE',
        }
        while self.alive and time.monotonic() < deadline:
            self.stage = 'WAITING_STABLE_READINESS'
            self.spin_until(
                lambda: self.ready() and self.guard_heartbeat_ready(),
                max(0.01, deadline - time.monotonic()),
            )
            self.arm_request_ns = self.get_clock().now().nanoseconds
            future = self.arm.call_async(Trigger.Request())
            self.spin_until(future.done, min(5.0, max(0.01, deadline - time.monotonic())))
            response = future.result()
            if response.success:
                self.accept_arm_response(response)
                return
            if response.message not in transient:
                self.accept_arm_response(response)  # original fail-closed path
            if response.message != last_reason:
                self.emit(
                    'ARM_WAIT: '
                    + response.message
                    + '; waiting for fresh readiness, motion remains disabled.',
                    flush=True,
                )
                last_reason = response.message
            retry_at = time.monotonic() + 0.4
            self.spin_until(
                lambda: time.monotonic() >= retry_at,
                min(1.0, max(0.01, deadline - time.monotonic())),
            )
        raise RuntimeError('Initial arm readiness timed out: ' + str(last_reason))

    def run(self):
        self.emit(
            'Navigation: waiting for standing posture, ZED floor/ROI, live map and laptop lease. Initial room must match the clear-room assumption.',
            flush=True,
        )
        self.spin_until(self.ready, 90)
        self.stage = 'WAITING_NAV2_ACTIONS'
        self.spin_until(
            lambda: self.plan_client.server_is_ready()
            and self.follow_client.server_is_ready()
            and self.spin_client.server_is_ready()
            and self.clear_client.service_is_ready(),
            20,
        )
        future = self.clear_client.call_async(Trigger.Request())
        self.spin_until(future.done, 5)
        if not future.result().success:
            raise RuntimeError(future.result().message)
        # Wait for a post-prior map, then exact heartbeat acknowledgement.
        self.map_msg = None
        self.spin_until(lambda: self.map_msg is not None and self.guard_heartbeat_ready(), 10)
        self.arm_when_ready()
        self.stage = 'WAITING_ARM_CONFIRMATION'
        self.publish_permit(False)
        self.spin_until(self.guard_arm_ready, 2.0)
        self.started = True
        self.event(
            'SESSION_ARMED',
            forward=self.cfg['speed'],
            side=self.cfg['side_speed'],
            yaw=self.cfg['yaw_speed'],
        )
        while self.alive:
            rclpy.spin_once(self, timeout_sec=0.02)
            self.diagnostics()
            self.check_latched_fault()
        raise RuntimeError(self.stop_reason or 'Operator stopped')

    def close(self):
        self.started = False
        self.moving = False
        self.publish_permit(False)
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('x', type=float)
    p.add_argument('y', type=float)
    p.add_argument('--token', required=True)
    p.add_argument('--clear-start', action='store_true')
    a = p.parse_args()
    if not a.clear_start:
        p.error('--clear-start confirms the initially clear room')
    try:
        validate_goal(a.x, a.y, config())
    except ValueError as exc:
        p.error(str(exc))
    if len(a.token) != 32 or any(c not in '0123456789abcdef' for c in a.token):
        p.error('Use the laptop console token')
    rclpy.init()
    n = ContinuousConsole(a)

    def stop(signum, frame):
        n.alive = False

    for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(s, stop)
    code = 0
    try:
        n.run()
    except (RuntimeError, KeyboardInterrupt) as exc:
        n.emit('SESSION STOP:', exc, flush=True)
        code = 1
    finally:
        n.close()
        n.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
