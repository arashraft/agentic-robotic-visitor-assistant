"""SEARCH-only orchestration on the existing Nav2 actions and motion lease.

One bounded CPU worker (shared with following), no additional ROS executor,
map builder, recognition model, velocity publisher or motor connection.
"""

import math
import time
from follower_core import wrap
from people_policy import SearchTurnWatch
from search_map import CenterReturn, decide, validate_path, in_box


class SearchNavigator:
    def __init__(self, node):
        self.rectangle = (
            node.cfg['footprint_half_length'] + node.cfg['footprint_padding'],
            node.cfg['footprint_half_width'] + node.cfg['footprint_padding'],
        )
        self.center = CenterReturn(node.behavior, node.cfg['soft_boundary'], self.rectangle)
        self.future = None
        self.job = None
        self.retry_at = 0.0
        self.selection = None
        self.goal = None
        self.yaw = None
        self.avoided = []
        self.progress = None
        self.progress_at = 0.0
        self.phase = 'SCAN'
        self.return_turn = False
        self.suspended = False
        self.worker_ms = None
        self.path_checked_at = None
        self.last_failure = None
        self.goal_is_center = False

    def suspend(self):
        self.center.suspend()
        self.suspended = True

    def force_center(self, node, now, reason):
        self.invalidate(node, 'SEARCH_RECOVERY_RESELECT', now, cooldown=True)
        self.center.due = True
        self.center.reason = reason
        self.suspended = False
        self.retry_at = now + 0.5

    def invalidate(self, node, reason, now, cooldown=False):
        if cooldown and self.goal is not None:
            self.avoided.append((tuple(self.goal), now + 8.0))
            self.avoided = self.avoided[-8:]
        node.enter_hold(reason)
        node.revision += 1
        node.pending_path = None
        self.goal = None
        self.yaw = None
        self.phase = 'SCAN'
        node.search_phase = 'SCAN'
        node.scan_pending = False
        node.scan_watch = None
        self.progress = None
        self.retry_at = now + 0.5
        self.last_failure = reason
        # Do not clear an outstanding action's result handle. cancel_old must
        # receive its terminal reply before a replacement can start.

    def status(self):
        return dict(
            protocol='PEOPLE_MAP_SEARCH_V1',
            phase=self.phase,
            **self.center.status(),
            candidate=self.goal,
            selection=self.selection,
            last_failure=self.last_failure,
            decision_roundtrip_ms=self.worker_ms,
            retry_after_s=max(0.0, self.retry_at - time.monotonic()),
        )

    def snapshot(self, node, pose):
        m = node.map_msg
        if m is None or time.monotonic() - node.map_time > 0.5:
            return None
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        age = node.get_clock().now().nanoseconds * 1e-9 - stamp
        if not -0.02 <= age <= 0.7:
            return None
        return (
            list(m.data),
            (m.info.height, m.info.width),
            m.info.resolution,
            (m.info.origin.position.x, m.info.origin.position.y),
            tuple(pose),
            tuple(node.cfg['soft_boundary']),
            tuple(node.cfg['boundary']),
            self.rectangle,
        )

    def submit(self, node, pose, now, kind, extra):
        if self.future is not None:
            return False
        # A previous following job shares this single worker. Drain it before
        # adding a search job; changed mission revisions discard its result.
        if node.choice_future is not None:
            if not node.choice_future.done():
                return False
            node.choice_future = None
        snap = self.snapshot(node, pose)
        if snap is None:
            node.stage = 'SEARCH_WAIT_FRESH_MAP'
            node.permit_motion(False)
            return False
        fn = validate_path if kind == 'VALIDATE' else decide
        self.future = node.pool.submit(fn, *snap, *extra)
        self.job = dict(
            kind=kind,
            pose=tuple(pose),
            revision=node.revision,
            started=now,
            map_time=node.map_time,
            extra=extra,
        )
        return True

    def blocked_signs(self, node, pose, now):
        return tuple(
            sign
            for sign, (until, xy) in node.search.blocked_turns.items()
            if now < until and math.dist(pose[:2], xy) < 0.25
        )

    def select(self, node, pose, now):
        if (
            now < self.retry_at
            or node.pending_path is not None
            or node.plan_send is not None
            or node.plan_result is not None
        ):
            return
        self.avoided = [v for v in self.avoided if now < v[1]]
        preferred = None
        if self.phase != 'TRAVEL' and not self.center.due:
            preferred = node.search.turn(pose, now)
            if preferred is None:
                node.stage = 'SEARCH_DWELL'
                node.permit_motion(False)
                return
        self.submit(
            node,
            pose,
            now,
            'DECIDE',
            (
                self.center.box,
                self.center.due,
                preferred,
                self.blocked_signs(node, pose, now),
                tuple(p for p, _ in self.avoided),
                self.goal,
                node.behavior['reposition_step_m'],
            ),
        )

    def spin(self, node, pose, now, angle):
        from nav2_msgs.action import Spin

        node.scan_watch = SearchTurnWatch(now, pose[2], angle, node.behavior['search_yaw_speed'])
        goal = Spin.Goal()
        goal.target_yaw = float(angle)
        goal.time_allowance.sec = node.scan_watch.allowance
        node.follow_kind = 'TURN'
        node.follow_revision = node.revision
        node.follow_started = now
        node.follow_send = node.spin_client.send_goal_async(goal)
        node.scan_started = now
        node.scan_pending = True
        node.moving = False
        node.hold_active = False
        self.return_turn = self.center.due
        node.permit_motion(False)
        node.stage = self.selection['state']
        node.event('SEARCH_TURN_SELECTED', angle_rad=angle, center_return=self.return_turn)

    def request_plan(self, node, pose, now, selection):
        from nav2_msgs.action import ComputePathToPose

        candidate = selection['candidate']
        self.retry_at = now + 0.8
        if self.goal is None or math.dist(self.goal, candidate) > 0.08:
            if self.goal is not None:
                self.invalidate(node, 'SEARCH_MAP_GOAL_CHANGED', now)
                # Stop and drain the previous action before planning new goal.
                return
            self.goal = tuple(candidate)
            self.yaw = pose[2]
            self.progress = tuple(pose)
            self.progress_at = now
            self.goal_is_center = self.center.due
            node.target = self.goal
            node.revision += 1
            node.escape = False
            node.completion = None
            node.nearest_ready = None
            self.phase = 'TRAVEL'
            node.search_phase = 'TRAVEL'
            node.search_started = now
            node.event(
                'SEARCH_DESTINATION',
                candidate=list(self.goal),
                reason=self.center.reason or selection['state'],
            )
        if selection.get('direct_points'):
            path = self.make_path(node, selection['direct_points'], self.yaw)
            node.pending_path = (node.revision, path, False, selection['state'])
            return
        goal = ComputePathToPose.Goal()
        goal.planner_id = 'GridBased'
        goal.use_start = False
        goal.goal.header.frame_id = 'go1_odom'
        goal.goal.header.stamp = node.get_clock().now().to_msg()
        goal.goal.pose.position.x, goal.goal.pose.position.y = map(float, self.goal)
        goal.goal.pose.orientation.z = math.sin(self.yaw * 0.5)
        goal.goal.pose.orientation.w = math.cos(self.yaw * 0.5)
        node.plan_revision = node.revision
        node.plan_escape = False
        node.plan_route = selection['state']
        node.plan_start = now
        node.last_candidate = self.goal
        node.route_state = selection['state']
        node.plan_send = node.plan_client.send_goal_async(goal)
        self.retry_at = now + 0.8

    @staticmethod
    def make_path(node, points, yaw):
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path

        path = Path()
        path.header.frame_id = 'go1_odom'
        path.header.stamp = node.get_clock().now().to_msg()
        # Densify direct slides for the existing MPPI path critics.
        for start, end in zip(points, points[1:]):
            n = max(1, int(math.ceil(math.dist(start, end) / 0.05)))
            for k in range(n):
                p = PoseStamped()
                p.header = path.header
                p.pose.position.x = float(start[0] + (end[0] - start[0]) * k / n)
                p.pose.position.y = float(start[1] + (end[1] - start[1]) * k / n)
                p.pose.orientation.z = math.sin(yaw * 0.5)
                p.pose.orientation.w = math.cos(yaw * 0.5)
                path.poses.append(p)
        p = PoseStamped()
        p.header = path.header
        p.pose.position.x = float(points[-1][0])
        p.pose.position.y = float(points[-1][1])
        p.pose.orientation.z = math.sin(yaw * 0.5)
        p.pose.orientation.w = math.cos(yaw * 0.5)
        path.poses.append(p)
        return path

    def dispatch(self, node, now, points):
        from nav2_msgs.action import FollowPath

        goal = FollowPath.Goal()
        goal.path = self.make_path(node, points, self.yaw)
        goal.controller_id = 'FollowHuman'
        goal.goal_checker_id = 'human_checker'
        node.follow_kind = 'PATH'
        node.follow_revision = node.revision
        node.follow_started = now
        node.follow_send = node.follow_client.send_goal_async(goal)
        node.hold_active = False
        node.path_serial += 1
        self.path_checked_at = now
        node.event(
            'SEARCH_PATH_ACCEPTABLE',
            candidate=list(self.goal),
            points=len(points),
            decision_roundtrip_ms=self.worker_ms,
        )

    def poll(self, node, pose, now):
        if self.future is None or not self.future.done():
            return
        future = self.future
        job = self.job
        self.future = None
        self.job = None
        self.worker_ms = round((now - job['started']) * 1000, 1)
        try:
            result = future.result()
        except Exception as exc:
            self.invalidate(node, 'SEARCH_MAP_WORKER_ERROR', now)
            node.event('SEARCH_MAP_ERROR', error=str(exc))
            self.retry_at = now + 1.0
            return
        if (
            job['revision'] != node.revision
            or node.mode != 'SEARCH'
            or node.paused
            or now - job['map_time'] > 0.7
            or math.dist(pose[:2], job['pose'][:2]) > 0.15
            or abs(wrap(pose[2] - job['pose'][2])) > 0.15
        ):
            self.retry_at = now + 0.1
            return
        if job['kind'] == 'VALIDATE':
            if not result:
                self.invalidate(node, 'SEARCH_PATH_CHANGED_RESELECT', now, cooldown=True)
                return
            if node.follow_send is None and node.cancel_future is None and not node.replacing:
                self.dispatch(node, now, job['extra'][0])
            return
        self.selection = result
        node.last_selection = result
        node.stage = result['state']
        if 'angle' in result:
            if node.goal_handle is None and node.follow_send is None:
                self.spin(node, pose, now, result['angle'])
            else:
                self.invalidate(node, 'SEARCH_STOP_BEFORE_TURN', now)
        elif result.get('candidate') is not None:
            self.request_plan(node, pose, now, result)
        else:
            if self.phase == 'TRAVEL':
                self.invalidate(node, result['state'], now)
            node.permit_motion(False)
            node.stage = result['state']
            self.retry_at = now + 1.0
            node.event(result['state'], center_return=self.center.due)

    def plan_failed(self, node, reason):
        if node.plan_revision != node.revision:
            return
        self.invalidate(node, 'SEARCH_REPLAN_' + reason, time.monotonic(), cooldown=True)
        node.event('SEARCH_REPLAN', error=reason)

    def tick(self, node, now, state, pose):
        node.poll_actions()
        if node.runtime_hold(state, now):
            self.suspend()
            return
        if (
            node.paused
            or state.get('hold_reason')
            or pose is None
            or now - node.guard_state[0] > 0.30
            or not node.lease_state_matches(state)
        ):
            self.suspend()
            node.enter_hold('SEARCH_WAITING_GUARD')
            node.cancel_old()
            return
        if self.suspended:
            self.suspended = False
            self.invalidate(node, 'SEARCH_RESUME_RECHECK_MAP', now)
        if node.replacing:
            node.permit_motion(False)
            if not node.cancel_old():
                return
            node.replacing = False
        self.center.tick(now, pose, node.search.block_count >= 2)
        # Preempt a casual viewpoint as soon as a proactive return is due.
        if self.center.due and self.phase == 'TRAVEL' and not self.goal_is_center:
            self.invalidate(node, 'SEARCH_RECENTER_PRIORITY', now)
            return
        if node.scan_pending:
            watch = node.scan_watch
            reason = (
                watch.observe(now, pose[2], state.get('blocking', {}).get('reason', ''))
                if watch
                else 'MISSING_TURN_WATCH'
            )
            if reason:
                node.event(
                    'SEARCH_TURN_RECOVERY',
                    reason=reason,
                    pose=list(pose),
                    collision=state.get('blocking', {}).get('collision'),
                )
                angle = watch.angle if watch else None
                self.invalidate(node, 'SEARCH_TURN_RECOVERY', now)
                node.search.blocked(now, pose, angle)
                return
            if node.goal_handle is not None or node.follow_send is not None:
                node.stage = 'SEARCH_CENTER_ALIGN' if self.return_turn else 'SEARCH_MAP_TURN'
                node.permit_motion(node.moving)
                return
            node.scan_pending = False
            node.escape = False
            node.scan_watch = None
            if abs(wrap(watch.target - pose[2])) < 0.15:
                node.search.finished(now)
            else:
                node.search.blocked(now, pose, watch.angle)
            self.retry_at = now + 0.5
        if self.center.complete(pose):
            self.invalidate(node, 'SEARCH_CENTERED_FORWARD', now)
            node.search.restart(now, wide=node.intent.task == 'FIND')
            node.search.block_count = 0
            node.event('SEARCH_CENTERED_FORWARD', pose=list(pose))
            return
        if self.phase == 'TRAVEL':
            if self.goal is not None and math.dist(pose[:2], self.goal) < 0.16:
                self.invalidate(node, 'SEARCH_VIEWPOINT_ARRIVED', now)
                return
            if self.progress is None or math.dist(pose[:2], self.progress[:2]) > 0.04:
                self.progress = tuple(pose)
                self.progress_at = now
            # Translation progress, not an arbitrary eight-second trip budget.
            if now - self.progress_at > 4.0:
                self.invalidate(node, 'SEARCH_NO_PROGRESS_RESELECT', now, cooldown=True)
                return
            node.stage = 'SEARCH_RETURN_CENTER' if self.center.due else 'SEARCH_VIEWPOINT_TRAVEL'
            node.permit_motion(node.moving)
        if node.pending_path is not None and self.future is None and node.follow_send is None:
            revision, path, _, _ = node.pending_path
            node.pending_path = None
            if revision == node.revision and self.goal is not None:
                points = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
                if path.header.frame_id != 'go1_odom' or any(
                    p.header.frame_id not in ('', 'go1_odom') for p in path.poses
                ):
                    self.invalidate(node, 'SEARCH_REJECT_PATH_FRAME', now)
                    return
                # Validation bridges from current pose to the path, checking
                # the newest map and the entire padded fixed-yaw footprint.
                self.submit(node, pose, now, 'VALIDATE', (points, self.yaw))
        self.poll(node, pose, now)
        if self.future is None and not node.scan_pending and not node.replacing:
            self.select(node, pose, now)


def tick(node, now, state, pose):
    if not hasattr(node, 'search_nav'):
        node.search_nav = SearchNavigator(node)
    node.search_nav.tick(node, now, state, pose)
