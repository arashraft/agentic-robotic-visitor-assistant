#!/usr/bin/python3
"""First-person follower using ZED tracks and the guarded navigation pipeline.

No Twist/motor publisher: movement uses Nav2 FollowPath and Spin actions. This
is the single laptop-leased mission console, not an additional motor owner.
"""
import argparse
import json
import math
import signal
import time
from collections import deque
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rcl_interfaces.srv import GetParameters
from nav2_msgs.action import FollowPath, Spin
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException
from tf2_msgs.msg import TFMessage
from capture_pose import AcceptedCameraPoses
from zed_msgs.msg import ObjectsStamped
from continuous_goal import ContinuousConsole
from nav_common import NS, json_safe
from nav_geometry import matrix
from follower_core import (
    TargetLock,
    FollowGeometry,
    boundary_contains,
    track_id,
    face_person,
    face_heading,
    plan_is_current,
    wrap,
)
from follow_routes import choose_follow


def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


class HumanFollower(ContinuousConsole):
    def __init__(self, args):
        args.x = args.y = 0.0
        super().__init__(args)
        self.lock = TargetLock()
        self.geometry = FollowGeometry(args.distance)
        self.buffer = Buffer(cache_time=Duration(seconds=4.0))
        # This buffer receives ONLY rigid /tf_static edges. Dynamic world pose
        # comes directly from the adapter's validated capture message.
        static_qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(TFMessage, '/tf_static', self.static_tf, static_qos)
        self.camera_poses = AcceptedCameraPoses()
        self.pending_objects = None
        self.object_queue = deque(maxlen=8)
        self.used_stamp = 0
        self.objects_seen = False
        self.object_messages = self.processed_objects = self.tf_waits = 0
        self.people_reason = 'WAITING_ZED_OBJECTS'
        self.startup_phase = 'WAITING_ZED_OBJECT_DETECTOR'
        self.people_age = None
        self.people_report = None
        self.object_frame = None
        self.last_diagnostic = 0.0
        self.last_follow_stage = None
        self.last_follow_log = 0.0
        self.lock_before = None
        self.last_process_ms = 0.0
        self.follow_state = None
        self.choice_target = self.plan_target = self.active_target = None
        self.plan_created = 0.0
        self.pending_meta = None
        self.active_until = 0.0
        self.turn_end_yaw = None
        self.turn_retry_after = 0.0
        self.hold_active = True
        self.reposition_requested = False
        self.reposition_goal = None
        self.reposition_deadline = 0.0
        self.soft_reposition_after = 0.0
        self.choice_reposition = False
        self.choice_yaw = 0.0
        self.plan_context = {}
        self.active_context = {}
        self.failed_views = []
        self.last_selection = None
        self.cfg['replan_interval'] = 0.30
        self.follow_status = self.create_publisher(String, NS + 'follow_status', 1)
        self.create_subscription(
            Odometry, NS + 'accepted_camera_pose', self.approve, qos_profile_sensor_data
        )
        self.create_subscription(
            ObjectsStamped, '/zed/zed_node/obj_det/objects', self.objects, qos_profile_sensor_data
        )
        self.create_service(Trigger, NS + 'release_target', self.release_target)
        self.zed_parameters = self.create_client(GetParameters, '/zed/zed_node/get_parameters')

    def static_tf(self, msg):
        for transform in msg.transforms:
            self.buffer.set_transform_static(transform, 'camera_rigid_tf')

    def approve(self, msg):
        try:
            self.camera_poses.add(msg)
        except ValueError as exc:
            self.people_reason = str(exc)  # invalid pose never approves a capture

    def objects(self, msg):
        self.object_messages += 1
        self.objects_seen = True
        if stamp_ns(msg.header.stamp) > self.used_stamp:
            self.object_queue.append(msg)
            self.pending_objects = msg

    def process_people(self):
        if self.pending_objects is None:
            return
        began = time.monotonic()
        now = self.get_clock().now().nanoseconds * 1e-9
        candidates = sorted(
            (
                m
                for m in self.object_queue
                if stamp_ns(m.header.stamp) > self.used_stamp
                and -0.02 <= now - stamp_ns(m.header.stamp) * 1e-9 <= 0.40
            ),
            key=lambda m: stamp_ns(m.header.stamp),
            reverse=True,
        )
        self.object_queue = deque(reversed(candidates), maxlen=8)
        if not candidates:
            self.people_reason = 'OBJECT_CAPTURE_STALE'
            self.pending_objects = None
            return
        # Just as for depth, an unapproved raw SDK pose must not move the target.
        approved = [
            m for m in candidates if self.camera_poses.get(stamp_ns(m.header.stamp)) is not None
        ]
        if not approved:
            self.people_reason = 'WAITING_APPROVED_OBJECT_CAPTURE'
            return
        # Objects and accepted camera poses use separate DDS channels. Process
        # at most one capture, choosing the newest matched one from eight small
        # object messages. A newer unaligned frame must not starve valid data.
        transform = None
        for msg in approved:
            try:
                tf = self.buffer.lookup_transform(
                    'zed_camera_link', msg.header.frame_id, Time.from_msg(msg.header.stamp)
                )
                camera_from_source = matrix(tf.transform.translation, tf.transform.rotation)
                transform = self.camera_poses.get(stamp_ns(msg.header.stamp)) @ camera_from_source
                break
            except (TransformException, ValueError) as exc:
                self.tf_waits += 1
                self.people_reason = 'WAITING_OBJECT_RIGID_TF: ' + str(exc)
        if transform is None:
            return
        ns = stamp_ns(msg.header.stamp)
        self.people_age = now - ns * 1e-9
        self.object_frame = msg.header.frame_id
        people = []
        observations = []
        rejected = {}
        person_count = 0
        for obj in msg.objects:
            label = (str(obj.label) + ' ' + str(getattr(obj, 'sublabel', ''))).lower().split()
            if not any(word in ('person', 'people', 'human') for word in label):
                continue
            person_count += 1
            try:
                key = track_id(obj)
            except (ValueError, TypeError, OverflowError):
                key = None
            confidence = float(obj.confidence)
            observation = dict(
                id=key,
                tracking_state=int(obj.tracking_state),
                confidence=confidence if math.isfinite(confidence) else None,
            )
            rejection = None
            if not obj.tracking_available or int(obj.tracking_state) != 1:
                rejection = 'TRACK_NOT_OBSERVED'
            elif not math.isfinite(confidence) or confidence < 65.0:
                rejection = 'LOW_CONFIDENCE'
            xyz = np.asarray(obj.position, dtype=float)
            if key is None:
                rejection = rejection or 'INVALID_TRACK_ID'
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                rejection = rejection or 'INVALID_POSITION'
                point = None
            else:
                point = transform[:3, :3] @ xyz + transform[:3, 3]
                observation['world_xy'] = [round(float(p), 3) for p in point[:2]]
            # All people remain in the existing depth map regardless of this
            # mission selection filter. No person points are removed from it.
            # Acquire inside the room. Once locked, retain an observed target
            # outside it so the robot can face them from a reachable point
            # INSIDE the hard boundary. This never expands robot free space.
            if (
                point is not None
                and not boundary_contains(point[:2], self.cfg['boundary'])
                and key != self.lock.selected
            ):
                rejection = rejection or 'OUTSIDE_ROOM'
            if point is not None:
                observation['inside_room'] = boundary_contains(point[:2], self.cfg['boundary'])
            observation['result'] = rejection or 'ACCEPTED'
            if rejection:
                rejected[rejection] = rejected.get(rejection, 0) + 1
            else:
                people.append(dict(id=key, xy=tuple(point[:2])))
            observations.append(observation)
        self.ingest_people(ns, people, msg)
        selected = [d for d in observations if d['id'] == self.lock.selected]
        self.people_report = dict(
            raw_count=len(msg.objects),
            person_count=person_count,
            accepted_ids=[p['id'] for p in people],
            rejected=rejected,
            selected_observation=selected[0] if selected else None,
            observations=observations[:12],
        )
        self.used_stamp = ns
        self.object_queue = deque(
            (m for m in self.object_queue if stamp_ns(m.header.stamp) > ns), maxlen=8
        )
        self.pending_objects = self.object_queue[-1] if self.object_queue else None
        self.processed_objects += 1
        self.people_reason = 'READY'
        self.last_process_ms = (time.monotonic() - began) * 1000.0

    def ingest_people(self, ns, people, msg):
        """Mission extension point. Navigation uses the same validated captures."""
        self.lock.ingest(ns * 1e-9, people)

    def set_goal(self, request, response):
        response.result.successful = False
        response.result.reason = 'Human follower owns this session. Use pause/resume or release_target; close it to use point goals.'
        return response

    def release_target(self, request, response):
        self.enter_hold('TARGET_RELEASED')
        self.reposition_requested = False
        self.reposition_goal = None
        self.failed_views.clear()
        self.lock.reset()
        self.geometry.translating = False
        self.pending_objects = None
        self.object_queue.clear()
        response.success = True
        response.message = 'Stopped and released target. Next confirmed person will be selected.'
        return response

    def start_choice(self, pose):
        m = self.map_msg
        now = time.monotonic()
        if m is None or now - self.map_time > 0.7:
            return
        self.choice_target = tuple(self.target)
        self.choice_reposition = self.reposition_requested
        self.choice_yaw = pose[2]
        self.choice_started = now
        self.choice_revision = self.revision
        self.choice_escape = False
        self.failed_views = [(xy, until) for xy, until in self.failed_views if until > now]
        radius = (
            math.hypot(
                self.cfg['footprint_half_length'] + self.cfg['footprint_padding'],
                self.cfg['footprint_half_width'] + self.cfg['footprint_padding'],
            )
            + 0.03
        )
        self.choice_future = self.pool.submit(
            choose_follow,
            list(m.data),
            (m.info.height, m.info.width),
            m.info.resolution,
            (m.info.origin.position.x, m.info.origin.position.y),
            tuple(pose),
            tuple(self.lock.xy),
            self.geometry.distance,
            radius,
            tuple(self.cfg['boundary']),
            self.choice_reposition,
            tuple(xy for xy, until in self.failed_views),
            self.last_candidate,
            soft_bounds=self.cfg.get('soft_boundary'),
            rectangle=(
                self.cfg['footprint_half_length'] + self.cfg['footprint_padding'],
                self.cfg['footprint_half_width'] + self.cfg['footprint_padding'],
            ),
        )

    def poll_choice(self):
        before = self.plan_send
        if self.choice_future is not None and self.choice_future.done():
            self.last_selection = self.choice_future.result()
            selection = self.last_selection
            if selection.get('state') == 'DIRECT_REPOSITION':
                self.choice_future = None
                if (
                    self.choice_revision != self.revision
                    or not self.reposition_requested
                    or self.paused
                ):
                    return
                if time.monotonic() - self.choice_started > 0.5:
                    return
                path = Path()
                path.header.frame_id = 'go1_odom'
                path.header.stamp = self.get_clock().now().to_msg()
                for x, y in selection['direct_points']:
                    p = PoseStamped()
                    p.header = path.header
                    p.pose.position.x = float(x)
                    p.pose.position.y = float(y)
                    p.pose.orientation.w = 1.0
                    path.poses.append(p)
                self.last_candidate = selection['candidate']
                self.route_state = 'DIRECT_REPOSITION'
                context = dict(reposition=True, yaw=self.choice_yaw, candidate=self.last_candidate)
                self.pending_path = (self.revision, path, False, self.route_state)
                self.pending_meta = (self.choice_target, self.choice_started, context)
                self.next_plan = time.monotonic() + 0.3
                return
        super().poll_choice()
        if before is None and self.plan_send is not None:
            self.plan_target = self.choice_target
            self.plan_created = self.choice_started
            self.plan_context = dict(
                reposition=self.choice_reposition,
                yaw=self.choice_yaw,
                candidate=self.last_candidate,
            )

    def poll_actions(self):
        before = self.pending_path
        previous_kind = self.follow_kind
        previous_revision = self.follow_revision
        super().poll_actions()
        if (
            previous_kind == 'TURN'
            and self.follow_kind == 'PATH'
            and self.escape
            and previous_revision == self.revision
            and not self.replacing
        ):
            self.turn_retry_after = time.monotonic() + 0.5
            self.escape = False
            self.request_reposition('TURN_FAILED_REPOSITION')
        if self.pending_path is not None and self.pending_path is not before:
            self.pending_meta = (self.plan_target, self.plan_created, dict(self.plan_context))

    def plan_failed(self, reason):
        if self.plan_revision != self.revision:
            return
        self.escape = False
        if self.last_candidate is not None:
            self.failed_views.append((tuple(self.last_candidate), time.monotonic() + 3.0))
            self.failed_views = self.failed_views[-8:]
        self.next_plan = time.monotonic() + 0.3
        self.route_state = 'WAIT_REPLAN_' + reason
        self.enter_hold(self.route_state)

    def request_reposition(self, reason):
        self.enter_hold(reason)
        self.reposition_requested = True
        self.reposition_goal = None
        self.active_context = {}

    def dispatch_person_path(self, now):
        if (
            self.pending_path is None
            or self.follow_send is not None
            or self.cancel_future is not None
        ):
            return
        revision, path, _, route = self.pending_path
        self.pending_path = None
        meta = self.pending_meta
        self.pending_meta = None
        if meta is None:
            return
        planned, created, context = meta
        if (
            revision != self.revision
            or planned is None
            or bool(context.get('reposition')) != self.reposition_requested
            or not plan_is_current(planned, self.target, now - created)
        ):
            return
        if (
            self.reposition_requested
            and self.follow_state is not None
            and self.follow_state['mode'] == 'RECOVER_DISTANCE'
            and any(
                math.hypot(p.pose.position.x - self.lock.xy[0], p.pose.position.y - self.lock.xy[1])
                < self.follow_state['distance'] - 0.10
                for p in path.poses
            )
        ):
            candidate = context.get('candidate')
            if candidate is not None:
                self.failed_views.append((tuple(candidate), now + 3.0))
            self.route_state = 'WAIT_RETREAT_PATH_KEEPS_DISTANCE'
            self.next_plan = now + 0.3
            return
        goal = FollowPath.Goal()
        goal.path = (
            face_heading(path, context['yaw'])
            if self.reposition_requested
            else face_person(path, self.lock.xy)
        )
        goal.controller_id = 'FollowHuman'
        goal.goal_checker_id = 'human_checker'
        self.follow_kind = 'PATH'
        self.follow_revision = self.revision
        self.follow_started = now
        self.active_target = planned
        self.active_context = dict(context)
        self.active_until = now + 1.0
        if self.reposition_requested:
            self.reposition_goal = context['candidate']
            self.reposition_deadline = now + 6.0
        self.follow_send = self.follow_client.send_goal_async(goal)
        self.path_serial += 1

    def enter_hold(self, reason):
        if not self.hold_active:
            self.revision += 1  # invalidate in-flight route computations once
        self.hold_active = True
        self.moving = False
        self.pending_path = None
        self.replacing = True
        self.publish_permit(False)
        self.stage = reason

    def permit_motion(self, allow):
        self.publish_permit(bool(allow and not self.a.observe))

    def publish_follow_status(self, ros):
        now = time.monotonic()
        if now - self.last_diagnostic < 0.2:
            return
        self.last_diagnostic = now
        data = dict(
            state=self.stage,
            observe_only=self.a.observe,
            target_id=self.lock.selected,
            target_state=self.lock.reason,
            target_xy=self.lock.xy,
            target_age_s=(
                None
                if not math.isfinite(self.lock.last_seen)
                else round(ros - self.lock.last_seen, 3)
            ),
            source_frame=self.object_frame,
            people_pipeline=self.people_reason,
            object_messages=self.object_messages,
            processed_objects=self.processed_objects,
            object_age_s=None if not self.used_stamp else ros - self.used_stamp * 1e-9,
            pose_handoff='ACCEPTED_CAMERA_POSE_V1',
            queued_objects=len(self.object_queue),
            tf_waits=self.tf_waits,
            process_ms=self.last_process_ms,
            room_bounds=self.cfg['boundary'],
            detections=self.people_report,
            route=self.last_selection,
            repositioning=self.reposition_requested,
            follow=self.follow_state,
            planner_ms=self.last_plan_ms,
            guard_reason=self.guard_state[1].get('reason'),
        )
        data = json_safe(data)
        payload = json.dumps(data, allow_nan=False)
        self.follow_status.publish(String(data=payload))
        key = (self.stage, self.lock.selected, self.lock.reason)
        if key != self.last_follow_stage or now - self.last_follow_log >= 1.0:
            self.emit('FOLLOW ' + payload, flush=True)
            self.journal.write('FOLLOW', **data)
            self.last_follow_stage = key
            self.last_follow_log = now

    def tick(self):
        self.process_people()
        ros = self.get_clock().now().nanoseconds * 1e-9
        target_ready = self.lock.ready(ros)
        state = self.guard_state[1]
        pose = state.get('pose')
        now = time.monotonic()
        self.follow_state = (
            self.geometry.update(pose, self.lock.xy) if pose is not None and target_ready else None
        )
        if not self.started or self.a.observe:
            if self.stage != 'WAITING_ARM_CONFIRMATION':
                self.stage = (
                    ('OBSERVE_' + self.follow_state['mode'])
                    if self.a.observe and self.follow_state
                    else (self.startup_phase if not self.started else self.lock.reason)
                )
            self.publish_follow_status(ros)
            return
        try:
            self.control_tick(now, state, pose, target_ready)
        finally:
            self.publish_follow_status(ros)

    def control_tick(self, now, state, pose, target_ready):
        self.poll_actions()
        if self.runtime_hold(state, now):
            return
        if not self.lease_state_matches(state):
            self.enter_hold('WAITING_ARM_CONFIRMATION')
            return
        reason = None
        if self.paused:
            reason = 'PAUSED_BY_OPERATOR'
        elif state.get('hold_reason'):
            reason = 'HOLD_' + state['hold_reason']
        elif pose is None or now - self.guard_state[0] > 0.30:
            reason = 'WAITING_ROBOT_POSE'
        elif not target_ready:
            reason = self.lock.reason
        if reason:
            self.reposition_requested = False
            self.reposition_goal = None
            self.active_context = {}
            self.enter_hold(reason)
            self.cancel_old()
            self.stage = reason
            return
        f = self.follow_state
        self.target = f['goal']
        self.poll_choice()
        if self.replacing:
            self.permit_motion(False)
            if not self.cancel_old():
                return
            self.replacing = False
            self.next_plan = 0.0
        self.escape = False
        self.completion = None
        if f['mode'] == 'RECOVER_DISTANCE' and not self.reposition_requested:
            self.request_reposition('PERSON_CLOSE_SELECT_RETREAT_OR_SLIDE')
            self.cancel_old()
            return
        blocked = state.get('blocking', {}).get('reason') in (
            'PATH_BLOCKED',
            'BRAKING_ENVELOPE_BLOCKED',
        )
        if blocked and self.moving:
            if self.blocked_since is None:
                self.blocked_since = now
        else:
            self.blocked_since = None
        if self.blocked_since is not None and now - self.blocked_since > 0.6:
            candidate = self.active_context.get('candidate')
            if candidate is not None:
                self.failed_views.append((tuple(candidate), now + 3.0))
                self.failed_views = self.failed_views[-8:]
            self.request_reposition('BLOCKED_REPOSITION')
            self.blocked_since = None
            self.cancel_old()
            return
        if self.reposition_requested:
            # A bounded step uses the same Omni controller and collision guard,
            # with a fixed heading. Turn to the person after room is available.
            if self.reposition_goal is not None:
                reached = math.dist(pose[:2], self.reposition_goal) <= 0.15
                expired = now > self.reposition_deadline
                heading_changed = (
                    abs(wrap(pose[2] - self.active_context.get('yaw', pose[2]))) > 0.30
                )
                if reached or expired or heading_changed:
                    if not reached:
                        self.failed_views.append((tuple(self.reposition_goal), now + 3.0))
                        self.failed_views = self.failed_views[-8:]
                    self.enter_hold('REPOSITION_COMPLETE' if reached else 'REPOSITION_REPLAN')
                    self.reposition_requested = not reached
                    self.reposition_goal = None
                    self.active_context = {}
                    self.soft_reposition_after = now + 3.0
                    self.cancel_old()
                    return
                if self.goal_handle is not None or self.follow_send is not None:
                    self.stage = 'REPOSITIONING_FOR_VIEW'
                    self.permit_motion(self.moving)
                    return
                # An aborted path is retryable. Retain the person and choose a
                # different reachable candidate; never terminate this session.
                self.failed_views.append((tuple(self.reposition_goal), now + 3.0))
                self.failed_views = self.failed_views[-8:]
                self.reposition_goal = None
            self.hold_active = False
            self.dispatch_person_path(now)
            if (
                self.reposition_goal is None
                and self.choice_future is None
                and self.plan_send is None
                and self.plan_result is None
                and now >= self.next_plan
            ):
                self.start_choice(pose)
            self.stage = 'REPOSITIONING_FOR_VIEW' if self.moving else 'WAIT_REPOSITION_PATH'
            if self.route_state.startswith(('WAIT_', 'HOLD_')) and not self.moving:
                self.stage = self.route_state
            self.permit_motion(self.moving)
            return
        # While a turn runs, track its absolute ending yaw. Refresh only when
        # the person changed bearing significantly; never queue Spin and Path.
        if self.follow_kind == 'TURN' and (
            self.goal_handle is not None or self.follow_send is not None
        ):
            desired_change = abs(wrap(f['yaw'] - self.turn_end_yaw))
            if desired_change > 0.20 or abs(f['yaw_error']) < 0.10 or blocked:
                if blocked:
                    self.turn_retry_after = now + 0.5
                    self.request_reposition('TURN_BLOCKED_REPOSITION')
                else:
                    self.enter_hold('REFRESH_FACING_TARGET')
                self.cancel_old()
            else:
                self.stage = 'FACING_TARGET'
                self.permit_motion(self.moving)
            return
        if f['mode'] == 'FACING_TARGET':
            if self.goal_handle is not None or self.follow_send is not None:
                self.enter_hold('STOPPING_PATH_TO_FACE_TARGET')
                self.cancel_old()
                return
            if now < self.turn_retry_after:
                self.stage = 'WAIT_TURN_CLEARANCE'
                self.permit_motion(False)
                return
            goal = Spin.Goal()
            self.hold_active = False
            goal.target_yaw = float(f['yaw_error'])
            goal.time_allowance.sec = 8
            self.turn_end_yaw = f['yaw']
            self.follow_kind = 'TURN'
            self.follow_revision = self.revision
            self.follow_started = now
            self.follow_send = self.spin_client.send_goal_async(goal)
            self.moving = False
            self.stage = 'FACING_TARGET'
            self.permit_motion(False)
            return
        if f['mode'] == 'HOLDING_DISTANCE':
            xmin, xmax, ymin, ymax = self.cfg['boundary']
            edge = min(pose[0] - xmin, xmax - pose[0], pose[1] - ymin, ymax - pose[1])
            turn_radius = (
                math.hypot(
                    self.cfg['footprint_half_length'] + self.cfg['footprint_padding'],
                    self.cfg['footprint_half_width'] + self.cfg['footprint_padding'],
                )
                + 0.03
            )
            if edge < turn_radius + 0.18 and now >= self.soft_reposition_after:
                self.request_reposition('BOUNDARY_REPOSITION')
                self.soft_reposition_after = now + 3.0
                self.cancel_old()
                return
            self.enter_hold('HOLDING_DISTANCE')
            self.cancel_old()
            self.stage = 'HOLDING_DISTANCE'
            return
        self.hold_active = False
        # Discard stale plan results but allow small, continuous target updates
        # to preempt the active path without cancel/disarm cycles.
        self.dispatch_person_path(now)
        if (
            self.goal_handle is not None
            and self.follow_kind == 'PATH'
            and (
                now > self.active_until
                or self.active_target is None
                or math.dist(self.active_target, self.target) > 0.65
            )
        ):
            self.enter_hold('WAITING_CURRENT_PERSON_PATH')
            self.cancel_old()
            return
        if (
            self.choice_future is None
            and self.plan_send is None
            and self.plan_result is None
            and now >= self.next_plan
        ):
            self.start_choice(pose)
        self.stage = 'FOLLOWING' if self.moving else self.route_state
        self.permit_motion(self.moving)

    def check_detector(self):
        self.stage = 'WAITING_ZED_OBJECT_DETECTOR'
        self.spin_until(self.zed_parameters.service_is_ready, 180.0)
        request = GetParameters.Request()
        request.names = [
            'object_detection.od_enabled',
            'object_detection.enable_tracking',
            'object_detection.prediction_timeout',
        ]
        future = self.zed_parameters.call_async(request)
        self.spin_until(future.done, 5.0)
        v = future.result().values
        if (
            len(v) != 3
            or v[0].type != 1
            or not v[0].bool_value
            or v[1].type != 1
            or not v[1].bool_value
            or v[2].type != 3
            or abs(v[2].double_value) > 1e-9
        ):
            raise RuntimeError(
                'ZED must have od_enabled=true, enable_tracking=true, prediction_timeout=0.0. Rebuild/restart with follower config.'
            )
        self.emit(
            'Waiting for native ZED detections. First use may download/optimize its FAST model. No follow movement yet.',
            flush=True,
        )
        self.startup_phase = 'WARMING_ZED_OBJECT_DETECTOR'
        self.spin_until(lambda: self.processed_objects > 0, 180.0)
        self.startup_phase = 'WAITING_NAV_READINESS'

    def run(self):
        self.check_detector()
        if self.a.observe:
            self.started = True
            self.emit(
                'OBSERVE ONLY: target and desired heading printed; this console does not arm navigation.',
                flush=True,
            )
            while self.alive:
                rclpy.spin_once(self, timeout_sec=0.02)
                self.diagnostics()
                self.check_latched_fault()
            return
        # Reuse proven readiness/heartbeat acknowledgement/arming handshake.
        super().run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--token', required=True)
    parser.add_argument('--distance', type=float, default=2.0)
    parser.add_argument('--clear-start', action='store_true')
    parser.add_argument('--observe', action='store_true')
    args = parser.parse_args()
    if len(args.token) != 32 or any(c not in '0123456789abcdef' for c in args.token):
        parser.error('Use the laptop console token')
    if not args.clear_start and not args.observe:
        parser.error('--clear-start is required for the existing bounded demo-room assumption')
    try:
        FollowGeometry(args.distance)
    except ValueError as exc:
        parser.error(str(exc))
    rclpy.init()
    node = None
    try:
        node = HumanFollower(args)

        def stop(signum, frame):
            node.alive = False
            node.stop_reason = 'Operator stopped'

        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, stop)
        node.run()
    except (RuntimeError, OSError, KeyboardInterrupt) as exc:
        if isinstance(exc, OSError) and exc.errno == 98:
            exc = RuntimeError(
                'Heartbeat port 41001 is already owned by another console. Close that goal/follow console first.'
            )
        if node is not None:
            node.emit('FOLLOW STOP: ' + str(exc), flush=True)
        else:
            print('FOLLOW START FAILED: ' + str(exc), flush=True)
        raise SystemExit(1)
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
