#!/usr/bin/python3
"""Front-first search -> recognize/approach -> stopped capture/learning -> next.

Combines point navigation and first-person follower. No raw velocity or
SDK publisher is introduced here. All maneuvers use the existing Nav2 guard.
"""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import time
import uuid
import rclpy
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from nav2_msgs.action import Spin
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from human_follow import HumanFollower
from continuous_goal import ContinuousConsole
from follower_core import FollowGeometry, track_id
from embedding_geometry import box_of
from nav_common import NS, json_safe
from people_core import capture_ready


class PeopleMission(HumanFollower):
    def __init__(self, args):
        super().__init__(args)
        self.mode = 'SEARCH'
        self.search_phase = 'SCAN'
        self.scan_pending = False
        self.scan_started = 0.0
        self.scan_blocked = None
        self.scan_watch = None
        self.search_started = time.monotonic()
        root = Path(os.environ.get('GO1_NAV_ROOT', Path(__file__).resolve().parents[3]))
        manifest = json.loads((root / 'models/manifest.json').read_text())
        from recognition_profile import model_key, gallery_for

        self.model_key = model_key(manifest)
        self.book = gallery_for(root, manifest)
        from appearance_memory import AppearanceMemory
        from people_policy import load_policy, MissionIntent, SearchPattern
        from people_directory import PeopleDirectory
        from model_lifecycle import WarmDemand

        self.behavior = load_policy(root)
        self.intent = MissionIntent()
        self.search = SearchPattern(self.behavior)
        self.search.restart(time.monotonic())
        self.directory = PeopleDirectory(self.book.directory)
        self.appearance = AppearanceMemory(self.book.body_dim, self.book.face_dim)
        self.confirmed_person = None
        self.learn_after_approach = False
        self.profile_sequence = 0
        self.profile_signature = None
        self.profile_ack = False
        self.warm_demand = WarmDemand(self.behavior['model_idle_s'])
        self.model_requested = None
        self.model_future = None
        self.model_request_at = 0.0
        self.model_control_error = None
        self.was_inactive = False
        self.waiting_probe = None
        self.probe_at = 0.0
        self.revisit_status = None
        self.capture_metrics = None
        self.capture_cancelled = False
        self.event(
            'GALLERY_LOADED',
            code_revision='PEOPLE_MODULAR_WARM_V1',
            records=len(self.book.records),
            directory=str(self.book.directory),
            skipped=self.book.load_errors,
            recognition_policy=self.book.policy,
            dimensions=[self.book.body_dim, self.book.face_dim],
        )
        self.boxes = []
        self.capture_stamp = 0
        self.target_history = deque(maxlen=15)
        self.box_scale = None
        self.target_started = 0.0
        self.target_before = None
        self.lost_since = None
        self.odom_sample = None
        self.odom_received = -math.inf
        self.capture_since = None
        self.settled_since = None
        self.waiting_capture = None
        self.face_samples = []
        self.face_body_samples = []
        self.body_samples = []
        self.capture_metadata = []
        self.last_sample_stamp = 0
        self.capture_retry_at = 0.0
        self.capture_reason = None
        self.embedding_state = {}
        self.embedding_received = -math.inf
        self.mission_diag_time = 0.0
        self.last_mission_key = None
        self.capture_pub = self.create_publisher(String, NS + 'embedding_request', 1)
        self.mission_pub = self.create_publisher(String, NS + 'people_status', 1)
        self.profile_pub = self.create_publisher(String, NS + 'people_motion_profile', 1)
        self.model_client = self.create_client(SetBool, NS + 'embedding_enable')
        self.recover_client = self.create_client(SetParametersAtomically, NS + 'recover_motion')
        from people_recovery import PeopleRecovery

        self.recovery = PeopleRecovery()
        self.create_service(SetParametersAtomically, NS + 'people_control', self.control_request)
        self.create_service(Trigger, NS + 'people_directory', self.directory_request)
        self.create_subscription(String, NS + 'embedding_status', self.embedding_status, 1)
        self.create_subscription(String, NS + 'embedding_result', self.embedding_result, 10)
        self.create_subscription(Odometry, NS + 'odom', self.motion_sample, qos_profile_sensor_data)

    def motion_sample(self, msg):
        self.odom_sample = msg
        self.odom_received = time.monotonic()

    def embedding_status(self, msg):
        try:
            self.embedding_state = json.loads(msg.data)
            self.embedding_received = time.monotonic()
        except (ValueError, TypeError):
            pass

    def publish_permit(self, allow):
        if not hasattr(self, 'profile_pub') or self.arm_lease_id is None:
            return ContinuousConsole.publish_permit(self, False)
        mode = (
            'HOLD'
            if self.paused or self.intent.task == 'HOLD' or self.mode == 'CAPTURE'
            else 'SEARCH' if self.mode == 'SEARCH' else 'APPROACH'
        )
        prefix = 'search' if mode == 'SEARCH' else 'approach'
        v = self.behavior[prefix + '_speed'] if mode != 'HOLD' else 0.0
        w = self.behavior[prefix + '_yaw_speed'] if mode != 'HOLD' else 0.0
        signature = (self.arm_lease_id, mode, v, w)
        if signature != self.profile_signature:
            self.profile_signature = signature
            self.profile_sequence += 1
        self.profile_pub.publish(
            String(
                data=json.dumps(
                    dict(
                        protocol='PEOPLE_SPEED_V1',
                        lease_id=self.arm_lease_id,
                        sequence=self.profile_sequence,
                        mode=mode,
                        linear=v,
                        angular=w,
                        stamp_ns=self.get_clock().now().nanoseconds,
                    )
                )
            )
        )
        ack = self.guard_state[1].get('people_motion_profile', {})
        self.profile_ack = (
            time.monotonic() - self.guard_state[0] < 0.30
            and ack.get('lease_id') == self.arm_lease_id
            and ack.get('sequence') == self.profile_sequence
            and ack.get('mode') == mode
            and ack.get('linear') == v
            and ack.get('angular') == w
        )
        ContinuousConsole.publish_permit(
            self, bool(allow and self.profile_ack and not self.a.observe)
        )

    def model_tick(self, now):
        desired = self.warm_demand.enabled(self.intent.task != 'HOLD' and not self.paused, now)
        if self.model_future is not None:
            if not self.model_future.done():
                if now - self.model_request_at <= 3.0:
                    return
                self.model_future.cancel()
                self.model_future = None
                self.model_requested = None
                self.model_control_error = 'MODEL_CONTROL_REPLY_TIMEOUT'
                return
            try:
                response = self.model_future.result()
                if response is None or not response.success:
                    raise RuntimeError('Model control rejected')
                self.model_control_error = None
            except Exception as exc:
                self.model_control_error = str(exc)
                self.model_requested = None
            self.model_future = None
        if (
            desired == self.model_requested
            or now - self.model_request_at < 2.0
            or not self.model_client.service_is_ready()
        ):
            return
        request = SetBool.Request()
        request.data = desired
        self.model_requested = desired
        self.model_request_at = now
        self.model_future = self.model_client.call_async(request)

    def directory_request(self, request, response):
        response.success = True
        response.message = json.dumps(
            dict(
                intent=self.intent.status(),
                model_key=self.model_key,
                gallery=str(self.book.directory),
                people=self.directory.snapshot(
                    self.book.records, self.get_clock().now().nanoseconds * 1e-9
                ),
            )
        )
        return response

    def control_request(self, request, response):
        try:
            values = {p.name: p.value.string_value for p in request.parameters if p.value.type == 4}
            if len(values) != len(request.parameters):
                raise ValueError('Unique string parameters required')
            command = values.get('command')
            known = {r['name'] for r in self.book.records}
            if command == 'LABEL':
                if set(values) - {'command', 'person', 'role', 'name', 'expertise'}:
                    raise ValueError('Unknown label parameter')
                result = self.directory.label(
                    values.get('person'),
                    known,
                    values.get('role', 'visitor'),
                    values.get('name', ''),
                    values.get('expertise', ''),
                )
                self.event('PERSON_LABEL_ASSIGNED', person=values.get('person'), label=result)
            else:
                if set(values) - {'command', 'person'}:
                    raise ValueError('Unknown task parameter')
                person = values.get('person')
                if command == 'FIND' and person not in known:
                    raise ValueError('Unknown saved person')
                self.intent.set(command, person)
                self.next_person('OPERATOR_TASK_CHANGED')
                result = self.intent.status()
                self.event('PEOPLE_TASK', task=result)
            response.result.successful = True
            response.result.reason = json.dumps(result)
        except (ValueError, TypeError, OSError) as exc:
            response.result.successful = False
            response.result.reason = str(exc)
        return response

    def ingest_people(self, ns, people, msg):
        stamp = ns * 1e-9
        self.capture_stamp = ns
        allowed = {p['id'] for p in people}
        boxes = []
        for obj in msg.objects:
            try:
                key = track_id(obj)
                box = box_of(obj)
                if key in allowed and box is not None:
                    boxes.append(dict(id=key, box=box))
            except (TypeError, ValueError, AttributeError):
                continue
        # All visible people remain in the association list and collision map;
        # excluding visited candidates must not hide competing faces/obstacles.
        self.boxes = boxes
        available = {p['id']: self.book.eligible(p['id'], p['xy'], stamp) for p in people}
        eligible = {key for key, value in available.items() if value}
        for person in people:
            binding = self.book.bindings.get(person['id'])
            if binding:
                self.directory.seen(binding['name'], person['xy'], stamp)
                if self.intent.task == 'FIND' and binding['name'] == self.intent.person:
                    eligible.add(person['id'])
        if self.intent.task == 'HOLD':
            eligible = set()
        self.lock.ingest(stamp, people, eligible_ids=eligible)
        epoch = self.appearance.epoch
        self.appearance.observe(self.lock.selected, stamp, self.lock.raw_xy, self.lock.visible)
        if self.appearance.epoch != epoch:
            self.waiting_probe = None
            self.book.probes.clear()
            if self.mode == 'CAPTURE':
                self.clear_capture()
                self.mode = 'FOLLOW'
        if self.lock.selected is not None and self.lock.visible:
            self.target_history.append((self.lock.selected, stamp, tuple(self.lock.xy)))

    def start_choice(self, pose):
        if self.mode == 'SEARCH':
            return ContinuousConsole.start_choice(self, pose)
        return super().start_choice(pose)

    def poll_choice(self):
        if self.mode == 'SEARCH':
            return ContinuousConsole.poll_choice(self)
        return super().poll_choice()

    def poll_actions(self):
        if self.mode == 'SEARCH':
            return ContinuousConsole.poll_actions(self)
        return super().poll_actions()

    def plan_failed(self, reason):
        if self.mode == 'SEARCH':
            if hasattr(self, 'search_nav'):
                return self.search_nav.plan_failed(self, reason)
            return ContinuousConsole.plan_failed(self, reason)
        return super().plan_failed(reason)

    def change_mode(self, mode, reason):
        self.enter_hold(reason)
        self.revision += 1
        if hasattr(self, 'search_nav'):
            self.search_nav.suspend()
        self.mode = mode
        self.pending_path = None
        self.pending_meta = None
        self.completion = None
        self.nearest_ready = None
        self.next_plan = 0.0
        self.escape = False
        self.visited = []
        self.reposition_requested = False
        self.reposition_goal = None
        self.failed_views.clear()
        self.active_context = {}
        self.progress_pose = None
        self.scan_pending = False
        self.scan_blocked = None
        self.lost_since = None
        self.clear_capture()
        self.waiting_probe = None
        self.probe_at = 0.0
        self.revisit_status = None
        self.event('MISSION_MODE', mode=mode, reason=reason)

    def clear_capture(self):
        self.waiting_capture = None
        self.face_samples = []
        self.face_body_samples = []
        self.body_samples = []
        self.capture_metadata = []
        self.settled_since = None
        self.capture_since = None
        self.last_sample_stamp = 0
        self.capture_reason = None
        self.capture_metrics = None
        self.capture_cancelled = False

    def next_person(self, reason, defer=False):
        key = self.lock.selected
        ros = self.get_clock().now().nanoseconds * 1e-9
        if defer and key is not None:
            self.book.defer(key, ros)
        self.change_mode('SEARCH', reason)
        self.lock.reset()
        self.target_history.clear()
        self.geometry.translating = False
        self.geometry.retreating = False
        self.target_before = None
        self.search_phase = 'SCAN'
        self.search_started = time.monotonic()
        self.search.restart(self.search_started, wide=self.intent.task == 'FIND')
        self.appearance.reset(reason)
        self.confirmed_person = None
        self.learn_after_approach = False

    def release_target(self, request, response):
        self.next_person('OPERATOR_SKIP_PERSON', defer=True)
        response.success = True
        response.message = (
            'Stopped; current track deferred for 30 seconds; searching for another person.'
        )
        return response

    def person_speed(self):
        points = [p for key, t, p in self.target_history if key == self.lock.selected]
        times = [t for key, t, p in self.target_history if key == self.lock.selected]
        if len(times) < 3 or times[-1] - times[0] < 0.2:
            return math.inf
        return math.dist(points[-1], points[0]) / (times[-1] - times[0])

    def can_capture(self, now):
        odom = self.odom_sample
        if odom is None:
            return False
        v = odom.twist.twist
        ros = self.get_clock().now().nanoseconds * 1e-9
        source_age = ros - (odom.header.stamp.sec + odom.header.stamp.nanosec * 1e-9)
        return (
            -0.02 <= source_age <= 0.25
            and self.lock.ready(ros)
            and self.follow_state is not None
            and abs(self.follow_state['distance'] - self.a.distance) <= 0.3
            and capture_ready(
                self.follow_state,
                [v.linear.x, v.linear.y],
                v.angular.z,
                max(now - self.odom_received, source_age),
                self.person_speed(),
            )
        )

    def capture_request(self, purpose, now):
        return dict(
            protocol='CAPTURE_V2',
            purpose=purpose,
            request_id=uuid.uuid4().hex,
            target_id=self.lock.selected,
            stamp_ns=self.capture_stamp,
            boxes=self.boxes,
            box_scale=self.box_scale,
            submitted=now,
            appearance_epoch=self.appearance.epoch,
        )

    def probe_tick(self, now):
        if not self.book.records or self.waiting_capture is not None:
            return
        if self.waiting_probe is not None:
            if now - self.waiting_probe['submitted'] > 4.0:
                self.waiting_probe = None
                self.revisit_status = dict(reason='PROBE_TIMEOUT')
            return
        if now < self.probe_at or not any(b['id'] == self.lock.selected for b in self.boxes):
            return
        req = self.capture_request('REVISIT', now)
        self.waiting_probe = req
        self.probe_at = now + 0.7
        self.capture_pub.publish(String(data=json.dumps(req)))

    def embedding_result(self, msg):
        try:
            result = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(result, dict):
            return
        if self.paused or self.intent.task == 'HOLD':
            self.waiting_probe = None
            self.waiting_capture = None
            return
        now = time.monotonic()
        probe = getattr(self, 'waiting_probe', None)
        if probe is not None and result.get('request_id') == probe['request_id']:
            self.waiting_probe = None
            ros = self.get_clock().now().nanoseconds * 1e-9
            if (
                self.mode != 'FOLLOW'
                or self.lock.selected != probe['target_id']
                or not self.lock.ready(ros)
                or probe.get('appearance_epoch') != self.appearance.epoch
                or now - probe['submitted'] > 2.0
                or result.get('stamp_ns') != probe['stamp_ns']
            ):
                return
            self.revisit_status = dict(
                reason=result.get('reason', result.get('face_reason')),
                metrics=result.get('metrics'),
            )
            if not result.get('ok') or result.get('model_key') != self.model_key:
                return
            try:
                report = self.book.revisit(
                    self.lock.selected,
                    self.lock.xy,
                    probe['stamp_ns'] * 1e-9,
                    result['body'],
                    result.get('face'),
                    bind_on_confirm=False,
                    defer_ambiguous=False,
                )
                self.appearance.add(result, probe, recognized=report.get('index') is not None)
            except (KeyError, TypeError, ValueError) as exc:
                self.revisit_status = dict(reason='INVALID_PROBE: ' + str(exc))
                return
            self.revisit_status = report
            self.event('REVISIT_CHECK', **report)
            if report['confirmed']:
                self.event('PERSON_RECOGNIZED', **report)
                self.directory.seen(report['person'], self.lock.xy, self.lock.last_seen)
                if self.intent.task == 'FIND' and report['person'] != self.intent.person:
                    self.book.bind(
                        self.lock.selected, self.lock.xy, self.lock.last_seen, report['index'], True
                    )
                    self.next_person('SEARCHING_FOR_DIFFERENT_PERSON')
                    return
                self.confirmed_person = report['person']
                if self.appearance.needs_learning() or self.intent.task == 'FIND':
                    self.learn_after_approach = self.appearance.needs_learning()
                    self.stage = (
                        'APPROACH_FOR_POSE_LEARNING'
                        if self.learn_after_approach
                        else 'APPROACH_SAVED_PERSON'
                    )
                else:
                    self.book.bind(
                        self.lock.selected, self.lock.xy, self.lock.last_seen, report['index'], True
                    )
                    self.next_person('ALREADY_VISITED_PERSON')
            elif report.get('defer'):
                self.event('PERSON_SKIP_UNCERTAIN_EXISTING', **report)
                self.next_person('POSSIBLE_EXISTING_PERSON_DEFERRED')
            return
        pending = self.waiting_capture
        if pending is None or result.get('request_id') != pending['request_id']:
            return
        self.waiting_capture = None
        if self.mode != 'CAPTURE' or not self.can_capture(now):
            return
        if pending.get('appearance_epoch') != self.appearance.epoch:
            return
        if result.get('target_id', pending['target_id']) != self.lock.selected:
            return
        if not result.get('ok'):
            self.capture_reason = result.get('reason', 'CAPTURE_FAILED')
            self.capture_retry_at = now + 0.35
            return
        if result.get('model_key', getattr(self, 'model_key', None)) != getattr(
            self, 'model_key', None
        ):
            self.capture_reason = 'EMBEDDING_MODEL_CHANGED'
            return
        if (
            result.get('stamp_ns') != pending['stamp_ns']
            or result['stamp_ns'] <= self.last_sample_stamp
        ):
            return
        if any(m['image_stamp_ns'] == result.get('image_stamp_ns') for m in self.capture_metadata):
            return
        if now - pending['submitted'] > 4.0:
            self.capture_reason = 'EMBEDDING_RESULT_TOO_LATE'
            return
        from people_core import normalized

        try:
            body = normalized(result['body'], getattr(self.book, 'body_dim', 768)).tolist()
            face = (
                normalized(result['face'], getattr(self.book, 'face_dim', 128)).tolist()
                if result.get('face') is not None
                else None
            )
        except (KeyError, ValueError, TypeError) as exc:
            self.capture_reason = 'INVALID_EMBEDDING: ' + str(exc)
            return
        self.body_samples.append(body)
        if face is not None and not any(
            m.get('face_stamp_s') == result.get('face_stamp_s') and m.get('face_accepted')
            for m in self.capture_metadata
        ):
            self.face_samples.append(face)
            self.face_body_samples.append(body)
        self.capture_metadata.append(
            dict(
                {k: v for k, v in result.items() if k not in ('face', 'body')},
                face_accepted=face is not None,
            )
        )
        try:
            self.appearance.add(result, pending, recognized=self.confirmed_person is not None)
        except (KeyError, TypeError, ValueError):
            pass
        self.last_sample_stamp = result['stamp_ns']
        self.capture_retry_at = now + 0.35
        self.capture_reason = result.get(
            'face_reason', 'FACE_ACCEPTED' if face is not None else 'FACE_PENDING'
        )
        self.capture_metrics = result.get('metrics')
        self.event(
            'EMBEDDING_SAMPLE',
            samples=len(self.body_samples),
            face_samples=len(self.face_samples),
            face_reason=self.capture_reason,
            metrics=self.capture_metrics,
            inference_s=result.get('inference_s'),
            response_s=now - pending['submitted'],
        )
        self.finish_capture(now)

    def finish_capture(self, now):
        paired = len(self.face_samples) >= 3
        fallback = (
            len(self.body_samples) >= 3
            and self.capture_since is not None
            and now - self.capture_since >= 4.0
        )
        if not paired and not fallback:
            return False
        try:
            from people_core import aggregate

            anchor_bodies = self.face_body_samples if paired else self.body_samples
            anchor_faces = self.face_samples if paired else []
            anchor_report = self.book.recognition_candidate(
                aggregate(anchor_bodies), aggregate(anchor_faces) if anchor_faces else None
            )
            if self.intent.task == 'FIND':
                index = anchor_report.get('index')
                name = self.book.records[index]['name'] if index is not None else None
                if name != self.intent.person:
                    self.next_person('FIND_CLOSE_MATCH_NOT_CONFIRMED', defer=True)
                    return True
            if paired:
                outcome = self.book.commit(
                    self.lock.selected,
                    self.lock.xy,
                    self.lock.last_seen,
                    self.face_samples,
                    self.face_body_samples,
                    self.capture_metadata,
                )
            else:
                outcome = self.book.commit_body(
                    self.lock.selected,
                    self.lock.xy,
                    self.lock.last_seen,
                    self.body_samples,
                    self.capture_metadata,
                )
        except (ValueError, TypeError) as exc:
            from recognition_gallery import DeferredEnrollment

            self.capture_reason = str(exc)
            self.event('ENROLLMENT_NOT_SAVED', reason=str(exc))
            if isinstance(exc, DeferredEnrollment):
                self.next_person('POSSIBLE_EXISTING_PERSON_DEFERRED')
            else:
                self.next_person('INCONSISTENT_ENROLLMENT', defer=True)
            return True
        self.event('PERSON_VISITED', **outcome)
        self.directory.seen(outcome['person'], self.lock.xy, self.lock.last_seen)
        if not outcome['new_record']:
            learning = self.book.learn_earlier_views(
                outcome['person'],
                self.appearance,
                anchor_bodies,
                anchor_faces,
                self.lock.last_seen,
                anchor_report,
            )
            self.event('GALLERY_POSE_UPDATE', **learning)
        if self.intent.task == 'FIND' and outcome['person'] == self.intent.person:
            self.intent.reached(outcome['person'], self.guard_state[1]['pose'])
            self.enter_hold('PERSON_REACHED')
            self.event('PERSON_REACHED', person=outcome['person'])
            self.clear_capture()
            return True
        self.next_person('SAVED_PERSON' if outcome['new_record'] else 'ALREADY_VISITED_PERSON')
        return True

    def capture_tick(self, now, state):
        self.poll_actions()
        if self.runtime_hold(state, now):
            return
        self.enter_hold('STOPPED_FOR_EMBEDDING')
        if not self.capture_cancelled:
            self.capture_cancelled = self.cancel_old()
        cancelled = self.capture_cancelled
        if self.paused or state.get('hold_reason') or not self.lease_state_matches(state):
            self.clear_capture()
            self.mode = 'FOLLOW'
            return
        if not self.can_capture(now):
            self.clear_capture()
            self.mode = 'FOLLOW'
            self.stage = 'CAPTURE_INTERRUPTED_PERSON_OR_ROBOT_MOVED'
            return
        if not cancelled:
            return
        if self.settled_since is None:
            self.settled_since = now
        if now - self.settled_since < 0.7:
            self.stage = 'SETTLING_FOR_EMBEDDING'
            return
        if self.capture_since is None:
            self.capture_since = now
        if self.finish_capture(now):
            return
        if now - self.capture_since > 12.0:
            self.next_person('FACE_CAPTURE_TIMEOUT_DEFERRED', defer=True)
            return
        self.stage = 'CAPTURING_FACE_AND_BODY'
        if self.waiting_capture is not None:
            if now - self.waiting_capture['submitted'] > 5.0:
                self.waiting_capture = None
                self.capture_reason = 'EMBEDDING_REQUEST_TIMEOUT'
            return
        if now < self.capture_retry_at or self.capture_stamp <= self.last_sample_stamp:
            return
        if not any(b['id'] == self.lock.selected for b in self.boxes):
            self.capture_reason = 'WAITING_SELECTED_BODY_BOX'
            return
        req = self.capture_request('ENROLL', now)
        self.waiting_capture = req
        self.capture_pub.publish(String(data=json.dumps(req)))

    def search_tick(self, now, state, pose):
        from search_runtime import tick

        tick(self, now, state, pose)

    def mission_status(self, ros):
        now = time.monotonic()
        if now - self.mission_diag_time < 0.2:
            return
        self.mission_diag_time = now
        d = dict(
            mode=self.mode,
            state=self.stage,
            intent=self.intent.status(),
            appearance=self.appearance.status(),
            motion_profile=self.guard_state[1].get('people_motion_profile'),
            profile_ack=self.profile_ack,
            behavior=self.behavior,
            model_control_error=self.model_control_error,
            target_id=self.lock.selected,
            target_state=self.lock.reason,
            visited_count=len(self.book.records),
            capture_samples=len(self.body_samples),
            face_samples=len(self.face_samples),
            capture_reason=self.capture_reason,
            capture_metrics=self.capture_metrics,
            revisit=self.revisit_status,
            gallery=str(self.book.directory),
            embeddings=self.embedding_state,
            soft_boundary=self.cfg['soft_boundary'],
            hard_boundary=self.cfg['boundary'],
            follow=self.follow_state,
            guard_reason=self.guard_state[1].get('reason'),
            route=self.last_selection,
            people_pipeline=self.people_reason,
            object_age_s=None if not self.used_stamp else ros - self.used_stamp * 1e-9,
            pose_handoff='ACCEPTED_CAMERA_POSE_V1',
            queued_objects=len(self.object_queue),
            tf_waits=self.tf_waits,
            detections=self.people_report,
            box_scale=self.box_scale,
            search=self.search_nav.status() if hasattr(self, 'search_nav') else None,
            recovery=self.recovery.status() if hasattr(self, 'recovery') else None,
        )
        # Use one normalized snapshot for ROS, console and journal. NumPy
        # booleans/numbers may arrive through geometry and route diagnostics.
        d = json_safe(d)
        payload = json.dumps(d, allow_nan=False)
        self.mission_pub.publish(String(data=payload))
        key = (
            self.mode,
            self.stage,
            self.lock.selected,
            len(self.book.records),
            self.capture_reason,
            self.embedding_state.get('state'),
            self.embedding_state.get('error'),
            self.people_reason,
        )
        if key != self.last_mission_key:
            self.emit('PEOPLE ' + payload, flush=True)
            self.journal.write('PEOPLE', **d)
            self.last_mission_key = key

    def tick(self):
        # Base __init__ creates the timer before mission fields are assigned;
        # ROS is not spun during construction, but keep this explicit for tests.
        if not hasattr(self, 'mode'):
            return
        self.process_people()
        ros = self.get_clock().now().nanoseconds * 1e-9
        now = time.monotonic()
        ready = self.lock.ready(ros)
        state = self.guard_state[1]
        pose = state.get('pose')
        self.follow_state = (
            self.geometry.update(pose, self.lock.xy) if pose is not None and ready else None
        )
        try:
            self.model_tick(now)
            if not self.started or self.a.observe:
                self.stage = 'OBSERVE_' + self.mode if self.a.observe else self.startup_phase
                return
            self.poll_actions()
            if hasattr(self, 'recovery') and self.recovery.tick(self, now, state):
                return
            if self.runtime_hold(state, now):
                if hasattr(self, 'search_nav'):
                    self.search_nav.suspend()
                self.clear_capture()
                self.waiting_probe = None
                return
            if self.intent.task == 'HOLD' or self.paused:
                if hasattr(self, 'search_nav'):
                    self.search_nav.suspend()
                if not self.was_inactive:
                    self.clear_capture()
                    self.waiting_probe = None
                    self.book.probes.clear()
                    self.appearance.reset('MISSION_INACTIVE')
                    if self.mode == 'CAPTURE':
                        self.mode = 'FOLLOW'
                self.was_inactive = True
                reason = 'TASK_HOLD' if self.intent.task == 'HOLD' else 'OPERATOR_PAUSED'
                self.poll_actions()
                self.enter_hold(reason)
                if self.cancel_old():
                    self.stage = reason
                return
            self.was_inactive = False
            if (
                self.embedding_state.get('state') != 'WARM'
                or now - self.embedding_received > 2.0
                or self.embedding_state.get('model_key') != self.model_key
                or self.embedding_state.get('desired_warm') is False
                or self.model_future is not None
            ):
                if hasattr(self, 'search_nav'):
                    self.search_nav.suspend()
                self.poll_actions()
                self.enter_hold('WAITING_EMBEDDING_WORKER')
                if self.cancel_old():
                    self.stage = 'WAITING_EMBEDDING_WORKER'
                return
            if hasattr(self, 'recovery') and self.recovery.search(self, now, state, pose):
                return
            if self.mode == 'SEARCH' and self.lock.selected is not None:
                self.change_mode('FOLLOW', 'PERSON_SELECTED')
                self.target_started = now
                self.target_before = self.lock.selected
            if self.mode == 'SEARCH':
                self.search_tick(now, state, pose)
                return
            if not ready:
                if self.lost_since is None:
                    self.lost_since = now
                if now - self.lost_since > 3.0:
                    self.next_person('PERSON_LOST_SEARCH_NEXT', defer=True)
                    return
            else:
                self.lost_since = None
            if self.mode != 'CAPTURE' and now - self.target_started > 35.0:
                self.next_person('APPROACH_TIMEOUT_SEARCH_NEXT', defer=True)
                return
            if self.mode == 'CAPTURE':
                self.capture_tick(now, state)
                return
            if ready and self.book.records:
                self.probe_tick(now)
                # Brief initial read-only check avoids a full repeat approach
                # after SDK ID turnover or console restart. Timeout continues
                # ordinary following; recognition keeps running at <=1.4 Hz.
                if now - self.target_started < 3.0:
                    self.poll_actions()
                    self.enter_hold('CHECKING_VISITED_PERSON')
                    self.cancel_old()
                    return
            self.control_tick(now, state, pose, ready)
            if self.can_capture(now) and not self.paused and not state.get('hold_reason'):
                self.enter_hold('STOPPING_FOR_EMBEDDING')
                self.mode = 'CAPTURE'
                self.clear_capture()
                self.waiting_probe = None
        finally:
            self.mission_status(ros)

    def run(self):
        self.startup_phase = 'WAITING_EMBEDDING_MODELS'

        def warm():
            if self.embedding_state.get('error'):
                raise RuntimeError('Embedding worker: ' + str(self.embedding_state['error']))
            if self.embedding_state.get('state', '').startswith('REALSENSE_ERROR'):
                raise RuntimeError(self.embedding_state['state'])
            if self.embedding_state.get('model_key') not in (None, self.model_key):
                raise RuntimeError('Worker/gallery model mismatch')
            return (
                self.embedding_state.get('state') == 'WARM'
                and time.monotonic() - self.embedding_received < 1.5
            )

        self.spin_until(warm, 90.0)
        super().run()

    def check_detector(self):
        super().check_detector()
        request = GetParameters.Request()
        request.names = ['general.pub_resolution', 'general.pub_downscale_factor']
        future = self.zed_parameters.call_async(request)
        self.spin_until(future.done, 5.0)
        values = future.result().values
        if len(values) != 2 or values[0].type != 4:
            raise RuntimeError('Cannot verify ZED image/object scaling')
        mode = values[0].string_value.upper()
        if mode == 'NATIVE':
            self.box_scale = 1.0
        elif mode == 'CUSTOM' and values[1].type == 3 and 1.0 <= values[1].double_value <= 4.0:
            self.box_scale = 1.0 / values[1].double_value
        else:
            raise RuntimeError('Unsupported ZED publish resolution for native SDK object boxes')
        self.event('OBJECT_IMAGE_SCALE_VERIFIED', box_scale=self.box_scale)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--token', required=True)
    p.add_argument('--distance', type=float, default=2.0)
    p.add_argument('--clear-start', action='store_true')
    p.add_argument('--observe', action='store_true')
    a = p.parse_args()
    if len(a.token) != 32 or any(c not in '0123456789abcdef' for c in a.token):
        p.error('Use the laptop console token')
    if not a.clear_start and not a.observe:
        p.error('--clear-start required')
    try:
        FollowGeometry(a.distance)
    except ValueError as exc:
        p.error(str(exc))
    rclpy.init()
    node = None
    code = 0
    try:
        node = PeopleMission(a)

        def stop(signum, frame):
            node.alive = False
            node.stop_reason = 'Operator stopped'

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
        node.run()
    except (RuntimeError, OSError, KeyboardInterrupt) as exc:
        code = 1
        if node is not None:
            node.emit('PEOPLE STOP: ' + str(exc), flush=True)
        else:
            print('PEOPLE START FAILED: ' + str(exc), flush=True)
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
