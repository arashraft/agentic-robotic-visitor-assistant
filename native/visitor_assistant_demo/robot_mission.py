"""Visitor adapter over the installed PeopleMission. Existing navigation owns all movement."""

import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import select
import sys
import time

ROOT = Path(os.environ.get('GO1_NAV_ROOT', '/mnt/nvme/projects/go1_ros_people_v1')).resolve()
sys.path.insert(0, str(ROOT / 'src/go1_navigation/scripts'))
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from people_mission import PeopleMission
from people_policy import MissionIntent
from follower_core import TargetLock, track_id
from embedding_geometry import image_array, box_of
from rcl_interfaces.srv import GetParameters
from nav_common import NS
from .requests import RequestGate
from .robot_flow import VisitorFlow
from .gesture_search import GestureSearchPattern, GestureSearchNavigator
from .gesture_binding import TrackEpisodes, scene_people
from .zed_parameters import ZedParameterProbe


def stamp_ns(msg):
    return msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec


class RequestIntent(MissionIntent):
    def __init__(self):
        super().__init__()
        self.set('HOLD')
        self.track = None

    def wait(self):
        self.task = 'WAIT_GESTURE'
        self.person = None
        self.track = None
        self.revision += 1
        self.outcome = None

    def request(self, track):
        self.task = 'REQUEST'
        self.person = None
        self.track = str(track)
        self.revision += 1
        self.outcome = None


class RequestLock(TargetLock):
    def __init__(self, intent):
        super().__init__()
        self.intent = intent

    def ingest(self, stamp, people, eligible_ids=None):
        if self.intent.task == 'REQUEST':
            eligible_ids = {self.intent.track}
        elif self.intent.task == 'WAIT_GESTURE':
            eligible_ids = set()
        return super().ingest(stamp, people, eligible_ids)


class RobotMission(PeopleMission):
    """Add gesture admission and conversation ports to the existing people navigator.

    The inherited mission owns goals and the guarded motion lease. This adapter
    adds asynchronous vision/dialogue jobs and exposes fresh encounter proofs.
    """

    def __init__(self, args, client):
        self.flow = None
        self.encounter = None
        self.last_visit = None
        self.owner_episodes = TrackEpisodes()
        self.request_binding = None
        super().__init__(args)
        self.intent = RequestIntent()
        self.lock = RequestLock(self.intent)
        self.search = GestureSearchPattern(self.behavior, self.intent)
        self.search_nav = GestureSearchNavigator(self)
        self.images = deque(maxlen=6)
        self.vision = None
        self.last_gesture_stamp = 0
        self.gesture_info = None
        self.gesture_reason = 'WAITING_CAPTURE'
        self.last_gesture_reason = None
        self.create_subscription(
            Image, args.image_topic, self.images.append, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, args.info_topic, self.gesture_camera_info, qos_profile_sensor_data
        )
        self.visitor_pub = self.create_publisher(String, NS + 'visitor_status', 1)
        self.client = client
        self.audio_pool = ThreadPoolExecutor(max_workers=1)
        self.cancel_file = ROOT / 'runtime/visitor_assistant_demo/cancel_audio'
        self.cancel_file.parent.mkdir(parents=True, exist_ok=True)
        self.gate = RequestGate()
        self.flow = VisitorFlow(FlowPort(self))
        self.status_at = 0.0
        self.keys_at = 0.0
        self.cancel_audio(False)
        self.wait_for_gesture()

    def event(self, name, **kw):
        super().event(name, **kw)
        if name == 'PERSON_VISITED':
            self.last_visit = kw
        if name == 'PERSON_REACHED' and hasattr(self, 'intent'):
            self.record_encounter(kw['person'])

    def record_encounter(self, person):
        record = next((r for r in self.book.records if r['name'] == person), None)
        if record is None:
            raise RuntimeError('Reached gallery record is missing')
        self.encounter = dict(
            person=person,
            track=self.lock.selected,
            epoch=self.appearance.epoch,
            model_key=self.model_key,
            record_created=record['created'],
            nav_revision=self.intent.revision,
        )
        if self.request_binding and self.request_binding['revision'] == self.intent.revision:
            self.encounter.update(
                gesture_owner_epoch=self.request_binding['owner_epoch'],
                gesture_capture_ns=self.request_binding['capture_ns'],
            )
        # Keep the just-confirmed continuity episode while stopped for dialogue.
        self.was_inactive = True
        self.mode = 'FOLLOW'

    def next_person(self, reason, defer=False):
        if getattr(getattr(self, 'intent', None), 'task', None) == 'REQUEST':
            if reason == 'ALREADY_VISITED_PERSON' and self.mode != 'CAPTURE':
                # A provisional recognition must still reach stopped close capture.
                self.stage = 'APPROACH_REQUESTING_VISITOR'
                return
            if reason in ('SAVED_PERSON', 'ALREADY_VISITED_PERSON') and self.last_visit:
                person = self.last_visit['person']
                self.intent.reached(person, self.guard_state[1]['pose'])
                self.enter_hold('VISITOR_REACHED')
                self.event('PERSON_REACHED', person=person)
                self.clear_capture()
                return
            self.enter_hold('REQUEST_FAILED')
            self.intent.outcome = dict(
                state='REQUEST_FAILED', reason=reason, revision=self.intent.revision
            )
            self.intent.task = 'HOLD'
            self.clear_capture()
            return
        return super().next_person(reason, defer)

    def search_tick(self, now, state, pose):
        if self.intent.task == 'REQUEST':
            self.enter_hold('WAITING_REQUESTING_TRACK')
            return
        super().search_tick(now, state, pose)

    def ingest_people(self, ns, people, msg):
        self.owner_episodes.update(ns * 1e-9, people)
        if self.intent.task == 'REQUEST' and not self.request_valid(ns * 1e-9):
            self.next_person('REQUEST_OWNER_CONTINUITY_LOST')
        super().ingest_people(ns, people, msg)
        if self.box_scale is None:
            return
        rows = scene_people(
            msg.objects,
            people,
            self.box_scale,
            self.guard_state[1].get('pose'),
            box_of,
            track_id,
            self.owner_episodes,
        )
        # Capture association must also see nearby bodies rejected by the room
        # filter; those people still compete for a face/body crop.
        self.boxes = [dict(id=p['id'], box=[v / self.box_scale for v in p['box']]) for p in rows]
        self.vision = dict(stamp_ns=ns, people=rows)

    def process_people(self):
        super().process_people()
        if self.intent.task == 'REQUEST' and not self.request_valid():
            self.next_person('REQUEST_OWNER_CONTINUITY_LOST')

    def request_valid(self, now=None):
        binding = self.request_binding
        if now is None:
            now = self.get_clock().now().nanoseconds * 1e-9
        return bool(
            binding
            and binding['revision'] == self.intent.revision
            and self.intent.track == binding['track']
            and self.lock.selected in (None, binding['track'])
            and self.owner_episodes.matches(binding['track'], binding['owner_epoch'], now)
        )

    def probe_tick(self, now):
        # The initial requester supplies embeddings only at stopped capture.
        if self.intent.task == 'REQUEST':
            return
        return super().probe_tick(now)

    def embedding_result(self, msg):
        if self.intent.task == 'REQUEST' and not self.request_valid():
            self.next_person('REQUEST_OWNER_CONTINUITY_LOST')
            return
        return super().embedding_result(msg)

    def finish_capture(self, now):
        if self.intent.task == 'REQUEST' and (
            not self.request_valid()
            or self.lock.selected != self.request_binding['track']
            or self.capture_stamp < self.request_binding['capture_ns']
            or not self.can_capture(now)
        ):
            self.next_person('REQUEST_CAPTURE_NOT_BOUND')
            return True
        return super().finish_capture(now)

    def control_request(self, request, response):
        # External task changes would otherwise invalidate a live visitor session.
        values = {p.name: p.value.string_value for p in request.parameters if p.value.type == 4}
        if values.get('command') in ('FIND', 'DISCOVER'):
            response.result.successful = False
            response.result.reason = (
                'Visitor run owns targeting; end this run before manual discovery/find.'
            )
            return response
        if values.get('command') == 'HOLD' and self.flow:
            self.flow.fault('OPERATOR_HOLD')
        return super().control_request(request, response)

    def release_target(self, request, response):
        if self.flow:
            self.flow.fault('OPERATOR_HOLD')
        response.success = True
        response.message = (
            'Visitor run held; retry resumes, end closes the session and resumes gesture search.'
        )
        return response

    def wait_for_gesture(self):
        self.request_binding = None
        if self.a.observe:
            self.hold()
            return
        self.intent.wait()
        self.last_visit = None
        self.encounter = None
        PeopleMission.next_person(self, 'WAIT_FOR_GESTURE_SEARCH')
        now = time.monotonic()
        self.search_nav.restart_wait(now)
        self.search_nav.force_center(self, now, 'WAIT_FOR_GESTURE_CENTER')

    def request(self, gesture):
        track = str(gesture['track'])
        epoch = gesture.get('owner_epoch')
        if not self.owner_episodes.matches(track, epoch, self.get_clock().now().nanoseconds * 1e-9):
            raise ValueError('Gesture owner is no longer continuous')
        self.last_visit = None
        self.encounter = None
        self.intent.request(track)
        self.request_binding = dict(
            track=track,
            owner_epoch=epoch,
            capture_ns=gesture['capture_ns'],
            revision=self.intent.revision,
        )
        PeopleMission.next_person(self, 'VISITOR_REQUEST_SELECTED')
        self.event('GESTURE_PERSON_BOUND', binding=dict(self.request_binding))
        return self.intent.revision

    def find(self, person):
        if person not in {r['name'] for r in self.book.records}:
            raise ValueError('Unknown saved target')
        self.request_binding = None
        self.encounter = None
        self.intent.set('FIND', person)
        PeopleMission.next_person(self, 'VISITOR_FIND_PERSON')
        return self.intent.revision

    def hold(self):
        self.intent.set('HOLD')
        self.enter_hold('VISITOR_HOLD')
        self.cancel_old()

    def outcome(self, revision):
        value = self.intent.outcome
        return value if value and value.get('revision') == revision else None

    def stopped(self):
        now = time.monotonic()
        ros = self.get_clock().now().nanoseconds * 1e-9
        if self.odom_sample is None or now - self.odom_received > 0.30:
            return False
        odom = self.odom_sample
        if not -0.02 <= ros - stamp_ns(odom) * 1e-9 <= 0.30:
            return False
        v = odom.twist.twist
        state = self.guard_state[1]
        return (
            now - self.guard_state[0] < 0.4
            and not state.get('latched_fault')
            and not state.get('hold_reason')
            and state.get('armed') is True
            and state.get('arm_lease_id') == self.arm_lease_id
            and not self.paused
            and self.intent.task == 'HOLD'
            and self.hold_active
            and math.hypot(v.linear.x, v.linear.y) < 0.04
            and abs(v.angular.z) < 0.06
            and self.goal_handle is None
            and self.follow_send is None
            and max(
                map(abs, state.get('velocity_chain', {}).get('smoothed', {}).get('velocity') or [0])
            )
            < 0.01
        )

    def target_valid(self):
        e = self.encounter
        return bool(
            e
            and self.stopped()
            and self.lock.ready(self.get_clock().now().nanoseconds * 1e-9)
            and self.lock.selected == e['track']
            and self.appearance.epoch == e['epoch']
            and self.follow_state
            and abs(self.follow_state['distance'] - self.a.distance) < 0.8
        )

    def proof(self):
        """Describe the current stopped encounter with its track and gallery generation."""
        if not self.target_valid():
            return None
        return dict(
            self.encounter,
            protocol='STOPPED_GALLERY_V1',
            stopped=True,
            continuous=True,
            observed_unix_s=time.time(),
        )

    def target_status(self):
        """Explain readiness without granting permission or changing thresholds."""
        valid = self.target_valid()
        e = self.encounter or {}
        same = bool(
            e
            and self.lock.selected == e.get('track')
            and self.appearance.epoch == e.get('epoch')
            and self.model_key == e.get('model_key')
        )
        now = time.monotonic()
        ros = self.get_clock().now().nanoseconds * 1e-9
        guard = self.guard_state[1]
        odom = self.odom_sample
        velocity = odom.twist.twist if odom is not None else None
        return dict(
            valid=valid,
            same_encounter=same,
            stopped=self.stopped(),
            track=self.lock.selected,
            expected_track=e.get('track'),
            track_state=self.lock.reason,
            track_age_s=ros - self.lock.last_seen if math.isfinite(self.lock.last_seen) else None,
            appearance_epoch=self.appearance.epoch,
            expected_epoch=e.get('epoch'),
            odom_age_s=now - self.odom_received if math.isfinite(self.odom_received) else None,
            guard_age_s=now - self.guard_state[0] if math.isfinite(self.guard_state[0]) else None,
            guard_hold=guard.get('hold_reason'),
            guard_fault=guard.get('latched_fault'),
            armed=guard.get('armed'),
            lease_matches=guard.get('arm_lease_id') == self.arm_lease_id,
            hold_active=self.hold_active,
            intent=self.intent.task,
            odom_capture_age_s=ros - stamp_ns(odom) * 1e-9 if odom is not None else None,
            measured_velocity=(
                [velocity.linear.x, velocity.linear.y, velocity.angular.z] if velocity else None
            ),
            smoothed_velocity=guard.get('velocity_chain', {}).get('smoothed', {}).get('velocity'),
            goal_active=self.goal_handle is not None or self.follow_send is not None,
            operator_paused=self.paused,
            distance=(self.follow_state or {}).get('distance'),
        )

    def cancel_audio(self, cancel):
        if cancel:
            self.cancel_file.touch(exist_ok=True)
        else:
            self.cancel_file.unlink(missing_ok=True)

    def finish_request(self):
        self.gate.finish(self.get_clock().now().nanoseconds * 1e-9)
        self.request_binding = None
        self.encounter = None
        self.lock.reset()
        self.appearance.reset('VISITOR_SESSION_FINISHED')

    def gesture_camera_info(self, msg):
        self.gesture_info = msg

    def gesture_packet(self, epoch, blocked_track):
        if not self.vision or not self.images or self.gesture_info is None:
            self.gesture_reason = 'WAITING_APPROVED_PEOPLE_RGB_CAMERA_INFO'
            return None
        if not self.started or self.paused:
            self.gesture_reason = 'WAITING_ACTIVE_CONSOLE'
            return None
        ns = self.vision['stamp_ns']
        now = self.get_clock().now().nanoseconds
        if not 0 <= (now - ns) * 1e-9 <= 0.35:
            self.gesture_reason = 'STALE_APPROVED_PEOPLE'
            return None
        if ns <= self.last_gesture_stamp:
            return None
        msg = min(self.images, key=lambda m: abs(stamp_ns(m) - ns))
        if abs(stamp_ns(msg) - ns) > 60000000:
            self.gesture_reason = 'WAITING_RGB_OBJECT_SYNC'
            return None
        if msg.header.frame_id != self.gesture_info.header.frame_id or (msg.width, msg.height) != (
            self.gesture_info.width,
            self.gesture_info.height,
        ):
            self.gesture_reason = 'RGB_CAMERA_INFO_MISMATCH'
            return None
        self.gesture_reason = 'READY' if self.vision['people'] else 'WAITING_PERSON_IN_ROOM'
        self.last_gesture_stamp = ns
        return dict(
            image_msg=msg,
            people=self.vision['people'],
            stamp_ns=ns,
            epoch=epoch,
            blocked_track=blocked_track,
        )

    def choose_gesture(self, result, epoch):
        """Accept a hand request only when it remains bound to the observed person."""
        now = self.get_clock().now().nanoseconds * 1e-9
        if result.get('epoch') != epoch or not 0 <= now - result['stamp_ns'] * 1e-9 <= 0.8:
            return None
        if not self.vision or now - self.vision['stamp_ns'] * 1e-9 > 0.35:
            return None
        if self.paused:
            return None
        if not self.a.observe and (self.intent.task != 'WAIT_GESTURE' or self.recovery.active):
            # Required native recovery finishes first. Sustained hands are
            # reported again on fresh frames; do not consume the request gate.
            self.gesture_reason = 'WAITING_CENTER_RECOVERY'
            return None
        visible = {p['id'] for p in self.vision['people'] if p['front_region']}
        chosen = self.gate.select(
            [
                dict(e, capture_ns=result['stamp_ns'])
                for e in result.get('events', [])
                if e['track'] in visible
                and self.owner_episodes.matches(e['track'], e.get('owner_epoch'), now)
            ],
            now,
        )
        if chosen and self.a.observe:
            self.emit_flow('OBSERVED_GESTURE', gesture=chosen)
            self.gate.finish(now)
            self.flow.blocked_track = chosen['track']
            self.flow.epoch += 1
            return None
        return chosen

    def submit(self, op, **kwargs):
        """Run blocking worker work outside the ROS/navigation tick."""

        def work():
            if op == 'gesture':
                import cv2

                msg = kwargs.pop('image_msg')
                image = image_array(msg)
                scale = min(1.0, 2048 / max(image.shape[:2]))
                if scale < 1:
                    image = cv2.resize(
                        image, (round(image.shape[1] * scale), round(image.shape[0] * scale))
                    )
                kwargs['people'] = [
                    dict(p, box=[v * scale for v in p['box']]) for p in kwargs['people']
                ]
                ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise RuntimeError('Could not encode camera image')
                kwargs['jpeg'] = base64.b64encode(jpeg).decode()
            # Card reprobe is a bounded background job. Keep the control loop
            # responsive while allowing its unload/load/PCM checks to finish.
            from .physical_audio import HEALTH_TIMEOUT

            timeout = (
                100
                if op in ('route', 'listen', 'robot_say')
                else HEALTH_TIMEOUT if op == 'audio_health' else 15
            )
            return self.client.call(op, timeout=timeout, **kwargs)

        return self.audio_pool.submit(work)

    def emit_flow(self, event, **data):
        self.event('VISITOR_' + event, **data)

    def tick(self):
        super().tick()
        if self.flow is None or not self.started:
            return
        now = time.monotonic()
        try:
            self.flow.tick(now)
            if now >= self.keys_at:
                self.keys_at = now + 0.2
                if select.select([sys.stdin], [], [], 0)[0]:
                    command = sys.stdin.readline().strip().lower()
                    if command == 'q':
                        self.alive = False
                        self.stop_reason = 'Visitor operator exit'
                    elif command in ('end', 'retry'):
                        self.flow.operator(command, now)
            if now - self.status_at >= 1.0:
                self.status_at = now
                if self.gesture_reason != self.last_gesture_reason:
                    self.last_gesture_reason = self.gesture_reason
                    self.emit_flow('VISION', reason=self.gesture_reason)
                self.visitor_pub.publish(
                    String(
                        data=json.dumps(
                            dict(
                                stage=self.flow.stage,
                                visitor=self.flow.visitor,
                                supervisor=self.flow.staff,
                                session_id=self.flow.session,
                                pending_job=self.flow.job,
                                gesture_frame=self.last_gesture_stamp,
                                vision_reason=self.gesture_reason,
                                waiting_motion=(
                                    'STATIONARY' if self.a.observe else 'FORWARD_CENTER_SEARCH'
                                ),
                                speaker_verification='visual_continuity_only',
                                motion_owner='existing_guarded_people_mission',
                            )
                        )
                    )
                )
        except Exception as exc:
            self.flow.fault(type(exc).__name__ + ': ' + str(exc))

    def close(self):
        if hasattr(self, 'cancel_file'):
            self.cancel_audio(True)
        super().close()
        if hasattr(self, 'audio_pool'):
            self.audio_pool.shutdown(wait=False, cancel_futures=True)

    def check_detector(self):
        # Humble may return [] when one parameter in a batch is undeclared.
        # Verify each setting after actual frames arrive; never guess box scale.
        self.stage = 'WAITING_ZED_OBJECT_DETECTOR'
        probe = ZedParameterProbe(self.zed_parameters, GetParameters.Request)

        def ready():
            frames = bool(
                self.images
                and self.gesture_info is not None
                and 0
                <= (self.get_clock().now().nanoseconds - stamp_ns(self.images[-1])) * 1e-9
                <= 0.4
            )
            scale = probe.poll(time.monotonic(), frames)
            if scale is None:
                return False
            self.box_scale = scale
            return self.processed_objects > 0

        try:
            self.spin_until(ready, 180.0)
        finally:
            probe.close()
        self.event('OBJECT_IMAGE_SCALE_VERIFIED', box_scale=self.box_scale)
        self.startup_phase = 'WAITING_NAV_READINESS'


class FlowPort:
    """Avoid shadowing the navigation console's emit signature."""

    def __init__(self, node):
        self.node = node

    def emit(self, event, **data):
        self.node.emit_flow(event, **data)

    def __getattr__(self, name):
        return getattr(self.node, name)
