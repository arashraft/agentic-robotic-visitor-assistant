"""Read-only ROS capture client. Publishes embedding requests, never motion.

Distance and centering use the rigid camera-to-optical transform, with no
map/odom-frame person localization. The existing service remains DISARMED.
"""

from collections import deque
import json
import math
import threading
import time
import uuid
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from rcl_interfaces.srv import GetParameters
from std_msgs.msg import String
from sensor_msgs.msg import CameraInfo
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException
from zed_msgs.msg import ObjectsStamped
from embedding_geometry import box_of
from follower_core import track_id
from nav_geometry import matrix
from nav_common import NS
from core import Continuity, CaptureInterrupted
from enrollment_zed_scale import ZedScaleProbe


def stamp_ns(stamp):
    return int(stamp.sec) * 1000000000 + int(stamp.nanosec)


def stationary_status(guard, guard_received, driver, driver_received, now, ros_ns):
    if now - guard_received > 0.6 or now - driver_received > 0.6:
        return 'WAIT_FRESH_DRIVER_AND_GUARD'
    stamp = guard.get('status_stamp_ns')
    if not isinstance(stamp, int) or not -0.02 <= (ros_ns - stamp) * 1e-9 <= 0.6:
        return 'WAIT_FRESH_GUARD_TIMESTAMP'
    if guard.get('armed') is not False:
        return 'CLOSE_MOTION_CONSOLE_FIRST'
    if driver.get('fault'):
        return 'DRIVER_FAULT: ' + str(driver['fault'])
    if driver.get('body_stationary') is not True:
        return 'WAIT_STATIONARY_ROBOT'
    if driver.get('posture_ready') is not True:
        return 'WAIT_READY_STANDING_ROBOT'
    for key in ('vx_sent', 'vy_sent', 'wz_sent'):
        value = driver.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 0.005:
            return 'ROBOT_COMMAND_NOT_ZERO'
    age = driver.get('state_age_s')
    if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= 0.25:
        return 'WAIT_FRESH_TELEMETRY'
    return None


class CaptureNode(Node):
    def __init__(self, model_key):
        super().__init__('supervisor_enrollment_camera')
        self.model_key = model_key
        self.mu = threading.RLock()
        self.latest = None
        self.objects_received = 0.0
        self.sequence = 0
        self.guard = {}
        self.driver = {}
        self.worker = {}
        self.camera_info = None
        self.guard_received = self.driver_received = self.worker_received = -math.inf
        self.continuity = Continuity()
        self.replies = {}
        self.box_scale = None
        self.buffer = Buffer()
        self.failure = None
        self.first_hold = None
        self.create_subscription(String, NS + 'motion_status', self.guard_message, 1)
        self.create_subscription(String, NS + 'driver_status', self.driver_message, 1)
        self.create_subscription(String, NS + 'embedding_status', self.worker_message, 1)
        self.create_subscription(String, NS + 'embedding_result', self.result_message, 10)
        self.create_subscription(
            ObjectsStamped,
            '/zed/zed_node/obj_det/objects',
            self.objects_message,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            '/zed/zed_node/rgb/color/rect/camera_info',
            self.info_message,
            qos_profile_sensor_data,
        )
        qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(TFMessage, '/tf_static', self.static_tf, qos)
        self.requests = self.create_publisher(String, NS + 'embedding_request', 1)
        self.parameters_client = self.create_client(GetParameters, '/zed/zed_node/get_parameters')
        self.create_timer(0.1, self.monitor)

    def info_message(self, msg):
        with self.mu:
            self.camera_info = msg

    def json_message(self, msg, field):
        try:
            value = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(value, dict):
            return
        with self.mu:
            setattr(self, field, value)
            setattr(self, field + '_received', time.monotonic())

    def guard_message(self, msg):
        self.json_message(msg, 'guard')

    def driver_message(self, msg):
        self.json_message(msg, 'driver')

    def worker_message(self, msg):
        self.json_message(msg, 'worker')

    def result_message(self, msg):
        try:
            value = json.loads(msg.data)
            if not isinstance(value, dict) or not isinstance(value.get('request_id'), str):
                return
            with self.mu:
                self.replies[value['request_id']] = value
                while len(self.replies) > 16:
                    self.replies.pop(next(iter(self.replies)))
        except (ValueError, TypeError):
            pass

    def static_tf(self, msg):
        for tf in msg.transforms:
            self.buffer.set_transform_static(tf, 'enrollment_rigid_tf')

    @staticmethod
    def people(msg):
        return [
            o
            for o in msg.objects
            if any(
                w in ('person', 'human', 'people')
                for w in (str(o.label) + ' ' + str(getattr(o, 'sublabel', ''))).lower().split()
            )
            and math.isfinite(float(o.confidence))
            and float(o.confidence) >= 40.0
        ]

    def objects_message(self, msg):
        with self.mu:
            stamp = stamp_ns(msg.header.stamp)
            if self.latest is not None and stamp <= stamp_ns(self.latest.header.stamp):
                return
            ids = []
            for obj in self.people(msg):
                try:
                    ids.append(track_id(obj))
                except (ValueError, TypeError, OverflowError):
                    ids.append('invalid')
            self.continuity.update(ids, stamp, time.monotonic())
            self.latest = msg
            self.objects_received = time.monotonic()
            self.sequence += 1

    def stopped_reason(self):
        return stationary_status(
            self.guard,
            self.guard_received,
            self.driver,
            self.driver_received,
            time.monotonic(),
            self.get_clock().now().nanoseconds,
        )

    def snapshot(self, reason=None):
        """Driver evidence for the first interruption and current recovery state."""
        with self.mu:
            now = time.monotonic()

            def age(received):
                value = now - received
                return round(value, 4) if math.isfinite(value) else None

            def clean(value):
                if isinstance(value, float) and not math.isfinite(value):
                    return None
                if isinstance(value, dict):
                    return {k: clean(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [clean(v) for v in value]
                return value

            fields = (
                'posture_ready',
                'body_stationary',
                'mode',
                'phase',
                'fault',
                'readiness_reason',
                'telemetry_reason',
                'state_age_s',
                'battery',
                'vx_sent',
                'vy_sent',
                'wz_sent',
                'command_status',
                'fault_snapshot',
            )
            return clean(
                dict(
                    reason=reason or self.stopped_reason(),
                    driver={key: self.driver.get(key) for key in fields},
                    guard={
                        key: self.guard.get(key) for key in ('armed', 'reason', 'status_stamp_ns')
                    },
                    driver_received_age_s=age(self.driver_received),
                    guard_received_age_s=age(self.guard_received),
                    worker_state=self.worker.get('state'),
                    worker_received_age_s=age(self.worker_received),
                )
            )

    def latch_hold(self, reason):
        # Preserve the first failure; later symptoms must not overwrite evidence.
        if self.first_hold is None:
            self.first_hold = self.snapshot(reason)
        if self.continuity.target is not None and not self.continuity.failed:
            self.continuity.failed = reason

    def monitor(self):
        with self.mu:
            if self.continuity.target is None:
                return
            reason = self.stopped_reason()
            if reason:
                self.latch_hold(reason)
            try:
                self.continuity.check(time.monotonic())
            except CaptureInterrupted:
                pass

    def check(self):
        if self.failure:
            raise RuntimeError('ROS capture executor: ' + self.failure)
        with self.mu:
            reason = self.stopped_reason()
            if reason:
                self.latch_hold(reason)
                raise CaptureInterrupted(reason)
            self.continuity.check(time.monotonic())

    def reset(self):
        with self.mu:
            self.continuity = Continuity()
            self.replies.clear()
            self.first_hold = None

    def observation(self):
        with self.mu:
            msg = self.latest
            info = self.camera_info
            scale = self.box_scale
            if msg is None or info is None or scale is None:
                raise ValueError('WAIT_ZED_OBJECTS_INTRINSICS_AND_SCALE')
            age = (self.get_clock().now().nanoseconds - stamp_ns(msg.header.stamp)) * 1e-9
            if not -0.02 <= age <= 0.3:
                raise ValueError('WAIT_FRESH_ZED_OBJECTS')
            people = self.people(msg)
            if len(people) != 1:
                raise ValueError('ONE_PERSON_VISIBLE_REQUIRED')
            obj = people[0]
            key = track_id(obj)
            if (
                not obj.tracking_available
                or int(obj.tracking_state) != 1
                or float(obj.confidence) < 65.0
            ):
                raise ValueError('WAIT_STABLE_PERSON_TRACK')
            if self.continuity.target is not None and key != self.continuity.target:
                raise CaptureInterrupted('TRACK_CHANGED')
            box = box_of(obj)
            if box is None:
                raise ValueError('WAIT_VALID_BODY_BOX')
            scaled = [v * scale for v in box]
            x0, y0, x1, y1 = scaled
            # Request a fuller view if the body box is clipped. Never impose
            # a minimum face-pixel threshold or infer face presence from size.
            if x0 <= 1 or y0 <= 1 or x1 >= info.width - 2 or y1 >= info.height - 2:
                raise ValueError('STEP_BACK_SLIGHTLY_FULL_BODY_CLIPPED')
            xyz = np.asarray(obj.position, dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError('WAIT_PERSON_DEPTH')
            try:
                tf = self.buffer.lookup_transform(info.header.frame_id, msg.header.frame_id, Time())
                transform = matrix(tf.transform.translation, tf.transform.rotation)
                optical = transform[:3, :3] @ xyz + transform[:3, 3]
            except (TransformException, ValueError) as exc:
                raise ValueError('WAIT_RIGID_CAMERA_TF: ' + str(exc)) from exc
            # CameraInfo is required to name an optical frame; no world TF used.
            if not info.header.frame_id.endswith('_optical'):
                raise ValueError('EXPECTED_OPTICAL_CAMERA_INFO_FRAME')
            distance = float(math.hypot(optical[0], optical[2]))
            heading = float(math.atan2(optical[0], optical[2]))
            if optical[2] <= 0 or not 1.5 <= distance <= 3.5:
                raise ValueError('STAND_ABOUT_TWO_METERS_FROM_CAMERA')
            if abs(heading) > 0.30:
                raise ValueError('MOVE_TOWARD_IMAGE_CENTER')
            return dict(
                target_id=key,
                stamp_ns=stamp_ns(msg.header.stamp),
                boxes=[dict(id=key, box=box)],
                box_scale=scale,
                distance=distance,
                optical=optical.tolist(),
            )

    def wait_ready(self, seconds=120.0, stable_seconds=1.0):
        # None is the recovery wait: stay quiet and alive until READY or Ctrl+C.
        deadline = math.inf if seconds is None else time.monotonic() + seconds
        printed = object()
        last_report = -math.inf
        stable_since = None
        while time.monotonic() < deadline:
            if self.failure:
                raise RuntimeError(self.failure)
            if (
                getattr(self, 'worker_process', None) is not None
                and self.worker_process.poll() is not None
            ):
                raise RuntimeError(
                    'Embedding worker exited; inspect enrollment embedding_worker.log'
                )
            with self.mu:
                reason = self.stopped_reason()
                if self.worker.get('error'):
                    raise RuntimeError('Embedding worker: ' + str(self.worker['error']))
                if not reason and (
                    self.worker.get('state') != 'WARM'
                    or time.monotonic() - self.worker_received > 2.0
                ):
                    reason = 'WAIT_WARM_EMBEDDING_WORKER'
                if not reason and self.worker.get('model_key') != self.model_key:
                    raise RuntimeError('Worker/gallery model key mismatch')
            if self.box_scale is None:
                if getattr(self, 'scale_probe', None) is None:
                    self.scale_probe = ZedScaleProbe(self.parameters_client, GetParameters.Request)
                self.box_scale = self.scale_probe.poll(time.monotonic())
                if self.box_scale is None:
                    reason = reason or (
                        'WAIT_ZED_IMAGE_SCALE: ' + json.dumps(self.scale_probe.status)
                    )
                else:
                    print(
                        'ENROLLMENT_ZED_SCALE: ' + json.dumps(self.scale_probe.status), flush=True
                    )
            if not reason and self.camera_info is None:
                reason = 'WAIT_ZED_CAMERA_INFO'
            now = time.monotonic()
            if reason:
                stable_since = None
            else:
                if stable_since is None:
                    stable_since = now
                if now - stable_since < stable_seconds:
                    reason = 'WAIT_STABLE_READINESS'
            if reason != printed or now - last_report >= 10.0:
                print('ENROLLMENT_READY_CHECK: ' + str(reason or 'READY'), flush=True)
                if reason:
                    print(
                        'ENROLLMENT_HOLD: ' + json.dumps(self.snapshot(reason), allow_nan=False),
                        flush=True,
                    )
                printed = reason
                last_report = now
            if not reason:
                return
            time.sleep(0.1)
        raise RuntimeError('Enrollment readiness timeout: ' + str(printed))

    def acquire(self, timeout=40.0):
        deadline = time.monotonic() + timeout
        settled = None
        key = None
        last = None
        while time.monotonic() < deadline:
            self.check()
            try:
                obs = self.observation()
                if obs['target_id'] != key:
                    key = obs['target_id']
                    settled = time.monotonic()
                if time.monotonic() - settled >= 0.7:
                    with self.mu:
                        self.continuity.lock(key, time.monotonic())
                    print('PARTICIPANT_LOCKED: ' + str(key), flush=True)
                    return
            except ValueError as exc:
                settled = None
                key = None
                if str(exc) != last:
                    print('POSITION: ' + str(exc), flush=True)
                    last = str(exc)
            time.sleep(0.1)
        raise CaptureInterrupted('No single centered participant acquired: ' + str(last))

    def capture_burst(self, label, body_only_wait=4.0):
        deadline = time.monotonic() + 25.0
        began = time.monotonic()
        samples = []
        images = set()
        last_stamp = 0
        last_point = None
        while time.monotonic() < deadline:
            self.check()
            try:
                obs = self.observation()
            except ValueError as exc:
                print('CAPTURE_WAIT: ' + str(exc), flush=True)
                samples = []
                images.clear()
                time.sleep(0.3)
                continue
            point = np.asarray(obs['optical'])
            if last_point is not None and float(np.linalg.norm(point - last_point)) > 0.12:
                samples = []
                images.clear()
                began = time.monotonic()
            last_point = point
            if obs['stamp_ns'] <= last_stamp:
                time.sleep(0.05)
                continue
            last_stamp = obs['stamp_ns']
            request_id = uuid.uuid4().hex
            req = dict(
                protocol='CAPTURE_V2',
                purpose='SUPERVISOR_' + label.upper(),
                request_id=request_id,
                target_id=obs['target_id'],
                stamp_ns=obs['stamp_ns'],
                boxes=obs['boxes'],
                box_scale=obs['box_scale'],
                submitted=time.monotonic(),
                appearance_epoch='standalone_enrollment',
            )
            self.requests.publish(String(data=json.dumps(req)))
            until = time.monotonic() + 5.0
            result = None
            while time.monotonic() < until:
                self.check()
                with self.mu:
                    result = self.replies.pop(request_id, None)
                if result is not None:
                    break
                time.sleep(0.05)
            if result is None or not result.get('ok'):
                print(
                    'CAPTURE_RETRY: ' + str((result or {}).get('reason', 'embedding timeout')),
                    flush=True,
                )
                time.sleep(0.3)
                continue
            if (
                result.get('target_id') != req['target_id']
                or result.get('stamp_ns') != req['stamp_ns']
                or result.get('model_key') != self.model_key
            ):
                raise CaptureInterrupted('EMBEDDING_RESPONSE_ASSOCIATION_MISMATCH')
            image_stamp = result.get('image_stamp_ns')
            if type(image_stamp) is not int or abs(image_stamp - req['stamp_ns']) > 60000000:
                raise CaptureInterrupted('RGB_OBJECT_STAMP_MISMATCH')
            if image_stamp in images:
                continue
            images.add(image_stamp)
            samples.append(result)
            face_stamps = {
                s['face_stamp_s']
                for s in samples
                if s.get('face') is not None and s.get('face_stamp_s') is not None
            }
            if (
                len(samples) >= 3
                and (max(images) - min(images)) * 1e-9 >= 0.4
                and (len(face_stamps) >= 3 or time.monotonic() - began >= body_only_wait)
            ):
                return samples
            if len(samples) >= 10:
                return samples
            time.sleep(0.25)
        raise CaptureInterrupted(
            'CAPTURE_TIMEOUT: check position, lighting and object/image stamps'
        )


class Camera:
    def __init__(self, model_key):
        rclpy.init()
        self.node = CaptureNode(model_key)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()

    def spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass
        except Exception as exc:
            self.node.failure = str(exc)

    def close(self):
        probe = getattr(self.node, 'scale_probe', None)
        if probe is not None:
            probe.close()
        self.executor.shutdown(timeout_sec=2.0)
        self.thread.join(timeout=2.0)
        self.node.destroy_node()
        rclpy.try_shutdown()
