#!/usr/bin/env python3
"""Camera-only palm/wave test using the gesture detection pipeline.

Run on Jetson with /usr/bin/python3. The script sources the existing ROS and
CUDA environments itself. It never launches navigation, the Go1 driver, a
recognition worker, ASR, TTS or an LLM. Only its own camera/hand-worker children
are stopped on exit. It does not edit the installed visitor or navigation code.
This tool shares the robot detector and uses native RGB in a run-local camera config, overlapping hand-search crops,
and wrist-based confirmation. Use --rgb-mode existing to compare camera load.
"""
import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

REVISION = 'CAMERA_GESTURE_OBSERVATION'
RGB = '/zed/zed_node/rgb/color/rect/image'
INFO = '/zed/zed_node/rgb/color/rect/camera_info'
OBJECTS = '/zed/zed_node/obj_det/objects'
PARAMETERS = '/zed/zed_node/get_parameters'
ZED_PARAMETERS = (
    'object_detection.od_enabled',
    'object_detection.enable_tracking',
    'object_detection.prediction_timeout',
    'general.pub_resolution',
    'general.pub_downscale_factor',
)


def stamp_ns(msg):
    return int(msg.header.stamp.sec) * 1000000000 + int(msg.header.stamp.nanosec)


def emit(event, **data):
    print(event + ' ' + json.dumps(data, allow_nan=False), flush=True)


def parameter_scale(values):
    if len(values) not in (4, 5):
        raise ValueError('Incomplete ZED parameter response')
    enabled, tracking, prediction, resolution = values[:4]
    if enabled.type != 1 or not enabled.bool_value or tracking.type != 1 or not tracking.bool_value:
        raise ValueError(
            'ZED person detection and tracking must be enabled in the existing camera config'
        )
    if (
        prediction.type != 3
        or not math.isfinite(prediction.double_value)
        or abs(prediction.double_value) > 1e-9
    ):
        raise ValueError('ZED prediction_timeout must be 0.0 for observed gesture ownership')
    if resolution.type != 4:
        raise ValueError('Missing ZED pub_resolution')
    mode = resolution.string_value.upper()
    if mode == 'NATIVE':
        return 1.0
    if mode == 'CUSTOM' and len(values) == 5:
        downscale = values[4]
        if downscale.type == 3 and 1.0 <= downscale.double_value <= 4.0:
            return 1.0 / downscale.double_value
    raise ValueError('Unsupported ZED publish resolution/downscale setting')


class ZedParameterProbe:
    """Readiness is separate from service discovery; never guess box scaling.

    Humble can return an empty list for the whole GetParameters request when
    even one name is undeclared. Query names individually so a persistent
    incompatibility identifies the exact missing setting. Retry reads only;
    the caller's overall startup deadline remains in force.
    """

    def __init__(self, client, request_type):
        self.client = client
        self.request_type = request_type
        self.pending = {}
        self.started = 0.0
        self.next_at = 0.0
        self.attempt = 0
        self.scale = None
        self.status = dict(state='WAITING_CAMERA_FRAMES', attempt=0)

    def poll(self, now, frames_ready):
        if self.scale is not None:
            return self.scale
        if self.pending:
            if not all(f.done() for f in self.pending.values()) and now - self.started < 5.0:
                return None
            found = {}
            unavailable = {}
            for name, future in self.pending.items():
                if not future.done():
                    self.client.remove_pending_request(future)
                    future.cancel()
                    unavailable[name] = 'RESPONSE_TIMEOUT'
                    continue
                try:
                    response = future.result()
                    values = list(response.values)
                    if len(values) != 1:
                        unavailable[name] = 'RESPONSE_COUNT_' + str(len(values))
                    elif values[0].type == 0:
                        unavailable[name] = 'NOT_SET'
                    else:
                        found[name] = values[0]
                except Exception as exc:
                    unavailable[name] = type(exc).__name__ + ': ' + str(exc)
            self.pending = {}
            self.next_at = now + 1.0
            required = list(ZED_PARAMETERS[:4])
            resolution = found.get(ZED_PARAMETERS[3])
            if (
                resolution is not None
                and resolution.type == 4
                and resolution.string_value.upper() == 'CUSTOM'
            ):
                required.append(ZED_PARAMETERS[4])
            missing = [name for name in required if name not in found]
            if not missing:
                try:
                    self.scale = parameter_scale([found[name] for name in required])
                except ValueError as exc:
                    raise RuntimeError('ZED parameter validation failed: ' + str(exc)) from exc
                self.status = dict(state='VERIFIED', attempt=self.attempt, scale=self.scale)
                return self.scale
            self.status = dict(
                state='WAITING_ZED_PARAMETERS',
                attempt=self.attempt,
                missing={name: unavailable.get(name, 'NO_VALUE') for name in missing},
            )
        if not frames_ready:
            self.status = dict(self.status, state='WAITING_CAMERA_FRAMES')
            return None
        if now < self.next_at:
            return None
        if not self.client.service_is_ready():
            self.status = dict(self.status, state='WAITING_ZED_PARAMETER_SERVICE')
            return None
        self.attempt += 1
        self.started = now
        for name in ZED_PARAMETERS:
            request = self.request_type()
            request.names = [name]
            self.pending[name] = self.client.call_async(request)
        self.status = dict(self.status, state='READING_ZED_PARAMETERS', attempt=self.attempt)
        return None

    def close(self):
        for future in self.pending.values():
            self.client.remove_pending_request(future)
            if not future.done():
                future.cancel()
        self.pending = {}


class Captures:
    """Match fresh 2-D ZED person boxes to RGB; no odometry or world origin."""

    def __init__(self, box_of, track_id):
        self.box_of = box_of
        self.track_id = track_id
        self.images = deque(maxlen=10)
        self.objects = deque(maxlen=10)
        self.info = None
        self.scale = None
        self.used = 0
        self.reason = 'WAITING_ZED_RGB'
        self.rgb_count = 0
        self.object_count = 0
        self.people = 0
        self.rejected = {}

    def image(self, msg):
        self.images.append(msg)
        self.rgb_count += 1

    def detection(self, msg):
        self.objects.append(msg)
        self.object_count += 1

    def camera_info(self, msg):
        self.info = msg

    def frames_ready(self, now_ns):
        if not self.images or self.info is None:
            return False
        frame = self.images[-1]
        return (
            -0.02 <= (now_ns - stamp_ns(frame)) * 1e-9 <= 0.4
            and (frame.width, frame.height) == (self.info.width, self.info.height)
            and frame.header.frame_id == self.info.header.frame_id
        )

    def visible_ids(self, now_ns):
        if not self.objects or not 0 <= (now_ns - stamp_ns(self.objects[-1])) * 1e-9 <= 0.4:
            return set()
        ids = set()
        for obj in self.objects[-1].objects:
            try:
                words = (str(obj.label) + ' ' + str(getattr(obj, 'sublabel', ''))).lower().split()
                key = self.track_id(obj)
                confidence = float(obj.confidence)
                if (
                    key is not None
                    and any(w in ('person', 'people', 'human') for w in words)
                    and obj.tracking_available
                    and int(obj.tracking_state) == 1
                    and math.isfinite(confidence)
                    and confidence >= 65.0
                ):
                    ids.add(key)
            except (AttributeError, TypeError, ValueError, OverflowError):
                pass
        return ids

    def packet(self, now_ns):
        if not self.images:
            self.reason = 'WAITING_ZED_RGB'
            return None
        if self.info is None:
            self.reason = 'WAITING_ZED_CAMERA_INFO'
            return None
        if self.scale is None:
            self.reason = 'WAITING_ZED_PARAMETERS'
            return None
        if not self.objects:
            self.reason = 'WAITING_ZED_OBJECTS'
            return None
        fresh = sorted(
            (m for m in self.objects if -0.02 <= (now_ns - stamp_ns(m)) * 1e-9 <= 0.4),
            key=stamp_ns,
            reverse=True,
        )
        if not fresh:
            self.reason = 'STALE_ZED_OBJECTS'
            return None
        candidates = [m for m in fresh if stamp_ns(m) > self.used]
        if not candidates:
            return None
        for detections in candidates:
            ns = stamp_ns(detections)
            images = [m for m in self.images if -0.02 <= (now_ns - stamp_ns(m)) * 1e-9 <= 0.4]
            if not images:
                continue
            image = min(images, key=lambda m: abs(stamp_ns(m) - ns))
            if abs(stamp_ns(image) - ns) <= 60000000:
                break
        else:
            self.reason = 'WAITING_RGB_OBJECT_SYNC'
            return None
        if (image.width, image.height) != (
            self.info.width,
            self.info.height,
        ) or image.header.frame_id != self.info.header.frame_id:
            self.reason = 'RGB_CAMERA_INFO_MISMATCH'
            return None
        people = []
        rejected = {}
        ids = set()
        for obj in detections.objects:
            words = (
                (str(getattr(obj, 'label', '')) + ' ' + str(getattr(obj, 'sublabel', '')))
                .lower()
                .split()
            )
            if not any(w in ('person', 'people', 'human') for w in words):
                continue
            reason = None
            try:
                key = self.track_id(obj)
                confidence = float(obj.confidence)
                if key is None:
                    reason = 'INVALID_TRACK'
                elif not obj.tracking_available or int(obj.tracking_state) != 1:
                    reason = 'NOT_OBSERVED'
                elif not math.isfinite(confidence) or confidence < 65.0:
                    reason = 'LOW_CONFIDENCE'
                else:
                    box = self.box_of(obj)
                    if box is None:
                        reason = 'INVALID_BOX'
                    else:
                        box = [float(v) * self.scale for v in box]
                        if (
                            not all(math.isfinite(v) for v in box)
                            or box[2] <= box[0]
                            or box[3] <= box[1]
                        ):
                            reason = 'INVALID_BOX'
                        elif (
                            box[2] <= 0
                            or box[3] <= 0
                            or box[0] >= image.width
                            or box[1] >= image.height
                        ):
                            reason = 'BOX_OUTSIDE_RGB'
                        elif key in ids:
                            self.reason = 'DUPLICATE_TRACK_ID'
                            self.used = ns
                            return None
                        else:
                            ids.add(key)
                            people.append(dict(id=key, box=box, front_region=True))
            except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
                reason = 'INVALID_OBJECT'
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
        self.used = ns
        self.people = len(people)
        self.rejected = rejected
        self.reason = 'READY' if people else 'WAITING_PERSON_IN_CAMERA'
        return dict(image_msg=image, people=people, stamp_ns=ns)


def fresh_events(result, now_ns, visible):
    """Observe image-plane events only; never treat them as movement admission."""
    if not 0 <= (now_ns - result['stamp_ns']) * 1e-9 <= 0.8:
        return []
    return [
        e
        for e in result.get('events', [])
        if e.get('confirmed') is True and e.get('track') in visible
    ]


def hand_command(root, audio_root):
    return [
        'bash',
        '-c',
        'set -e; export GO1_DEMO_ROOT="$1"; cd -- "$1"; source "$1/scripts/50_demo_env.sh"; '
        'export OMP_NUM_THREADS=2; cd -- "$2"; exec python3 "$3" --hand-worker --root "$2"',
        'camera-hand-worker',
        str(audio_root),
        str(root),
        str(Path(__file__).resolve()),
    ]


def camera_command(config):
    return [
        'ros2',
        'launch',
        'zed_wrapper',
        'zed_camera.launch.py',
        'camera_model:=zedx',
        'camera_name:=zed',
        'publish_tf:=false',
        'publish_map_tf:=false',
        'publish_imu_tf:=false',
        'ros_params_override_path:=' + str(config),
    ]


def camera_test_config(source, run, rgb_mode):
    if rgb_mode == 'existing':
        return source
    import yaml

    config = yaml.safe_load(source.read_text())
    general = config['/**']['ros__parameters'].setdefault('general', {})
    general['pub_resolution'] = 'NATIVE'
    general['pub_downscale_factor'] = 1.0
    target = run / 'zed_camera_test.yaml'
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    return target


def RangeGestureDetector(require_cuda=True):
    from visitor_assistant_demo.gesture_range import RangeGestureDetector as Detector

    return Detector(require_cuda=require_cuda)


def stop_owned(process):
    if process is None:
        return
    # Signal only the process group we created, including a camera component
    # whose ros2 launch leader might have exited first.
    for sig, seconds in ((signal.SIGINT, 12), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            continue
        # A live launch leader normally reaps its children on SIGINT. If it
        # has already exited, verify that no descendant remains in its group.
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return


def tail(path, lines=25):
    try:
        with Path(path).open(errors='replace') as stream:
            return ''.join(deque(stream, maxlen=lines))
    except OSError:
        return '(no log available)'


def preflight(root, audio_root):
    required = [
        root / 'tools/env.sh',
        root / 'visitor_assistant_demo/gesture_model.py',
        root / 'visitor_assistant_demo/resident_client.py',
        audio_root / 'scripts/50_demo_env.sh',
    ]
    for path in required:
        if not path.is_file():
            raise RuntimeError('Required installed file missing: ' + str(path))
    status = subprocess.run(
        ['systemctl', 'show', 'go1-people.service', '--property=ActiveState', '--value'],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if status.stdout.strip() in ('active', 'activating', 'deactivating', 'reloading'):
        raise RuntimeError(
            'The existing navigation service is still running. Stop it first with: sudo /usr/bin/python3 '
            + str(root / 'go1_nav_service.py')
            + ' stop'
        )


def run_hand_worker(root):
    sys.path.insert(0, str(root))
    detector = None
    for line in sys.stdin:
        request = {}
        try:
            decoded = json.loads(line)
            if not isinstance(decoded, dict):
                raise ValueError('Camera-only request must be a JSON object')
            request = decoded
            op = request['op']
            if op == 'warm_gesture':
                if detector is None:
                    detector = RangeGestureDetector(require_cuda=True)
                data = dict(ready=True, providers=detector.providers)
            elif op == 'gesture':
                if detector is None:
                    raise RuntimeError('Hand detector is not warm')
                data = detector.request(request)
            else:
                raise ValueError('Unsupported camera-only operation: ' + str(op))
            result = dict(ok=True, request_id=request.get('request_id'), data=data)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            result = dict(ok=False, request_id=request.get('request_id'), error=str(exc))
        print(json.dumps(result, allow_nan=False), flush=True)


def infer(client, packet, epoch, blocked_track):
    import cv2
    from embedding_geometry import image_array

    image = image_array(packet['image_msg'])
    scale = min(1.0, 2048 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    people = [dict(p, box=[v * scale for v in p['box']]) for p in packet['people']]
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError('Could not encode the camera image')
    return client.call(
        'gesture',
        timeout=15,
        jpeg=base64.b64encode(jpeg).decode(),
        people=people,
        stamp_ns=packet['stamp_ns'],
        epoch=epoch,
        blocked_track=blocked_track,
    )


def run_node(args):
    root = args.root.resolve()
    audio_root = args.audio_root.resolve()
    preflight(root, audio_root)
    sys.path[:0] = [str(root), str(root / 'src/go1_navigation/scripts')]
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rcl_interfaces.srv import GetParameters
    from sensor_msgs.msg import Image, CameraInfo
    from zed_msgs.msg import ObjectsStamped
    from ament_index_python.packages import get_package_share_directory
    from embedding_geometry import box_of
    from follower_core import track_id
    from visitor_assistant_demo.resident_client import ResidentClient

    run = (
        root
        / 'runs'
        / ('stationary_gesture_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    )
    run.mkdir(parents=True)
    (root / 'runtime').mkdir(exist_ok=True)
    emit(
        'CAMERA_ONLY_TEST',
        revision=REVISION,
        run=str(run),
        robot_connection_required=False,
        navigation_started=False,
        identity_embeddings=False,
        hand_scope='CAMERA_IMAGE_ONLY',
    )
    node = None
    camera = None
    client = None
    pool = None
    stop = [False]
    camera_log = None
    began = time.monotonic()
    ready_once = False
    last_report = 0.0
    last_counts = (0, 0)
    report_time = began
    captured = Captures(box_of, track_id)
    future = None
    job = None
    parameter_probe = None
    epoch = 0
    blocked = None
    next_infer = 0.0
    last_inference = None
    last_hands = 0
    last_age = None
    hand_diagnostics = {}
    alive = lambda: not stop[0] and (args.duration <= 0 or time.monotonic() - began < args.duration)
    with contextlib.ExitStack() as stack:
        for name in ('visitor_robot_launch.lock', 'visitor_foundation_llm.lock'):
            lock = stack.enter_context((root / 'runtime' / name).open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Close the other visitor/audio console before this test')
        try:
            rclpy.init()
            node = Node('visitor_camera_only_test')
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, lambda *_: stop.__setitem__(0, True))
            node.create_subscription(Image, RGB, captured.image, qos_profile_sensor_data)
            node.create_subscription(
                CameraInfo, INFO, captured.camera_info, qos_profile_sensor_data
            )
            node.create_subscription(
                ObjectsStamped, OBJECTS, captured.detection, qos_profile_sensor_data
            )
            params = node.create_client(GetParameters, PARAMETERS)
            parameter_probe = ZedParameterProbe(params, GetParameters.Request)
            # Let discovery settle; reuse a camera that is already publishing.
            discovery_end = time.monotonic() + 1.5
            while alive() and time.monotonic() < discovery_end:
                rclpy.spin_once(node, timeout_sec=0.05)
            if not alive():
                return
            if any(name == 'go1_driver' for name, _ in node.get_node_names_and_namespaces()):
                raise RuntimeError(
                    'A Go1 driver is active. Close its console/service before the camera-only test.'
                )
            if node.count_publishers(RGB) > 0:
                emit('REUSING_ZED_CAMERA', owned=False)
            elif params.service_is_ready():
                raise RuntimeError(
                    'An existing ZED node has no RGB publisher. Close its owner before this test; no second camera launch was started.'
                )
            else:
                config = (
                    Path(get_package_share_directory('go1_navigation'))
                    / 'config/zed_navigation.yaml'
                )
                if not config.is_file():
                    raise RuntimeError('Existing ZED configuration missing: ' + str(config))
                config = camera_test_config(config, run, args.rgb_mode)
                camera_log = (run / 'camera.log').open('a', buffering=1)
                camera = subprocess.Popen(
                    camera_command(config),
                    stdout=camera_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                emit(
                    'STARTING_ZED_CAMERA_ONLY', log=str(run / 'camera.log'), rgb_mode=args.rgb_mode
                )
            client = ResidentClient(run / 'hand_worker.log', command=hand_command(root, audio_root))
            pool = ThreadPoolExecutor(max_workers=1)
            future = pool.submit(client.call, 'warm_gesture', timeout=90)
            job = 'warm'
            emit('WARMING_HAND_MODELS', identity_models=False, speech_models=False)
            while alive() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.02)
                now = time.monotonic()
                ros_ns = node.get_clock().now().nanoseconds
                if camera is not None and camera.poll() is not None:
                    raise RuntimeError(
                        'ZED launch exited with code '
                        + str(camera.returncode)
                        + '\n'
                        + tail(run / 'camera.log')
                    )
                if captured.scale is None:
                    captured.scale = parameter_probe.poll(now, captured.frames_ready(ros_ns))
                    if captured.scale is not None:
                        emit('ZED_BOX_SCALE', scale=captured.scale)
                if future is not None and future.done():
                    result = future.result()
                    future = None
                    if job == 'warm':
                        emit('HAND_MODELS_READY', **result)
                    else:
                        last_inference = result.get('inference_s')
                        last_hands = result.get('hands', 0)
                        hand_diagnostics = result.get('hand_diagnostics', {})
                        last_age = round((ros_ns - result['stamp_ns']) * 1e-9, 3)
                        events = fresh_events(result, ros_ns, captured.visible_ids(ros_ns))
                        if events:
                            chosen = min(
                                events, key=lambda e: (e['first_capture_s'], str(e['track']))
                            )
                            emit(
                                'OBSERVED_GESTURE',
                                **chosen,
                                frame_age_s=last_age,
                                inference_s=last_inference,
                                scope='CAMERA_IMAGE_ONLY',
                                movement_requested=False,
                            )
                            blocked = chosen['track']
                            epoch += 1
                    job = None
                if future is None and now >= next_infer:
                    packet = captured.packet(ros_ns)
                    if packet is not None:
                        if not ready_once:
                            ready_once = True
                            emit(
                                'CAMERA_GESTURE_READY',
                                instruction='Raise an open palm or wave. Lower your hand between trials. Ctrl+C stops.',
                            )
                        next_infer = now + 0.15
                        future = pool.submit(infer, client, packet, epoch, blocked)
                        job = 'gesture'
                if now - last_report >= 2.0:
                    elapsed = max(0.001, now - report_time)
                    rgb_hz = (captured.rgb_count - last_counts[0]) / elapsed
                    objects_hz = (captured.object_count - last_counts[1]) / elapsed
                    rgb_age = (
                        None
                        if not captured.images
                        else round((ros_ns - stamp_ns(captured.images[-1])) * 1e-9, 3)
                    )
                    obj_age = (
                        None
                        if not captured.objects
                        else round((ros_ns - stamp_ns(captured.objects[-1])) * 1e-9, 3)
                    )
                    emit(
                        'VISION_STATUS',
                        state='WARMING_HAND_MODELS' if job == 'warm' else captured.reason,
                        rgb_hz=round(rgb_hz, 1),
                        objects_hz=round(objects_hz, 1),
                        rgb_age_s=rgb_age,
                        objects_age_s=obj_age,
                        people=captured.people,
                        rejected=captured.rejected,
                        hands=last_hands,
                        inference_s=last_inference,
                        result_age_s=last_age,
                        zed_parameters=parameter_probe.status,
                        hand_diagnostics=hand_diagnostics,
                    )
                    last_report = report_time = now
                    last_counts = (captured.rgb_count, captured.object_count)
                    if any(
                        name == 'go1_driver' for name, _ in node.get_node_names_and_namespaces()
                    ):
                        raise RuntimeError(
                            'A Go1 driver appeared during the camera-only test. Closing this test.'
                        )
                if not ready_once and now - began > args.startup_timeout:
                    raise RuntimeError(
                        'Camera-only startup timed out: '
                        + captured.reason
                        + '; parameters='
                        + json.dumps(parameter_probe.status)
                        + '; see '
                        + str(run / 'camera.log')
                        + '\n'
                        + tail(run / 'camera.log')
                    )
        except KeyboardInterrupt:
            pass
        finally:
            # Closing the client unblocks pending inference; no robot services
            # are called and no motion or heartbeat publisher exists here.
            if client is not None:
                client.close()
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            if parameter_probe is not None:
                parameter_probe.close()
            stop_owned(camera)
            if camera_log is not None:
                camera_log.close()
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()
            emit('CAMERA_TEST_STOPPED', run=str(run))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/mnt/nvme/projects/go1_ros_people_v1'))
    p.add_argument('--audio-root', type=Path, default=Path('/mnt/nvme/projects/go1_simple_demo'))
    p.add_argument('--startup-timeout', type=float, default=120.0)
    p.add_argument(
        '--rgb-mode',
        choices=('native', 'existing'),
        default='native',
        help='Native RGB in this test only (default), or keep the installed camera resolution',
    )
    p.add_argument(
        '--duration',
        type=float,
        default=0.0,
        help='Optional test duration in seconds; zero waits for Ctrl+C',
    )
    p.add_argument('--node', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--hand-worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    if not math.isfinite(args.startup_timeout) or not 10 <= args.startup_timeout <= 300:
        p.error('startup-timeout must be 10 to 300 seconds')
    if not math.isfinite(args.duration) or args.duration < 0:
        p.error('duration must be zero or positive')
    if args.hand_worker:
        run_hand_worker(args.root.resolve())
        return
    if args.node:
        run_node(args)
        return
    preflight(args.root.resolve(), args.audio_root.resolve())
    command = [
        'bash',
        '-c',
        'set -e; source "$1/tools/env.sh"; exec /usr/bin/python3 "$2" --node "${@:3}"',
        'stationary-camera',
        str(args.root.resolve()),
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    os.execvp(command[0], command)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('CAMERA_TEST_ERROR: ' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
