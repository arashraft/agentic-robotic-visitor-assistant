#!/usr/bin/python3
"""Adapt native ZED camera odometry to the Go1 footprint and fixed start frame.

No camera driver, visual odometry, point-cloud repacking, or ray tracer lives
here. ZED estimates raw_odom->camera; the mount is camera->body. We freeze the
initial SDK floor/gravity alignment in odom and expose the SDK map correction
above it. The adapter publishes accepted camera and footprint TF together.
The same accepted full camera pose is published for exact capture matching.
Native publish_tf/publish_map_tf are OFF so each dynamic edge has one owner.
"""
import json
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import TransformStamped, PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import String
from std_srvs.srv import Trigger
from zed_msgs.msg import PosTrackStatus
from tf2_ros import Buffer, TransformListener, TransformBroadcaster, StaticTransformBroadcaster
from nav_common import NS, config, stamp_s, publish_json, Journal
from nav_geometry import matrix, quaternion
from native_core import (
    WORLD,
    MAP,
    RAW,
    START,
    BODY,
    FOOT,
    planar,
    navigation_footprint,
    planar_twist,
    boundary_grid,
    advance_ok,
)
from mask_model import make_mask
from native_core import OdomValidator, PlanarRecovery
from zed_startup import StartupRecovery, stationary_driver


def tf_message(parent, child, value, stamp):
    result = TransformStamped()
    result.header.frame_id, result.child_frame_id, result.header.stamp = parent, child, stamp
    (
        result.transform.translation.x,
        result.transform.translation.y,
        result.transform.translation.z,
    ) = map(float, value[:3, 3])
    q = quaternion(value)
    (
        result.transform.rotation.x,
        result.transform.rotation.y,
        result.transform.rotation.z,
        result.transform.rotation.w,
    ) = map(float, q)
    return result


class Adapter(Node):
    def __init__(self):
        super().__init__('zed_adapter')
        self.cfg, self.log = config(), Journal('zed_adapter')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster, self.static = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        durable = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub = self.create_publisher(Odometry, NS + 'odom', latest)
        # Small capture/pose handoff independent of dynamic TF delivery. Only
        # accepted SDK samples are published; consumers match exact stamps.
        self.camera_pose_pub = self.create_publisher(
            Odometry,
            NS + 'accepted_camera_pose',
            QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.status_pub = self.create_publisher(String, NS + 'perception_status', 1)
        self.map_pub = self.create_publisher(OccupancyGrid, NS + 'boundary_map', durable)
        self.create_subscription(Odometry, self.cfg['zed_odom'], self.receive, latest)
        self.create_subscription(PoseStamped, '/zed/zed_node/pose', self.map_pose, latest)
        self.create_subscription(PosTrackStatus, '/zed/zed_node/pose/status', self.tracking, latest)
        self.roi_sub = self.create_subscription(Image, self.cfg['zed_roi_mask'], self.roi, latest)
        # Pinned ZED wrapper 33dfefa: processRtRoi() counts only image_transport
        # subscribers, although raw images use a separate TypeAdapter publisher.
        # Briefly subscribe to compressed to trigger retrieval of the RAW mask.
        # Compressed bytes never authorize startup (JPEG can alter mask edges).
        self.roi_wakeup_topic = self.cfg['zed_roi_mask'].rstrip('/') + '/compressed'
        self.roi_wakeup_sub = self.create_subscription(
            CompressedImage, self.roi_wakeup_topic, self.roi_wakeup, latest
        )
        self.roi_raw_count = self.roi_wakeup_count = 0
        self.create_subscription(String, NS + 'map_guard_status', self.guard, 1)
        self.create_subscription(String, NS + 'driver_status', self.driver, 1)
        self.create_service(Trigger, NS + 'confirm_start_clear', self.clear_start)
        self.odom_validator = OdomValidator()
        self.planar_recovery = PlanarRecovery()
        self.odom_correction = np.eye(4)
        self.pending = None
        self.map_samples = {}
        self.raw_samples = {}
        self.last_map_key = -1
        self.world_raw = None
        self.tracking_time = -1e9
        self.odometry_status = None
        self.spatial_status = None
        self.start = self.previous = self.stable_pose = None
        self.previous_stamp = None
        self.stable_since = None
        self.origin_height = None
        self.sdk_map_body_z = None
        self.sdk_map_camera_z = None
        self.tracking_fusion_status = None
        self.floor_wait_since = None
        self.floor_wait_recorded = False
        self.map_pose_count = self.odom_count = self.tracking_count = 0
        self.stable_height = None
        self.last_odom = -1e9
        self.roi_ok = self.start_clear = False
        self.fatal = None
        self.reason = 'WAITING_ZED'
        self.guard_status, self.guard_time = {}, -1e9
        self.driver_status, self.driver_time = {}, -1e9
        self.last_reason, self.last_report = None, -1e9
        self.sdk_map_stamp = None
        self.startup_barrier = -1e9
        self.raw_stamp = -1e9
        self.camera_status, self.camera_status_time = {}, -1e9
        self.camera_status_count = self.driver_count = 0
        self.last_startup_wait_log = -1e9
        self.reset_future = self.restart_future = None
        managed = bool(self.declare_parameter('managed_camera_startup', False).value)
        self.startup = StartupRecovery() if managed else None
        if managed:
            self.reset_client = self.create_client(Trigger, '/zed/zed_node/reset_pos_tracking')
            self.restart_client = self.create_client(Trigger, NS + 'restart_startup_camera')
            self.create_subscription(String, NS + 'camera_startup_status', self.camera_status_cb, 1)
        self.create_timer(0.01, self.tick)
        self.create_timer(0.10, self.report)

    def receive(self, msg):
        self.odom_count += 1
        if stamp_s(msg.header.stamp) <= getattr(self, 'startup_barrier', -1e9):
            return
        self.raw_stamp = stamp_s(msg.header.stamp)
        self.pending = msg  # latest sample only; never wait inside this callback

    def map_pose(self, msg):
        self.map_pose_count += 1
        if stamp_s(msg.header.stamp) <= getattr(self, 'startup_barrier', -1e9):
            return
        if msg.header.frame_id != MAP:
            self.fatal = 'UNEXPECTED_ZED_MAP_FRAME_' + msg.header.frame_id
            return
        key = int(msg.header.stamp.sec) * 1000000000 + msg.header.stamp.nanosec
        self.map_samples[key] = msg
        while len(self.map_samples) > 90:
            del self.map_samples[next(iter(self.map_samples))]
        self.publish_map_correction(key)

    def publish_map_correction(self, key):
        # DDS may deliver /pose before or after /odom. Pair captures in either
        # order, without making continuous local odometry wait for SLAM.
        if self.world_raw is None or key <= self.last_map_key or self.fatal:
            return
        mapped = self.map_samples.get(key)
        accepted_camera = self.raw_samples.get(key)
        if mapped is None or accepted_camera is None:
            return
        try:
            map_camera = matrix(mapped.pose.position, mapped.pose.orientation)
            map_world = map_camera @ np.linalg.inv(accepted_camera)
            self.broadcaster.sendTransform(tf_message(MAP, WORLD, map_world, mapped.header.stamp))
            self.last_map_key = key
        except ValueError as exc:
            self.fatal = 'INVALID_MAP_POSE: ' + str(exc)
            self.log.write('FRAME_FAULT', reason=self.fatal)

    def tracking(self, msg):
        self.tracking_count += 1
        self.tracking_time = time.monotonic()
        self.odometry_status = int(msg.odometry_status)
        self.spatial_status = int(msg.spatial_memory_status)
        fusion = getattr(msg, 'tracking_fusion_status', None)
        self.tracking_fusion_status = int(fusion) if fusion is not None else None

    def guard(self, msg):
        try:
            self.guard_status = json.loads(msg.data)
            self.guard_time = time.monotonic()
        except ValueError:
            pass

    def driver(self, msg):
        try:
            self.driver_status = json.loads(msg.data)
            self.driver_time = time.monotonic()
            self.driver_count = getattr(self, 'driver_count', 0) + 1
        except ValueError:
            pass

    def roi(self, msg):
        self.roi_raw_count += 1
        if stamp_s(msg.header.stamp) <= getattr(self, 'startup_barrier', -1e9):
            return
        if self.roi_ok:
            return
        try:
            if (
                msg.encoding not in ('mono8', '8UC1')
                or msg.width <= 0
                or msg.height <= 0
                or msg.step < msg.width
                or memoryview(msg.data).nbytes < msg.height * msg.step
            ):
                raise ValueError('SDK_ROI_LAYOUT_INVALID')
            actual = np.ndarray(
                (msg.height, msg.width), np.uint8, buffer=msg.data, strides=(msg.step, 1)
            )
            excluded = make_mask(msg.width, msg.height) != 0
            if np.any(actual[excluded] != 0) or np.mean(actual != 0) < 0.4:
                raise ValueError('SDK_ROI_DOES_NOT_COVER_HEAD')
            import cv2

            cv2.imwrite(str(self.log.directory / 'zed_applied_roi.png'), actual)
            self.roi_ok = True
            self.log.write('SDK_ROI_VERIFIED', width=msg.width, height=msg.height)
            self.get_logger().info(
                'SDK_ROI_VERIFIED: raw SDK mask covers the robot head; disconnecting startup image subscriptions.'
            )
        except Exception as exc:
            self.fatal = str(exc)

    def roi_wakeup(self, msg):
        # Receipt is diagnostic only. The uncompressed SDK mask must pass roi().
        self.roi_wakeup_count += 1

    def lookup(self, target, source, stamp):
        tf = self.buffer.lookup_transform(target, source, Time.from_msg(stamp))
        return matrix(tf.transform.translation, tf.transform.rotation)

    def camera_status_cb(self, msg):
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                self.camera_status, self.camera_status_time = data, time.monotonic()
                self.camera_status_count = getattr(self, 'camera_status_count', 0) + 1
        except ValueError:
            pass

    def reset_startup_samples(self, recheck_roi):
        if self.start is not None:
            raise RuntimeError('Cannot reset calibrated run')
        self.startup_barrier = self.get_clock().now().nanoseconds * 1e-9
        self.pending = None
        self.raw_stamp = -1e9
        self.map_samples.clear()
        self.raw_samples.clear()
        self.stable_since = self.stable_pose = self.stable_height = None
        self.floor_wait_since = None
        self.floor_wait_recorded = False
        self.sdk_map_body_z = self.sdk_map_camera_z = self.sdk_map_stamp = None
        self.tracking_time = -1e9
        self.odometry_status = None
        self.reason = 'WAITING_NEW_ZED_CAPTURES'
        if recheck_roi:
            self.roi_ok = False
            latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            if self.roi_sub is None:
                self.roi_sub = self.create_subscription(
                    Image, self.cfg['zed_roi_mask'], self.roi, latest
                )
            if self.roi_wakeup_sub is None:
                self.roi_wakeup_sub = self.create_subscription(
                    CompressedImage, self.roi_wakeup_topic, self.roi_wakeup, latest
                )

    def startup_tick(self):
        recovery = getattr(self, 'startup', None)
        if recovery is None:
            return False
        if self.start is not None:
            if not recovery.ready:
                recovery.commit()
            return False
        now = time.monotonic()
        ros = self.get_clock().now().nanoseconds * 1e-9
        camera = self.camera_status
        fresh = now - self.camera_status_time < 0.6
        running = fresh and camera.get('phase') == 'RUNNING'
        if fresh and camera.get('error'):
            recovery.fail(str(camera['error']))
        if recovery.observe_camera(camera.get('generation', 0), running, now):
            # The previous camera process (and any timed-out SDK reset) has
            # exited. No queued sample may establish this generation's origin.
            if self.reset_future is not None:
                if not self.reset_future.done():
                    try:
                        self.reset_client.remove_pending_request(self.reset_future)
                    except (KeyError, ValueError):
                        pass  # already removed by rclpy
                self.reset_future = None
            self.restart_future = None
            self.reset_startup_samples(recheck_roi=True)
            self.log.write('STARTUP_CAMERA_GENERATION', generation=recovery.generation)
        if (
            self.reset_future is not None
            and recovery.stage == 'RESET_PENDING'
            and self.reset_future.done()
        ):
            try:
                success = bool(self.reset_future.result().success)
            except Exception:
                success = False
            self.reset_future = None
            if recovery.reset_done(success, now):
                self.reset_startup_samples(recheck_roi=False)
            self.log.write('STARTUP_TRACKING_RESET_RESULT', success=success)
        if (
            self.restart_future is not None
            and recovery.stage == 'RESTART_PENDING'
            and self.restart_future.done()
        ):
            try:
                result = self.restart_future.result()
                generation = (
                    json.loads(result.message).get('generation') if result.success else None
                )
                recovery.restart_done(bool(result.success), generation)
            except Exception:
                recovery.restart_done(False, None)
            self.restart_future = None
        # A stale supervisor is missing data, never evidence of a healthy
        # camera. The old cause=None here cleared the recovery timer forever.
        cause = 'WAITING_STARTUP_CAMERA_STATUS' if not fresh else None
        if fresh and not running:
            cause = 'WAITING_STARTUP_CAMERA_RUNNING'
        elif running:
            if now - self.tracking_time > 0.35:
                cause = 'WAITING_FRESH_ZED_TRACKING_STATUS'
            elif self.odometry_status != int(PosTrackStatus.OK):
                cause = 'WAITING_ZED_TRACKING_OK'
            elif not -0.02 <= ros - self.raw_stamp <= self.cfg['odom_max_age']:
                cause = 'WAITING_FRESH_ZED_ODOM'
            elif self.reason in (
                'WAITING_ZED_FLOOR_ALIGNMENT',
                'WAITING_MATCHED_ZED_POSE_AND_ODOM',
            ):
                cause = self.reason
        stopped = stationary_driver(self.driver_status, now - self.driver_time)
        # Do not reset a camera through missing status/driver links. Keep the
        # pending cause and elapsed wait; resume existing recovery when both
        # links return. No cached posture is allowed to authorize a reset.
        action = recovery.step(now, stopped and running, cause)
        if action:
            self.log.write(
                'STARTUP_RECOVERY_ACTION',
                action=action,
                **recovery.status(now),
                last_body_z=self.sdk_map_body_z,
                last_body_z_age_s=None if self.sdk_map_stamp is None else ros - self.sdk_map_stamp,
            )
            self.get_logger().warning(
                'STARTUP_RECOVERY ' + action + ' cause=' + str(recovery.cause)
            )
            self.report()  # publish the held state before asking the supervisor
            if action == 'RESET_TRACKING':
                if self.reset_client.service_is_ready():
                    self.reset_future = self.reset_client.call_async(Trigger.Request())
                else:
                    recovery.reset_done(False, now)
        # Wait for the supervisor to ACK observing this held generation, rather
        # than racing a service request against an unrelated DDS topic delivery.
        if (
            recovery.stage == 'RESTART_PENDING'
            and self.restart_future is None
            and fresh
            and camera.get('restart_permitted')
            and camera.get('generation') == recovery.generation
            and stopped
            and self.restart_client.service_is_ready()
        ):
            self.restart_future = self.restart_client.call_async(Trigger.Request())
        if recovery.error:
            self.reason = recovery.error
        elif recovery.blocking:
            self.reason = 'STARTUP_' + recovery.stage
        elif not running:
            self.reason = 'WAITING_STARTUP_CAMERA_STATUS'
        return recovery.blocking or not running

    def startup_inputs(self, now):
        def age(t):
            value = now - t
            return round(value, 3) if 0 <= value < 1e8 else None

        driver_age = now - self.driver_time
        return dict(
            revision='STARTUP_LINK_DIAGNOSTICS_V2',
            camera_status_age_s=age(self.camera_status_time),
            driver_status_age_s=age(self.driver_time),
            tracking_status_age_s=age(self.tracking_time),
            camera_status_messages=getattr(self, 'camera_status_count', 0),
            driver_status_messages=getattr(self, 'driver_count', 0),
            camera_phase=self.camera_status.get('phase'),
            driver_stationary=stationary_driver(self.driver_status, driver_age),
            driver_posture_ready=self.driver_status.get('posture_ready'),
            driver_body_stationary=self.driver_status.get('body_stationary'),
            driver_fault=self.driver_status.get('fault'),
            driver_send_count=self.driver_status.get('send_count'),
            recovery_requires_fresh_camera_and_stationary_driver=True,
        )

    def tick(self):
        if not self.fatal and self.startup_tick():
            return
        if not self.fatal and self.odom_validator.poll(time.monotonic()):
            self.fatal = self.odom_validator.fatal
            self.log.write('FRAME_FAULT', reason=self.fatal, detail=self.odom_validator.last_detail)
            self.report()
        if self.roi_ok and self.roi_sub is not None:
            self.destroy_subscription(self.roi_sub)
            self.roi_sub = None
        if self.roi_ok and self.roi_wakeup_sub is not None:
            self.destroy_subscription(self.roi_wakeup_sub)
            self.roi_wakeup_sub = None
        if self.fatal or self.pending is None:
            return
        if time.monotonic() - self.tracking_time > 0.35 or self.odometry_status != int(
            PosTrackStatus.OK
        ):
            self.reason = 'WAITING_ZED_TRACKING_OK: odometry_status=' + str(self.odometry_status)
            return
        msg = self.pending
        stamp = stamp_s(msg.header.stamp)
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if not -0.02 <= age <= self.cfg['odom_max_age']:
            self.reason = 'WAITING_FRESH_ZED_ODOM'
            return
        try:
            if msg.header.frame_id != RAW:
                raise ValueError('ZED_ODOM_PARENT_EXPECTED_' + RAW + '_GOT_' + msg.header.frame_id)
            if msg.child_frame_id not in (
                'zed_camera_link',
                'zed_left_camera_frame',
                'zed_camera_center',
            ):
                raise ValueError('UNEXPECTED_ZED_ODOM_CHILD_' + msg.child_frame_id)
            child_body = self.lookup(msg.child_frame_id, BODY, msg.header.stamp)
            raw_camera = matrix(msg.pose.pose.position, msg.pose.pose.orientation)
            raw_body = raw_camera @ child_body
            # Canonical camera root. Internal camera/mount transforms are
            # static; this never waits for the wrapper's dynamic odometry TF.
            raw_link = (
                raw_camera
                if msg.child_frame_id == 'zed_camera_link'
                else raw_camera
                @ self.lookup(msg.child_frame_id, 'zed_camera_link', msg.header.stamp)
            )
            key = int(msg.header.stamp.sec) * 1000000000 + msg.header.stamp.nanosec
            mapped = self.map_samples.get(key)
            if self.start is None:
                if (
                    time.monotonic() - self.driver_time > 0.3
                    or not self.driver_status.get('posture_ready')
                    or not self.driver_status.get('body_stationary')
                ):
                    self.stable_since = None
                    self.stable_pose = None
                    self.reason = 'WAITING_SETTLED_DRIVER_POSTURE'
                    return
                if mapped is None:
                    self.reason = 'WAITING_MATCHED_ZED_POSE_AND_ODOM'
                    return
                map_camera = matrix(mapped.pose.position, mapped.pose.orientation)
                mapped_body = map_camera @ child_body
                height = float(mapped_body[2, 3])
                self.sdk_map_body_z = height
                self.sdk_map_camera_z = float(map_camera[2, 3])
                self.sdk_map_stamp = stamp
                if not 0.15 <= height <= 0.65:
                    if self.floor_wait_since is None:
                        self.floor_wait_since = time.monotonic()
                    self.reason = 'WAITING_ZED_FLOOR_ALIGNMENT'
                    self.stable_since = None
                    return
                self.floor_wait_since = None
                now = time.monotonic()
                stable = (
                    self.stable_since is not None
                    and self.stable_pose is not None
                    and self.stable_height is not None
                    and abs(height - self.stable_height) < 0.015
                    and np.linalg.norm(raw_body[:3, 3] - self.stable_pose[:3, 3]) < 0.015
                    and np.linalg.norm(raw_body[:3, :3] - self.stable_pose[:3, :3]) < 0.025
                )
                if not stable:
                    self.stable_pose = raw_body.copy()
                    self.stable_since = now
                    self.stable_height = height
                if now - self.stable_since < 1.5 or not self.roi_ok:
                    self.reason = (
                        'SETTLING_STANDING_POSE' if self.roi_ok else 'WAITING_SDK_ROI_MASK'
                    )
                    return
                self.origin_height = height
                if getattr(self, 'startup', None) is not None:
                    self.startup.commit()
                # One constant alignment: SDK floor at z=0, body x=y=yaw=0.
                map_start = planar(mapped_body, height)
                self.world_raw = np.linalg.inv(map_start) @ map_camera @ np.linalg.inv(raw_camera)
                self.start = np.eye(4)
                self.static.sendTransform(tf_message(WORLD, START, self.start, msg.header.stamp))
                self.publish_boundary()
                record = dict(
                    start_in_odom=self.start.tolist(),
                    body_height_m=height,
                    native_zed_frames=[MAP, RAW, msg.child_frame_id],
                    body_frame=BODY,
                    world_from_raw=self.world_raw.tolist(),
                    mount_fixed_for_run=True,
                    goal_frame=START,
                )
                (self.log.directory / 'frames.json').write_text(json.dumps(record, indent=2))
                self.log.write('START_FRAME_READY', **record)
            body = self.odom_correction @ self.world_raw @ raw_body
            was_holding = self.odom_validator.hold
            driver = getattr(self, 'driver_status', {})
            stationary = (
                time.monotonic() - getattr(self, 'driver_time', -math.inf) < 0.3
                and driver.get('posture_ready')
                and driver.get('body_stationary')
                and not driver.get('fault')
                and all(
                    isinstance(driver.get(k), (int, float))
                    and math.isfinite(driver[k])
                    and abs(driver[k]) < 0.01
                    for k in ('vx_sent', 'vy_sent', 'wz_sent')
                )
            )
            verdict = self.odom_validator.evaluate(
                stamp, body, time.monotonic(), recovery_stationary=stationary
            )
            if verdict == 'FAULT':
                self.fatal = self.odom_validator.fatal
                self.log.write(
                    'FRAME_FAULT', reason=self.fatal, detail=self.odom_validator.last_detail
                )
                self.pending = None
                self.report()
                return
            if verdict == 'HOLD':
                correction = self.planar_recovery.consider(
                    self.odom_validator, stamp, body, time.monotonic(), stationary
                )
                if correction is not None:
                    self.odom_correction = correction @ self.odom_correction
                    body = correction @ body
                    # Explicit approximation after stopped, stable SDK samples.
                    # Keep the strict validator for all ordinary motion/outliers.
                    old = self.odom_validator
                    self.odom_validator = OdomValidator()
                    self.odom_validator.rejections = old.rejections
                    self.odom_validator.recoveries = old.recoveries + 1
                    verdict = self.odom_validator.evaluate(stamp, body, time.monotonic())
                    self.previous_stamp = None
                    self.previous = None  # no artificial twist impulse
                    self.log.write(
                        'ODOM_SMALL_SHIFT_RECOVERED',
                        **self.planar_recovery.last,
                        correction=self.odom_correction.tolist(),
                    )
            elif verdict != 'SKIP':
                self.planar_recovery.reset_window()
            if verdict in ('HOLD', 'SKIP'):
                self.pending = None
                if self.odom_validator.hold:
                    self.reason = self.odom_validator.reason
                    if not was_holding:
                        self.log.write('ODOM_SAMPLE_REJECTED', **self.odom_validator.last_detail)
                        self.report()  # zero permission immediately via perception status
                return
            if verdict == 'RECOVERED':
                self.log.write('ODOM_RECOVERED_SAME_FRAME', **self.odom_validator.last_detail)
            self.raw_samples[key] = self.odom_correction @ self.world_raw @ raw_camera
            while len(self.raw_samples) > 90:
                del self.raw_samples[next(iter(self.raw_samples))]
            self.publish_map_correction(key)
            foot = navigation_footprint(body, self.origin_height, self.cfg['terrain_profile'])
            # One TFMessage, one capture stamp, one accepted SDK estimate.
            # Independent camera TF used to lag already-fresh footprint/odom.
            self.broadcaster.sendTransform(
                [
                    tf_message(RAW, 'zed_camera_link', raw_link, msg.header.stamp),
                    tf_message(WORLD, FOOT, foot, msg.header.stamp),
                    tf_message(WORLD, RAW, self.odom_correction @ self.world_raw, msg.header.stamp),
                ]
            )
            odom = Odometry()
            odom.header.frame_id = WORLD
            odom.header.stamp = msg.header.stamp
            odom.child_frame_id = FOOT
            odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = map(
                float, foot[:3, 3]
            )
            q = quaternion(foot)
            (
                odom.pose.pose.orientation.x,
                odom.pose.pose.orientation.y,
                odom.pose.pose.orientation.z,
                odom.pose.pose.orientation.w,
            ) = map(float, q)
            if self.previous_stamp is not None:
                dt = stamp - self.previous_stamp
                if 0.005 < dt < 0.3:
                    vx, vy, wz = planar_twist(self.previous, body, dt)
                    odom.twist.twist.linear.x = vx
                    odom.twist.twist.linear.y = vy
                    odom.twist.twist.angular.z = wz
            camera_pose = Odometry()
            camera_pose.header.frame_id = WORLD
            camera_pose.header.stamp = msg.header.stamp
            camera_pose.child_frame_id = 'zed_camera_link'
            camera = self.odom_correction @ self.world_raw @ raw_link
            (
                camera_pose.pose.pose.position.x,
                camera_pose.pose.pose.position.y,
                camera_pose.pose.pose.position.z,
            ) = map(float, camera[:3, 3])
            cq = quaternion(camera)
            (
                camera_pose.pose.pose.orientation.x,
                camera_pose.pose.pose.orientation.y,
                camera_pose.pose.pose.orientation.z,
                camera_pose.pose.pose.orientation.w,
            ) = map(float, cq)
            self.camera_pose_pub.publish(camera_pose)
            self.pub.publish(odom)
            self.previous_stamp, self.previous = stamp, body
            self.last_odom = stamp
            self.pending = None
            self.reason = 'READY'
        except ValueError as exc:
            self.fatal = str(exc)
            self.log.write('FRAME_FAULT', reason=self.fatal)
        except Exception as exc:
            # TF may arrive after the matching odometry; retry the latest slot,
            # without extrapolating, changing stamps, or blocking the executor.
            self.reason = 'WAITING_CAPTURE_TIME_TF: ' + str(exc)

    def publish_boundary(self):
        origin, data = boundary_grid(
            self.start,
            self.cfg['boundary'],
            clear_radius=0.8 if self.start_clear else 0.0,
            clear_room=self.start_clear and self.cfg.get('initial_map') == 'confirmed_clear_room',
        )
        msg = OccupancyGrid()
        msg.header.frame_id = WORLD
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = 0.05
        msg.info.width = data.shape[1]
        msg.info.height = data.shape[0]
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, origin)
        msg.info.origin.orientation.w = 1.0
        msg.data = data.ravel().tolist()
        self.map_pub.publish(msg)

    def clear_start(self, request, response):
        if self.start_clear:
            response.success = True
            response.message = 'Original startup prior already recorded; no map was cleared'
            return response
        if self.start is None or self.previous is None or self.fatal:
            response.success = False
            response.message = 'Start frame not ready'
            return response
        p = np.linalg.inv(self.start) @ self.previous
        if math.hypot(p[0, 3], p[1, 3]) > 0.10:
            response.success = False
            response.message = 'Startup clear radius can only be confirmed at the original start'
            return response
        self.start_clear = True
        self.publish_boundary()
        room = self.cfg.get('initial_map') == 'confirmed_clear_room'
        self.log.write(
            'OPERATOR_START_CLEARANCE',
            prior=self.cfg.get('initial_map', 'startup_disk'),
            boundary=self.cfg['boundary'],
            radius_m=None if room else 0.8,
        )
        response.success = True
        response.message = (
            'Initially clear room prior installed ONCE; observed obstacles override it'
            if room
            else 'Startup disk confirmed; measured obstacles still override it'
        )
        return response

    def report(self):
        ros = self.get_clock().now().nanoseconds * 1e-9
        sensors = self.guard_status
        # Frame initialization does not depend on segmentation. Waiting for
        # perception ok here would create a startup dependency cycle.
        frames_ready = (
            self.start is not None
            and self.roi_ok
            and not self.fatal
            and not self.odom_validator.hold
            and time.monotonic() - self.tracking_time < 0.35
            and self.odometry_status == int(PosTrackStatus.OK)
            and -0.02 <= ros - self.last_odom <= self.cfg['odom_max_age']
        )
        ready = (
            frames_ready
            and time.monotonic() - self.guard_time < 0.5
            and sensors.get('sensor_ok', False)
        )
        if self.fatal:
            reason = self.fatal
        elif getattr(self, 'startup', None) is not None and self.startup.blocking:
            reason = self.startup.error or 'STARTUP_' + self.startup.stage
        elif (
            self.start is None
            and getattr(self, 'startup', None) is not None
            and time.monotonic() - self.camera_status_time >= 0.6
        ):
            reason = 'WAITING_STARTUP_CAMERA_STATUS'
        elif self.start is None and time.monotonic() - self.driver_time >= 0.3:
            reason = 'WAITING_STARTUP_DRIVER_STATUS'
        elif self.odom_validator.hold:
            self.odom_validator.poll(time.monotonic())
            reason = self.odom_validator.reason
        elif time.monotonic() - self.tracking_time >= 0.35:
            reason = 'WAITING_FRESH_ZED_TRACKING_STATUS'
        elif self.odometry_status != int(PosTrackStatus.OK):
            reason = 'WAITING_ZED_TRACKING_OK: odometry_status=' + str(self.odometry_status)
        elif self.reason != 'READY':
            reason = self.reason
        elif not -0.02 <= ros - self.last_odom <= self.cfg['odom_max_age']:
            reason = 'WAITING_FRESH_ZED_ODOM'
        elif time.monotonic() - self.guard_time >= 0.5:
            reason = 'WAITING_NATIVE_GUARD_STATUS'
        else:
            reason = 'READY' if ready else sensors.get('sensor_reason', 'WAITING_NATIVE_DEPTH')
        state = dict(
            ok=bool(ready),
            frames_ready=bool(frames_ready),
            reason=reason,
            frame_fault=self.fatal,
            floor_calibrated=self.start is not None,
            odom_age_s=(ros - self.last_odom if self.previous_stamp is not None else None),
            roi_verified=self.roi_ok,
            body_height_m=self.origin_height,
            current_body_height_m=(
                float(self.previous[2, 3]) if self.previous is not None else None
            ),
            body_roll_rad=(
                math.atan2(self.previous[2, 1], self.previous[2, 2])
                if self.previous is not None
                else None
            ),
            body_pitch_rad=(
                math.atan2(
                    -self.previous[2, 0], math.hypot(self.previous[0, 0], self.previous[1, 0])
                )
                if self.previous is not None
                else None
            ),
            floor_reference=(
                'fixed_startup_floor'
                if self.cfg['terrain_profile'] == 'flat'
                else 'experimental_body_height_offset'
            ),
            roi_topic=self.cfg['zed_roi_mask'],
            roi_wakeup_topic=self.roi_wakeup_topic,
            roi_raw_messages=self.roi_raw_count,
            roi_wakeup_messages=self.roi_wakeup_count,
            cloud_age_s=sensors.get('cloud_age_s'),
            obstacle_age_s=sensors.get('obstacle_age_s'),
            sdk_depth_valid=sensors.get('valid_depth_points'),
            start_clear=self.start_clear,
            map_prior=self.cfg.get('initial_map', 'startup_disk'),
            room_boundary=self.cfg['boundary'],
            zed_odometry_status=self.odometry_status,
            zed_spatial_memory_status=self.spatial_status,
            zed_tracking_fusion_status=self.tracking_fusion_status,
            sdk_map_body_z_m=self.sdk_map_body_z,
            sdk_map_camera_z_m=self.sdk_map_camera_z,
            sdk_map_pose_age_s=(
                ros - self.sdk_map_stamp
                if getattr(self, 'sdk_map_stamp', None) is not None
                else None
            ),
            startup_recovery=(
                self.startup.status(time.monotonic())
                if getattr(self, 'startup', None) is not None
                else None
            ),
            startup_inputs=(
                self.startup_inputs(time.monotonic())
                if getattr(self, 'startup', None) is not None
                else None
            ),
            sdk_floor_wait_s=(
                time.monotonic() - self.floor_wait_since
                if self.floor_wait_since is not None
                else 0.0
            ),
            received_odom=self.odom_count,
            received_map_pose=self.map_pose_count,
            received_tracking_status=self.tracking_count,
            planar_recovery=self.planar_recovery.status(),
            odom_validation=dict(
                holding=self.odom_validator.hold,
                hold_age_s=self.odom_validator.hold_age,
                recovery_stationary=self.odom_validator.recovery_stationary,
                rejections=self.odom_validator.rejections,
                recoveries=self.odom_validator.recoveries,
                last_rejection=self.odom_validator.last_detail,
            ),
            camera_tf_source='ACCEPTED_ZED_ODOMETRY',
            pipeline='ZED_VIO_LIVE_WORLD_MPPI',
            goal_frame=START,
        )
        if state['sdk_floor_wait_s'] >= 30 and not self.floor_wait_recorded:
            self.floor_wait_recorded = True
            self.log.write('SDK_FLOOR_ORIGIN_NOT_ESTABLISHED', **state)
            self.get_logger().error(
                'SDK_FLOOR_ORIGIN_NOT_ESTABLISHED: map_body_z=%.3f m after 30 s; navigation remains stopped. Collect the run archive; no nominal height was substituted.'
                % self.sdk_map_body_z
            )
        publish_json(self.status_pub, state)
        now = time.monotonic()
        if (
            self.start is None
            and getattr(self, 'startup', None) is not None
            and now - getattr(self, 'last_startup_wait_log', -1e9) >= 5.0
        ):
            detail = dict(
                reason=reason,
                inputs=state['startup_inputs'],
                recovery=state['startup_recovery'],
                received_odom=self.odom_count,
                received_map_pose=self.map_pose_count,
                received_tracking_status=self.tracking_count,
                roi_verified=self.roi_ok,
            )
            self.log.write('STARTUP_WAIT', **detail)
            self.get_logger().info('STARTUP_WAIT ' + json.dumps(detail))
            self.last_startup_wait_log = now
        if reason != self.last_reason or time.monotonic() - self.last_report > 2:
            self.log.write('PERCEPTION_STATUS', **state)
            self.last_report = time.monotonic()
        if reason != self.last_reason:
            self.get_logger().info(reason)
            self.last_reason = reason


def main():
    rclpy.init()
    node = Adapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
