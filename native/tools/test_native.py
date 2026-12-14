#!/usr/bin/python3
"""Jetson gate: real mapper, Nav2 Smac/MPPI and smoother, synthetic inputs only.
Unique namespace + isolated TF; NO driver, camera, SDK, motor publisher or device.
"""
import copy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from nav2_msgs.action import ComputePathToPose, FollowPath, Spin
from lifecycle_msgs.srv import ChangeState
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from native_log_check import assert_no_tf_thread_errors

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / 'install/go1_navigation/lib/go1_navigation')
)
from lease_bridge import Bridge
from people_policy import MotionProfile
from geometry_msgs.msg import TwistStamped


class Fixture(Node):
    def __init__(self, ns):
        super().__init__(
            'fixture',
            namespace=ns,
            cli_args=[
                '--ros-args',
                '-r',
                '/tf:=' + ns + '/tf',
                '-r',
                '/tf_static:=' + ns + '/tf_static',
            ],
        )
        self.ns = ns
        self.approve = True
        self.depth = True
        self.mark = False
        self.manual = True
        self.request = (0.2, 0.0, 0.0)
        self.permit = True
        self.last_guard = {}
        self.last_guard_t = 0.0
        self.world = None
        self.command_samples = []
        self.control_samples = []
        self.cloud_times = []
        durable = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, 'boundary_map', durable)
        self.cloud_pub = self.create_publisher(PointCloud2, 'raw_cloud', qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, 'odom', qos_profile_sensor_data)
        self.camera_pub = self.create_publisher(
            Odometry, 'accepted_camera_pose', qos_profile_sensor_data
        )
        self.pose_delay = 0
        self.delayed_poses = []
        self.command_pub = self.create_publisher(Twist, 'cmd_vel_smoothed', 1)
        # Exercise the installed Bridge's actual profiling callback, with NO
        # motor publisher or arm service. Only synthetic test topics are used.
        self.armed = True
        self.latch_reason = ''
        self.velocity_samples = {}
        self.people_profile = MotionProfile()
        self.profiled_pub = self.create_publisher(TwistStamped, 'cmd_vel_profiled', 1)
        self.create_subscription(Twist, 'cmd_vel_smoothed', lambda m: Bridge.smoothed(self, m), 1)
        self.permit_pub = self.create_publisher(Bool, 'mission_permit', 1)
        self.create_subscription(String, 'map_guard_status', self.guard, 10)
        self.create_subscription(OccupancyGrid, 'world_map', self.receive_map, durable)
        self.create_subscription(
            Twist,
            'cmd_vel_checked',
            lambda m: self.command_samples.append(
                (time.monotonic(), m.linear.x, m.linear.y, m.angular.z)
            ),
            50,
        )
        self.create_subscription(
            Twist,
            'cmd_vel_planned',
            lambda m: self.control_samples.append(
                (time.monotonic(), m.linear.x, m.linear.y, m.angular.z)
            ),
            50,
        )
        self.tf_pub = TransformBroadcaster(self)
        self.static_pub = StaticTransformBroadcaster(self)
        grid = np.zeros((120, 140), np.int8)
        grid[:10] = 100
        grid[-10:] = 100
        grid[:, :10] = 100
        grid[:, -10:] = 100
        m = OccupancyGrid()
        m.header.frame_id = 'go1_odom'
        m.info.width = 140
        m.info.height = 120
        m.info.resolution = 0.05
        m.info.origin.position.x = -3.5
        m.info.origin.position.y = -3.0
        m.info.origin.orientation.w = 1.0
        m.data = grid.ravel().tolist()
        self.map_pub.publish(m)
        # >100 valid sampled rays. Floor returns do not mark a 10cm obstacle.
        x, y = np.meshgrid(np.linspace(0.5, 3, 60), np.linspace(-1.8, 1.8, 40))
        self.floor = np.stack((x.ravel() - 0.18, y.ravel(), np.full(x.size, -0.49)), axis=1).astype(
            '<f4'
        )
        self.create_timer(0.05, self.tick)
        self.transition_clients = {
            n: self.create_client(ChangeState, n + '/change_state')
            for n in ('planner_server', 'controller_server', 'behavior_server', 'velocity_smoother')
        }
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.follower = ActionClient(self, FollowPath, 'follow_path')
        self.spinner = ActionClient(self, Spin, 'spin')

    def latch(self, reason):
        raise RuntimeError('Synthetic bridge input rejected: ' + reason)

    def publish_rigid_transform(self):
        tf = TransformStamped()
        tf.header.frame_id = 'zed_camera_link'
        tf.child_frame_id = 'test_camera'
        tf.transform.rotation.w = 1.0
        tf.header.stamp = self.get_clock().now().to_msg()
        self.static_pub.sendTransform(tf)

    def guard(self, m):
        self.last_guard = json.loads(m.data)
        self.last_guard_t = time.monotonic()

    def receive_map(self, m):
        self.world = m
        self.cloud_times.append(time.monotonic())

    def tick(self):
        stamp = (self.get_clock().now() - Duration(seconds=0.08)).to_msg()
        od = Odometry()
        od.header.frame_id = 'go1_odom'
        od.child_frame_id = 'go1_base_footprint'
        od.header.stamp = copy.deepcopy(stamp)
        if not self.approve:
            # An odometry message with a DIFFERENT stamp must not approve this cloud.
            ns = int(stamp.sec) * 1000000000 + stamp.nanosec + 1
            od.header.stamp.sec, od.header.stamp.nanosec = divmod(ns, 1000000000)
        od.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(od)
        camera = copy.deepcopy(od)
        camera.child_frame_id = 'zed_camera_link'
        camera.pose.pose.position.x = 0.18
        camera.pose.pose.position.z = 0.5
        self.delayed_poses.append(camera)
        if len(self.delayed_poses) > self.pose_delay:
            self.camera_pub.publish(self.delayed_poses.pop(0))
        tf = TransformStamped()
        tf.header = od.header
        tf.child_frame_id = od.child_frame_id
        tf.transform.rotation.w = 1.0
        self.tf_pub.sendTransform(tf)
        self.permit_pub.publish(Bool(data=self.permit))
        if self.manual:
            t = Twist()
            t.linear.x, t.linear.y, t.angular.z = map(float, self.request)
            self.command_pub.publish(t)
        if self.depth:
            cloud = PointCloud2()
            cloud.header.frame_id = 'test_camera'
            cloud.header.stamp = stamp
            points = self.floor
            if self.mark:
                # Obstacle spans whole body travel corridor; endpoint lattice avoids cell-edge ambiguity.
                y, z = np.meshgrid(np.linspace(-0.45, 0.45, 30), np.linspace(0.15, 0.8, 20))
                block = np.stack(
                    (np.full(y.size, 0.72), y.ravel(), z.ravel() - 0.5), axis=1
                ).astype('<f4')
                points = np.concatenate((points, block))
            cloud.height = 1
            cloud.width = len(points)
            cloud.point_step = 12
            cloud.row_step = 12 * len(points)
            cloud.is_dense = True
            cloud.fields = [
                PointField(name=n, offset=i * 4, datatype=7, count=1) for i, n in enumerate('xyz')
            ]
            cloud.data = points.tobytes()
            self.cloud_pub.publish(cloud)

    def cost(self, x, y):
        m = self.world
        if m is None:
            return None
        ix = int((x - m.info.origin.position.x) / m.info.resolution)
        iy = int((y - m.info.origin.position.y) / m.info.resolution)
        return m.data[iy * m.info.width + ix]

    def recent(self, axis, minimum):
        return any(
            t > time.monotonic() - 0.5 and abs(v[axis]) > minimum for t, *v in self.command_samples
        )


def spin(node, predicate, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)
        if predicate():
            return
    raise RuntimeError('Native test timeout; guard=' + json.dumps(node.last_guard))


def settle(n, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.02)


def result(n, f, timeout=8.0):
    spin(n, f.done, timeout)
    return f.result()


def lifecycle(n, name, transition):
    c = n.transition_clients[name]
    spin(n, c.service_is_ready)
    q = ChangeState.Request()
    q.transition.id = transition
    if not result(n, c.call_async(q)).success:
        raise RuntimeError('Lifecycle refused ' + name)


def path_to(n, x, y):
    g = ComputePathToPose.Goal()
    g.goal.header.frame_id = 'go1_odom'
    g.goal.pose.position.x = float(x)
    g.goal.pose.position.y = float(y)
    g.goal.pose.orientation.w = 1.0
    g.planner_id = 'GridBased'
    g.use_start = False
    h = result(n, n.planner.send_goal_async(g))
    assert h.accepted
    r = result(n, h.get_result_async())
    assert r.status == 4 and len(r.result.path.poses) > 1
    return r.result.path


def main():
    root = Path(__file__).resolve().parents[1]
    ns = '/go1_v5_test_' + uuid.uuid4().hex[:8]
    processes = []
    rclpy.init()
    n = Fixture(ns)
    with tempfile.TemporaryDirectory(prefix='go1_v5_native_') as temp:
        p = Path(temp)
        cfg = yaml.safe_load((root / 'src/go1_navigation/config/nav2.yaml').read_text())
        text = (
            yaml.safe_dump(cfg)
            .replace('/go1_nav5/', ns + '/')
            .replace('/zed/zed_node/point_cloud/cloud_registered', ns + '/raw_cloud')
        )
        cfg = yaml.safe_load(text)
        (p / 'params.yaml').write_text(yaml.safe_dump({ns.strip('/'): cfg}))
        log = (p / 'native.log').open('w')
        try:
            for pkg, exe in (
                ('go1_navigation', 'live_world'),
                ('nav2_planner', 'planner_server'),
                ('nav2_controller', 'controller_server'),
                ('nav2_behaviors', 'behavior_server'),
                ('nav2_velocity_smoother', 'velocity_smoother'),
            ):
                args = [
                    'ros2',
                    'run',
                    pkg,
                    exe,
                    '--ros-args',
                    '-r',
                    '__ns:=' + ns,
                    '--params-file',
                    str(p / 'params.yaml'),
                    '-r',
                    '/tf:=' + ns + '/tf',
                    '-r',
                    '/tf_static:=' + ns + '/tf_static',
                    '-r',
                    'cmd_vel:=' + ns + '/cmd_vel_planned',
                    '-r',
                    'cmd_vel_smoothed:=' + ns + '/cmd_vel_smoothed',
                ]
                processes.append(
                    subprocess.Popen(
                        args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                    )
                )
            # Exercise the real static-only lookup before the mount TF arrives.
            # Missing static data must hold at zero and recover without a new
            # session; successful map output must not hide TF ERROR log spam.
            spin(n, lambda: n.last_guard.get('tf_waits', 0) >= 3, 12.0)
            assert n.last_guard.get('sensor_reason') == 'WAITING_FIRST_WORLD_MAP', n.last_guard
            assert (
                n.last_guard.get('checked') == [0, 0, 0] and n.last_guard.get('fatal') is None
            ), n.last_guard
            assert n.last_guard.get('rigid_tf_lookup') == 'BUFFER_CORE_STATIC_V1', n.last_guard
            log.flush()
            assert_no_tf_thread_errors((p / 'native.log').read_text())
            n.publish_rigid_transform()
            spin(n, lambda: n.last_guard.get('sensor_ok') and n.recent(0, 0.15), 12.0)
            print(
                'NATIVE LIVE PASS forward via accepted camera pose, NO dynamic camera TF',
                flush=True,
            )
            log.flush()
            assert_no_tf_thread_errors((p / 'native.log').read_text())
            print(
                'NATIVE STATIC TF PASS late mount transform recovers, no dedicated-thread errors',
                flush=True,
            )
            n.people_profile.angular = 0.30
            n.request = (0.0, 0.0, 0.9)
            settle(n, 0.6)
            assert n.last_guard.get('command_pipeline') == 'PROFILE_BEFORE_GUARD_V1', n.last_guard
            assert abs(n.last_guard['profiled'][2] - 0.30) < 1e-6, n.last_guard
            assert 0 < n.last_guard['checked'][2] <= 0.30001, n.last_guard
            n.people_profile.angular = 0.90
            n.request = (0.2, 0.0, 0.0)
            settle(n, 0.3)
            print(
                'NATIVE PROFILE PASS actual Bridge limits .90 to .30 before C++ collision prediction; no motor publisher',
                flush=True,
            )
            n.pose_delay = 4
            settle(n, 1.2)
            assert n.last_guard.get('sensor_ok') and n.recent(0, 0.10), n.last_guard
            assert n.last_guard.get('pose_handoff') == 'ACCEPTED_CAMERA_POSE_V1'
            assert n.last_guard.get('capture_queue_size', 99) <= 8
            n.pose_delay = 0
            n.delayed_poses.clear()
            settle(n, 0.3)
            print(
                'NATIVE LIVE PASS continually advancing depth with camera poses delayed four frames',
                flush=True,
            )
            for name, cmd, axis in (
                ('SIDE', (0.0, 0.3, 0.0), 1),
                ('REVERSE', (-0.3, 0.0, 0.0), 0),
                ('ROTATE', (0.0, 0.0, 0.9), 2),
            ):
                n.request = cmd
                settle(n, 0.6)
                assert n.recent(axis, 0.15), n.last_guard
                print('NATIVE LIVE PASS ' + name, flush=True)
            n.request = (0.6, 0.0, 0.0)
            n.mark = True
            spin(
                n,
                lambda: n.last_guard.get('reason')
                in ('CLEAR_REDUCED', 'PATH_BLOCKED', 'BRAKING_ENVELOPE_BLOCKED'),
            )
            settle(n, 0.5)
            assert n.last_guard.get('checked', [1])[0] < 0.59
            print('NATIVE LIVE PASS swept obstacle slows/stops', flush=True)
            assert (
                n.last_guard.get('collision', {}).get('kind') == 'OBSERVED_OBSTACLE'
            ), n.last_guard
            n.depth = False
            settle(n, 0.8)
            assert n.last_guard.get('reason') == 'DEPTH_STALE'
            assert n.last_guard.get('checked') == [0, 0, 0]
            n.depth = True
            n.mark = False
            n.request = (0.2, 0.0, 0.0)
            spin(n, lambda: n.recent(0, 0.15), 8.0)
            print(
                'NATIVE LIVE PASS depth outage stops and auto-recovers, no motor session',
                flush=True,
            )
            n.approve = False
            n.mark = True
            settle(n, 0.8)
            assert n.last_guard.get('reason') == 'DEPTH_STALE', n.last_guard
            assert n.last_guard.get('checked') == [0, 0, 0]
            assert n.last_guard.get('unapproved_captures', 0) > 0
            assert n.cost(0.72, 0) < 100
            n.approve = True
            n.mark = False
            spin(n, lambda: n.last_guard.get('sensor_ok') and n.recent(0, 0.15), 8.0)
            print(
                'NATIVE LIVE PASS unapproved depth cannot mark/clear map; fresh approved capture recovers',
                flush=True,
            )
            # Clear cache through capture advancement, then test installed MPPI.
            settle(n, 3.5)
            n.manual = False
            for name in n.transition_clients:
                lifecycle(n, name, 1)
                lifecycle(n, name, 3)
            spin(n, lambda: n.planner.server_is_ready() and n.follower.server_is_ready())
            old = None
            for target in ((1.5, 0.0), (0.0, 1.2), (-1.5, 0.0)):
                path = path_to(n, *target)
                goal = FollowPath.Goal()
                goal.path = path
                goal.controller_id = 'FollowPath'
                goal.goal_checker_id = 'goal_checker'
                began = time.monotonic()
                h = result(n, n.follower.send_goal_async(goal))
                assert h.accepted

                def direction_ok():
                    for t, x, y, w in n.control_samples:
                        if t < began + 0.2:
                            continue
                        if target[0] > 0 and x > 0.10:
                            return True
                        if target[1] > 0 and (y > 0.10 or w > 0.15):
                            return True
                        if target[0] < 0 and (x < -0.10 or abs(w) > 0.15):
                            return True
                    return False

                spin(n, direction_ok, 5.0)
                if old is not None:
                    spin(n, old.done, 3.0)
                    assert old.result().status in (5, 6)
                old = h.get_result_async()
                print('NATIVE MPPI PASS accepted/preempted target ' + str(target), flush=True)
            result(n, h.cancel_goal_async())
            settle(n, 0.6)
            recent = [(x, y, w) for t, x, y, w in n.command_samples if t > time.monotonic() - 0.2]
            assert recent and all(max(map(abs, v)) < 0.01 for v in recent)
            print('NATIVE MPPI PASS cancellation reaches zero', flush=True)
            # Same translation path, opposite requested gaze: actual Humble
            # MPPI must change yaw sign, not silently ignore pose orientation.
            for gaze in (0.65, -0.65):
                path = path_to(n, 1.5, 0.0)
                for ps in path.poses:
                    ps.pose.orientation.z = math.sin(gaze / 2)
                    ps.pose.orientation.w = math.cos(gaze / 2)
                goal = FollowPath.Goal()
                goal.path = path
                goal.controller_id = 'FollowHuman'
                goal.goal_checker_id = 'human_checker'
                began = time.monotonic()
                h = result(n, n.follower.send_goal_async(goal))
                assert h.accepted
                spin(
                    n,
                    lambda: any(
                        t > began + 0.3 and w * math.copysign(1, gaze) > 0.10
                        for t, x, y, w in n.control_samples
                    ),
                    5.0,
                )
                result(n, h.cancel_goal_async())
                result(n, h.get_result_async())
                settle(n, 0.9)
                print(
                    'NATIVE HUMAN HEADING PASS ' + str(gaze) + ' rad, no motor publisher',
                    flush=True,
                )
            # Reposition must translate sideways/backward while retaining yaw,
            # using the already-installed Omni FollowHuman controller.
            for shift in ((0.0, 0.60), (-0.60, 0.0)):
                path = path_to(n, *shift)
                for ps in path.poses:
                    ps.pose.orientation.x = ps.pose.orientation.y = ps.pose.orientation.z = 0.0
                    ps.pose.orientation.w = 1.0
                goal = FollowPath.Goal()
                goal.path = path
                goal.controller_id = 'FollowHuman'
                goal.goal_checker_id = 'human_checker'
                began = time.monotonic()
                h = result(n, n.follower.send_goal_async(goal))
                assert h.accepted

                def shift_ok():
                    return any(
                        t > began + 0.3
                        and abs(w) < 0.25
                        and (y > 0.04 if shift[1] > 0 else x < -0.04)
                        for t, x, y, w in n.control_samples
                    )

                spin(n, shift_ok, 5.0)
                result(n, h.cancel_goal_async())
                result(n, h.get_result_async())
                settle(n, 0.9)
                print(
                    'NATIVE REPOSITION PASS fixed-yaw translation '
                    + str(shift)
                    + ', no motor publisher',
                    flush=True,
                )
            spin(n, n.spinner.server_is_ready)
            for angle in (1.5, -1.5):
                goal = Spin.Goal()
                goal.target_yaw = angle
                goal.time_allowance.sec = 10
                began = time.monotonic()
                h = result(n, n.spinner.send_goal_async(goal))
                assert h.accepted
                spin(
                    n,
                    lambda: any(
                        t > began + 0.2 and w * math.copysign(1, angle) > 0.20
                        for t, x, y, w in n.command_samples
                    ),
                    4.0,
                )
                result(n, h.cancel_goal_async())
                result(n, h.get_result_async())
                settle(n, 0.9)
                print('NATIVE SPIN PASS yaw ' + str(angle) + ' with 80 ms odometry age', flush=True)
            if len(n.cloud_times) > 3:
                gaps = np.diff(n.cloud_times)
                print(
                    'Native map publication gap p95/max ms:',
                    np.percentile(gaps, 95) * 1000,
                    max(gaps) * 1000,
                    flush=True,
                )
            log.flush()
            assert_no_tf_thread_errors((p / 'native.log').read_text())
            print(
                'NATIVE PASS. Synthetic CPU/DDS/plugin gate only; physical speed/braking/clearance are untested.',
                flush=True,
            )
        except BaseException as exc:
            log.flush()
            archive = root / 'native_test_failure.log'
            archive.write_text((p / 'native.log').read_text())
            raise RuntimeError(
                str(exc) + '\nDetails: ' + str(archive) + '\n' + archive.read_text()[-5000:]
            ) from exc
        finally:
            n.permit = False
            n.request = (0.0, 0.0, 0.0)
            for proc in processes:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGINT)
            for proc in processes:
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5.0)
            log.close()
            n.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
