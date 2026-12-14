#!/usr/bin/python3
"""Laptop lease and Unitree command boundary. No cloud processing or planning."""
import json
import math
import time
import uuid
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String, Header
from std_srvs.srv import Trigger
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rcl_interfaces.srv import SetParametersAtomically
from nav_common import NS, config, stamp_s, publish_json, Journal
from motion_response import MotionResponse
from people_policy import MotionProfile
from runtime_link import OperatorLink


class Bridge(Node):
    def __init__(self):
        super().__init__('lease_bridge')
        self.cfg, self.log = config(), Journal('bridge')
        self.health = {}
        self.armed = False
        self.latch_reason = ''
        self.fault_detail = None
        self.arm_lease_id = None
        self.people_profile = MotionProfile()
        self.hold_reason = None
        self.hold_detail = None
        self.command = (0.0, 0.0, 0.0)
        self.planned_command = (0.0, 0.0, 0.0)
        self.velocity_samples = {}
        self.command_time = self.heartbeat_time = self.last_status = -1e9
        self.heartbeat_stamp = 0
        self.accepted = self.rejected = 0
        self.operator_link = OperatorLink(
            self.cfg['heartbeat_max_age'],
            self.cfg['heartbeat_resume_grace'],
            self.cfg.get('heartbeat_reconfirm_s', 1.0),
        )
        self.pose = None
        self.measured = (0.0, 0.0, 0.0)
        self.pose_stamp = -1e9
        self.response = MotionResponse()
        self.last_reason = None
        self.reason = 'DISARMED'
        self.nav_warning = None
        self.last_tick = time.monotonic()
        self.last_reason_log = -1e9
        self.pub = self.create_publisher(
            TwistStamped, NS + 'motor_command', qos_profile_sensor_data
        )
        self.profiled_pub = self.create_publisher(TwistStamped, NS + 'cmd_vel_profiled', 1)
        self.status_pub = self.create_publisher(String, NS + 'motion_status', 1)
        self.create_subscription(Twist, NS + 'cmd_vel_checked', self.checked, 1)
        self.create_subscription(Twist, NS + 'cmd_vel_planned', self.planned, 1)
        self.create_subscription(Twist, NS + 'cmd_vel_smoothed', self.smoothed, 1)
        self.create_subscription(Header, NS + 'operator_heartbeat', self.heartbeat, 1)
        self.create_subscription(String, NS + 'people_motion_profile', self.profile, 1)
        self.create_subscription(Odometry, NS + 'odom', self.odom, qos_profile_sensor_data)
        for topic in ('driver_status', 'perception_status', 'map_guard_status', 'nav_status'):
            self.create_subscription(String, NS + topic, self.callback(topic), 1)
        self.create_subscription(Log, '/rosout', self.rosout, 20)
        self.create_service(Trigger, NS + 'arm', self.arm)
        self.create_service(Trigger, NS + 'stop', self.stop)
        self.create_service(Trigger, NS + 'resume_operator_link', self.resume_link)
        self.create_service(SetParametersAtomically, NS + 'recover_motion', self.recover_motion)
        self.create_timer(0.02, self.tick)

    def callback(self, topic):
        def receive(msg):
            try:
                self.health[topic] = (time.monotonic(), json.loads(msg.data))
            except ValueError:
                self.latch('INVALID_STATUS_' + topic)

        return receive

    def rosout(self, msg):
        level = msg.level[0] if isinstance(msg.level, bytes) else msg.level
        if level >= 30 and any(
            s in msg.name
            for s in (
                'nav2',
                'controller_server',
                'planner_server',
                'bt_navigator',
                'costmap',
                'obstacles_detection',
                'collision_monitor',
                'getTransform',
            )
        ):
            self.nav_warning = dict(node=msg.name, text=msg.msg)
            self.log.write('ROS_WARNING', **self.nav_warning)

    def velocity_callback(self, stage):
        def receive(msg):
            self.velocity_samples[stage] = (
                time.monotonic(),
                (msg.linear.x, msg.linear.y, msg.angular.z),
            )

        return receive

    def smoothed(self, msg):
        """Limit intent BEFORE collision prediction, once per upstream sample.

        This is not motor permission. LiveWorld checks this command, then tick()
        enforces the lease, health and final cap. Never refresh a missing Nav2
        command from a timer or bypass the measured-velocity braking check.
        """
        v, w = msg.linear, msg.angular
        values = (v.x, v.y, v.z, w.x, w.y, w.z)
        if (
            not all(math.isfinite(x) for x in values)
            or not -0.3001 <= v.x <= 0.6001
            or abs(v.y) > 0.3001
            or abs(w.z) > 0.9001
            or abs(v.z) + abs(w.x) + abs(w.y) > 1e-6
        ):
            self.latch('INVALID_SMOOTHED_COMMAND')
            return
        now = time.monotonic()
        raw = (v.x, v.y, w.z)
        self.velocity_samples['smoothed'] = (now, raw)
        command = (
            self.people_profile.apply(raw)
            if self.armed and not self.latch_reason
            else (0.0, 0.0, 0.0)
        )
        self.velocity_samples['profiled'] = (now, command)
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'base_link'
        out.twist.linear.x, out.twist.linear.y, out.twist.angular.z = map(float, command)
        self.profiled_pub.publish(out)

    def velocity_diagnostics(self):
        now = time.monotonic()
        return {
            stage: dict(age_s=round(now - seen, 4), velocity=list(velocity))
            for stage, (seen, velocity) in self.velocity_samples.items()
        }

    def planned(self, msg):
        self.planned_command = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.velocity_samples['planned'] = (time.monotonic(), self.planned_command)

    def profile(self, msg):
        try:
            value = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if isinstance(value, dict) and self.armed:
            self.people_profile.receive(value, self.get_clock().now().nanoseconds * 1e-9)

    def checked(self, msg):
        v, w = msg.linear, msg.angular
        values = (v.x, v.y, v.z, w.x, w.y, w.z)
        if (
            not all(math.isfinite(x) for x in values)
            or not -0.3001 <= v.x <= 0.6001
            or abs(v.y) > 0.3001
            or math.hypot(v.x, v.y) > 0.6001
            or abs(w.z) > 0.9001
            or abs(v.z) + abs(w.x) + abs(w.y) > 1e-6
        ):
            self.latch('INVALID_CHECKED_COMMAND')
            return
        self.command = (v.x, v.y, w.z)
        self.command_time = time.monotonic()

    def heartbeat(self, msg):
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp_s(msg.stamp)
        stamp = int(msg.stamp.sec) * 1000000000 + msg.stamp.nanosec
        if msg.frame_id == 'laptop_live_v2' and -0.02 <= age < 0.2 and stamp > self.heartbeat_stamp:
            self.heartbeat_stamp = stamp
            self.heartbeat_time = time.monotonic()
            self.accepted += 1
            self.operator_link.observe(self.heartbeat_time)
        else:
            self.rejected += 1

    def odom(self, msg):
        if msg.header.frame_id != 'go1_odom' or msg.child_frame_id != 'go1_base_footprint':
            self.latch('ODOM_FRAME_MISMATCH')
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = (
            p.x,
            p.y,
            q.x,
            q.y,
            q.z,
            q.w,
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.angular.z,
        )
        if not all(math.isfinite(x) for x in values):
            self.latch('INVALID_ODOM')
            return
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)
        self.pose_stamp = stamp_s(msg.header.stamp)
        self.measured = (
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.angular.z,
        )

    def check(self):
        now = time.monotonic()
        link = self.operator_link.status(now)
        if not link['motion_ok']:
            return link['state']
        seen, driver = self.health.get('driver_status', (-1e9, {}))
        if driver.get('fault'):
            self.latch('DRIVER_FAULT: ' + driver['fault'])
            return self.latch_reason
        if now - seen > 0.30 or not driver.get('posture_ready'):
            return 'DRIVER_NOT_READY'
        seen, perception = self.health.get('perception_status', (-1e9, {}))
        if perception.get('frame_fault'):
            self.latch(perception['frame_fault'])
            return self.latch_reason
        if now - seen > 0.5 or not perception.get('ok'):
            return 'PERCEPTION: ' + str(perception.get('reason', 'missing'))
        seen, native = self.health.get('map_guard_status', (-1e9, {}))
        if native.get('fatal'):
            self.latch(native['fatal'])
            return self.latch_reason
        if now - seen > 0.20:
            return 'MAP_GUARD_EXECUTOR_STALE'
        if not native.get('ok'):
            return str(native.get('reason', 'MAP_GUARD_NOT_READY'))
        seen, nav = self.health.get('nav_status', (-1e9, {}))
        if now - seen > 1.5 or not nav.get('ok'):
            return 'NAV2_NOT_ACTIVE'
        if (
            not -0.02
            <= self.get_clock().now().nanoseconds * 1e-9 - self.pose_stamp
            <= self.cfg['odom_max_age']
        ):
            return 'ODOM_STALE'
        return ''

    def arm(self, request, response):
        if not self.armed and not self.latch_reason:
            self.operator_link.resume(time.monotonic())
        reason = self.latch_reason or self.check()
        response.success = not reason
        response.message = reason or 'ARMED'
        if not reason:
            # Service replies and motion_status travel on separate DDS channels.
            # An exact arm identity establishes causality; a client-side request
            # timestamp cannot distinguish a queued pre-arm DISARMED status.
            self.arm_lease_id = uuid.uuid4().hex
            self.people_profile.reset(self.arm_lease_id)
            self.armed = True
            self.hold_reason = self.hold_detail = None
            self.response = MotionResponse()
            self.command_time = -1e9
            from motion_response import RecoveryBudget

            self.recovery = RecoveryBudget()
            response.message = json.dumps(
                dict(
                    protocol='ARM_ACK_V1',
                    lease_id=self.arm_lease_id,
                    acknowledged_ns=self.get_clock().now().nanoseconds,
                )
            )
            self.reason = 'ARMED_WAITING_MISSION'
            self.last_status = -1e9
            self.log.write('ARMED', pose=self.pose, lease_id=self.arm_lease_id)
        else:
            self.log.write('ARM_REFUSED', reason=reason)
        return response

    def resume_link(self, request, response):
        # Explicit request after a long outage retains the same arm identity.
        response.success = bool(
            self.armed
            and not self.latch_reason
            and not self.hold_reason
            and self.operator_link.resume(time.monotonic())
        )
        response.message = (
            'LINK_RESUMED'
            if response.success
            else 'Fresh round trips and the existing healthy arm are required'
        )
        self.log.write('OPERATOR_LINK_RESUME', success=response.success, reason=response.message)
        return response

    def stop(self, request, response):
        self.armed = False
        self.send((0.0, 0.0, 0.0))
        self.reason = self.latch_reason or 'OPERATOR_STOP'
        response.success = True
        response.message = 'STOPPED'
        self.log.write('OPERATOR_STOP', latched_fault=self.latch_reason or None)
        return response

    def recovery_budget(self):
        from motion_response import RecoveryBudget

        if not hasattr(self, 'recovery'):
            self.recovery = RecoveryBudget()
        return self.recovery

    def recovery_settled(self, now, issue):
        driver = self.health.get('driver_status', (-1e9, {}))[1]
        native = self.health.get('map_guard_status', (-1e9, {}))[1]
        sent = [driver.get(k, math.inf) for k in ('vx_sent', 'vy_sent', 'wz_sent')]
        return bool(
            not issue
            and self.armed
            and not self.latch_reason
            and driver.get('body_stationary') is True
            and all(
                isinstance(v, (int, float)) and math.isfinite(v) and abs(v) < 0.01 for v in sent
            )
            and math.hypot(*self.measured[:2]) < 0.04
            and abs(self.measured[2]) < 0.05
            and now - self.command_time < 0.20
            and max(map(abs, self.command)) < 0.01
            and native.get('reason') == 'MISSION_IDLE'
        )

    def recover_motion(self, request, response):
        """Same-lease, episode-bound retry, after cancellation and fresh stop.

        Does not arm, grant mission permission, change mode or send velocity.
        A retry still needs a newly validated Nav2 path and collision checks.
        """
        now = time.monotonic()
        budget = self.recovery_budget()
        reason = ''
        try:
            p = {v.name: v.value for v in request.parameters}
            if len(p) != 2 or len(request.parameters) != 2 or set(p) != {'lease_id', 'episode'}:
                raise ValueError('RECOVERY_INVALID_REQUEST')
            if p['lease_id'].type != 4 or p['episode'].type != 2:
                raise ValueError('RECOVERY_INVALID_TYPES')
            if p['lease_id'].string_value != self.arm_lease_id:
                raise ValueError('RECOVERY_LEASE_CHANGED')
            episode = p['episode'].integer_value
            if not self.armed or self.latch_reason:
                raise ValueError('RECOVERY_NOT_ARMED')
            issue = self.check()
            if issue:
                raise ValueError('RECOVERY_' + issue)
            if not self.hold_reason and episode == budget.last_recovered and episode > 0:
                response.result.successful = True
                response.result.reason = 'RECOVERY_ALREADY_ACKNOWLEDGED'
                return response
            if self.hold_reason != 'NO_MOTION_RESPONSE':
                raise ValueError('RECOVERY_HOLD_NOT_ELIGIBLE')
            profile = self.people_profile.status()
            if (
                profile.get('lease_id') != self.arm_lease_id
                or profile.get('mode') != 'SEARCH'
                or profile.get('linear', math.inf) > 0.20
                or profile.get('angular', math.inf) > 0.45
            ):
                raise ValueError('RECOVERY_WAIT_SEARCH_PROFILE')
            budget.settle(now, self.recovery_settled(now, issue))
            reason = budget.refusal(episode, now)
            if reason:
                raise ValueError(reason)
            budget.release()
            self.response = MotionResponse()
            self.hold_reason = self.hold_detail = None
            self.command = (0.0, 0.0, 0.0)
            self.command_time = -1e9
            self.log.write('MOTION_RECOVERY_ACK', lease_id=self.arm_lease_id, **budget.status())
        except (ValueError, TypeError, AttributeError) as exc:
            reason = str(exc)
        response.result.successful = not reason
        response.result.reason = reason or 'RECOVERY_ACKNOWLEDGED'
        return response

    def latch(self, reason):
        if not self.latch_reason:
            self.latch_reason = reason
            self.fault_detail = dict(
                reason=reason, health={k: v[1] for k, v in self.health.items()}
            )
            self.log.write('LATCHED_FAULT', **self.fault_detail)
        self.armed = False
        self.reason = self.latch_reason
        self.send((0.0, 0.0, 0.0))

    def send(self, command):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = map(float, command)
        self.pub.publish(msg)

    def tick(self):
        now = time.monotonic()
        dt = now - self.last_tick
        self.last_tick = now
        output = (0.0, 0.0, 0.0)
        if self.count_publishers(NS + 'motor_command') > 1:
            self.latch('MULTIPLE_MOTOR_PUBLISHERS')
        native = self.health.get('map_guard_status', (0, {}))[1]
        budget = self.recovery_budget()
        if self.armed:
            issue = self.check()
            budget.settle(
                now, self.hold_reason == 'NO_MOTION_RESPONSE' and self.recovery_settled(now, issue)
            )
            if not issue and not self.hold_reason and self.pose is not None:
                budget.progress(self.pose)
            if issue:
                self.reason = 'PAUSED_' + issue
            elif self.hold_reason:
                self.reason = 'HOLD_' + self.hold_reason
            elif dt > 0.25:
                self.reason = 'PAUSED_BRIDGE_EXECUTOR_GAP'
            elif now - self.command_time > 0.20:
                self.reason = 'PAUSED_CHECKED_COMMAND_STALE'
            else:
                scale = self.operator_link.status(now)['scale']
                output = tuple(v * scale for v in self.people_profile.apply(self.command))
                self.reason = 'LINK_DEGRADED' if scale < 1.0 else native.get('reason', 'CLEAR')
            if self.pose is not None and self.armed and not self.hold_reason:
                fault = self.response.update(now, self.pose, *output)
                if fault:
                    budget.failed(self.pose)
                    self.hold_reason = fault
                    output = (0.0, 0.0, 0.0)
                    self.reason = 'HOLD_' + fault
                    self.hold_detail = dict(
                        response=self.response.status(),
                        driver=self.health.get('driver_status', (0, {}))[1],
                        trigger_guard=native,
                        recovery=budget.status(),
                    )
                    self.log.write('MOTION_HOLD', reason=fault, **self.hold_detail)
        elif not self.latch_reason:
            self.reason = 'DISARMED'
        if not self.armed:
            output = (0.0, 0.0, 0.0)
        self.send(output)
        if now - self.last_status >= 0.1 or self.reason != self.last_reason:
            driver = self.health.get('driver_status', (0, {}))[1]
            state = dict(
                status_stamp_ns=self.get_clock().now().nanoseconds,
                armed=self.armed,
                reason=self.reason,
                arm_protocol='ARM_ACK_V1',
                arm_lease_id=self.arm_lease_id,
                people_motion_profile=self.people_profile.status(),
                pose=self.pose,
                planned=self.planned_command,
                permitted=output,
                sent=[driver.get('vx_sent'), driver.get('vy_sent'), driver.get('wz_sent')],
                measured=self.measured,
                driver=driver,
                cloud_age_s=native.get('cloud_age_s'),
                odom_age_s=native.get('odom_age_s'),
                obstacle_age_s=native.get('obstacle_age_s'),
                costmap_age_s=native.get('costmap_age_s'),
                blocking=native,
                latched_fault=self.latch_reason or None,
                fault_detail=self.fault_detail,
                hold_reason=self.hold_reason,
                hold_detail=self.hold_detail,
                motion_response=self.response.status(),
                motion_recovery=budget.status(),
                velocity_chain=self.velocity_diagnostics(),
                latest_nav2_warning=self.nav_warning,
                heartbeat_protocol='GUARD_ACK_V2',
                operator_link=self.operator_link.status(now),
                operator_heartbeat_stamp_ns=self.heartbeat_stamp,
                operator_heartbeat_age_s=now - self.heartbeat_time,
                operator_heartbeat_accepted=self.accepted,
                operator_heartbeat_rejected=self.rejected,
            )
            publish_json(self.status_pub, state)
            self.log.write('MOTION_STATUS', **state)
            self.last_status = now
        if self.reason != self.last_reason:
            if (
                now - self.last_reason_log > 1.0
                or self.latch_reason
                or self.hold_reason
                or self.reason == 'LAPTOP_HEARTBEAT_LOST'
            ):
                self.get_logger().info(self.reason)
                self.last_reason_log = now
            self.last_reason = self.reason


def main():
    rclpy.init()
    node = Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.send((0.0, 0.0, 0.0))
        node.log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
