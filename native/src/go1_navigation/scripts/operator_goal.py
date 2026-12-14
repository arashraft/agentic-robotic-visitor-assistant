#!/usr/bin/env python3
"""Goal session controlled by fresh UDP heartbeats generated on the laptop."""
import argparse, json, math, signal, socket, time
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from nav_common import config, AsyncConsoleJournal
from runtime_link import ChallengeReceiver


class Console(Node):
    def __init__(self, a):
        super().__init__('goal_console')
        self.journal = AsyncConsoleJournal('console')
        self.a = a
        self.alive = True
        self.last_packet = -1e9
        self.sequence = -1
        self.goal_handle = None
        self.last_print = 0.0
        self.health = {}
        self.ever_heartbeat = False
        self.guard_state = (-1e9, {})
        self.sent_heartbeats = deque(maxlen=64)
        self.udp_received = 0
        self.ros_published = 0
        self.max_udp_gap = 0.0
        self.last_udp_gap = 0.0
        self.sequence_skips = 0
        self.link_receiver = ChallengeReceiver(a.token)
        self.link_gap_reported = False
        self.arm_request_ns = 0
        self.stage = 'WAITING_FOR_READINESS'
        self.stop_reason = ''
        self.max_callback_gap = 0.0
        self.last_callback = None
        self.arm_lease_id = None
        self.arm_ack_ns = 0
        self.arm_confirmed = False
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('0.0.0.0', 41001))
        self.sock.setblocking(False)
        self.pub = self.create_publisher(Header, '/go1_nav5/operator_heartbeat', 1)
        self.arm = self.create_client(Trigger, '/go1_nav5/arm')
        self.stop = self.create_client(Trigger, '/go1_nav5/stop')
        for topic in ('driver_status', 'perception_status', 'nav_status'):
            self.create_subscription(String, '/go1_nav5/' + topic, self.health_callback(topic), 1)
        self.create_subscription(String, '/go1_nav5/motion_status', self.status, 1)
        self.create_timer(0.05, self.heartbeat)

    def emit(self, *args, **kwargs):
        self.journal.display(*args, **kwargs)

    def health_callback(self, topic):
        def receive(m):
            self.health_msg(topic, m)

        return receive

    def health_msg(self, topic, m):
        try:
            self.health[topic] = (time.monotonic(), json.loads(m.data))
        except Exception:
            pass

    def status(self, m):
        try:
            value = json.loads(m.data)
            if not isinstance(value, dict):
                return
            if value.get('status_stamp_ns', 0) < self.guard_state[1].get('status_stamp_ns', 0):
                return
            self.guard_state = (time.monotonic(), value)
        except (ValueError, TypeError):
            return

    def diagnostics(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_print < 1.0:
            return
        self.last_print = now
        seen, state = self.guard_state
        values = dict(
            heartbeat_link=dict(
                udp_received=self.udp_received,
                ros_published=self.ros_published,
                udp_age_s=now - self.last_packet if self.ever_heartbeat else None,
                max_console_callback_gap_s=self.max_callback_gap,
                guard_accepted=state.get('operator_heartbeat_accepted'),
                guard_age_s=state.get('operator_heartbeat_age_s'),
                max_udp_gap_s=self.max_udp_gap,
                last_udp_gap_s=self.last_udp_gap,
                sequence_skips=self.sequence_skips,
                protocol='LAPTOP_ROUND_TRIP_V2',
                round_trip_rejected=self.link_receiver.rejected,
                round_trip=self.link_receiver.diagnostics(),
                operator_link=state.get('operator_link'),
                console_io=self.journal.stats(),
            ),
            stage=self.stage,
            reason=state.get('reason'),
            armed=state.get('armed'),
            arm_confirmed=self.arm_confirmed,
            arm_lease_id=self.arm_lease_id,
            latched_fault=state.get('latched_fault'),
            hold_reason=state.get('hold_reason'),
            motion_response=state.get('motion_response'),
            motion_recovery=state.get('motion_recovery'),
            velocity_chain=state.get('velocity_chain'),
            pose=state.get('pose'),
            planned=state.get('planned'),
            permitted=state.get('permitted'),
            sent=state.get('sent'),
            cloud_age_s=state.get('cloud_age_s'),
            obstacle_age_s=state.get('obstacle_age_s'),
            costmap_age_s=state.get('costmap_age_s'),
            odom_age_s=state.get('odom_age_s'),
            driver_mode=state.get('driver', {}).get('mode'),
            command_mode=state.get('driver', {}).get('cmd_mode_sent'),
            body_stationary=state.get('driver', {}).get('body_stationary'),
        )
        if hasattr(self, 'target'):
            values.update(goal=self.target, goal_revision=self.revision)
        if state.get('hold_detail'):
            values['hold_detail'] = state['hold_detail']
        if state.get('fault_detail'):
            values['fault_detail'] = state['fault_detail']
        if self.stage != 'GOAL_ACTIVE':
            values['readiness'] = {
                key: entry[1].get('reason', entry[1].get('readiness_reason'))
                for key, entry in self.health.items()
            }
        if state.get('blocking', {}).get('reason') not in (None, 'CLEAR', 'CLEAR_AT_REDUCED_SPEED'):
            values['blocking'] = state['blocking']
        if state.get('latest_nav2_warning'):
            values['nav2_warning'] = state['latest_nav2_warning']['text']
        self.emit(json.dumps(values), flush=True)
        self.journal.write('CONSOLE', **values)

    def heartbeat(self):
        now = time.monotonic()
        callback_gap = 0.0 if self.last_callback is None else now - self.last_callback
        self.max_callback_gap = max(self.max_callback_gap, callback_gap)
        self.last_callback = now
        if not self.alive:
            return
        io = self.journal.stats()
        if io['stdout']['error'] or io['journal']['error']:
            self.alive = False
            self.stop_reason = 'CONSOLE_IO_ERROR: ' + str(io)
            return
        # A transport gap pauses motion in the bridge, not this session. Drain
        # the socket even after a gap; only a recent challenge echo is fresh.
        if self.ever_heartbeat and now - self.last_packet > 0.60 and not self.link_gap_reported:
            self.link_gap_reported = True
            self.journal.write(
                'HEARTBEAT_GAP',
                udp_age_s=now - self.last_packet,
                udp_received=self.udp_received,
                ros_published=self.ros_published,
                max_console_callback_gap_s=self.max_callback_gap,
                callback_gap_s=callback_gap,
                guard=self.guard_state[1].get('operator_heartbeat_age_s'),
                timeout_kind='CONSOLE_CALLBACK_GAP' if callback_gap > 0.20 else 'UDP_RECEIVE_GAP',
                console_io=io,
                max_udp_gap_s=self.max_udp_gap,
                sequence_skips=self.sequence_skips,
            )
        fresh_packet = False
        for _ in range(256):
            try:
                data, peer = self.sock.recvfrom(256)
            except BlockingIOError:
                break
            except OSError as exc:
                self.journal.write('HEARTBEAT_SOCKET_ERROR', error=str(exc))
                break
            received = time.monotonic()
            accepted, reply = self.link_receiver.receive(data, peer, received)
            if reply is not None:
                try:
                    self.sock.sendto(reply, peer)
                except (BlockingIOError, OSError):
                    pass  # retry handshake on next packet
            if accepted:
                if self.ever_heartbeat:
                    self.last_udp_gap = received - self.last_packet
                    self.max_udp_gap = max(self.max_udp_gap, self.last_udp_gap)
                    self.sequence_skips += max(0, self.link_receiver.sequence - self.sequence - 1)
                self.sequence = self.link_receiver.sequence
                self.last_packet = received
                self.ever_heartbeat = True
                fresh_packet = True
                self.udp_received += 1
                if self.link_gap_reported:
                    self.journal.write('HEARTBEAT_TRANSPORT_RETURNED', gap_s=self.last_udp_gap)
                    self.link_gap_reported = False
        if self.alive and fresh_packet:
            m = Header()
            m.stamp = self.get_clock().now().to_msg()
            m.frame_id = 'laptop_live_v2'
            self.pub.publish(m)
            stamp_ns = int(m.stamp.sec) * 1000000000 + int(m.stamp.nanosec)
            self.sent_heartbeats.append((stamp_ns, time.monotonic()))
            self.ros_published += 1

    def spin_until(self, predicate, timeout):
        deadline = time.monotonic() + timeout
        while self.alive and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.diagnostics()
            if not self.alive:
                break
            self.check_latched_fault()
            if predicate():
                return
        self.diagnostics(force=True)
        raise RuntimeError(
            (self.stop_reason or 'Laptop heartbeat lost/session stopped')
            if not self.alive
            else 'Wait timed out in ' + self.stage + '; inspect console diagnostics above'
        )

    def check_latched_fault(self):
        seen, state = self.guard_state
        if time.monotonic() - seen < 0.6 and state.get('latched_fault'):
            if getattr(self, 'started', False):
                self.publish_permit(False)  # runtime_hold reports it; keep session/models alive
                return
            raise RuntimeError(
                'Latched fault: '
                + state['latched_fault']
                + '; restart the main run_nav.sh launch before another goal; details='
                + json.dumps(state.get('fault_detail'))
            )

    def guard_heartbeat_ready(self):
        now = time.monotonic()
        seen, state = self.guard_state
        if state and state.get('heartbeat_protocol') != 'GUARD_ACK_V2':
            raise RuntimeError('Unexpected supervisor heartbeat protocol')
        if (
            not self.alive
            or not self.ever_heartbeat
            or now - self.last_packet >= 0.2
            or now - seen >= 0.35
        ):
            return False
        if self.pub.get_subscription_count() < 1:
            return False
        stamp = state.get('operator_heartbeat_stamp_ns')
        age = state.get('operator_heartbeat_age_s')
        if (
            not isinstance(age, (int, float))
            or not math.isfinite(age)
            or not 0 <= age + (now - seen) < 0.3
        ):
            return False
        # Exact timestamp acknowledgement ties this status to a heartbeat
        # this session actually published, not a previous console's lease.
        return any(
            stamp == sent_stamp and 0 <= now - sent_time < 0.3
            for sent_stamp, sent_time in self.sent_heartbeats
        )

    def accept_arm_response(self, response):
        if not response.success:
            raise RuntimeError('Arm refused: ' + response.message)
        try:
            ack = json.loads(response.message)
            lease = ack['lease_id']
            stamp = ack['acknowledged_ns']
            if (
                ack['protocol'] != 'ARM_ACK_V1'
                or not isinstance(lease, str)
                or len(lease) != 32
                or any(c not in '0123456789abcdef' for c in lease)
                or not isinstance(stamp, int)
                or stamp <= 0
            ):
                raise ValueError('invalid acknowledgement')
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(
                'ARM_PROTOCOL_MISMATCH: rebuild and restart the navigation service before following'
            ) from exc
        self.arm_lease_id = lease
        self.arm_ack_ns = stamp
        self.arm_confirmed = False

    def lease_state_matches(self, state):
        if self.arm_lease_id is None:
            raise RuntimeError('LEASE_NOT_CONFIRMED')
        if (
            state.get('arm_protocol') != 'ARM_ACK_V1'
            or state.get('arm_lease_id') != self.arm_lease_id
        ):
            # During startup only, wait past queued statuses produced before
            # the server accepted this arm. No mission permission is sent yet.
            if not self.arm_confirmed and state.get('status_stamp_ns', 0) < self.arm_ack_ns:
                return False
            raise RuntimeError('LEASE_ID_CHANGED: supervisor restarted or another session armed')
        if state.get('armed') is False:
            raise RuntimeError('Lease disarmed: ' + str(state.get('reason')))
        return state.get('armed') is True

    def guard_arm_ready(self):
        seen, state = self.guard_state
        if not self.lease_state_matches(state):
            return False
        if time.monotonic() - seen >= 0.30 or not self.guard_heartbeat_ready():
            return False
        self.arm_confirmed = True
        return True

    def goal_finished(self, done):
        self.lease_state_matches(self.guard_state[1])
        return done.done()

    def ready(self):
        now = time.monotonic()
        return (
            self.ever_heartbeat
            and now - self.last_packet < 0.2
            and all(
                now - self.health.get(t, (-1e9, {}))[0] < 0.6 and self.health[t][1].get(k, False)
                for t, k in (
                    ('driver_status', 'posture_ready'),
                    ('perception_status', 'ok'),
                    ('nav_status', 'ok'),
                )
            )
        )

    def close(self):
        self.alive = False
        if self.stop.service_is_ready():
            f = self.stop.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(self, f, timeout_sec=1.0)
        if self.goal_handle is not None and self.goal_handle.accepted:
            f = self.goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, f, timeout_sec=1.0)
        self.sock.close()
        self.journal.close()
