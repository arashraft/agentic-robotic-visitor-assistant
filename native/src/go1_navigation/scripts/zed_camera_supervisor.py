#!/usr/bin/python3
"""Own the native camera launch; bounded restarts only before origin commit.

No motor publisher/client. The separate Go1 driver remains alive at zero.
After calibration this supervisor monitors its child, but will never restart it.
"""
import json
import time
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String
from std_srvs.srv import Trigger
from nav_common import NS, Journal, publish_json
from zed_startup import CameraProcess, StartupRecovery, stationary_driver


class CameraSupervisor(Node):
    def __init__(self):
        super().__init__('zed_camera_supervisor')
        self.child = CameraProcess(['ros2', 'launch', 'go1_navigation', 'camera.launch.py'])
        self.journal = Journal('zed_camera_startup')
        self.driver_status, self.driver_time = {}, -1e9
        self.health, self.health_time = {}, -1e9
        self.committed = False
        self.phase = 'WAITING_SETTLED_DRIVER'
        self.generation = self.restarts = 0
        self.stable_since = self.cooldown_since = None
        self.error = None
        self.last_report = -1e9
        self.previous_state = None
        self.status_pub = self.create_publisher(String, NS + 'camera_startup_status', 1)
        self.create_subscription(String, NS + 'driver_status', self.driver, 1)
        self.create_subscription(String, NS + 'perception_status', self.perception, 1)
        self.create_service(Trigger, NS + 'restart_startup_camera', self.restart)
        self.create_timer(0.1, self.tick)

    def driver(self, msg):
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                self.driver_status, self.driver_time = data, time.monotonic()
        except ValueError:
            pass

    def perception(self, msg):
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                self.health, self.health_time = data, time.monotonic()
                # Latch, even if a later stale-health packet says false.
                self.committed |= data.get('floor_calibrated') is True
        except ValueError:
            pass

    def restart(self, request, response):
        now = time.monotonic()
        recovery = self.health.get('startup_recovery') or {}
        permitted = (
            not self.committed
            and not self.error
            and self.phase == 'RUNNING'
            and self.restarts < StartupRecovery.MAX_RESTARTS
            and now - self.health_time < 0.5
            and self.health.get('floor_calibrated') is False
            and recovery.get('stage') == 'RESTART_PENDING'
            and recovery.get('generation') == self.generation
            and stationary_driver(self.driver_status, now - self.driver_time)
        )
        if not permitted:
            response.success = False
            response.message = 'Startup camera restart interlock refused: ' + self.phase
            self.journal.write('CAMERA_RESTART_REFUSED', phase=self.phase, committed=self.committed)
            return response
        self.restarts += 1
        self.phase = 'STOPPING'
        self.child.stop(now)
        self.journal.write(
            'CAMERA_RESTART_ACCEPTED',
            generation=self.generation,
            next_generation=self.generation + 1,
            cause=recovery.get('cause'),
        )
        response.success = True
        response.message = json.dumps(dict(generation=self.generation + 1))
        return response

    def tick(self):
        now = time.monotonic()
        stopped = stationary_driver(self.driver_status, now - self.driver_time)
        if self.phase == 'WAITING_SETTLED_DRIVER':
            self.stable_since = (
                (now if self.stable_since is None else self.stable_since) if stopped else None
            )
            if self.stable_since is not None and now - self.stable_since >= 1.0:
                self.launch_camera()
        elif self.phase == 'STOPPING':
            if self.child.stopped(now):
                self.phase = 'COOLDOWN'
                self.cooldown_since = now
            elif now - self.child.stopping_since > 13.0:
                self.error = 'CAMERA_PROCESS_WOULD_NOT_EXIT'
        elif self.phase == 'COOLDOWN':
            if now - self.cooldown_since >= 2.0 and stopped:
                self.launch_camera()
        elif self.phase == 'RUNNING' and self.child.leader_exited():
            self.error = 'CAMERA_LAUNCH_EXITED'
        if self.error:
            self.phase = 'FAILED'
        state = dict(
            phase=self.phase,
            generation=self.generation,
            restarts=self.restarts,
            origin_committed=self.committed,
            error=self.error,
            restart_permitted=(
                not self.committed
                and not self.error
                and self.phase == 'RUNNING'
                and self.restarts < StartupRecovery.MAX_RESTARTS
                and now - self.health_time < 0.5
                and self.health.get('floor_calibrated') is False
                and stopped
                and (self.health.get('startup_recovery') or {}).get('stage') == 'RESTART_PENDING'
                and (self.health.get('startup_recovery') or {}).get('generation') == self.generation
            ),
            driver_stationary=bool(stopped),
            revision='ZED_STARTUP_RECOVERY_V1',
            diagnostics_revision='STARTUP_LINK_DIAGNOSTICS_V2',
            driver_status_age_s=(
                round(now - self.driver_time, 3) if self.driver_time > -1e8 else None
            ),
            perception_status_age_s=(
                round(now - self.health_time, 3) if self.health_time > -1e8 else None
            ),
            driver_posture_ready=self.driver_status.get('posture_ready'),
            driver_body_stationary=self.driver_status.get('body_stationary'),
            driver_fault=self.driver_status.get('fault'),
        )
        publish_json(self.status_pub, state)
        signature = (self.phase, self.generation, self.error)
        if signature != self.previous_state or now - self.last_report >= 2.0:
            self.journal.write('CAMERA_STARTUP', **state)
            self.last_report = now
        if signature != self.previous_state:
            self.get_logger().info('CAMERA_STARTUP ' + json.dumps(state))
            self.previous_state = signature
        if self.error:
            # Main launch stops the other critical nodes and the driver performs
            # its existing shutdown. No surprise camera restart during motion.
            raise RuntimeError(self.error)

    def launch_camera(self):
        if self.committed:
            raise RuntimeError('Cannot restart camera after origin commit')
        self.child.start()
        self.generation += 1
        self.phase = 'RUNNING'

    def close_camera(self):
        self.child.stop(time.monotonic())
        end = time.monotonic() + 13.0
        while time.monotonic() < end:
            if self.child.stopped(time.monotonic()):
                return
            time.sleep(0.05)
        self.journal.write('CAMERA_CLEANUP_INCOMPLETE')


def main():
    rclpy.init()
    node = None
    try:
        node = CameraSupervisor()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close_camera()
            node.journal.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
