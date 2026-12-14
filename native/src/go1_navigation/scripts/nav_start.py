#!/usr/bin/python3
"""Configure and activate Nav2 after the actual camera/body chain is ready."""
import json
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav2_msgs.srv import ManageLifecycleNodes
from lifecycle_msgs.srv import GetState
from nav_common import NS, publish_json, Journal


class Start(Node):
    def __init__(self):
        super().__init__('nav_start')
        self.health = {}
        self.start_future = None
        self.done = False
        self.error = None
        self.states = {}
        self.futures = {}
        self.last_query = -1e9
        self.last_reason = None
        self.journal = Journal('nav_start')
        self.client = self.create_client(
            ManageLifecycleNodes, NS + 'lifecycle_manager/manage_nodes'
        )
        self.pub = self.create_publisher(String, NS + 'nav_status', 1)
        self.state_clients = {
            name: self.create_client(GetState, NS + name + '/get_state')
            for name in (
                'planner_server',
                'controller_server',
                'behavior_server',
                'velocity_smoother',
            )
        }
        self.create_subscription(String, NS + 'perception_status', self.perception, 1)
        self.create_timer(0.25, self.tick)

    def perception(self, msg):
        try:
            self.health = json.loads(msg.data)
            self.health_time = time.monotonic()
        except ValueError:
            pass

    def tick(self):
        now = time.monotonic()
        ready = self.health.get('ok') and now - getattr(self, 'health_time', -1e9) < 0.5
        if (
            self.start_future is None
            and self.error is None
            and ready
            and self.client.service_is_ready()
        ):
            request = ManageLifecycleNodes.Request()
            request.command = 0
            self.start_future = self.client.call_async(request)
        if (
            self.start_future is not None
            and self.start_future.done()
            and not self.done
            and self.error is None
        ):
            try:
                self.done = bool(self.start_future.result().success)
                if not self.done:
                    self.error = 'NAV2_STARTUP_FAILED: see Nav2 error in launch.log'
            except Exception as exc:
                self.error = str(exc)
        if self.done:
            for name, future in list(self.futures.items()):
                if future.done():
                    try:
                        self.states[name] = (now, future.result().current_state.id)
                    except Exception:
                        self.states[name] = (now, -1)
                    del self.futures[name]
            if now - self.last_query > 0.5:
                for name, client in self.state_clients.items():
                    if name not in self.futures and client.service_is_ready():
                        self.futures[name] = client.call_async(GetState.Request())
                self.last_query = now
        ok = self.done and all(
            now - self.states.get(name, (-1e9, 0))[0] < 2.0 and self.states[name][1] == 3
            for name in self.state_clients
        )
        reason = self.error or (
            'NAV_READY'
            if ok
            else (
                'CHECKING_NAV2_LIFECYCLE'
                if self.done
                else 'WAITING: ' + str(self.health.get('reason', 'ZED'))
            )
        )
        publish_json(
            self.pub, dict(ok=ok, reason=reason, states={k: v[1] for k, v in self.states.items()})
        )
        if reason != self.last_reason:
            self.get_logger().info(reason)
            self.journal.write('STATE', ok=ok, reason=reason)
            self.last_reason = reason


def main():
    rclpy.init()
    node = Start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.journal.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
