#!/usr/bin/python3
"""Update an existing laptop-leased session; never starts a motor session."""
import argparse
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically
from std_srvs.srv import Trigger
from nav_common import NS, config
from continuous_goal import validate_goal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('x', type=float, nargs='?')
    parser.add_argument('y', type=float, nargs='?')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pause', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.pause or args.resume:
        if args.x is not None or args.y is not None:
            parser.error('Pause/resume cannot include coordinates')
        kind, service, request = (
            Trigger,
            NS + ('pause_goal' if args.pause else 'resume_goal'),
            Trigger.Request(),
        )
    else:
        if args.x is None or args.y is None:
            parser.error('Provide x y, --pause, or --resume')
        try:
            validate_goal(args.x, args.y, config())
        except ValueError as exc:
            parser.error(str(exc))
        kind, service, request = (
            SetParametersAtomically,
            NS + 'set_goal',
            SetParametersAtomically.Request(),
        )
        request.parameters = [
            Parameter(name=k, value=ParameterValue(type=3, double_value=v))
            for k, v in (('x', args.x), ('y', args.y))
        ]
    rclpy.init()
    node = Node('set_goal_once')
    try:
        client = node.create_client(kind, service)
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(
                'No continuous goal session; start the laptop console and leave it open'
            )
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        if not future.done():
            raise RuntimeError('No acknowledgement; inspect the active console before retrying')
        reply = future.result()
        ok, message = (
            (reply.success, reply.message)
            if kind is Trigger
            else (reply.result.successful, reply.result.reason)
        )
        print(message, flush=True)
        if not ok:
            raise SystemExit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
