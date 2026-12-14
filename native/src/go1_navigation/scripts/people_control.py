#!/usr/bin/python3
"""Small client for a running people session; the laptop lease stays required."""
import argparse
import json
import rclpy
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically
from std_srvs.srv import Trigger
from nav_common import NS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('list', 'discover', 'hold'):
        commands.add_parser(name)
    find = commands.add_parser('find')
    find.add_argument('person')
    label = commands.add_parser('label')
    label.add_argument('person')
    label.add_argument(
        '--role', choices=['visitor', 'supervisor_1', 'supervisor_2'], default='visitor'
    )
    label.add_argument('--name', default='')
    label.add_argument('--expertise', default='')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('people_control_client')
    try:
        listing = args.command == 'list'
        service = Trigger if listing else SetParametersAtomically
        client = node.create_client(
            service, NS + ('people_directory' if listing else 'people_control')
        )
        if not client.wait_for_service(timeout_sec=4.0):
            raise RuntimeError('Start the people laptop console and leave it open')
        request = service.Request()
        if not listing:
            values = {k: str(v) for k, v in vars(args).items() if k != 'command'}
            values['command'] = args.command.upper()
            request.parameters = [
                Parameter(name=k, value=ParameterValue(type=4, string_value=v))
                for k, v in values.items()
            ]
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        if not future.done():
            raise RuntimeError('People session did not acknowledge the request')
        response = future.result()
        ok = response.success if listing else response.result.successful
        text = response.message if listing else response.result.reason
        if not ok:
            raise RuntimeError(text)
        try:
            print(json.dumps(json.loads(text), indent=2))
        except ValueError:
            print(text)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
