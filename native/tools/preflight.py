#!/usr/bin/python3
"""Read-only package, plugin, configuration, process and transport preflight."""
import argparse
from pathlib import Path
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--build-only', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    from catkin_pkg.package import parse_package

    parse_package(str(root / 'src/go1_navigation/package.xml')).validate()
    from ament_index_python.packages import get_package_share_directory, get_package_prefix

    errors = []
    from dds_transport import validate

    try:
        validate(root)
    except Exception as e:
        errors.append('ROS transport: ' + str(e))
    packages = {
        'rmw_fastrtps_cpp': None,
        'zed_wrapper': None,
        'zed_description': None,
        'nav2_planner': 'planner_server',
        'nav2_controller': 'controller_server',
        'nav2_behaviors': 'behavior_server',
        'nav2_lifecycle_manager': 'lifecycle_manager',
        'nav2_velocity_smoother': 'velocity_smoother',
        'nav2_common': None,
    }
    for name, exe in packages.items():
        try:
            prefix = Path(get_package_prefix(name))
            if exe and not (prefix / 'lib' / name / exe).is_file():
                errors.append('Missing executable: ' + name + '/' + exe)
        except Exception:
            errors.append('Missing ROS package ' + name)
    for package, plugins in {
        'nav2_smac_planner': ['nav2_smac_planner/SmacPlanner2D'],
        'nav2_mppi_controller': ['nav2_mppi_controller::MPPIController'],
        'nav2_behaviors': ['nav2_behaviors/Spin'],
    }.items():
        try:
            available = set()
            for file in Path(get_package_share_directory(package)).rglob('*.xml'):
                for c in ET.parse(file).iter('class'):
                    available.update((c.get('name'), c.get('type')))
            errors.extend('Missing installed plugin ' + x for x in plugins if x not in available)
        except Exception as e:
            errors.append(package + ': ' + str(e))
    try:
        common = Path(get_package_share_directory('zed_wrapper')) / 'config/common_stereo.yaml'
        text = common.read_text()
        for key in (
            'floor_alignment',
            'point_cloud_res',
            'area_memory',
            'publish_roi_mask',
            'manual_polygon',
            'od_enabled',
            'enable_tracking',
            'prediction_timeout',
            'allow_reduced_precision_inference',
        ):
            if key not in text:
                errors.append('Installed ZED wrapper lacks required parameter ' + key)
    except Exception as e:
        errors.append('ZED config check: ' + str(e))
    sdk = Path('/mnt/nvme/ros_ws/go1_ws/src/unitree_ros/utils/unitree_legged_sdk')
    if not (sdk / 'lib/cpp/arm64/libunitree_legged_sdk.a').exists():
        errors.append('Installed Unitree SDK arm64 library missing')
    if not args.build_only:
        try:
            subprocess.run(
                [sys.executable, str(root / 'tools/verify_build.py')], check=True, timeout=10
            )
        except Exception as e:
            errors.append('Native gate/build verification: ' + str(e))
        for file in (root / 'src/go1_navigation/config').iterdir():
            installed = root / 'install/go1_navigation/share/go1_navigation/config' / file.name
            if not installed.exists() or file.read_bytes() != installed.read_bytes():
                errors.append('Rebuild after config change: ' + file.name)
        if not errors:
            try:
                subprocess.run(
                    [sys.executable, str(root / 'tools/runtime_check.py')], check=True, timeout=20
                )
            except Exception as e:
                errors.append('Installed runtime: ' + str(e))
        for port in (8090, 41001):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.bind(('0.0.0.0', port))
            except OSError:
                errors.append('UDP port %d is in use; stop old robot/goal processes first' % port)
            finally:
                sock.close()
        processes = subprocess.run(
            ['ps', '-eo', 'pid,args'], capture_output=True, text=True, check=True
        ).stdout
        for line in processes.splitlines():
            if any(
                s in line
                for s in (
                    '/go1_goal_driver',
                    '/go1_driver',
                    '/unitree_driver',
                    '/lease_bridge.py',
                    '/supervisor_node.py',
                )
            ):
                if 'preflight.py' not in line:
                    errors.append('Old motor/guard process: ' + line.strip())
        try:
            import rclpy

            rclpy.init()
            node = rclpy.create_node('go1_v5_preflight')
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
            for name, ns in node.get_node_names_and_namespaces():
                if ns in ('/go1_nav', '/go1_nav3', '/go1_nav4', '/go1_nav5') or (
                    name == 'zed_node' and ns == '/zed'
                ):
                    errors.append('Old ROS node ' + ns + '/' + name + '; stop its launcher first')
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception as e:
            errors.append('ROS discovery: ' + str(e))
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        print('Missing dependencies: bash tools/install_dependencies.sh', file=sys.stderr)
        raise SystemExit(1)
    print(
        'NAVIGATION PREFLIGHT PASS: actual installed Humble plugins and ZED capabilities verified'
    )


if __name__ == '__main__':
    main()
