"""Compose the camera, Nav2, mapping and guarded Go1 driver for one managed run."""

from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, EmitEvent
from launch.events import Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    share = Path(get_package_share_directory('go1_navigation'))
    params = RewrittenYaml(
        source_file=str(share / 'config/nav2.yaml'),
        root_key='go1_nav5',
        param_rewrites={},
        convert_types=True,
    )
    common = dict(
        namespace='go1_nav5',
        output='screen',
        emulate_tty=True,
        sigterm_timeout='10',
        sigkill_timeout='5',
    )
    nodes = [
        Node(
            package='go1_navigation',
            executable='go1_driver',
            name='go1_driver',
            parameters=[
                {
                    'enable_motors': ParameterValue(
                        LaunchConfiguration('enable_motors'), value_type=bool
                    ),
                    'start_already_standing': True,
                    'sit_on_shutdown': True,
                }
            ],
            **common,
        )
    ]
    for executable in ('zed_adapter.py', 'lease_bridge.py', 'nav_start.py'):
        parameters = [{'managed_camera_startup': True}] if executable == 'zed_adapter.py' else []
        nodes.append(
            Node(package='go1_navigation', executable=executable, parameters=parameters, **common)
        )
    camera_common = {**common, 'sigterm_timeout': '18'}
    nodes.append(
        Node(package='go1_navigation', executable='zed_camera_supervisor.py', **camera_common)
    )
    nodes.append(
        Node(
            package='go1_navigation',
            executable='live_world',
            name='live_world',
            parameters=[params],
            **common,
        )
    )
    for package, exe in (
        ('nav2_planner', 'planner_server'),
        ('nav2_controller', 'controller_server'),
        ('nav2_behaviors', 'behavior_server'),
        ('nav2_velocity_smoother', 'velocity_smoother'),
        ('nav2_lifecycle_manager', 'lifecycle_manager'),
    ):
        remaps = [('cmd_vel', '/go1_nav5/cmd_vel_planned')]
        if exe == 'velocity_smoother':
            remaps += [('cmd_vel_smoothed', '/go1_nav5/cmd_vel_smoothed')]
        nodes.append(
            Node(
                package=package,
                executable=exe,
                name=exe,
                parameters=[params],
                remappings=remaps,
                **common,
            )
        )
    actions = [DeclareLaunchArgument('enable_motors', default_value='false')]
    requested = False

    def critical_exit(event, context):
        nonlocal requested
        if requested or context.is_shutdown:
            return []
        requested = True
        return [
            EmitEvent(
                event=Shutdown(reason='Critical navigation process exited; inspect launch.log')
            )
        ]

    for n in nodes:
        actions.append(RegisterEventHandler(OnProcessExit(target_action=n, on_exit=critical_exit)))
    return LaunchDescription(actions + nodes)
