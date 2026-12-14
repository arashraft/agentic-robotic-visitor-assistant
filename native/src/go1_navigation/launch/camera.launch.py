"""Camera-only launch; mount measured at stereo lens midpoint. No Unitree.

Resolve the camera_link lever arm from the installed camera URDF, rather than
applying a lens-centre measurement to the bottom mounting-hole frame.
"""

from pathlib import Path
import math
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def matrix(xyz, rpy):
    values = np.asarray(list(xyz) + list(rpy), dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('Invalid mounting pose')
    roll, pitch, yaw = values[3:]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    result = np.eye(4)
    result[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    result[:3, 3] = values[:3]
    return result


def rpy_from_matrix(m):
    r = m[:3, :3]
    pitch = math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0]))
    if abs(math.cos(pitch)) < 1e-6:
        raise ValueError('Unsupported near-vertical mounting orientation')
    return [math.atan2(r[2, 1], r[2, 2]), pitch, math.atan2(r[1, 0], r[0, 0])]


def camera_link_from_lens_measurement(xml, xyz, rpy):
    root = ET.fromstring(xml)
    joints = {}
    for j in root.findall('joint'):
        child = j.find('child')
        parent = j.find('parent')
        if child is None or parent is None:
            continue
        name = child.get('link')
        if name in joints:
            raise ValueError('Multiple parents in camera URDF')
        origin = j.find('origin')
        translation = [
            float(x)
            for x in (origin.get('xyz', '0 0 0') if origin is not None else '0 0 0').split()
        ]
        rotation = [
            float(x)
            for x in (origin.get('rpy', '0 0 0') if origin is not None else '0 0 0').split()
        ]
        joints[name] = (parent.get('link'), j.get('type'), matrix(translation, rotation))

    def link_to(frame):
        result = np.eye(4)
        seen = set()
        while frame != 'zed_camera_link':
            if frame in seen or frame not in joints:
                raise ValueError('Missing/cyclic camera frame ' + frame)
            seen.add(frame)
            parent, kind, tf = joints[frame]
            if kind != 'fixed':
                raise ValueError('Camera internal joint is not fixed')
            result = tf @ result
            frame = parent
        return result

    left = link_to('zed_left_camera_frame')
    right = link_to('zed_right_camera_frame')
    if not np.allclose(left[:3, :3], right[:3, :3], atol=1e-6):
        raise ValueError('Camera-frame axes differ; inspect installed URDF before resolving mount')
    separation = left[:3, :3].T @ (left[:3, 3] - right[:3, 3])
    if not 0.10 < separation[1] < 0.14 or np.linalg.norm(separation[[0, 2]]) > 0.01:
        raise ValueError('Unexpected ZED X baseline/frame axes')
    link_mid = left.copy()
    link_mid[:3, 3] = (left[:3, 3] + right[:3, 3]) / 2
    if np.linalg.norm(link_mid[:3, 3]) > 0.3:
        raise ValueError('Unexpected camera reference offset')
    body_mid = matrix(xyz, rpy)
    body_link = body_mid @ np.linalg.inv(link_mid)
    if not np.allclose(body_link @ link_mid, body_mid, atol=1e-9):
        raise ValueError('Mount composition failed')
    return body_link, link_mid


def generate_launch_description():
    share = Path(get_package_share_directory('go1_navigation'))
    zed = Path(get_package_share_directory('zed_wrapper'))
    description = Path(get_package_share_directory('zed_description')) / 'urdf/zed_descr.urdf.xacro'
    cfg = yaml.safe_load((share / 'config/nominal_mount.yaml').read_text())
    if cfg['measurement_reference'] != 'stereo_lens_midpoint' or cfg['parent_frame'] != 'base_link':
        raise ValueError('Expected trunk-centre to stereo-lens-midpoint measurement')
    xml = subprocess.run(
        ['xacro', str(description), 'camera_name:=zed', 'camera_model:=zedx'],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout
    tf, offset = camera_link_from_lens_measurement(xml, cfg['xyz_m'], cfg['rpy_rad'])
    tf = np.linalg.inv(tf)  # Native ZED localization makes camera_link the root of the robot.
    roll, pitch, yaw = rpy_from_matrix(tf)
    return LaunchDescription(
        [
            LogInfo(
                msg='NOMINAL lens midpoint '
                + str(cfg['xyz_m'])
                + '; resolved inverse camera_link-to-body translation '
                + str(tf[:3, 3].tolist())
                + '. Mount rotation still requires calibration after remounting.'
            ),
            Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                name='go1_camera_mount',
                arguments=[
                    '--x',
                    str(tf[0, 3]),
                    '--y',
                    str(tf[1, 3]),
                    '--z',
                    str(tf[2, 3]),
                    '--roll',
                    str(roll),
                    '--pitch',
                    str(pitch),
                    '--yaw',
                    str(yaw),
                    '--frame-id',
                    'zed_camera_link',
                    '--child-frame-id',
                    'base_link',
                ],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(zed / 'launch/zed_camera.launch.py')),
                launch_arguments={
                    'camera_model': 'zedx',
                    'camera_name': 'zed',
                    'publish_tf': 'false',
                    'publish_map_tf': 'false',
                    'publish_imu_tf': 'false',
                    'ros_params_override_path': str(share / 'config/zed_navigation.yaml'),
                }.items(),
            ),
        ]
    )
