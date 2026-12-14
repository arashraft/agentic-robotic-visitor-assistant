#!/usr/bin/env python3
"""Stationary camera-to-camera calibration; no motor or goal interfaces.

Generate/print the provided ArUco target at actual size. Hold it still in both
cameras, then move it to at least twelve different positions/tilts. Repeat after
either camera is remounted. Default black-square side is 150 mm.
"""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/go1_navigation/scripts'))
from embedding_geometry import image_array, camera_matrix, validate_transform


def tag_svg(path):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 7, 6)
    cells = []
    for y in range(6):
        for x in range(6):
            if marker[y, x] == 0:
                cells.append(f'<rect x="{30+x*25}" y="{45+y*25}" width="25" height="25"/>')
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">'
        '<rect width="210" height="297" fill="white"/><g fill="black">'
        + ''.join(cells)
        + '</g><text x="12" y="218" font-size="5">Print actual size: black square = 150 mm</text>'
        '<text x="12" y="229" font-size="4">DICT_4X4_50, ID 7. Measure with a ruler.</text></svg>'
    )


def board_pose(image, k, dist, detector, size):
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return None
    hits = [c for c, i in zip(corners, ids.ravel()) if i == 7]
    if len(hits) != 1:
        return None
    pts = hits[0].reshape(4, 2).astype(np.float64)
    if min(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)) < 45:
        return None
    s = size / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
    ok, rv, tv = cv2.solvePnP(obj, pts, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or tv[2, 0] <= 0.2:
        return None
    predicted, _ = cv2.projectPoints(obj, rv, tv, k, dist)
    error = float(np.sqrt(np.mean((predicted.reshape(-1, 2) - pts) ** 2)))
    if error > 1.2:
        return None
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(rv)[0]
    t[:3, 3] = tv.ravel()
    return t, error


def delta(a, b):
    return (
        np.linalg.norm(a[:3, 3] - b[:3, 3]),
        Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--make-target', type=Path)
    p.add_argument('--size', type=float, default=0.15)
    p.add_argument('--serial', default='')
    p.add_argument('--seconds', type=float, default=180.0)
    p.add_argument('--output', type=Path, default=ROOT / 'config/realsense_extrinsics.json')
    p.add_argument('--preview', action='store_true')
    a = p.parse_args()
    if a.make_target:
        tag_svg(a.make_target)
        print('Print at ACTUAL SIZE and measure the black square: ' + str(a.make_target))
        return
    if not 0.05 <= a.size <= 0.5:
        p.error('--size is the measured black-square width in meters')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo
    from realsense_source import RealSenseSource

    rclpy.init()
    node = Node('people_camera_calibration')
    images = deque(maxlen=5)
    info = [None]
    node.create_subscription(
        Image, '/zed/zed_node/rgb/color/rect/image', images.append, qos_profile_sensor_data
    )
    node.create_subscription(
        CameraInfo,
        '/zed/zed_node/rgb/color/rect/camera_info',
        lambda m: info.__setitem__(0, m),
        qos_profile_sensor_data,
    )
    real = RealSenseSource(a.serial)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    samples = []
    last_pose = None
    last_accepted = None
    stable_since = None
    used = -1
    meta = None
    start = time.monotonic()
    last_print = 0.0
    print(
        'No robot commands. Keep robot standing and stationary. Hold target still at different locations visible in BOTH cameras.',
        flush=True,
    )
    try:
        while time.monotonic() - start < a.seconds and len(samples) < 12:
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            if not images or info[0] is None:
                continue
            msg = images[-1]
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if stamp == used:
                continue
            used = stamp
            try:
                rs = real.nearest(stamp, 0.08)
            except ValueError:
                continue
            k = camera_matrix(info[0])
            zed = image_array(msg)
            zp = board_pose(zed, k, np.zeros(5), detector, a.size)
            rp = board_pose(rs['color'], rs['k'], rs['distortion'], detector, a.size)
            if a.preview:
                view = np.hstack([cv2.resize(zed, (640, 400)), cv2.resize(rs['color'], (640, 400))])
                cv2.putText(
                    view, f'Accepted views: {len(samples)}/12', (20, 30), 0, 0.8, (0, 255, 0), 2
                )
                cv2.imshow('Camera calibration', view)
                if cv2.waitKey(1) & 255 == ord('q'):
                    break
            if zp is None or rp is None:
                stable_since = None
                last_pose = None
                continue
            current = zp[0]
            if (
                last_pose is None
                or delta(last_pose, current)[0] > 0.015
                or delta(last_pose, current)[1] > 0.05
            ):
                stable_since = now
            last_pose = current
            if stable_since is None or now - stable_since < 0.3:
                continue
            if last_accepted is not None:
                d, ang = delta(last_accepted, current)
                if d < 0.07 and ang < 0.14:
                    continue
            transform = validate_transform(zp[0] @ np.linalg.inv(rp[0]))
            samples.append(transform)
            last_accepted = current.copy()
            stable_since = None
            meta = dict(
                serial=rs['serial'],
                zed_frame=msg.header.frame_id,
                zed_size=[msg.width, msg.height],
                rs_size=[rs['width'], rs['height']],
                zed_k=k.tolist(),
                rs_k=rs['k'].tolist(),
                rs_distortion=rs['distortion'].tolist(),
                marker_side_m=a.size,
            )
            print(
                f'Accepted {len(samples)}/12 views. Move the target to another position/tilt and hold.',
                flush=True,
            )
        if len(samples) < 12:
            raise RuntimeError('Not enough stable shared views. No calibration was replaced.')
        translations = np.array([s[:3, 3] for s in samples])
        rotations = Rotation.from_matrix(np.array([s[:3, :3] for s in samples]))
        r = rotations.mean()
        t = np.median(translations, axis=0)
        te = np.linalg.norm(translations - t, axis=1)
        re = (r.inv() * rotations).magnitude()
        if max(te) > 0.025 or max(re) > math.radians(2):
            raise RuntimeError(
                f'Inconsistent views: max {max(te):.3f} m, {math.degrees(max(re)):.2f} degrees. Repeat calibration; nothing replaced.'
            )
        result = np.eye(4)
        result[:3, :3] = r.as_matrix()
        result[:3, 3] = t
        meta.update(
            zed_from_realsense=result.tolist(),
            samples=len(samples),
            created_unix_s=time.time(),
            max_translation_spread_m=float(max(te)),
            max_rotation_spread_deg=float(math.degrees(max(re))),
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        temp = a.output.with_suffix('.json.tmp')
        temp.write_text(json.dumps(meta, indent=2) + '\n')
        os.replace(temp, a.output)
        print('CALIBRATION SAVED: ' + str(a.output))
    finally:
        real.close()
        node.destroy_node()
        rclpy.try_shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
