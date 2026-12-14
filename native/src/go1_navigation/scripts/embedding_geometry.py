"""Image association helpers. Optical coordinates: right, down, forward."""

import math
import numpy as np


def camera_matrix(info):
    # Rectified images use P, not distortion from the original imager.
    p = np.asarray(info.p, dtype=float).reshape(3, 4)
    return p[:, :3]


def box_of(obj):
    p = np.asarray([v.kp for v in obj.bounding_box_2d.corners], dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return None
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    if np.any(hi - lo < 1):
        return None
    return [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]


def owners(u, v, boxes, head_fraction=0.55):
    return [
        b['id']
        for b in boxes
        if b['box'][0] <= u <= b['box'][2]
        and b['box'][1] <= v <= b['box'][1] + head_fraction * (b['box'][3] - b['box'][1])
    ]


def project(point, transform, k):
    q = np.asarray(transform)[:3, :3] @ np.asarray(point) + np.asarray(transform)[:3, 3]
    if not np.isfinite(q).all() or q[2] <= 0.1:
        return None
    h = np.asarray(k) @ q
    return float(h[0] / h[2]), float(h[1] / h[2]), float(q[2])


def validate_transform(value):
    t = np.asarray(value, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError('Invalid extrinsic matrix')
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid homogeneous matrix')
    r = t[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or abs(np.linalg.det(r) - 1) > 1e-4:
        raise ValueError('Extrinsic rotation is not rigid')
    if np.linalg.norm(t[:3, 3]) > 1.5:
        raise ValueError('Implausible camera separation')
    return t


def image_array(msg):
    enc = msg.encoding.lower()
    channels = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4}.get(enc)
    if channels is None:
        raise ValueError('Unsupported color encoding ' + enc)
    if msg.step < msg.width * channels or len(msg.data) < msg.height * msg.step:
        raise ValueError('Invalid image stride')
    rows = np.frombuffer(msg.data, dtype=np.uint8, count=msg.height * msg.step).reshape(
        msg.height, msg.step
    )
    img = rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels)[:, :, :3]
    if enc.startswith('rgb'):
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def crop_box(image, box):
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    if not all(math.isfinite(x) for x in box):
        raise ValueError('Nonfinite body box')
    # SDK boxes and color images must have the same native resolution. Do not
    # silently rescale boxes: a resolution mismatch could assign another face.
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        raise ValueError('Body box outside RGB resolution')
    x0, y0 = int(x0), int(y0)
    x1, y1 = int(x1), int(y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Empty body crop')
    return image[y0:y1, x0:x1].copy()
