"""OSNet + SCRFD + ArcFace inference; neural networks execute in TensorRT.

Input transforms and SCRFD decoding follow the upstream model contracts.
Small crop resize/alignment and tiny gallery dot products intentionally use
NumPy/OpenCV CPU code; transferring those few pixels/vectors adds overhead.
"""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from embedding_models import Models
from people_core import normalized
from recognition_profile import GPU_PROFILE, model_key


ARCFACE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    np.float64,
)


def similarity_transform(source, target=ARCFACE_POINTS):
    """Least-squares orientation-preserving 2D similarity, all five landmarks."""
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError('INVALID_FACE_LANDMARKS')
    x = source - source.mean(axis=0)
    y = target - target.mean(axis=0)
    variance = np.sum(x * x)
    if variance < 1e-8:
        raise ValueError('DEGENERATE_FACE_LANDMARKS')
    u, s, vt = np.linalg.svd(x.T @ y)
    d = np.ones(2)
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1
    rotation = u @ np.diag(d) @ vt
    scale = float(s @ d) / variance
    a = scale * rotation.T
    t = target.mean(axis=0) - a @ source.mean(axis=0)
    return np.column_stack((a, t)).astype(np.float32)


def body_blob(image):
    rgb = cv2.resize(image, (128, 256))[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def decode_scrfd(outputs, names, size=640, threshold=0.50):
    if len(names) != 9:
        raise ValueError('Expected SCRFD three-level nine-output model')
    scores = []
    boxes = []
    landmarks = []
    for i, stride in enumerate((8, 16, 32)):
        score = outputs[names[i]].reshape(-1)
        offsets = outputs[names[i + 3]].reshape(-1, 4) * stride
        kps = outputs[names[i + 6]].reshape(-1, 10) * stride
        grid = np.stack(np.mgrid[: size // stride, : size // stride][::-1], axis=-1).astype(
            np.float32
        )
        centers = np.repeat((grid * stride).reshape(-1, 2), 2, axis=0)
        if len(score) != len(centers) or len(offsets) != len(centers) or len(kps) != len(centers):
            raise ValueError('SCRFD output shape mismatch')
        chosen = np.flatnonzero(score >= threshold)
        centers = centers[chosen]
        offsets = offsets[chosen]
        scores.append(score[chosen])
        boxes.append(np.column_stack((centers - offsets[:, :2], centers + offsets[:, 2:])))
        landmarks.append((kps[chosen].reshape(-1, 5, 2) + centers[:, None, :]).reshape(-1, 10))
    scores = np.concatenate(scores)
    boxes = np.concatenate(boxes)
    landmarks = np.concatenate(landmarks)
    if not len(scores):
        return np.empty((0, 15), np.float32)
    # SCRFD upstream uses inclusive-pixel IoU for NMS.
    order = np.argsort(-scores)
    keep = []
    area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        wh = np.maximum(0, hi - lo + 1)
        intersection = wh[:, 0] * wh[:, 1]
        iou = intersection / (area[i] + area[rest] - intersection + 1e-9)
        order = rest[iou <= 0.4]
    boxes = boxes[keep]
    boxes[:, 2:] -= boxes[:, :2]
    return np.column_stack((boxes, landmarks[keep], scores[keep])).astype(np.float32)


class GpuModels(Models):
    def __init__(self, directory, engine_factory=None):
        if engine_factory is None:
            from trt_engine import Engine

            engine_factory = Engine
        cv2.setNumThreads(1)
        root = Path(directory)
        self.manifest = json.loads((root / 'manifest.json').read_text())
        self.nets = {}
        self.timings = {}
        if self.manifest.get('profile') != GPU_PROFILE:
            raise ValueError('Unexpected GPU model profile')
        self.model_key = model_key(self.manifest)
        self.body_dim = self.face_dim = 512
        self.backend = 'TENSORRT_GPU_FP16'
        self.face_net = None
        try:
            for key in ('body', 'face', 'detector'):
                entry = self.manifest[key]
                p = root / entry['engine']
                if p.parent.resolve() != root.resolve():
                    raise ValueError('Invalid engine path')
                if hashlib.sha256(p.read_bytes()).hexdigest() != entry['engine_sha256']:
                    raise RuntimeError('Engine checksum mismatch ' + key)
                self.nets[key] = engine_factory(p)
            # Warm all three actual vision paths, not just an empty text request.
            for _ in range(3):
                self.body(np.full((256, 128, 3), 127, np.uint8))
                self.faces(np.full((640, 640, 3), 127, np.uint8))
                self.face_feature(np.full((112, 112, 3), 127, np.uint8))
        except Exception:
            self.close()
            raise

    def forward(self, key, blob):
        result = self.nets[key](blob)
        self.timings[key] = self.nets[key].last_seconds
        return result

    def body(self, image):
        self.valid_image(image)
        return normalized(next(iter(self.forward('body', body_blob(image)).values())), 512)

    def faces(self, image):
        self.valid_image(image)
        h, w = image.shape[:2]
        scale = min(640.0 / h, 640.0 / w)
        # Same top-left padded letterbox as SCRFD upstream. Preserve each
        # rounded resize scale when returning coordinates to the original crop.
        nw, nh = min(640, int(w * scale)), min(640, int(h * scale))
        nw = max(1, nw)
        nh = max(1, nh)
        canvas = np.zeros((640, 640, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(image, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (640, 640), (127.5,) * 3, swapRB=True)
        out = self.forward('detector', blob)
        rows = decode_scrfd(out, self.manifest['detector']['outputs'])
        if len(rows):
            rows[:, [0, 2, 4, 6, 8, 10, 12]] /= nw / w
            rows[:, [1, 3, 5, 7, 9, 11, 13]] /= nh / h
        return list(rows)

    def face_feature(self, crop):
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        return normalized(next(iter(self.forward('face', blob).values())), 512)

    def face_with_metrics(self, image, row):
        self.valid_image(image)
        row = np.asarray(row, dtype=np.float32).reshape(-1)
        if row.size != 15 or not np.isfinite(row).all():
            raise ValueError('INVALID_FACE_DETECTION')
        x, y, w, h = row[:4]
        ih, iw = image.shape[:2]
        if w <= 0 or h <= 0 or x >= iw or y >= ih or x + w <= 0 or y + h <= 0:
            raise ValueError('FACE_BOX_OUTSIDE_IMAGE')
        points = row[4:14].reshape(5, 2)
        if np.linalg.norm(points[0] - points[1]) <= 1e-6:
            raise ValueError('DEGENERATE_FACE_LANDMARKS')
        if not np.any(
            (points[:, 0] >= 0) & (points[:, 0] < iw) & (points[:, 1] >= 0) & (points[:, 1] < ih)
        ):
            raise ValueError('FACE_LANDMARKS_OUTSIDE_IMAGE')
        crop = cv2.warpAffine(image, similarity_transform(points), (112, 112), borderValue=0)
        metrics = dict(
            face_pixels=[float(w), float(h)],
            eye_distance_px=float(np.linalg.norm(points[0] - points[1])),
            laplacian_variance=float(
                cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            ),
            detection_score=float(row[14]),
            quality_policy='DIAGNOSTIC_ONLY_NO_PIXEL_CUTOFF',
            backend=self.backend,
        )
        return self.face_feature(crop), metrics

    def close(self):
        for net in self.nets.values():
            net.close()
        self.nets.clear()
