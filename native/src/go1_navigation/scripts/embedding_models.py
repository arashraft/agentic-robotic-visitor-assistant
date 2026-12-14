"""OpenCV DNN CPU inference, isolated from navigation. Original integration.

Model architecture/preprocessing references and licenses are in THIRD_PARTY.md.
"""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from people_core import normalized


def load_models(directory):
    from recognition_profile import GPU_PROFILE

    manifest = json.loads((Path(directory) / 'manifest.json').read_text())
    if manifest.get('profile') == GPU_PROFILE:
        from gpu_embeddings import GpuModels

        return GpuModels(directory)
    return Models(directory)


class Models:
    def __init__(self, directory):
        self.body_dim = 768
        self.face_dim = 128
        self.backend = 'OPENCV_CPU_LEGACY'
        self.timings = {}
        cv2.setNumThreads(2)
        root = Path(directory)
        self.manifest = json.loads((root / 'manifest.json').read_text())
        self.model_key = hashlib.sha256(
            json.dumps(self.manifest, sort_keys=True).encode()
        ).hexdigest()
        paths = {}
        for key in ('body', 'face', 'detector'):
            entry = self.manifest[key]
            p = root / entry['file']
            if p.parent.resolve() != root.resolve():
                raise ValueError('Invalid model path')
            h = hashlib.sha256()
            with p.open('rb') as f:
                for b in iter(lambda: f.read(1048576), b''):
                    h.update(b)
            if h.hexdigest() != entry['sha256']:
                raise RuntimeError('Model checksum mismatch ' + key)
            paths[key] = str(p)
        self.body_net = cv2.dnn.readNetFromONNX(paths['body'])
        self.body_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.body_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.detector = cv2.FaceDetectorYN.create(
            paths['detector'], '', (640, 480), 0.90, 0.3, 5000
        )
        self.face_net = cv2.FaceRecognizerSF.create(paths['face'], '')
        self.body(np.zeros((256, 128, 3), np.uint8))
        self.faces(np.zeros((480, 640, 3), np.uint8))
        normalized(self.face_net.feature(np.zeros((112, 112, 3), np.uint8)), 128)

    def body(self, image):
        self.valid_image(image)
        rgb = cv2.resize(image, (128, 256))[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        self.body_net.setInput(cv2.dnn.blobFromImage(rgb))
        return normalized(self.body_net.forward(), 768)

    def faces(self, image):
        # Resize only the detector input. Return landmarks in original pixels.
        self.valid_image(image)
        h, w = image.shape[:2]
        scale = min(1.0, 960.0 / max(h, w))
        small = (
            cv2.resize(image, (int(round(w * scale)), int(round(h * scale))))
            if scale < 1
            else image
        )
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, rows = self.detector.detect(small)
        if rows is None:
            return []
        rows = rows.copy()
        rows[:, :14] /= scale
        return list(rows)

    def faces_in_box(self, image, box):
        # Crop before detection, at the original image resolution. This avoids
        # shrinking a small face when detecting across the entire camera image.
        x0, y0, x1, y1 = box
        h, w = image.shape[:2]
        pad = 0.15 * (x1 - x0)
        left = max(0, int(x0 - pad))
        right = min(w, int(x1 + pad))
        top = max(0, int(y0 - pad))
        bottom = min(h, int(y0 + 0.65 * (y1 - y0) + pad))
        if right <= left or bottom <= top:
            return []
        rows = self.faces(image[top:bottom, left:right])
        for row in rows:
            row[0] += left
            row[1] += top
            row[4:14:2] += left
            row[5:14:2] += top
        return rows

    @staticmethod
    def valid_image(image):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.shape[0]
            or not image.shape[1]
            or image.dtype != np.uint8
        ):
            raise ValueError('INVALID_BGR_IMAGE')

    def face_with_metrics(self, image, row):
        """Extract any geometrically valid face; size/sharpness are diagnostics.

        There is no face-width, eye-distance-in-pixels, blur or border cutoff.
        Resizing for the model does not recover detail absent from the source.
        """
        self.valid_image(image)
        row = np.asarray(row, dtype=np.float32).reshape(-1)
        if row.size != 15 or not np.isfinite(row).all():
            raise ValueError('INVALID_FACE_DETECTION')
        x, y, w, h = map(float, row[:4])
        ih, iw = image.shape[:2]
        if w <= 0 or h <= 0 or x >= iw or y >= ih or x + w <= 0 or y + h <= 0:
            raise ValueError('FACE_BOX_OUTSIDE_IMAGE')
        landmarks = row[4:14].reshape(5, 2)
        # Numerical degeneracy is not a resolution or recognition-quality gate.
        eye_distance = float(np.linalg.norm(landmarks[0] - landmarks[1]))
        if eye_distance <= 1e-6:
            raise ValueError('DEGENERATE_FACE_LANDMARKS')
        if not np.any(
            (landmarks[:, 0] >= 0)
            & (landmarks[:, 0] < iw)
            & (landmarks[:, 1] >= 0)
            & (landmarks[:, 1] < ih)
        ):
            raise ValueError('FACE_LANDMARKS_OUTSIDE_IMAGE')
        crop = self.face_net.alignCrop(image, row)
        self.valid_image(crop)
        metrics = dict(
            face_pixels=[w, h],
            eye_distance_px=eye_distance,
            laplacian_variance=float(
                cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            ),
            touches_image_edge=bool(x < 0 or y < 0 or x + w > iw or y + h > ih),
            detection_score=float(row[14]),
            quality_policy='DIAGNOSTIC_ONLY_NO_PIXEL_CUTOFF',
        )
        return normalized(self.face_net.feature(crop), 128), metrics

    def face(self, image, row):
        return self.face_with_metrics(image, row)[0]
