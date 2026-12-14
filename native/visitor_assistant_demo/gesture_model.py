"""OpenCV Zoo geometry with existing ONNX Runtime CUDA inference."""

import base64
import hashlib
import json
from pathlib import Path
import time
from .gesture_policy import GestureHistory


class OrtNetwork:
    def __init__(self, path, require_cuda=True):
        import onnxruntime as ort

        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if require_cuda
            else ['CPUExecutionProvider']
        )
        if require_cuda and 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('Gesture models need the existing CUDA ONNX Runtime environment')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        if require_cuda and self.session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('Gesture CUDA provider failed to load')
        self.input = self.session.get_inputs()[0].name
        # OpenCV DNN returns lexicographic output layer order, not ONNX graph order.
        self.outputs = sorted(o.name for o in self.session.get_outputs())

    def setPreferableBackend(self, _):
        pass

    def setPreferableTarget(self, _):
        pass

    def setInput(self, value):
        self.blob = value

    def getUnconnectedOutLayersNames(self):
        return self.outputs

    def forward(self, names):
        return self.session.run(list(names), {self.input: self.blob})


class GestureDetector:
    def __init__(self, require_cuda=True):
        import numpy as np
        from .vendor.mp_palmdet import MPPalmDet
        from .vendor.mp_handpose import MPHandPose

        folder = Path(__file__).parent / 'gesture_models'
        manifest = json.loads((folder / 'manifest.json').read_text())
        networks = []
        for record in manifest['models']:
            path = folder / record['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise RuntimeError('Gesture model checksum mismatch: ' + path.name)
            networks.append(OrtNetwork(path, require_cuda))
        self.palm = MPPalmDet('', scoreThreshold=0.70, topK=10, network=networks[0])
        self.hand = MPHandPose('', confThreshold=0.8, network=networks[1])
        self.history = GestureHistory()
        # Both networks really run before READY is reported.
        for net, size in zip(networks, (192, 224)):
            net.setInput(np.zeros((1, size, size, 3), dtype=np.float32))
            net.forward(net.outputs)
        self.providers = [net.session.get_providers() for net in networks]

    def infer(self, image, people, stamp, epoch, blocked_track=None):
        began = time.monotonic()
        hands = []
        # No person means no neural inference and no identity embeddings.
        # Person crops keep a distant hand from shrinking to a few pixels in a
        # full-frame 192-pixel palm input. All people still take part in ownership.
        regions = []
        height, width = image.shape[:2]
        for person in people[:8]:
            if not person.get('front_region'):
                continue
            x1, y1, x2, y2 = person['box']
            w = x2 - x1
            h = y2 - y1
            left = max(0, int(x1 - 0.4 * w))
            right = min(width, int(x2 + 0.4 * w))
            top = max(0, int(y1 - 0.4 * h))
            bottom = min(height, int(y1 + 0.7 * h))
            if right - left >= 8 and bottom - top >= 8:
                regions.append((left, top, right, bottom))
        for left, top, right, bottom in regions:
            crop = image[top:bottom, left:right]
            for palm in self.palm.infer(crop)[:3]:
                try:
                    hand = self.hand.infer(crop, palm)
                except (ValueError, IndexError):
                    continue
                if hand is None:
                    continue
                points = hand[4:67].reshape(21, 3)
                points[:, 0] += left
                points[:, 1] += top
                # Overlapping crops can detect the same hand twice.
                if any(
                    (points[0][0] - h['points'][0][0]) ** 2
                    + (points[0][1] - h['points'][0][1]) ** 2
                    < 144
                    for h in hands
                ):
                    continue
                hands.append(
                    dict(
                        points=points.tolist(),
                        confidence=float(hand[131]),
                        handedness=float(hand[130]),
                    )
                )
        events = self.history.update(stamp, hands, people, epoch, blocked_track)
        return dict(
            events=events,
            hands=len(hands),
            inference_s=round(time.monotonic() - began, 4),
            providers=self.providers,
        )

    def request(self, req):
        import cv2
        import numpy as np

        encoded = req['jpeg']
        if len(encoded) > 1500000:
            raise ValueError('Gesture image is too large')
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None or max(image.shape[:2]) > 1280:
            raise ValueError('Invalid gesture image')
        result = self.infer(
            image, req['people'], req['stamp_ns'] * 1e-9, req['epoch'], req.get('blocked_track')
        )
        return dict(result, stamp_ns=req['stamp_ns'], epoch=req['epoch'])
