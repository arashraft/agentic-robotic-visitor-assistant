#!/usr/bin/env python3
"""Actual GPU numerical/latency gate, read-only and no camera/motor nodes."""
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/go1_navigation/scripts'))


def verify(root, manifest):
    import onnxruntime as ort
    from trt_engine import Engine

    result = dict(
        backend='TENSORRT_GPU_FP16',
        checked_unix_s=time.time(),
        models={},
        note='Synthetic numerical agreement and warmed latency, not identity accuracy or concurrent navigation benchmark',
    )
    rng = np.random.default_rng(7301)
    for key in ('body', 'face', 'detector'):
        entry = manifest[key]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        cpu = ort.InferenceSession(
            str(root / entry['onnx']), sess_options=options, providers=['CPUExecutionProvider']
        )
        gpu = Engine(root / entry['engine'])
        try:
            differences = []
            cosines = []
            times = []
            for trial in range(8):
                image = rng.normal(0, 0.7, entry['shape']).astype(np.float32)
                ref = cpu.run(None, {cpu.get_inputs()[0].name: image})
                actual = gpu(image)
                for meta, a in zip(cpu.get_outputs(), ref):
                    b = actual[meta.name]
                    if b.shape != a.shape or not np.isfinite(b).all():
                        raise RuntimeError('Invalid GPU output ' + key)
                    differences.append(float(np.max(abs(a - b))))
                    if key != 'detector':
                        cosine = float(
                            a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b))
                        )
                        cosines.append(cosine)
                        if cosine < 0.999:
                            raise RuntimeError(
                                'FP16 embedding/reference mismatch ' + key + ': ' + str(cosine)
                            )
                    elif not np.allclose(a, b, rtol=0.05, atol=0.05):
                        raise RuntimeError('SCRFD FP16/reference mismatch ' + meta.name)
                if trial >= 3:
                    times.append(gpu.last_seconds)
            record = dict(
                warm_p50_ms=float(np.median(times) * 1000),
                warm_max_ms=max(times) * 1000,
                max_abs_difference=max(differences),
                min_cosine=min(cosines) if cosines else None,
            )
            result['models'][key] = record
            print('GPU NUMERICAL PASS ' + key + ' ' + json.dumps(record), flush=True)
        finally:
            gpu.close()
    return result


if __name__ == '__main__':
    root = ROOT / 'models'
    manifest = json.loads((root / 'manifest.json').read_text())
    print(json.dumps(verify(root, manifest), indent=2))
