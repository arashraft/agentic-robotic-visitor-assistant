#!/usr/bin/env python3
"""Dedicated CUDA gesture worker: no dialogue, ASR, TTS, or identity model imports."""
import argparse
import contextlib
import json
from pathlib import Path
import sys
import time
import traceback


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.source))
    detector = None
    for line in sys.stdin:
        req = {}
        try:
            req = json.loads(line)
            started = time.monotonic()
            with contextlib.redirect_stdout(sys.stderr):
                if req['op'] == 'warm_gesture':
                    from visitor_assistant_demo.gesture_range import RangeGestureDetector

                    if detector is None:
                        detector = RangeGestureDetector(require_cuda=True)
                    providers = detector.providers
                    if not providers or any(
                        not row or row[0] != 'CUDAExecutionProvider' for row in providers
                    ):
                        raise RuntimeError('Hand models are not using the required CUDA provider')
                    result = dict(
                        ready=True,
                        providers=providers,
                        identity_models=False,
                        dialogue_loaded=False,
                        speech_loaded=False,
                    )
                elif req['op'] == 'gesture':
                    if detector is None:
                        raise RuntimeError('Gesture models are not warm')
                    result = detector.request(req)
                else:
                    raise ValueError('Unsupported vision operation')
            result['worker_s'] = round(time.monotonic() - started, 4)
            out = dict(ok=True, request_id=req.get('request_id'), data=result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            out = dict(
                ok=False,
                request_id=req.get('request_id'),
                error=type(exc).__name__ + ': ' + str(exc),
            )
        print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
