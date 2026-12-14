#!/usr/bin/env python3
"""Read existing frozen ONNX models; write only this package's private index."""
import contextlib, hashlib, json, os, sys, tempfile
from pathlib import Path


def main():
    source, audio, state = map(Path, sys.argv[1:4])
    sys.path[:0] = [str(source), str(audio)]
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        from visitor_assistant.settings import load_settings
        from visitor_assistant.models import OnnxTextModel

        cfg = load_settings(audio)
        folder = audio / cfg['models_dir']
        encoder = OnnxTextModel(folder / 'encoder', embedding=True, require_cuda=True)
        cross = OnnxTextModel(folder / 'reranker', embedding=False, require_cuda=True)
    matrix = None
    ids = []
    version = None

    def unit(x):
        a = np.asarray(x, dtype=np.float32)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValueError('Invalid vectors')
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        if np.any(norms < 1e-9):
            raise ValueError('Zero vector')
        return a / norms

    for line in sys.stdin:
        key = None
        try:
            r = json.loads(line)
            key = r['id']
            op = r['op']
            with contextlib.redirect_stdout(sys.stderr):
                if op in ('build', 'load'):
                    v = r['version']
                    if len(v) != 64 or any(c not in '0123456789abcdef' for c in v):
                        raise ValueError('Bad fingerprint')
                    sig = hashlib.sha256(str(encoder.signature).encode()).hexdigest()[:16]
                    file = state / 'index' / (v + '-' + sig + '.npz')
                    file.parent.mkdir(parents=True, exist_ok=True)
                    if op == 'build':
                        mat = unit(encoder.encode(r['texts']))
                        meta = dict(version=v, ids=r['ids'], encoder=str(encoder.signature))
                        fd, tmp = tempfile.mkstemp(dir=file.parent)
                        try:
                            with os.fdopen(fd, 'wb') as f:
                                np.savez_compressed(
                                    f, vectors=mat, metadata=np.array(json.dumps(meta))
                                )
                            os.replace(tmp, file)
                        finally:
                            if os.path.exists(tmp):
                                os.unlink(tmp)
                    if not file.is_file():
                        raise ValueError('Private index missing or stale; run bash run.sh index')
                    with np.load(file, allow_pickle=False) as data:
                        meta = json.loads(str(data['metadata'].item()))
                        matrix = unit(data['vectors'])
                    if meta != {
                        'version': v,
                        'ids': r['ids'],
                        'encoder': str(encoder.signature),
                    } or len(matrix) != len(r['ids']):
                        raise ValueError('Index identity mismatch')
                    ids = r['ids']
                    version = v
                    result = dict(
                        ready=True,
                        passages=len(ids),
                        providers=[encoder.providers, cross.providers],
                        path=str(file),
                    )
                elif op == 'search':
                    if matrix is None or r['version'] != version:
                        raise ValueError('Index not loaded')
                    vector = unit(encoder.encode([r['query']]))
                    scores = (vector @ matrix.T).reshape(-1)
                    result = [ids[int(i)] for i in np.argsort(-scores, kind='stable')[:18]]
                elif op == 'rank':
                    pairs = r['pairs']
                    if len(pairs) > 36:
                        raise ValueError('Rank batch exceeds budget')
                    scores = np.asarray(cross.score([tuple(x) for x in pairs])).reshape(-1)
                    if len(scores) != len(pairs) or not np.isfinite(scores).all():
                        raise ValueError('Invalid reranker result')
                    result = scores.tolist()
                else:
                    raise ValueError('Unknown read operation')
            reply = dict(id=key, ok=True, result=result)
        except Exception as e:
            reply = dict(id=key, ok=False, error=type(e).__name__ + ': ' + str(e))
        print(json.dumps(reply), file=output, flush=True)


if __name__ == '__main__':
    main()
