#!/usr/bin/env python3
"""Build native Orin TensorRT engines and verify against pinned ONNX graphs.

Downloads InsightFace buffalo_l weights for non-commercial research only.
No framework replacement, CUDA install, source modification or motor action.
The active model manifest is switched ONLY after every numerical check passes.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/go1_navigation/scripts'))
from recognition_profile import GPU_PROFILE

SOURCES = {
    'body': (
        'osnet_msmt17_256x128.onnx',
        '94698b135b82f7a822bfeb415be08553903f49d5c15c0f770f603a2acc770d0e',
        (1, 3, 256, 128),
    ),
    'face': (
        'w600k_r50.onnx',
        '4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43',
        (1, 3, 112, 112),
    ),
    'detector': (
        'det_10g.onnx',
        '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91',
        (1, 3, 640, 640),
    ),
}
ZIP_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'
ZIP_SHA = '80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f'
SETUP_REVISION = 'PEOPLE_GPU_SHAPE_FIX_1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)


def download(path):
    if path.is_file() and sha(path) == ZIP_SHA:
        return
    print(
        'Downloading official buffalo_l package (289 MB). Weights: non-commercial research license.',
        flush=True,
    )
    tmp = path.with_suffix('.download')
    last = time.monotonic()
    total = 0
    try:
        with urllib.request.urlopen(ZIP_URL, timeout=60) as src, tmp.open('wb') as dst:
            for data in iter(lambda: src.read(1048576), b''):
                dst.write(data)
                total += len(data)
                if time.monotonic() - last > 5:
                    print('Downloaded %.1f MB' % (total / 1e6), flush=True)
                    last = time.monotonic()
        if sha(tmp) != ZIP_SHA:
            raise RuntimeError('Model archive checksum mismatch')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def build_model(path, shape):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, '')
    builder = trt.Builder(logger)
    if hasattr(builder, 'max_threads'):
        builder.max_threads = 2
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            'ONNX parse failed: '
            + '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if network.num_inputs != 1:
        raise RuntimeError('Expected one network input')
    inp = network.get_input(0)
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.builder_optimization_level = 3
    declared = tuple(int(v) for v in inp.shape)
    requested = tuple(int(v) for v in shape)
    detail = (
        'model='
        + path.name
        + ' input='
        + inp.name
        + ' declared='
        + str(declared)
        + ' requested='
        + str(requested)
    )
    print('TensorRT input: ' + detail, flush=True)
    if (
        len(declared) != len(requested)
        or any(v <= 0 for v in requested)
        or any(d != -1 and d != r for d, r in zip(declared, requested))
    ):
        raise RuntimeError('Incompatible ONNX input dimensions: ' + detail)
    if -1 in declared:
        profile = builder.create_optimization_profile()
        # Python set_shape() returns None on success and raises on invalid
        # arguments. Its return value is not a success/failure boolean.
        try:
            profile.set_shape(inp.name, requested, requested, requested)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise RuntimeError('TensorRT profile rejected ' + detail + ': ' + str(exc)) from exc
        actual = tuple(tuple(int(v) for v in dims) for dims in profile.get_shape(inp.name))
        if not profile or actual != (requested, requested, requested):
            raise RuntimeError('Invalid TensorRT profile: ' + detail + ' stored=' + str(actual))
        # Index zero is the first successfully registered profile.
        if cfg.add_optimization_profile(profile) < 0:
            raise RuntimeError('Cannot register TensorRT profile: ' + detail)
    print('Building ' + path.name + ' FP16; tactic profiling can take several minutes.', flush=True)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError('TensorRT build failed ' + path.name)
    return bytes(blob)


def main():
    import tensorrt as trt

    print(SETUP_REVISION, flush=True)
    if int(trt.__version__.split('.')[0]) != 10:
        raise RuntimeError('Requires installed TensorRT 10.x; do not pip-replace JetPack TensorRT')
    from trt_engine import Cuda

    Cuda()  # Check GPU before downloading/building anything.
    root = ROOT / 'models'
    root.mkdir(exist_ok=True)
    print(
        'Models: OSNet MSMT17 body; SCRFD-10G detector; ArcFace R50 face. Batch=1, FP16, no CPU fallback.',
        flush=True,
    )
    body = ROOT / 'assets' / SOURCES['body'][0]
    if not body.is_file() or sha(body) != SOURCES['body'][1]:
        raise RuntimeError('Bundled OSNet ONNX is missing/corrupt; reinstall the complete patch')
    shutil.copy2(body, root / body.name)
    missing = [
        key
        for key in ('face', 'detector')
        if not (root / SOURCES[key][0]).is_file() or sha(root / SOURCES[key][0]) != SOURCES[key][1]
    ]
    if missing:
        archive = root / 'buffalo_l.download.zip'
        download(archive)
        with zipfile.ZipFile(archive) as z:
            for key in missing:
                name, digest, _ = SOURCES[key]
                entries = [n for n in z.namelist() if Path(n).name == name]
                if len(entries) != 1:
                    raise RuntimeError('Expected exactly one ' + name)
                dest = root / name
                temp = dest.with_suffix('.tmp')
                temp.write_bytes(z.read(entries[0]))
                if sha(temp) != digest:
                    raise RuntimeError('Model checksum mismatch ' + name)
                os.replace(temp, dest)
    manifest = dict(
        profile=GPU_PROFILE,
        preprocessing='OSNET_RGB_IMAGENET_256x128_ARCFACE_RGB_112_SCRFD_RGB_640_V1',
        backend='TENSORRT_GPU_FP16',
        tensorrt=trt.__version__,
        license='InsightFace weights: non-commercial research only',
    )
    for key, (name, digest, shape) in SOURCES.items():
        src = root / name
        engine = root / (src.stem + '_fp16.engine')
        build_key = root / (src.stem + '_build.json')
        signature = dict(
            source=digest, tensorrt=trt.__version__, shape=list(shape), precision='FP16'
        )
        previous = json.loads(build_key.read_text()) if build_key.is_file() else {}
        valid = (
            engine.is_file()
            and previous.get('signature') == signature
            and previous.get('engine_sha256') == sha(engine)
        )
        if not valid:
            temp = engine.with_suffix('.tmp')
            temp.write_bytes(build_model(src, shape))
            os.replace(temp, engine)
            write_json(build_key, dict(signature=signature, engine_sha256=sha(engine)))
        else:
            print('REUSING verified engine: ' + engine.name, flush=True)
        manifest[key] = dict(
            onnx=name,
            onnx_sha256=digest,
            engine=engine.name,
            engine_sha256=sha(engine),
            shape=list(shape),
        )
    manifest['detector']['outputs'] = [
        '448',
        '471',
        '494',
        '451',
        '474',
        '497',
        '454',
        '477',
        '500',
    ]
    from check_people_gpu import verify

    result = verify(root, manifest)
    write_json(root / 'gpu_validation.json', result)
    current = root / 'manifest.json'
    old = root / 'manifest_before_gpu.json'
    if current.is_file() and not old.exists():
        shutil.copy2(current, old)
    write_json(current, manifest)
    print(
        'ACTIVE: TENSORRT_GPU_FP16. New model-specific gallery; previous gallery is preserved.',
        flush=True,
    )
    print('Validation: ' + str(root / 'gpu_validation.json'), flush=True)


if __name__ == '__main__':
    try:
        with (
            open('/tmp/go1_nav_v2_driver.lock', 'a') as driver,
            open('/tmp/go1_people_embeddings.lock', 'a') as worker,
        ):
            try:
                fcntl.flock(driver, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    'Stop go1-people.service and the people console before GPU setup'
                )
            main()
    except Exception as exc:
        print('GPU SETUP ERROR: ' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
