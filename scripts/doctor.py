#!/usr/bin/env python3
"""Read-only checks of installed source, native gate, packages and model assets.

Imports inference libraries to query available providers; it never opens a
camera/microphone, starts a service, warms an LLM or sends motor commands.
"""
import json
import platform
import subprocess
from pathlib import Path
from urllib.request import urlopen
from common import REPO, LAYOUT, ENVS, SDK, MODEL, read, sha, native_digest
from verify_source import verify
from models import TEXT_HASHES


def main():
    checks = []

    def check(name, passed, detail=''):
        checks.append({'name': name, 'ok': bool(passed), 'detail': str(detail)})

    check('aarch64', platform.machine() == 'aarch64', platform.machine())
    source = verify(installed=True)
    check('installed_source', source['source_matches'], json.dumps(source['failures']))
    for name, path in {
        'ROS Humble': Path('/opt/ros/humble/setup.bash'),
        'vendor ROS overlay': Path('/mnt/nvme/ros_ws/go1_ws/install/setup.bash'),
        'Unitree SDK arm64': SDK / 'lib/cpp/arm64/libunitree_legged_sdk.a',
        'native install': LAYOUT['native'] / 'install/local_setup.bash',
        'managed service': Path('/etc/systemd/system/go1-people.service'),
    }.items():
        check(name, path.is_file(), path)
    gate = LAYOUT['native'] / 'build_verified.json'
    try:
        good = read(gate).get('sha256') == native_digest(LAYOUT['native'])
        check('native source/build gate', good, 'A recorded gate is not a live mission test')
    except (OSError, ValueError) as exc:
        check('native source/build gate', False, exc)
    probes = {
        'dialogue': "import langgraph,httpx,yaml; print('dialogue imports OK')",
        'people': "import numpy,cv2,tensorrt; assert tensorrt.__version__.split('.')[0]=='10'; print('TensorRT',tensorrt.__version__)",
        'audio': "import onnxruntime as o,ctranslate2 as c,faster_whisper; from piper import PiperVoice; assert 'CUDAExecutionProvider' in o.get_available_providers(); assert 'float16' in c.get_supported_compute_types('cuda',0); print(o.get_available_providers())",
    }
    for name, code in probes.items():
        try:
            result = subprocess.run(
                [str(ENVS[name] / 'bin/python'), '-c', code],
                capture_output=True,
                text=True,
                timeout=40,
            )
            check(
                name + ' environment',
                result.returncode == 0,
                (result.stdout + result.stderr)[-1800:],
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            check(name + ' environment', False, exc)
    try:
        # Resolve only cached files; no network request and no model load.
        cache_check = "from huggingface_hub import hf_hub_download; [hf_hub_download('Systran/faster-whisper-medium.en', n, local_files_only=True) for n in ['model.bin','config.json','tokenizer.json']]; print('Whisper medium.en cache found')"
        result = subprocess.run(
            [str(ENVS['audio'] / 'bin/python'), '-c', cache_check],
            capture_output=True,
            text=True,
            timeout=15,
        )
        check('Whisper user cache', result.returncode == 0, (result.stdout + result.stderr)[-1200:])
    except (OSError, subprocess.TimeoutExpired) as exc:
        check('Whisper user cache', False, exc)
    expected = {}
    for kind, digest in TEXT_HASHES.items():
        expected[LAYOUT['shared_audio'] / 'models/visitor_assistant' / kind / 'onnx/model.onnx'] = (
            digest
        )
    for row in read(REPO / 'config/model-assets/gestures/manifest.json')['models']:
        expected[LAYOUT['native'] / 'visitor_assistant_demo/gesture_models' / row['file']] = row[
            'sha256'
        ]
    try:
        manifest = read(LAYOUT['native'] / 'models/manifest.json')
        check('identity backend', manifest.get('backend') == 'TENSORRT_GPU_FP16')
        for kind in ('body', 'face', 'detector'):
            row = manifest[kind]
            expected[LAYOUT['native'] / 'models' / row['onnx']] = row['onnx_sha256']
            expected[LAYOUT['native'] / 'models' / row['engine']] = row['engine_sha256']
    except (OSError, ValueError, KeyError) as exc:
        check('identity manifest', False, exc)
    for path, digest in expected.items():
        try:
            check('asset ' + path.name, sha(path) == digest, path)
        except OSError as exc:
            check('asset ' + path.name, False, exc)
    for name in ('en_US-amy-low.onnx', 'en_US-amy-low.onnx.json'):
        path = LAYOUT['shared_audio'] / 'tts_models' / name
        check('Piper ' + name, path.is_file(), path)
    try:
        with urlopen('http://127.0.0.1:11434/api/tags', timeout=4) as response:
            tags = json.load(response)['models']
        check('local dialogue model', any(r.get('name') == MODEL for r in tags), MODEL)
    except (OSError, ValueError, KeyError) as exc:
        check('local dialogue model', False, exc)
    print(
        json.dumps(
            {
                'checks': checks,
                'ok': all(r['ok'] for r in checks),
                'hardware_tested': False,
                'next': 'Native build/runtime checks and stationary/enrollment acceptance in docs/robot.md',
            },
            indent=2,
        )
    )
    return 0 if all(r['ok'] for r in checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
