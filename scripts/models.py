#!/usr/bin/env python3
"""Prepare model assets separately from robot launch.

ONNX hashes are enforced. Speech repository revisions are recorded on download.
TensorRT engines must be built and verified on the target Jetson.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
from common import REPO, LAYOUT, ENVS, MODEL, read, sha, run

TEXT_HASHES = {
    'encoder': '6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452',
    'reranker': '5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a',
}


def install_bytes(source, dest, expected=None):
    source, dest = Path(source), Path(dest)
    digest = sha(source)
    if expected and digest != expected:
        raise ValueError('Downloaded checksum mismatch: ' + str(source))
    if dest.exists():
        if sha(dest) != digest:
            raise ValueError('Preserving a different existing asset: ' + str(dest))
        return digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.asset-', dir=dest.parent)
    try:
        with os.fdopen(fd, 'wb') as stream, source.open('rb') as src:
            shutil.copyfileobj(src, stream, 1024 * 1024)
        os.replace(temp, dest)
    finally:
        Path(temp).unlink(missing_ok=True)
    return digest


def download(url, dest, expected):
    if dest.is_file():
        if sha(dest) != expected:
            raise ValueError('Existing asset hash differs: ' + str(dest))
        return
    print('Downloading', url, flush=True)
    with tempfile.TemporaryDirectory(prefix='go1-assets-') as directory:
        temp = Path(directory) / 'asset'
        with urllib.request.urlopen(url, timeout=60) as response, temp.open('wb') as stream:
            shutil.copyfileobj(response, stream, 1024 * 1024)
        install_bytes(temp, dest, expected)


def text_models():
    meta = REPO / 'config/model-assets/text_models'
    target = LAYOUT['shared_audio'] / 'models/visitor_assistant'
    for kind, info in read(meta / 'model_revisions.json').items():
        for p in (meta / kind).glob('*.json'):
            install_bytes(p, target / kind / p.name)
        url = 'https://huggingface.co/{repository}/resolve/{revision}/onnx/model.onnx'.format(
            **info
        )
        download(url, target / kind / 'onnx/model.onnx', TEXT_HASHES[kind])
    install_bytes(meta / 'model_revisions.json', target / 'model_revisions.json')


def gestures():
    meta = REPO / 'config/model-assets/gestures/manifest.json'
    target = LAYOUT['native'] / 'visitor_assistant_demo/gesture_models'
    for record in read(meta)['models']:
        download(record['url'], target / record['file'], record['sha256'])
    install_bytes(meta, target / 'manifest.json')


def speech():
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    # WhisperModel('medium.en', local_files_only=True) uses this user's normal
    # Hugging Face cache and its main reference. Do not run this command as root.
    whisper = Path(
        snapshot_download(
            'Systran/faster-whisper-medium.en',
            revision='main',
            allow_patterns=[
                'config.json',
                'model.bin',
                'tokenizer.json',
                'vocabulary.*',
                'preprocessor_config.json',
            ],
        )
    )
    voice_repo = 'rhasspy/piper-voices'
    revision = HfApi().model_info(voice_repo).sha
    target = LAYOUT['shared_audio'] / 'tts_models'
    receipts = {
        'whisper': {'repository': 'Systran/faster-whisper-medium.en', 'revision': whisper.name},
        'piper': {'repository': voice_repo, 'revision': revision, 'files': {}},
    }
    for name in ('en_US-amy-low.onnx', 'en_US-amy-low.onnx.json', 'MODEL_CARD'):
        source = Path(hf_hub_download(voice_repo, 'en/en_US/amy/low/' + name, revision=revision))
        expected = (
            sha(REPO / 'config/model-assets/piper_voice/en_US-amy-low.onnx.json')
            if name.endswith('.json')
            else None
        )
        receipts['piper']['files'][name] = install_bytes(source, target / name, expected)
    (target / 'download-receipts.json').write_text(json.dumps(receipts, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--group', choices=['all', 'text', 'speech', 'gestures', 'identity', 'llm'], default='all'
    )
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(
        'Groups: frozen MiniLM retrieval, Whisper medium.en, Amy-low Piper, MediaPipe hands, OSNet/ArcFace TensorRT, '
        + MODEL
    )
    print(
        'InsightFace pretrained face weights are for non-commercial research; see THIRD_PARTY_NOTICES.md.'
    )
    if not args.apply:
        print(
            'PLAN ONLY. Pass --apply in the robot user account to download/build the selected group.'
        )
        return
    if os.geteuid() == 0:
        raise ValueError('Run as the robot user so offline speech uses the same user cache')
    for target in LAYOUT.values():
        if not target.is_dir():
            raise ValueError('Install source first: ' + str(target))
    # Runtime launchers intentionally set these to offline. Preparation is the
    # explicit online phase and must occur before importing huggingface_hub.
    os.environ.pop('HF_HUB_OFFLINE', None)
    os.environ.pop('TRANSFORMERS_OFFLINE', None)
    selected = (
        ['text', 'speech', 'gestures', 'identity', 'llm'] if args.group == 'all' else [args.group]
    )
    for name in selected:
        print('Preparing', name, flush=True)
        if name == 'text':
            text_models()
        elif name == 'speech':
            speech()
        elif name == 'gestures':
            gestures()
        elif name == 'identity':
            # The builder locks out the running driver/worker and
            # numerically checks engines before activating its manifest.
            run([ENVS['people'] / 'bin/python', LAYOUT['native'] / 'tools/setup_people_gpu.py'])
        elif name == 'llm':
            run(['ollama', 'pull', MODEL])
    print('ASSETS PREPARED. No robot mission was launched. Run doctor.py before enrollment.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
