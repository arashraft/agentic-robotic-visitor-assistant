#!/usr/bin/env python3
"""Read-only source/API and model-manifest inspection; no robot connections."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

REQUIRED = {
    'visitor_assistant_demo/robot_mission.py': {
        'RobotMission': [
            'ingest_people',
            'submit',
            'proof',
            'target_status',
            'stopped',
            'request',
            'find',
            'outcome',
            'finish_request',
            'wait_for_gesture',
            'choose_gesture',
            'close',
        ]
    },
    'visitor_assistant_demo/robot_dialogue.py': {'': ['validate_proof']},
    'visitor_assistant_demo/visitor_names.py': {'VisitorBook': ['known', 'visit']},
    'visitor_assistant_demo/resident_client.py': {'ResidentClient': ['call', 'close']},
    'visitor_assistant_demo/gesture_range.py': {'RangeGestureDetector': ['request', 'infer']},
    'visitor_assistant_demo/physical_audio.py': {
        '': ['attach', 'prepare', 'before_listen', 'after_listen', 'health']
    },
    'visitor_assistant_demo/duplex_recovery.py': {'DuplexRecovery': ['tick', 'invalidate_pcm']},
    'visitor_assistant_demo/turn_audio.py': {'': ['remaining_speech']},
    'visitor_assistant_demo/roster.py': {'': ['session_roster']},
    'src/go1_navigation/scripts/people_mission.py': {'PeopleMission': ['run', 'embedding_status']},
    'src/go1_navigation/scripts/recognition_profile.py': {'': ['gallery_for', 'model_key']},
}


def check(source, require_models=True):
    source = Path(source).resolve()
    hashes = {}
    for relative, classes in REQUIRED.items():
        path = source / relative
        if not path.is_file():
            raise RuntimeError('Missing installed interface: ' + relative)
        tree = ast.parse(path.read_text())
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        for cls, names in classes.items():
            if cls:
                node = next(
                    (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls), None
                )
                if node is None:
                    raise RuntimeError('Missing installed class: ' + relative + ':' + cls)
                nodes = node.body
            else:
                nodes = tree.body
            available = {
                n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            missing = set(names) - available
            if missing:
                raise RuntimeError(
                    'Missing installed interface: ' + relative + ':' + ','.join(sorted(missing))
                )
    model_path = source / 'models/manifest.json'
    manifest = json.loads(model_path.read_text()) if model_path.exists() else {}
    profile = manifest.get('profile', 'LEGACY_CPU_OR_MISSING')
    hands = source / 'visitor_assistant_demo/gesture_models/manifest.json'
    if require_models:
        if not model_path.exists():
            raise RuntimeError('Installed identity manifest is missing')
        for entry in json.loads(hands.read_text())['models']:
            path = (hands.parent / entry['file']).resolve()
            if not path.is_relative_to(hands.parent) or not path.is_file():
                raise RuntimeError('Missing hand model')
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise RuntimeError('Hand model checksum mismatch')
    return dict(
        ok=True,
        revision='GO1_SOURCE_CHECK',
        source=str(source),
        source_sha256=hashes,
        language='dialogue and audio',
        identity_profile=profile,
        identity_gpu_configured=profile == 'OSNET_ARCFACE_TRT_V1',
        gesture_provider_required='CUDAExecutionProvider',
        runtime_gpu_verified=False,
        idle_identity_embeddings=False,
        physical_hardware_tested=False,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('/mnt/nvme/projects/go1_ros_people_v1'))
    args = p.parse_args()
    try:
        print('FAST_ROBOT_CHECK', json.dumps(check(args.source), indent=2))
    except Exception as exc:
        raise SystemExit('FAST_ROBOT_CHECK_ERROR: ' + str(exc) + '; no installed code changed.')
