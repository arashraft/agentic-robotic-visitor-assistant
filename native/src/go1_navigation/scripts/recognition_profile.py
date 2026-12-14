"""Embedding identity and demo policies; independent of ROS/GPU libraries."""

import hashlib
import json
from pathlib import Path

GPU_PROFILE = 'OSNET_ARCFACE_TRT_V1'
PROFILES = {
    'legacy': dict(
        body_match=0.82,
        body_margin=0.02,
        face_match=0.48,
        face_margin=0.04,
        face_body_min=0.68,
        new_person_body_max=0.72,
        new_person_face_max=0.35,
        burst_body_min=0.75,
        burst_face_min=0.65,
    ),
    'gpu': dict(
        body_match=0.68,
        body_margin=0.035,
        face_match=0.40,
        face_margin=0.04,
        face_body_min=0.45,
        new_person_body_max=0.55,
        new_person_face_max=0.30,
        burst_body_min=0.65,
        burst_face_min=0.50,
    ),
}


def model_key(manifest):
    # Engine bytes vary with GPU/TRT/build tactics. They are not embedding
    # identity: retain the gallery across rebuilds of the SAME weights/preproc.
    if manifest.get('profile') == GPU_PROFILE:
        value = dict(
            profile=GPU_PROFILE,
            preprocessing=manifest['preprocessing'],
            models={k: manifest[k]['onnx_sha256'] for k in ('body', 'face', 'detector')},
        )
    else:
        value = manifest
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def policy_for(root, manifest):
    profile = 'gpu' if manifest.get('profile') == GPU_PROFILE else 'legacy'
    policy = dict(PROFILES[profile])
    path = Path(root) / 'config/people_recognition.json'
    if path.is_file():
        overrides = json.loads(path.read_text()).get(profile, {})
        if not isinstance(overrides, dict) or set(overrides) - set(policy):
            raise ValueError('Unknown recognition setting')
        policy.update(overrides)
    for key, value in policy.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
            raise ValueError('Invalid recognition threshold ' + key)
    if policy['new_person_body_max'] >= policy['body_match']:
        raise ValueError('Novelty threshold must be below body match threshold')
    return policy


def gallery_for(root, manifest):
    from recognition_gallery import RecognitionGallery

    root = Path(root)
    key = model_key(manifest)
    gpu = manifest.get('profile') == GPU_PROFILE
    directory = root / 'data/people_gallery'
    if gpu:
        directory = directory / ('gpu_' + key[:16])
    return RecognitionGallery(
        directory,
        model_key=key,
        body_dim=512 if gpu else 768,
        face_dim=512 if gpu else 128,
        policy=policy_for(root, manifest),
    )
