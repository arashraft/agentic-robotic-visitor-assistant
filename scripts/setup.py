#!/usr/bin/env python3
"""Stage the application on a fresh, prepared Jetson; default is a printed plan.

Existing source/venvs are never overwritten. GPU wheels must be supplied for
JetPack's CUDA ABI: pip's generic CPU resolver cannot establish that contract.
The installer never starts navigation, enables a service, or records a build.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from common import REPO, LAYOUT, ENVS, SDK, run, sha
from verify_source import verify

MARKER = '.go1-release-owner.json'


def check_destinations(destinations, token, resume=False):
    """Validate the complete write set before making any directories."""
    for dest in destinations:
        dest = Path(dest)
        # An absent destination with a symlinked ancestor could still write
        # into an existing project. Reject it instead of following aliases.
        if any(p.is_symlink() for p in (dest, *dest.parents)):
            raise ValueError('Symlink destination/ancestor: ' + str(dest))
        if dest.exists():
            marker = dest / MARKER
            if (
                not resume
                or not marker.is_file()
                or json.loads(marker.read_text()).get('source') != token
            ):
                raise ValueError('Destination already exists; preserved: ' + str(dest))


def copy_source(source, target):
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Unexpected source symlink: ' + str(path))
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        dest = target / path.relative_to(source)
        if any(p.is_symlink() for p in (dest, *dest.parents)):
            raise ValueError('Symlink in staged destination: ' + str(dest))
        if dest.exists():
            if sha(dest) != sha(path):
                raise ValueError('Resume would overwrite an edited file: ' + str(dest))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        if dest.suffix == '.sh':
            dest.chmod(0o755)


def validate_wheel(path, package):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix != '.whl' or not path.name.startswith(package + '-'):
        raise ValueError('Expected a local ' + package + ' wheel: ' + str(path))
    if 'aarch64' not in path.name or ('cp310' not in path.name and 'abi3' not in path.name):
        raise ValueError('Wheel must support Python 3.10 and aarch64: ' + path.name)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument(
        '--resume', action='store_true', help='Resume only directories created by this release'
    )
    parser.add_argument(
        '--ort-wheel', type=Path, help='JetPack-compatible onnxruntime_gpu 1.24.0 wheel'
    )
    parser.add_argument('--ct2-wheel', type=Path, help='JetPack-compatible ctranslate2 4.8.2 wheel')
    args = parser.parse_args()
    if not verify()['source_matches']:
        raise ValueError('Source verification failed; run scripts/verify_source.py')
    print(
        json.dumps(
            {
                'source': {k: str(v) for k, v in LAYOUT.items()},
                'environments': {k: str(v) for k, v in ENVS.items()},
                'starts_robot': False,
                'writes_system_service': False,
            },
            indent=2,
        )
    )
    if not args.apply:
        print(
            'PLAN ONLY. Existing Jetson: use scripts/doctor.py. Fresh machine: see docs/installation.md.'
        )
        return
    if platform.machine() != 'aarch64' or sys.version_info[:2] != (3, 10):
        raise ValueError('Fresh installation requires Jetson aarch64 Python 3.10')
    if os.geteuid() == 0:
        raise ValueError(
            'Run as the robot user, not root; create/chown /mnt/nvme/projects and /mnt/nvme/venvs first'
        )
    if not os.path.ismount('/mnt/nvme'):
        raise ValueError('/mnt/nvme must be a mounted filesystem (existing runtime requirement)')
    for path in (
        Path('/opt/ros/humble/setup.bash'),
        Path('/mnt/nvme/ros_ws/go1_ws/install/setup.bash'),
        SDK / 'lib/cpp/arm64/libunitree_legged_sdk.a',
    ):
        if not path.is_file():
            raise ValueError('Prepare hardware dependency first: ' + str(path))
    if not args.ort_wheel or not args.ct2_wheel:
        raise ValueError('Supply --ort-wheel and --ct2-wheel; see docs/installation.md')
    ort = validate_wheel(args.ort_wheel, 'onnxruntime_gpu')
    ct2 = validate_wheel(args.ct2_wheel, 'ctranslate2')
    if not ort.name.startswith('onnxruntime_gpu-1.24.0-') or not ct2.name.startswith(
        'ctranslate2-4.8.2-'
    ):
        raise ValueError(
            'Use the observed 1.24.0 ORT and 4.8.2 CT2 versions; record any deliberate port separately'
        )
    token = sha(REPO / 'config/source-checksums.json')
    destinations = [*LAYOUT.values(), *ENVS.values()]
    check_destinations(destinations, token, args.resume)
    for dest in destinations:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / MARKER).write_text(json.dumps({'source': token, 'repository': str(REPO)}) + '\n')
    for name, dest in LAYOUT.items():
        copy_source(REPO / name, dest)
    for name, env in ENVS.items():
        if not (env / 'bin/python').is_file():
            flags = [] if name == 'dialogue' else ['--system-site-packages']
            run([sys.executable, '-m', 'venv', *flags, env])
        run(
            [
                env / 'bin/python',
                '-m',
                'pip',
                'install',
                '-r',
                REPO / ('requirements/' + name + '.txt'),
            ]
        )
    audio = ENVS['audio'] / 'bin/python'
    # --no-deps prevents faster-whisper/Piper from pulling a second CPU ORT
    # distribution over the CUDA provider. Supporting dependencies are explicit.
    run(
        [
            audio,
            '-m',
            'pip',
            'install',
            '--no-deps',
            ort,
            ct2,
            'faster-whisper==1.2.1',
            'piper-tts==1.8.0',
        ]
    )
    (LAYOUT['shared_audio'] / 'installed_gpu_wheels.json').write_text(
        json.dumps({p.name: sha(p) for p in (ort, ct2)}, indent=2) + '\n'
    )
    print(
        'SOURCE AND ENVIRONMENTS STAGED. Next: models.py, native tools/build.sh, doctor.py, then enrollment.'
    )


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
