#!/usr/bin/env python3
"""Read-only check of the integrated application and installed native interfaces."""
import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/mnt/nvme/projects/go1_ros_people_v1')


def check(target=ROOT, source=SOURCE):
    target, source = Path(target).resolve(), Path(source).resolve()
    records = json.loads((target / 'source-checksums.json').read_text())
    if not records or 'robot_remote.sh' not in records or 'fast_agent/engine.py' not in records:
        raise RuntimeError('Incomplete integrated application manifest')
    for name, expected in records.items():
        path = target / name
        if (
            Path(name).is_absolute()
            or '..' in Path(name).parts
            or not path.resolve().is_relative_to(target)
        ):
            raise RuntimeError('Invalid integrated application path: ' + name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Integrated application file differs: ' + name)

    # robot_worker.py gives the native source directory precedence. Check that
    # this cannot silently load a second, older dialogue implementation.
    for name in ('fast_agent', 'audio_agent', 'robot_agent'):
        spec = importlib.machinery.PathFinder.find_spec(name, [str(source), str(target)])
        expected = target / name / '__init__.py'
        if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
            raise RuntimeError('Native source shadows the integrated package: ' + name)

    spec = importlib.util.spec_from_file_location(
        'go1_integration_native_check', target / 'robot_check.py'
    )
    native_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native_check)
    native = native_check.check(source)
    for name in (
        'tools/env.sh',
        'go1_nav_service.py',
        'src/go1_navigation/scripts/embedding_worker.py',
    ):
        if not (source / name).is_file():
            raise RuntimeError('Missing installed launch dependency: ' + name)

    # Import definitions only: no model initialization, microphone, camera,
    # service start, identity enrollment, robot connection or navigation call.
    sys.path[:0] = [str(source), str(target)]
    origins = {}
    for name in (
        'fast_agent.engine',
        'fast_agent.controls',
        'fast_agent.prompts',
        'audio_agent.dialogue',
        'robot_agent.dialogue',
        'robot_agent.service',
    ):
        module = importlib.import_module(name)
        expected = target / (name.replace('.', '/') + '.py')
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError('Wrong imported module: ' + name)
        origins[name] = str(expected)
    engine = sys.modules['fast_agent.engine'].Engine
    audio = sys.modules['audio_agent.dialogue'].AudioEngine
    robot = sys.modules['robot_agent.dialogue'].RobotEngine
    if audio.__bases__ != (engine,) or robot.__bases__ != (audio,):
        raise RuntimeError('Moving robot is not attached to the verified dialogue engine')
    return dict(
        ok=True,
        revision='GO1_APPLICATION_CHECK',
        target=str(target),
        application_files_verified=len(records),
        dialogue_chain=['RobotEngine', 'AudioEngine', 'Engine'],
        imported_modules=origins,
        native_interfaces=native,
        physical_hardware_tested=False,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=ROOT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    args = parser.parse_args()
    try:
        print('ROBOT_INTEGRATION_CHECK', json.dumps(check(args.target, args.source)), flush=True)
    except Exception as exc:
        raise SystemExit('ROBOT_INTEGRATION_ERROR: ' + type(exc).__name__ + ': ' + str(exc))
