"""Exercise the real preflight in a new interpreter; native interfaces are fixtures."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import robot_check

ROOT = Path(__file__).resolve().parents[1]


def native_fixture(source):
    for name, classes in robot_check.REQUIRED.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for cls, methods in classes.items():
            if cls:
                lines.append('class ' + cls + ':')
            for method in methods:
                lines.append(('    ' if cls else '') + 'def ' + method + '(*args, **kwargs): pass')
        path.write_text('\n'.join(lines) + '\n')
    for name in (
        'tools/env.sh',
        'go1_nav_service.py',
        'src/go1_navigation/scripts/embedding_worker.py',
    ):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# Offline interface fixture only\n')
    (source / 'models').mkdir()
    (source / 'models/manifest.json').write_text('{"profile":"OFFLINE_TEST_FIXTURE"}')
    hands = source / 'visitor_assistant_demo/gesture_models'
    hands.mkdir()
    (hands / 'fixture.onnx').write_bytes(b'not a real model')
    (hands / 'manifest.json').write_text(
        json.dumps(
            {
                'models': [
                    dict(
                        file='fixture.onnx', sha256=hashlib.sha256(b'not a real model').hexdigest()
                    )
                ]
            }
        )
    )


class Preflight(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.target = base / 'application'
        self.source = base / 'native'
        self.target.mkdir()
        self.source.mkdir()
        records = json.loads((ROOT / 'source-checksums.json').read_text())
        for name in [*records, 'source-checksums.json']:
            path = self.target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, path)
        native_fixture(self.source)

    def run_check(self):
        env = os.environ.copy()
        for name in ('PYTHONPATH', 'PYTHONHOME'):
            env.pop(name, None)
        env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run(
            [
                sys.executable,
                '-B',
                str(self.target / 'integration_check.py'),
                '--source',
                str(self.source),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )

    def test_installed_chain_matches_real_engine_without_hardware(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout.split('ROBOT_INTEGRATION_CHECK ', 1)[1])
        self.assertEqual(report['dialogue_chain'], ['RobotEngine', 'AudioEngine', 'Engine'])
        self.assertFalse(report['physical_hardware_tested'])
        self.assertEqual(report['native_interfaces']['identity_profile'], 'OFFLINE_TEST_FIXTURE')

    def test_old_or_edited_runtime_is_rejected(self):
        path = self.target / 'fast_agent/engine.py'
        path.write_bytes(path.read_bytes() + b'\n# unreviewed change\n')
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('file differs: fast_agent/engine.py', result.stderr)

    def test_shadow_package_is_rejected_before_import(self):
        path = self.source / 'fast_agent'
        path.mkdir()
        (path / '__init__.py').write_text('raise AssertionError("must not be imported")\n')
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('shadows the integrated package', result.stderr)
        self.assertNotIn('AssertionError', result.stderr)

    def test_missing_native_interface_is_rejected(self):
        (self.source / 'visitor_assistant_demo/robot_dialogue.py').write_text(
            '# Missing proof validation\n'
        )
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Missing installed interface', result.stderr)

    def test_missing_or_changed_gesture_model_is_rejected(self):
        (self.source / 'visitor_assistant_demo/gesture_models/fixture.onnx').write_bytes(b'changed')
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Hand model checksum mismatch', result.stderr)
