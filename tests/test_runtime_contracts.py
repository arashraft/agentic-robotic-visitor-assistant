"""Behavioral coverage for the shared flow, roster, settings and worker transport."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'native'), str(ROOT / 'app')]
from visitor_assistant_demo import roster, cli
from visitor_assistant_demo.resident_client import ResidentClient, AudioOperationError
from visitor_assistant_demo.robot_flow import VisitorFlow
from robot_agent.presence import ClassicFlow

spec = importlib.util.spec_from_file_location(
    'shared_worker_settings', ROOT / 'shared_audio/visitor_assistant/settings.py'
)
settings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(settings)


class SharedFlow(unittest.TestCase):
    def test_presence_uses_production_flow(self):
        self.assertIn(VisitorFlow, ClassicFlow.__mro__)
        self.assertEqual(
            Path(sys.modules[VisitorFlow.__module__].__file__).resolve(),
            ROOT / 'native/visitor_assistant_demo/robot_flow.py',
        )


class Roster(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'visitor_assistant_demo').mkdir()
        (self.root / 'runs').mkdir()
        (self.root / 'runs/LATEST.txt').write_text('current-run')
        self.config = {p: {'name': p.title(), 'aliases': [p]} for p in ('arash', 'fallah')}
        (self.root / 'visitor_assistant_demo/settings.json').write_text(
            json.dumps({'supervisors': self.config})
        )
        self.lock = patch.object(roster, 'enrollment_lock', contextlib.nullcontext)
        self.lock.start()
        self.addCleanup(self.lock.stop)

    def test_initialize_without_legacy_knowledge_or_models(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = cli.main(['--root', str(self.root), 'init-roster'])
        self.assertEqual(result, {'arash': 'arash', 'fallah': 'fallah'})
        self.assertFalse((self.root / 'knowledge').exists())

    def test_session_preserves_names_and_expires_previous_run(self):
        roster.initialize_names(self.root, self.config)
        folder = self.root / 'data/visitor_assistant'
        names = (folder / 'supervisor_names.json').read_bytes()
        (folder / 'supervisor_presence.json').write_text(
            json.dumps({'schema': 1, 'run': 'old', 'people': {'other': {'state': 'available'}}})
        )
        with contextlib.redirect_stdout(io.StringIO()):
            result = roster.session_roster(self.root, 'arash', now=100)
        data = json.loads((folder / 'supervisor_presence.json').read_text())
        self.assertEqual(result['selected'], ['arash'])
        self.assertEqual(data['run'], 'current-run')
        self.assertNotIn('other', data['people'])
        self.assertEqual(data['people']['arash'], {'state': 'available', 'confirmed_unix_s': 100})
        self.assertEqual(data['people']['fallah']['state'], 'unavailable')
        self.assertEqual(names, (folder / 'supervisor_names.json').read_bytes())

    def test_unresolved_selection_does_not_write_availability(self):
        with self.assertRaisesRegex(RuntimeError, 'no resolved enrolled name'):
            roster.session_roster(self.root, 'arash')
        self.assertFalse((self.root / 'data/visitor_assistant/supervisor_presence.json').exists())


class SharedSettings(unittest.TestCase):
    def test_defaults_match_current_workers(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(
                settings.load_settings(td),
                {
                    'asr_model': 'medium.en',
                    'asr_compute_type': 'float16',
                    'models_dir': 'models/visitor_assistant',
                },
            )

    def test_unknown_and_escaping_settings_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'config').mkdir()
            for value in ({'llm_model': 'old'}, {'models_dir': '../outside'}, {'asr_model': ''}):
                (root / 'config/visitor_assistant.json').write_text(json.dumps(value))
                with self.subTest(value=value), self.assertRaises(ValueError):
                    settings.load_settings(root)


class WorkerTransport(unittest.TestCase):
    def test_explicit_worker_survives_completed_audio_error(self):
        worker = '''import json,sys
for line in sys.stdin:
 r=json.loads(line)
 out={'request_id':r['request_id'], 'ok':r['op']!='listen', 'data':r['op'], 'error':'recording failed'}
 print(json.dumps(out),flush=True)
'''
        with tempfile.TemporaryDirectory() as td:
            with ResidentClient(
                Path(td) / 'worker.log', command=[sys.executable, '-u', '-c', worker]
            ) as client:
                self.assertEqual(client.call('health', timeout=2), 'health')
                with self.assertRaises(AudioOperationError):
                    client.call('listen', timeout=2)
                self.assertEqual(client.call('health', timeout=2), 'health')
            self.assertIsNotNone(client.process.poll())

    def test_no_implicit_obsolete_worker(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'worker.log'
            with self.assertRaises(ValueError):
                ResidentClient(path, command=[])
            self.assertFalse(path.exists())
