import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from robot_agent.dialogue import RobotModel, RobotEngine
from audio_agent.client import AudioClient
from collect_robot import collect

ROOT = Path(__file__).resolve().parents[1]


class Context(unittest.IsolatedAsyncioTestCase):
    async def test_only_delivery_context_changes_and_same_model_is_used(self):
        class Model:
            async def generate(self, *args):
                self.args = args
                return {'result': 1}

        m = Model()
        a = RobotModel(m)
        messages = [
            dict(
                role='system',
                content='Only supervisor delivery is simulated in this console; the lab itself is not a simulation.',
            )
        ]
        old = copy.deepcopy(messages)
        result = await a.generate(messages, None, 12, 300, 'answer')
        self.assertEqual(messages, old)
        self.assertEqual(result, {'result': 1})
        self.assertIn('searches for the enrolled supervisor', m.args[0][0]['content'])
        self.assertNotIn('stationary', m.args[0][0]['content'])
        self.assertEqual(m.args[2:], (12, 300, 'answer'))

    async def test_external_cancel_command_reaches_worker_without_shell_interpolation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            source = p / 'source'
            audio = p / 'audio'
            (audio / 'scripts').mkdir(parents=True)
            (audio / 'scripts/50_demo_env.sh').write_text('true\n')
            (source / 'visitor_assistant_demo').mkdir(parents=True)
            (source / 'visitor_assistant_demo/settings.json').write_text(
                json.dumps({'audio_root': str(audio)})
            )
            c = AudioClient(
                ROOT,
                source,
                p / 'out',
                external_cancel=source / 'runtime/visitor_assistant_demo/cancel_audio',
            )
            with patch('asyncio.create_subprocess_exec', side_effect=OSError('test')) as start:
                with self.assertRaises(OSError):
                    await c.start()
                args = start.call_args.args
                self.assertIn('--external-cancel "$6"', args[2])
                self.assertEqual(args[-1], str(c.external_cancel))

    def test_update_checksums_and_preflight_before_launch(self):
        import hashlib

        records = json.loads((ROOT / 'source-checksums.json').read_text())
        self.assertTrue(records)
        for name, digest in records.items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest, name)
        remote = (ROOT / 'robot_remote.sh').read_text()
        check = '"$GO1_FAST_PYTHON" -B "$GO1_PACKAGE/integration_check.py" --source "$VISITOR_ROOT"'
        self.assertEqual(remote.count(check), 1)
        self.assertLess(remote.index(check), remote.index('sudo /usr/bin/python3'))

    def test_windows_default_is_new_mission_and_stationary_is_new_audio(self):
        text = (ROOT / 'robot_console.ps1').read_text()
        self.assertIn('go1_fast_robot_r1/robot_remote.sh', text)
        self.assertIn('go1_fast_robot_r1/run.sh audio', text)
        self.assertNotIn('r8_stationary.sh $testMode', text)

    def test_collect_current_run_omits_embedding_and_wave_files(self):
        import zipfile

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            run = p / 'var/robot_runs/one'
            run.mkdir(parents=True)
            source = p / 'source'
            nav = source / 'runs/one'
            nav.mkdir(parents=True)
            (p / 'var/LAST_ROBOT_RUN.txt').write_text(str(run))
            (run / 'configuration.json').write_text(
                json.dumps(dict(source=str(source), native_run=str(nav)))
            )
            (run / 'dialogue_worker.log').write_text('actual run')
            (run / 'recording.wav').write_bytes(b'audio')
            (nav / 'person.npz').write_bytes(b'vectors')
            (run / 'solo_identity/data').mkdir(parents=True)
            (run / 'solo_identity/data/private.json').write_text('{"names":"test only"}')
            (nav / 'embedding_worker.log').write_text('TENSORRT_GPU_FP16')
            with patch('subprocess.run', side_effect=FileNotFoundError()):
                archive = collect(p)
            with zipfile.ZipFile(archive) as z:
                self.assertIn('application/dialogue_worker.log', z.namelist())
                self.assertIn('navigation/embedding_worker.log', z.namelist())
                self.assertFalse(any(x.endswith(('.npz', '.wav')) for x in z.namelist()))
                self.assertFalse(any('solo_identity/data' in x for x in z.namelist()))

    def test_gpu_vision_worker_has_no_dialogue_or_speech_import(self):
        import ast

        tree = ast.parse((ROOT / 'vision_worker.py').read_text())
        imports = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertIn('visitor_assistant_demo.gesture_range', imports)
        self.assertFalse(
            any('stationary_worker' in n or 'llm' in n or 'audio_agent' in n for n in imports)
        )
