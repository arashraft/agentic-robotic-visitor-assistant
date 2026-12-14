"""Exercise the real bash -> worker -> legacy-settings boundary without models."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from voice_client import Voice


ENV_SCRIPT = '''\
# Same root-dependent configuration assignments as 50_demo_env.sh.
export GO1_CONFIG="$GO1_DEMO_ROOT/config/system.yaml"
export GO1_DEMO_CONFIG="$GO1_DEMO_ROOT/simple_demo/config.json"
'''
SYSTEM_SETTINGS = '''\
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.getenv('GO1_CONFIG', PROJECT_ROOT / 'config/system.yaml'))
with CONFIG_PATH.open() as stream:
    data = stream.read()
'''
VISITOR_SETTINGS = '''\
import json
import sys
from pathlib import Path
def load_settings(root):
    assert not any(name in sys.modules for name in
        ('rclpy', 'faster_whisper', 'ctranslate2', 'piper', 'audio.live_audio'))
    return json.loads((Path(root) / 'config/visitor_assistant.json').read_text())
'''


class AudioEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'audio project $(not_a_command)'
        self.log = Path(self.tmp.name) / 'audio.log'
        for folder in ('scripts', 'config', 'visitor_assistant'):
            (self.root / folder).mkdir(parents=True)
        for folder in ('config', 'visitor_assistant'):
            (self.root / folder / '__init__.py').write_text('')
        (self.root / 'scripts/50_demo_env.sh').write_text(ENV_SCRIPT)
        (self.root / 'config/settings.py').write_text(SYSTEM_SETTINGS)
        (self.root / 'config/system.yaml').write_text('audio: {}\n')
        (self.root / 'config/visitor_assistant.json').write_text(
            json.dumps(dict(asr_model='existing-medium', asr_compute_type='float16'))
        )
        (self.root / 'visitor_assistant/settings.py').write_text(VISITOR_SETTINGS)
        env = dict(os.environ)
        env.pop('GO1_DEMO_ROOT', None)
        env.pop('GO1_CONFIG', None)
        self.environment = patch.dict(os.environ, env, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def query(self):
        voice = Voice(self.root, self.log)
        try:
            return voice.call('check_config', timeout=5)
        finally:
            voice.close()
            voice.process.stdin.close()
            voice.process.stdout.close()

    def test_old_source_order_reproduces_root_config_path(self):
        result = subprocess.run(
            [
                'bash',
                '-c',
                'source "$1/scripts/50_demo_env.sh"; printf "%s" "$GO1_CONFIG"',
                'legacy-reproduction',
                str(self.root),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout, '/config/system.yaml')

    def test_missing_parent_root_fixed_and_configured_model_preserved(self):
        response = self.query()
        self.assertEqual(response['system_config'], str(self.root / 'config/system.yaml'))
        self.assertEqual(response['model'], 'existing-medium')
        self.assertFalse(response['models_loaded'])
        self.assertNotIn('GO1_DEMO_ROOT', os.environ)
        self.assertIn('AUDIO_CONFIG_READY', self.log.read_text())

    def test_inherited_other_project_is_not_used(self):
        os.environ['GO1_DEMO_ROOT'] = '/another/project'
        os.environ['GO1_CONFIG'] = '/config/system.yaml'
        response = self.query()
        self.assertEqual(response['audio_root'], str(self.root))
        self.assertEqual(os.environ['GO1_DEMO_ROOT'], '/another/project')

    def test_missing_config_identifies_actual_project_and_logs_traceback(self):
        (self.root / 'config/system.yaml').unlink()
        with self.assertRaisesRegex(RuntimeError, 'Existing visitor audio configuration missing'):
            self.query()
        log = self.log.read_text()
        self.assertIn('Traceback', log)
        self.assertIn(str(self.root / 'config/system.yaml'), log)

    def test_broken_env_script_override_is_reported_before_models(self):
        (self.root / 'scripts/50_demo_env.sh').write_text('export GO1_CONFIG=/wrong/system.yaml\n')
        with self.assertRaisesRegex(RuntimeError, 'Speech GO1_CONFIG='):
            self.query()


if __name__ == '__main__':
    unittest.main()
