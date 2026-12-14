import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dds_transport import validate

ROOT = Path(__file__).resolve().parents[1]


class TransportConfigTests(unittest.TestCase):
    def env(self, root):
        return dict(
            RMW_IMPLEMENTATION='rmw_fastrtps_cpp',
            RMW_FASTRTPS_USE_QOS_FROM_XML='0',
            FASTRTPS_DEFAULT_PROFILES_FILE=str(root / 'tools/fastdds_udp.xml'),
            FASTDDS_DEFAULT_PROFILES_FILE=str(root / 'tools/fastdds_udp.xml'),
        )

    def test_reviewed_profile_and_environment_pass(self):
        with patch.dict(os.environ, self.env(ROOT)):
            self.assertEqual(validate(ROOT)['revision'], 'GO1_UDP_V1')

    def test_wrong_middleware_or_profile_fails_before_robot_launch(self):
        for key in (
            'RMW_IMPLEMENTATION',
            'FASTRTPS_DEFAULT_PROFILES_FILE',
            'FASTDDS_DEFAULT_PROFILES_FILE',
        ):
            with patch.dict(os.environ, {**self.env(ROOT), key: 'unexpected'}):
                with self.assertRaises(RuntimeError):
                    validate(ROOT)

    def test_reenabled_default_shared_memory_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'tools').mkdir()
            original = (ROOT / 'tools/fastdds_udp.xml').read_text()
            (root / 'tools/fastdds_udp.xml').write_text(
                original.replace('<useBuiltinTransports>false', '<useBuiltinTransports>true')
            )
            with patch.dict(os.environ, self.env(root)):
                with self.assertRaises(RuntimeError):
                    validate(root)
