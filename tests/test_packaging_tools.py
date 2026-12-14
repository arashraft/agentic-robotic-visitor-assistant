"""Regression checks for preservation guarantees introduced by this release."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import setup
from common import sha
from models import install_bytes, download
from verify_source import verify


class Preservation(unittest.TestCase):
    def test_existing_deployment_rejected_before_any_creation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old = root / 'existing'
            old.mkdir()
            (old / 'code').write_text('working')
            new = root / 'new'
            with self.assertRaisesRegex(ValueError, 'already exists'):
                setup.check_destinations([new, old], 'token')
            self.assertFalse(new.exists())
            self.assertEqual((old / 'code').read_text(), 'working')

    def test_symlinked_parent_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / 'working'
            target.mkdir()
            link = root / 'alias'
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'Symlink'):
                setup.check_destinations([link / 'new'], 'token')
            self.assertFalse((target / 'new').exists())

    def test_resume_requires_same_owner(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / setup.MARKER).write_text(json.dumps({'source': 'old'}))
            with self.assertRaises(ValueError):
                setup.check_destinations([root], 'new', resume=True)
            setup.check_destinations([root], 'old', resume=True)

    def test_resume_preserves_edited_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            target = root / 'target'
            source.mkdir()
            target.mkdir()
            (source / 'a.py').write_text('new')
            (target / 'a.py').write_text('user edit')
            with self.assertRaisesRegex(ValueError, 'edited'):
                setup.copy_source(source, target)
            self.assertEqual((target / 'a.py').read_text(), 'user edit')

    def test_bad_download_does_not_publish_partial_asset(self):
        import io

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'model.onnx'
            with patch('urllib.request.urlopen', return_value=io.BytesIO(b'corrupt')):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    download('https://example.org/model', dest, '0' * 64)
            self.assertFalse(dest.exists())

    def test_existing_asset_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / 'download'
            dest = root / 'model'
            src.write_bytes(b'new')
            dest.write_bytes(b'known working')
            with self.assertRaisesRegex(ValueError, 'Preserving'):
                install_bytes(src, dest)
            self.assertEqual(dest.read_bytes(), b'known working')

    def test_successful_asset_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / 'download'
            dest = root / 'nested/model'
            src.write_bytes(b'valid asset')
            for _ in range(2):
                self.assertEqual(install_bytes(src, dest, sha(src)), sha(src))
            self.assertEqual(dest.read_bytes(), b'valid asset')

    def test_corrupt_source_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'config').mkdir()
            (root / 'app').mkdir()
            (root / 'app/test.py').write_text('edited')
            (root / 'config/source-checksums.json').write_text(
                json.dumps(
                    [
                        {
                            'repository_path': 'app/test.py',
                            'sha256': '0' * 64,
                        }
                    ]
                )
            )
            from common import native_digest

            (root / 'config/build-inputs.json').write_text(
                json.dumps({'native_source_sha256': native_digest(root / 'native')})
            )
            result = verify(repo=root)
            self.assertFalse(result['source_matches'])
            self.assertEqual(result['failures'][0]['error'], 'hash differs')

    def test_wheel_architecture_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'onnxruntime_gpu-1.24.0-cp310-cp310-linux_x86_64.whl'
            p.write_bytes(b'example')
            with self.assertRaisesRegex(ValueError, 'aarch64'):
                setup.validate_wheel(p, 'onnxruntime_gpu')


if __name__ == '__main__':
    unittest.main()
