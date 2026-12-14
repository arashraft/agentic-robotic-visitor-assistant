import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import unittest


class DebugArchive(unittest.TestCase):
    def test_archive_includes_failed_start_and_current_run_without_models_or_gallery(self):
        p = Path(__file__).resolve().parents[1] / 'tools/collect_debug.py'
        spec = importlib.util.spec_from_file_location('test_collect_debug_tool', p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.command = lambda args, timeout=20: (b'journal evidence', dict(command=args, returncode=0))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('failed_start', 'working'):
                folder = root / 'runs' / name
                folder.mkdir(parents=True)
                (folder / 'adapter.jsonl').write_text(
                    json.dumps(dict(event='START_FRAME_READY', run=name)) + '\n'
                )
            (root / 'runs/working/bridge.jsonl').write_text(
                json.dumps(
                    dict(
                        event='MOTION_STATUS',
                        reason='BRAKING_ENVELOPE_BLOCKED',
                        blocking=dict(collision=dict(kind='OBSERVED_OBSTACLE', cell_xy=[0.2, 0.5])),
                    )
                )
                + '\n{"partial":'
            )
            (root / 'runs/working/image.jpg').write_bytes(b'private-image')
            (root / 'data').mkdir()
            (root / 'data/private.npz').write_bytes(b'private-vectors')
            (root / 'src').mkdir()
            (root / 'src/code.py').write_text('a=1\n')
            archive = m.collect(root)
            with tarfile.open(archive) as f:
                names = f.getnames()
                s = json.loads(f.extractfile('diagnostics_summary.json').read())
                self.assertEqual(len(s['startup']), 2)
                self.assertEqual(len(s['collisions']), 1)
                self.assertIn('service_journal.txt', names)
                self.assertIn('source_hashes.json', names)
                self.assertFalse(any('private' in n or 'image.jpg' in n for n in names))


if __name__ == '__main__':
    unittest.main()
