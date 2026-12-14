"""Execute the native startup fixture's mask against the real adapter check.

ROS transport alone is substituted. This catches invalid fixture dimensions
on the host, before the native DDS gate is attempted on Jetson.
"""

import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace as N
import unittest
import numpy as np
from mask_model import make_mask

ROOT = Path(__file__).resolve().parents[1]


class StartupFixtureTests(unittest.TestCase):
    def test_native_roi_fixture_passes_actual_adapter_validation(self):
        path = ROOT / 'tools/test_startup_native.py'
        definition = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == 'make_test_roi'
        )
        symbols = dict(
            np=np, make_mask=make_mask, Image=lambda: N(header=N(stamp=N(sec=1, nanosec=0)))
        )
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), symbols)
        roi = symbols['make_test_roi']()
        self.assertAlmostEqual(roi.width / roi.height, 1.6)
        self.assertEqual(len(roi.data), roi.height * roi.step)
        path = ROOT / 'src/go1_navigation/scripts/zed_adapter.py'
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == 'Adapter'
        )
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'roi')
        symbols = dict(np=np, make_mask=make_mask, stamp_s=lambda s: s.sec + s.nanosec * 1e-9)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), symbols)
        with tempfile.TemporaryDirectory() as tmp:
            node = N(
                roi_raw_count=0,
                roi_ok=False,
                fatal=None,
                log=N(directory=Path(tmp), write=lambda *a, **kw: None),
                get_logger=lambda: N(info=lambda *a: None),
            )
            symbols['roi'](node, roi)
            self.assertIsNone(node.fatal, node.fatal)
            self.assertTrue(node.roi_ok)
            self.assertTrue((Path(tmp) / 'zed_applied_roi.png').is_file())


if __name__ == '__main__':
    unittest.main()
