"""Recorded outlier replay and recovery predicates; no robot/ROS connection."""

import ast
import json
from pathlib import Path
import unittest
import numpy as np
import yaml
from native_core import OdomValidator
from test_odom_recovery import pose

ROOT = Path(__file__).resolve().parents[1]


class RuntimeRecoveryTests(unittest.TestCase):
    def test_recorded_jump_is_stopped_but_does_not_kill_session_after_250ms(self):
        d = json.loads((ROOT / 'tests/fixtures/odometry_jump.json').read_text())
        old, new = np.array(d['old_pose']), np.array(d['new_pose'])
        v = OdomValidator()
        self.assertEqual(v.evaluate(d['old_stamp_s'], old, 0.0), 'ACCEPT')
        self.assertEqual(v.evaluate(d['stamp_s'], new, d['dt_s']), 'HOLD')
        self.assertAlmostEqual(v.last_detail['translation_m'], d['translation_m'])
        limits = v.anchor_limits
        # A smooth, persistent displaced trajectory must NEVER age into safety.
        for i in range(1, 91):
            self.assertEqual(
                v.evaluate(d['stamp_s'] + i / 30.0, new, 0.04 + i / 30.0, True), 'HOLD'
            )
            self.assertIsNone(v.fatal)
            self.assertEqual(v.anchor_limits, limits)
            np.testing.assert_allclose(v.body, old)
        self.assertEqual(v.reason, 'ODOM_HOLD_NEEDS_RELOCALIZATION')
        # Synthetic recovery: three fresh returns to the original frame.
        # The uploaded excerpt does not show whether the real camera returned.
        result = []
        for i in range(1, 4):
            result.append(v.evaluate(d['stamp_s'] + 3.0 + i / 30.0, old, 3.04 + i / 30.0, True))
        self.assertEqual(result, ['HOLD', 'HOLD', 'RECOVERED'])
        self.assertFalse(v.hold)
        self.assertIsNone(v.fatal)
        self.assertEqual(v.recoveries, 1)

    def test_returning_poses_require_stopped_feedback_and_restart_confirmation(self):
        v = OdomValidator()
        v.evaluate(10.0, pose(), 0.0)
        v.evaluate(10.033, pose(x=0.2), 0.033)
        for i in range(2, 20):
            self.assertEqual(v.evaluate(10.0 + i / 30.0, pose(), i / 30.0), 'HOLD')
        self.assertEqual(v.good, 0)
        for i in (20, 21):
            self.assertEqual(v.evaluate(10.0 + i / 30.0, pose(), i / 30.0, True), 'HOLD')
        self.assertEqual(v.evaluate(10.0 + 22 / 30.0, pose(), 22 / 30.0, False), 'HOLD')
        self.assertEqual(v.good, 0)
        for i in (23, 24):
            self.assertEqual(v.evaluate(10.0 + i / 30.0, pose(), i / 30.0, True), 'HOLD')
        self.assertEqual(v.evaluate(10.0 + 25 / 30.0, pose(), 25 / 30.0, True), 'RECOVERED')

    def test_capture_gap_requires_confirmation_without_silently_resetting_origin(self):
        v = OdomValidator()
        v.evaluate(10.0, pose(), 0.0)
        self.assertEqual(v.evaluate(12.0, pose(x=0.01), 2.0, True), 'HOLD')
        for i in (1, 2):
            self.assertEqual(
                v.evaluate(12.0 + i / 30.0, pose(x=0.01), 2.0 + i / 30.0, True), 'HOLD'
            )
        self.assertEqual(v.evaluate(12.1, pose(x=0.01), 2.1, True), 'RECOVERED')
        self.assertAlmostEqual(v.body[0, 3], 0.01)

    def test_camera_tf_authority_is_disabled_in_both_wrapper_override_and_launch(self):
        cfg = yaml.safe_load((ROOT / 'src/go1_navigation/config/zed_navigation.yaml').read_text())
        pos = cfg['/**']['ros__parameters']['pos_tracking']
        self.assertIs(pos['publish_tf'], False)
        self.assertIs(pos['publish_map_tf'], False)
        tree = ast.parse((ROOT / 'src/go1_navigation/launch/camera.launch.py').read_text())
        settings = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value == 'publish_tf':
                        settings.append(ast.literal_eval(v))
        self.assertEqual(settings, ['false'])


if __name__ == '__main__':
    unittest.main()
