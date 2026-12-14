"""Pose promotion through continuous capture history, not track ID alone."""

import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from appearance_memory import AppearanceMemory
from recognition_gallery import RecognitionGallery
from recognition_profile import PROFILES


def vec(angle, axis=1):
    v = np.zeros(512, np.float32)
    v[0] = math.cos(angle)
    v[axis] = math.sin(angle)
    return v


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.g = RecognitionGallery(self.tmp.name, 'test', 512, 512, dict(PROFILES['gpu']))
        self.g.commit_body('original', (2, 0), 1, [vec(0)] * 3, {})
        self.m = AppearanceMemory(512, 512)

    def observation(self, t, angle, recognized=False):
        # Continuous tracking runs faster than feature inference.
        start = self.m.last_stamp if self.m.last_stamp is not None else t
        for stamp in np.arange(start + 0.05, t, 0.05):
            self.m.observe('new', float(stamp), (2, 0), True)
        self.m.observe('new', t, (2, 0), True)
        result = dict(
            stamp_ns=round(t * 1e9),
            image_stamp_ns=round(t * 1e9),
            body=vec(angle).tolist(),
            face=None,
        )
        self.m.add(result, dict(target_id='new', appearance_epoch=self.m.epoch), recognized)

    def sequence(self):
        for t, angle in (
            (10, 1.2),
            (10.5, 1.2),
            (11, 0.85),
            (11.5, 0.85),
            (12, 0.35),
            (12.5, 0.35),
        ):
            self.observation(t, angle, angle < 0.4)

    def promote(self):
        b = vec(0.20)
        report = self.g.recognition_candidate(b)
        outcome = self.g.commit_body('new', (2, 0), 13, [b] * 3, {})
        return self.g.learn_earlier_views(outcome['person'], self.m, [b] * 3, [], 13, report)

    def test_different_pose_is_backfilled_only_after_close_confirmed_match(self):
        self.sequence()
        self.m.observe('new', 13, (2, 0), True)
        self.assertTrue(self.m.needs_learning())
        self.assertIsNone(self.g.recognition_candidate(vec(1.2))['index'])
        result = self.promote()
        self.assertGreater(result['added'], 0)
        self.assertEqual(len(self.g.records), 1)
        self.assertEqual(self.g.recognition_candidate(vec(1.2))['index'], 0)
        restored = RecognitionGallery(self.tmp.name, 'test', 512, 512, dict(PROFILES['gpu']))
        self.assertEqual(restored.recognition_candidate(vec(1.2))['index'], 0)
        self.assertEqual(restored.records[0]['metadata']['last_pose_learning']['track'], 'new')

    def test_crossing_or_disappearance_invalidates_all_earlier_poses_and_inflight_requests(self):
        self.sequence()
        epoch = self.m.epoch
        self.m.observe('new', 12.6, (2, 0), False)
        self.m.observe('new', 12.7, (2, 0), True)
        self.assertFalse(
            self.m.add(
                dict(stamp_ns=12700000000, image_stamp_ns=12700000000, body=vec(1.2)),
                dict(target_id='new', appearance_epoch=epoch),
            )
        )
        self.assertFalse(self.m.samples)
        self.assertEqual(self.promote()['added'], 0)

    def test_long_gap_or_same_id_position_jump_clears_episode(self):
        for stamp, xy in ((13.1, (2, 0)), (12.6, (-1, 1))):
            self.m.reset()
            self.sequence()
            old = self.m.epoch
            self.m.observe('new', stamp, xy, True)
            self.assertGreater(self.m.epoch, old)
            self.assertFalse(self.m.samples)

    def test_unconnected_pose_cannot_be_attached_just_because_id_is_unchanged(self):
        for t, a in ((10, 2.0), (10.5, 2.0), (11, 0.0), (11.5, 0.0)):
            self.observation(t, a, a == 0)
        self.m.observe('new', 12, (2, 0), True)
        report = self.g.recognition_candidate(vec(0))
        r = self.g.learn_earlier_views('person_0001', self.m, [vec(0)] * 3, [], 12, report)
        self.assertEqual(r['added'], 0)
        self.assertIsNone(self.g.recognition_candidate(vec(2.0))['index'])

    def test_permissive_match_can_skip_but_cannot_teach_borderline_templates(self):
        self.sequence()
        report = self.g.recognition_candidate(vec(math.acos(0.70)))
        r = self.g.learn_earlier_views('person_0001', self.m, [vec(0.79)] * 3, [], 12.5, report)
        self.assertEqual(r['reason'], 'MATCH_NOT_STRONG_ENOUGH_TO_LEARN')

    def test_pose_matching_another_saved_person_is_not_promoted(self):
        self.g.save_record(None, vec(1.2), 1, (2, 1), {})
        self.sequence()
        self.m.observe('new', 13, (2, 0), True)
        self.promote()
        self.assertLess(max(float(vec(1.2) @ b) for b in self.g.records[0]['body_views']), 0.9)

    def test_view_banks_are_bounded_and_keep_the_initial_template(self):
        bank = [vec(0)]
        for i in range(20):
            bank = self.g.add_views(bank, [vec(0.7, axis=i + 1)])
        self.assertLessEqual(len(bank), 8)
        self.assertTrue(np.allclose(bank[0], vec(0)))


if __name__ == '__main__':
    unittest.main()
