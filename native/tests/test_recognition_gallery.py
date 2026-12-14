"""Regression for duplicate enrollments, multi-view storage and model migration."""

import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
from people_core import VisitBook
from recognition_gallery import RecognitionGallery, DeferredEnrollment
from recognition_profile import PROFILES, GPU_PROFILE, model_key, gallery_for


def axis(n, i=0):
    a = np.zeros(n, np.float32)
    a[i] = 1
    return a


def similar(n, cosine, i=1):
    return cosine * axis(n) + np.sqrt(1 - cosine * cosine) * axis(n, i)


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.g = RecognitionGallery(self.tmp.name, 'test', 512, 512, dict(PROFILES['gpu']))

    def tearDown(self):
        self.tmp.cleanup()

    def test_lower_threshold_recognizes_three_observations_without_another_record(self):
        b = axis(512)
        self.g.commit_body('old', (2, 0), 1, [b] * 3, {})
        for t in (10, 10.25, 10.5):
            r = self.g.revisit('new', (2, 0), t, similar(512, 0.75))
        self.assertTrue(r['confirmed'])
        self.assertEqual(len(self.g.records), 1)
        self.assertFalse(self.g.eligible('new', (2, 0), 10.6))

    def test_ambiguous_duplicate_scores_defer_and_never_create_third_entry(self):
        # Same failure shape as the supplied .879/.854 scores: two plausible
        # gallery records, insufficient separation; old commit created another.
        for value in (0.879, 0.854):
            self.g.save_record(None, similar(512, value), 1, (2, 0), {})
        r = self.g.recognition_candidate(axis(512))
        self.assertTrue(r['ambiguous'])
        with self.assertRaises(DeferredEnrollment):
            self.g.commit_body('id3', (2, 0), 10, [axis(512)] * 3, {})
        self.assertEqual(len(self.g.records), 2)
        self.assertEqual(len(list(Path(self.tmp.name).glob('person_*.npz'))), 2)
        for t in (70, 70.2, 70.5):
            r = self.g.revisit('id4', (2, 0), t, axis(512))
        self.assertFalse(r['confirmed'])
        self.assertTrue(r['defer'])
        self.assertIsNone(r['person'])
        self.assertFalse(self.g.eligible('id4', (2, 0), 71))

    def test_face_resolves_body_ambiguity_on_same_record(self):
        self.g.save_record(axis(512), axis(512), 1, (2, 0), {})
        self.g.save_record(axis(512, 1), axis(512), 1, (2, 1), {})
        r = self.g.recognition_candidate(axis(512), axis(512, 1))
        self.assertEqual(r['index'], 1)
        self.assertEqual(r['reason'], 'FACE_ASSISTED_BODY_MATCH')

    def test_uncertain_close_match_does_not_become_new_person_but_dissimilar_does(self):
        self.g.commit_body('a', (2, 0), 1, [axis(512)] * 3, {})
        with self.assertRaises(DeferredEnrollment):
            self.g.commit_body('b', (2, 0), 10, [similar(512, 0.60)] * 3, {})
        result = self.g.commit_body('c', (2, 0), 10, [axis(512, 2)] * 3, {})
        self.assertTrue(result['new_record'])
        self.assertEqual(len(self.g.records), 2)

    def test_other_visible_track_cannot_silently_reuse_identity_or_create_duplicate(self):
        self.g.commit_body('a', (2, 0), 10, [axis(512)] * 3, {})
        with self.assertRaises(DeferredEnrollment):
            self.g.commit_body('b', (2, 1), 10.1, [axis(512)] * 3, {})
        self.assertEqual(len(self.g.records), 1)

    def test_verified_view_bank_survives_restart_and_matches_new_angle(self):
        a = axis(512)
        b = similar(512, 0.75)
        self.g.commit_body('a', (2, 0), 1, [a] * 3, {})
        r = self.g.commit_body('b', (2, 0), 10, [b] * 3, {})
        self.assertFalse(r['new_record'])
        self.assertEqual(r['body_views'], 2)
        restored = RecognitionGallery(self.tmp.name, 'test', 512, 512, dict(PROFILES['gpu']))
        self.assertEqual(len(restored.records), 1)
        self.assertAlmostEqual(restored.body_candidate(b)['body_cosine'], 1.0, places=5)

    def test_low_quality_or_invalid_burst_cannot_poison_views(self):
        self.g.commit_body('a', (2, 0), 1, [axis(512)] * 3, {})
        with self.assertRaises(ValueError):
            self.g.commit_body('b', (2, 0), 10, [axis(512), -axis(512), axis(512, 1)], {})
        self.assertEqual(len(self.g.records[0]['body_views']), 1)

    def test_legacy_records_remain_loadable_with_lower_legacy_profile(self):
        legacy = VisitBook(self.tmp.name, model_key='old')
        legacy.commit_body('old', (2, 0), 1, [axis(768)] * 3, {})
        loaded = RecognitionGallery(self.tmp.name, 'old', 768, 128, dict(PROFILES['legacy']))
        self.assertEqual(len(loaded.records), 1)
        self.assertIsNotNone(loaded.body_candidate(similar(768, 0.84))['index'])
        self.assertEqual(len(loaded.records[0]['body_views']), 1)

    def test_gpu_engine_rebuild_does_not_invalidate_weight_identity(self):
        m = dict(
            profile=GPU_PROFILE,
            preprocessing='v1',
            body=dict(onnx_sha256='b', engine_sha256='1'),
            face=dict(onnx_sha256='f'),
            detector=dict(onnx_sha256='d'),
        )
        rebuilt = copy.deepcopy(m)
        rebuilt['body']['engine_sha256'] = '2'
        self.assertEqual(model_key(m), model_key(rebuilt))
        rebuilt['body']['onnx_sha256'] = 'different'
        self.assertNotEqual(model_key(m), model_key(rebuilt))
        g = gallery_for(Path(self.tmp.name), m)
        self.assertIn('gpu_', g.directory.name)
        self.assertEqual(g.body_dim, 512)


if __name__ == '__main__':
    unittest.main()
