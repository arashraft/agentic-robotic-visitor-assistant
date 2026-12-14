"""Small-crop and body-first policy regressions; no model files or motors."""

import tempfile
import types
import unittest
import cv2
import numpy as np
from embedding_geometry import crop_box
from embedding_models import Models
from people_core import VisitBook, normalized
from test_people_reliability import Worker, image_message, vector


def axis(n, index=0):
    v = np.zeros(n, np.float32)
    v[index] = 1.0
    return v


class SmallCropTests(unittest.TestCase):
    def test_small_body_is_accepted_but_empty_and_wrong_resolution_are_not(self):
        im = np.zeros((30, 20, 3), np.uint8)
        self.assertEqual(crop_box(im, [2, 3, 14, 27]).shape, (24, 12, 3))
        self.assertEqual(crop_box(im, [0, 0, 1, 1]).shape, (1, 1, 3))
        with self.assertRaisesRegex(ValueError, 'Empty'):
            crop_box(im, [2, 2, 2, 3])
        with self.assertRaisesRegex(ValueError, 'outside'):
            crop_box(im, [0, 0, 100, 200])

    def test_tiny_face_short_eye_distance_and_low_sharpness_are_not_vetoes(self):
        m = Models.__new__(Models)
        m.face_net = types.SimpleNamespace(
            alignCrop=lambda *a: np.zeros((112, 112, 3), np.uint8), feature=lambda im: axis(128)
        )
        # 6x8 face, 2 px eye separation, touches the image edge and no texture.
        row = np.array([0, 0, 6, 8, 1, 2, 3, 2, 2, 4, 1, 6, 3, 6, 0.99], np.float32)
        f, q = m.face_with_metrics(np.zeros((20, 20, 3), np.uint8), row)
        self.assertEqual(f.shape, (128,))
        self.assertEqual(q['laplacian_variance'], 0)
        self.assertEqual(q['eye_distance_px'], 2)
        self.assertEqual(q['face_pixels'], [6, 8])
        row[6:8] = row[4:6]
        with self.assertRaisesRegex(ValueError, 'DEGENERATE'):
            m.face(np.zeros((20, 20, 3), np.uint8), row)
        row[5] = float('nan')
        with self.assertRaisesRegex(ValueError, 'INVALID'):
            m.face(np.zeros((20, 20, 3), np.uint8), row)


class BodyFirstPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.book = VisitBook(self.temp.name)
        self.face = axis(128)
        self.body = axis(768)
        self.book.commit('old', (2, 0), 1, [self.face] * 3, [self.body] * 3, {})

    def tearDown(self):
        self.temp.cleanup()

    def test_face_can_support_moderate_body_but_cannot_match_unrelated_body(self):
        moderate = 0.78 * self.body + np.sqrt(1 - 0.78**2) * axis(768, 1)
        self.assertIsNone(self.book.recognition_candidate(moderate)['index'])
        r = self.book.recognition_candidate(moderate, self.face)
        self.assertEqual(r['index'], 0)
        self.assertEqual(r['reason'], 'FACE_ASSISTED_BODY_MATCH')
        self.assertIsNone(self.book.recognition_candidate(axis(768, 1), self.face)['index'])

    def test_face_matching_another_record_does_not_replace_strong_body_winner(self):
        self.book.save_record(-self.face, axis(768, 1), 1, (2, 1), {})
        r = self.book.recognition_candidate(self.body, -self.face)
        self.assertEqual(r['index'], 0)
        self.assertFalse(r['face_supports_body'])

    def test_ambiguous_body_without_face_cannot_be_skipped(self):
        self.book.save_record(-self.face, self.body, 1, (2, 1), {})
        self.assertIsNone(self.book.recognition_candidate(self.body)['index'])
        r = self.book.recognition_candidate(self.body, -self.face)
        self.assertEqual(r['index'], 1)
        self.assertEqual(r['reason'], 'FACE_ASSISTED_BODY_MATCH')

    def test_inconsistent_optional_face_does_not_cancel_valid_body_enrollment(self):
        r = self.book.commit(
            'new', (2, 0), 10, [self.face, self.face, -self.face], [self.body] * 3, {}
        )
        self.assertFalse(r['new_record'])
        self.assertEqual(r['face_reason'], 'INCONSISTENT_FACE_BURST')

    def test_body_only_capture_checks_existing_gallery_instead_of_recapturing(self):
        r = self.book.commit_body('new', (2, 0), 10, [self.body] * 3, {})
        self.assertFalse(r['new_record'])
        self.assertEqual(len(self.book.records), 1)
        self.assertTrue(self.book.bindings['new']['provisional'])

    def test_bad_optional_face_vector_does_not_disable_body(self):
        for f in ([1, 2], np.full(128, float('nan')), np.zeros(128)):
            self.assertEqual(self.book.recognition_candidate(self.body, f)['index'], 0)

    def test_concurrently_visible_track_cannot_reuse_same_gallery_identity(self):
        for t in (1.1, 1.3, 1.5):
            r = self.book.revisit('other', (2, 1), t, self.body)
            self.assertFalse(r['confirmed'])
            self.assertEqual(r['reason'], 'RECORD_ALREADY_VISIBLE_ON_OTHER_TRACK')


class OptionalFaceWorkerTests(unittest.TestCase):
    def worker(self, source='zed'):
        w = Worker.__new__(Worker)
        w.real = None
        w.face_source_error = 'REALSENSE_TEST_UNAVAILABLE'
        w.a = types.SimpleNamespace(face_source=source)
        w.models = types.SimpleNamespace(
            body=lambda im: vector(768), faces_in_box=lambda *a: [], manifest={}, model_key='m'
        )
        req = dict(
            request_id='a',
            target_id='7',
            stamp_ns=10000000000,
            box_scale=1.0,
            boxes=[dict(id='7', box=[80, 0, 105, 55])],
        )
        return w, req

    def test_small_body_with_unavailable_realsense_returns_body(self):
        w, req = self.worker('realsense')
        r = w.infer(req, image_message(), None)
        self.assertTrue(r['ok'])
        self.assertEqual(len(r['body']), 768)
        self.assertIsNone(r['face'])
        self.assertEqual(r['metrics']['body_pixels'], [25, 55])
        self.assertIn('REALSENSE_TEST', r['face_reason'])

    def test_face_detector_opencv_failure_returns_body(self):
        w, req = self.worker()

        def broken(*a):
            raise cv2.error('synthetic detector error')

        w.models.faces_in_box = broken
        r = w.infer(req, image_message(), None)
        self.assertTrue(r['ok'])
        self.assertEqual(len(r['body']), 768)
        self.assertIn('synthetic', r['face_reason'])

    def test_small_associated_face_is_returned_with_quality_metrics(self):
        w, req = self.worker()
        row = np.array([85, 3, 8, 12, 86, 7, 90, 7, 88, 9, 86, 12, 90, 12, 0.99], np.float32)
        w.models.faces_in_box = lambda *a: [row]
        w.models.face_with_metrics = lambda *a: (
            axis(128),
            {'quality_policy': 'DIAGNOSTIC_ONLY_NO_PIXEL_CUTOFF'},
        )
        r = w.infer(req, image_message(), None)
        self.assertEqual(len(r['face']), 128)
        self.assertEqual(r['face_reason'], 'FACE_ACCEPTED')
        self.assertEqual(r['metrics']['face_pixels'], [8, 12])


if __name__ == '__main__':
    unittest.main()
