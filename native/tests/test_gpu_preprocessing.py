"""Numerical frame/pixel contracts independent of CUDA availability."""

import unittest
import cv2
import numpy as np
from gpu_embeddings import similarity_transform, ARCFACE_POINTS, body_blob, decode_scrfd


class PreprocessingTests(unittest.TestCase):
    def test_arcface_alignment_exactly_recovers_known_rotation_and_scale(self):
        angle = 0.2
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, -s], [s, c]])
        source = ARCFACE_POINTS @ r.T * 1.7 + [23.0, -9.0]
        m = similarity_transform(source)
        mapped = source @ m[:, :2].T + m[:, 2]
        np.testing.assert_allclose(mapped, ARCFACE_POINTS, atol=1e-5)
        with self.assertRaises(ValueError):
            similarity_transform(np.zeros((5, 2)))

    def test_osnet_uses_rgb_imagenet_normalization_nchw(self):
        image = np.full((64, 32, 3), (0, 127, 255), np.uint8)
        blob = body_blob(image)
        self.assertEqual(blob.shape, (1, 3, 256, 128))
        np.testing.assert_allclose(
            blob[0, :, 0, 0],
            (np.array([1.0, 127 / 255, 0]) - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225],
            atol=1e-6,
        )

    def test_scrfd_distance_and_landmark_decode_and_duplicate_nms(self):
        names = [str(i) for i in range(9)]
        out = {}
        for i, stride in enumerate((8, 16, 32)):
            n = (640 // stride) ** 2 * 2
            out[names[i]] = np.zeros((n, 1), np.float32)
            out[names[i + 3]] = np.ones((n, 4), np.float32)
            out[names[i + 6]] = np.zeros((n, 10), np.float32)
        index = (20 * 80 + 30) * 2
        out['0'][index : index + 2] = 0.9
        rows = decode_scrfd(out, names)
        self.assertEqual(rows.shape, (1, 15))
        np.testing.assert_allclose(rows[0, :4], [232, 152, 16, 16])
        np.testing.assert_allclose(rows[0, 4:14].reshape(5, 2), [[240, 160]] * 5)
        out['0'][:] = 0
        self.assertEqual(decode_scrfd(out, names).shape, (0, 15))


if __name__ == '__main__':
    unittest.main()
