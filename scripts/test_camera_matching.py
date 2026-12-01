"""CPU regression checks for camera-ID matching. Run with python -m unittest discover -s scripts."""
import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np

from berry_reconstruction.lift_berries import resolve_camera_id_offset


class CameraMatchingTests(unittest.TestCase):
    def setUp(self):
        self.normalization = np.eye(4)
        self.normalization[:3, 3] = [2, -3, 1]
        self.cameras = np.repeat(np.eye(4)[None], 12, axis=0)
        images = {}
        for i in range(12):
            centre = np.array([0.1 * i, 0.01 * i ** 2, 0.02 * i])
            self.cameras[i, :3, 3] = centre + self.normalization[:3, 3]
            images[i + 1] = SimpleNamespace(
                image_id=i + 1,
                projection_center=lambda c=centre: c,
                cam_from_world=lambda: SimpleNamespace(
                    rotation=SimpleNamespace(matrix=lambda: np.eye(3))),
            )
        self.rec = SimpleNamespace(images=images)

    def resolve(self, ids, cameras=None, normalization=None, requested=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return resolve_camera_id_offset(
                self.rec, ids, self.cameras if cameras is None else cameras,
                self.normalization if normalization is None else normalization, requested)

    def test_current_ids(self):
        self.assertEqual(self.resolve(np.arange(1, 13)), 0)

    def test_legacy_zero_based_ids(self):
        self.assertEqual(self.resolve(np.arange(12)), -1)

    def test_sparse_and_shuffled_metadata(self):
        indices = np.array([10, 1, 6, 3, 8, 0])
        self.assertEqual(self.resolve(indices, self.cameras[indices]), -1)

    def test_wrong_normalization_is_rejected(self):
        wrong = self.normalization.copy()
        wrong[:3, 3] += 100
        with self.assertRaises(ValueError):
            self.resolve(np.arange(12), normalization=wrong)

    def test_missing_normalization_requires_override(self):
        with self.assertRaises(ValueError):
            resolve_camera_id_offset(self.rec, np.arange(12), self.cameras, None)
        self.assertEqual(resolve_camera_id_offset(
            self.rec, np.arange(12), self.cameras, None, requested=-1), -1)

    def test_ambiguous_offsets_are_rejected(self):
        # For the cameras shared by both conventions, place each pose halfway
        # between the two possibilities: neither convention is well supported.
        cameras = self.cameras.copy()
        cameras[:-1, :3, 3] = 0.5 * (cameras[:-1, :3, 3] + cameras[1:, :3, 3])
        with self.assertRaises(ValueError):
            self.resolve(np.arange(12), cameras)


if __name__ == "__main__":
    unittest.main()
