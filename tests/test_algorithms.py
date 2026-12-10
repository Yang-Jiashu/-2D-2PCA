import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feret"))

from preprocess_data import preprocess_data  # noqa: E402
from two_d2pca import TwoD2PCA  # noqa: E402
from two_dpca import TwoDPCA  # noqa: E402


class ProjectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.images = rng.normal(size=(8, 60, 60))
        cls.centered, cls.mean_image = preprocess_data(cls.images)

    def test_preprocessing_centers_training_images(self):
        np.testing.assert_allclose(self.centered.mean(axis=0), 0, atol=1e-12)
        self.assertEqual(self.mean_image.shape, (60, 60))

    def test_two_dpca_projection_is_finite_and_deterministic(self):
        model = TwoDPCA(threshold=0.9)
        model.fit(self.centered)
        first = model.transform(self.centered)
        second = model.transform(self.centered)
        self.assertEqual(first.shape[0], len(self.images))
        self.assertGreater(first.shape[1], 0)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)

    def test_two_d2pca_projection_is_finite_and_deterministic(self):
        model = TwoD2PCA(threshold=0.9)
        model.fit(self.centered)
        first = model.transform(self.centered)
        second = model.transform(self.centered)
        self.assertEqual(first.shape[0], len(self.images))
        self.assertGreater(first.shape[1], 0)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)


class CommandLineTest(unittest.TestCase):
    def test_experiment_help_does_not_need_a_dataset(self):
        for dataset in ("feret", "orl"):
            with self.subTest(dataset=dataset):
                result = subprocess.run(
                    [sys.executable, "experiment.py", "--help"],
                    cwd=ROOT / dataset,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--threshold", result.stdout)
                self.assertIn("data_dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
