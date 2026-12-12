from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from feret.load_data import load_feret_data
from orl.load_data import load_data


def sample(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 8), value).save(path)


class DataSplitTests(unittest.TestCase):
    def test_feret_ignores_path_substrings_and_unassigned_files(self):
        with TemporaryDirectory() as root:
            data = Path(root) / "faces"
            sample(data / "fa" / "001_fa.TIF", 10)
            sample(data / "fb" / "sub" / "001_fb.tiff", 20)
            sample(data / "faces" / "002_fa.tif", 30)
            (train, train_labels), (test, test_labels) = load_feret_data(data)
            np.testing.assert_array_equal(train_labels, ["001"])
            np.testing.assert_array_equal(test_labels, ["001"])
            self.assertEqual((train[0, 0], test[0, 0]), (10, 20))

    def test_feret_refuses_conflicting_split(self):
        with TemporaryDirectory() as root:
            sample(Path(root) / "fa" / "fb" / "001_fb.tif", 1)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                load_feret_data(root)

    def test_orl_file_creation_order_does_not_change_split(self):
        with TemporaryDirectory() as root:
            results = []
            for folder, order in (("a", range(8)), ("b", reversed(range(8)))):
                data = Path(root) / folder
                for i in order:
                    sample(data / f"s{i // 4}" / f"{i}.PGM", i)
                results.append(load_data(data))
            for first, second in zip(*results):
                for left, right in zip(first, second):
                    np.testing.assert_array_equal(left, right)

    def test_orl_reports_missing_samples(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "No ORL"):
                load_data(root)
            sample(Path(root) / "s1" / "1.pgm", 0)
            with self.assertRaisesRegex(ValueError, "at least two"):
                load_data(root)
