from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from dr.prepare_independent import historical_eyeq, pick_eyeq


class ExternalCohortTests(unittest.TestCase):
    def test_excludes_all_eyes_of_prior_patients(self):
        labels = pd.DataFrame(dict(image=["1_right.jpeg", "2_left.jpeg", "3_left.jpeg", "4_left.jpeg"],
                                   quality=[2, 1, 2, 0], DR_grade=[2, 0, 3, 0]))
        grades = pd.DataFrame(dict(image=["1_right", "2_left", "3_left", "4_left"], level=[2, 0, 3, 0]))
        prior = pd.DataFrame({"image": ["1_left"]})
        actual = pick_eyeq(labels, prior, grades, 20, 11)
        self.assertEqual(actual.key.tolist(), ["2_left", "3_left"])

    def test_rejects_label_disagreement(self):
        labels = pd.DataFrame(dict(image=["2_left.jpeg", "3_left.jpeg"],
                                   quality=[1, 2], DR_grade=[0, 3]))
        grades = pd.DataFrame(dict(image=["2_left", "3_left"], level=[0, 2]))
        with self.assertRaisesRegex(ValueError, "grades differ"):
            pick_eyeq(labels, pd.DataFrame({"image": ["1_left"]}), grades, 20, 11)

    def test_historical_fallback_keeps_only_lower_quality_test_originals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = ["a.jpeg", "b.jpeg", "c.jpeg", "d.jpeg"]
            for path in paths:
                (root / path).touch()
            table = pd.DataFrame(dict(image=["1_left","2_left","3_left","4_left"],
                                      patient=["1", "2", "3", "4"], path=paths,
                                      grade=[0, 3, 4, 0], quality=[2, 1, 0, 2],
                                      split=["test", "test", "test", "train"]))
            manifest = root / "manifest.csv"
            table.to_csv(manifest, index=False)
            result = historical_eyeq(manifest, 20, 11)
            self.assertEqual(result.image.tolist(), ["1_left", "2_left"])
            self.assertEqual(set(result.split), {"external"})
