import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from dr.paper_benchmark import check_independence, clean_deltas, crossfit_probes, lesion_threshold, tiles


class PaperBenchmarkTests(unittest.TestCase):
    def test_tiles_use_only_photo_and_heatmaps(self):
        image = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
        maps = np.full((2, 64, 64), .75)
        t = tiles(image, maps)
        self.assertEqual(len(t), 128)
        self.assertTrue((t.peak == .75).all())
        self.assertTrue((t.sharpness == 0).all())

    def test_threshold_uses_false_positive_cap(self):
        counts = pd.DataFrame(dict(cut=[.2, .5, .7], fp=[4, 2, 1], hits=[8, 7, 5]))
        self.assertEqual(lesion_threshold(counts, 2), .5)

    def test_patient_overlap_is_rejected(self):
        a = pd.DataFrame(dict(patient=["p"], image=["one"], path=["first"]))
        b = pd.DataFrame(dict(patient=["p"], image=["two"], path=["second"]))
        with self.assertRaisesRegex(ValueError, "patient"):
            check_independence(a, b, "cohort")

    def test_clean_delta_pairs_patients(self):
        a = pd.DataFrame(dict(lesion=["ma"]*4, patient=["p", "p", "q", "q"],
                              model=["original", "ma_replacement"]*2,
                              annotated=[4, 4, 2, 2], hits=[1, 2, 0, 2]))
        row = clean_deltas(a, 30, 11).iloc[0]
        self.assertEqual(row.patients, 2)
        self.assertAlmostEqual(row.sensitivity_delta, .5)

    def test_crossfit_holds_out_entire_patient(self):
        pairs = pd.DataFrame(dict(patient=["a", "a", "b", "c"]))
        with patch("dr.paper_benchmark.train_probes",
                   side_effect=lambda fitted: set(fitted.patient)), patch(
                       "dr.paper_benchmark.predict_probes") as predict:
            def verify(held, fitted_patients):
                self.assertTrue(fitted_patients.isdisjoint(held.patient))
                return held
            predict.side_effect = verify
            self.assertEqual(len(crossfit_probes(pairs)), 4)
            self.assertEqual(predict.call_count, 3)
