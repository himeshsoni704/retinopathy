import unittest

import numpy as np
import pandas as pd

from dr.local_blur import apply_disk, control_center, summarize


class LocalBlurTests(unittest.TestCase):
    def test_disks_are_matched_and_keep_outside_unchanged(self):
        clean = np.zeros((50, 50, 3), dtype=np.uint8)
        blurred = np.full_like(clean, 160)
        a = np.asarray(apply_disk(clean, blurred, (15, 15), 5))
        b = np.asarray(apply_disk(clean, blurred, (30, 30), 5))
        np.testing.assert_array_equal(a[10:21, 10:21], b[25:36, 25:36])
        self.assertEqual(a[15, 15, 0], 160)
        self.assertEqual(a[10, 15, 0], 0)
        self.assertEqual(a[20:, 20:].sum(), 0)

    def test_control_excludes_field_edges_and_annotated_lesions(self):
        field = np.zeros((25, 25))
        lesions = np.zeros_like(field)
        field[12, 6] = field[12, 18] = 5
        lesions[12, 18] = 5
        self.assertEqual(control_center(field, lesions, (12, 12), 3), (12, 18))
        field[12, 18] = 3
        self.assertIsNone(control_center(field, lesions, (12, 12), 3))

    def test_retention_is_conditional_and_preserves_paired_sign(self):
        pairs = pd.DataFrame(dict(lesion=["ma"]*4, level=[2]*4, patient=["a","a","b","c"],
                                  clean_detected=[True, True, True, False],
                                  target_detected=[False, False, True, True],
                                  control_detected=[True, True, True, False]))
        row = summarize(pairs, 100, 11).iloc[0]
        self.assertEqual(row.patients, 3)
        self.assertEqual(row.clean_detected, 3)
        self.assertAlmostEqual(row.target_minus_control, -2/3)
        self.assertLessEqual(row.ci_high, 0)

    def test_zero_clean_detections_do_not_become_zero_retention(self):
        pairs = pd.DataFrame(dict(lesion=["ma"], level=[5], patient=["a"],
                                  clean_detected=[False], target_detected=[False],
                                  control_detected=[False]))
        row = summarize(pairs, 10, 11).iloc[0]
        self.assertTrue(np.isnan(row.target_retention))
        self.assertEqual(row.valid_bootstraps, 0)
