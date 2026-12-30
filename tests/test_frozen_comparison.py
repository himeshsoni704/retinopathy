import unittest

import pandas as pd

from dr.frozen_comparison import add_regional_terms


class RegionalTermsTests(unittest.TestCase):
    def test_geometry_and_evidence_interact_with_contrast(self):
        columns = {}
        for q in range(4):
            prefix = f"bio_red_q{q}"
            columns[f"{prefix}_field_fraction"] = [1., 1., 0.]
            columns[f"{prefix}_contrast"] = [.1, .3, .1]
            for lesion in ("ma", "haemorrhage"):
                columns[f"{prefix}_{lesion}_peak"] = [.2, .2, .2]
        original = pd.DataFrame(columns)
        table, names = add_regional_terms(original)
        self.assertEqual(len(names), 16)
        low = table["regional_ma_q0_low_contrast_no_detection"]
        supported = table["regional_ma_q0_supported_detection"]
        self.assertGreater(low.iloc[0], low.iloc[1])
        self.assertLess(supported.iloc[0], supported.iloc[1])
        self.assertTrue((table.loc[2, names] == 0).all())
        self.assertEqual(len(original.columns), len(columns))
