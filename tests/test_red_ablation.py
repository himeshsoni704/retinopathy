import unittest

import numpy as np

from dr.red_ablation import negative_tiles


class NegativeTilesTests(unittest.TestCase):
    def test_excludes_both_lesion_masks_and_outside_field(self):
        masks = np.zeros((2, 8, 8), dtype=bool)
        masks[1, 1, 1] = True
        field = np.ones((8, 8), dtype=bool)
        field[4:, 4:] = False
        scores = np.zeros((8, 8))
        scores[1, 1] = 1
        scores[6, 6] = .9
        scores[6, 2] = .8
        scores[2, 6] = .5
        self.assertEqual(negative_tiles(scores, masks, field, 4), [(0, 4), (4, 0)])
