import unittest

from dr.ma_ablation import ARMS, build_model

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for the model shape test")
class MicroaneurysmModels(unittest.TestCase):
    def test_mask_shapes_match_input(self):
        with torch.inference_mode():
            x = torch.zeros(1, 3, 64, 96)
            for arm in ARMS:
                with self.subTest(arm=arm):
                    model = build_model(arm).eval()
                    self.assertEqual(tuple(model(x).shape),
                                     (1, 2 if arm == "joint" else 1, 64, 96))
