import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from dr.ma_metrics import (BUDGETS, component_counts, matched_ids, operating_indices, paired_sensitivity_delta,
                           pixel_counts, pixel_summary)


class FrocTests(unittest.TestCase):
    def test_pixel_metrics_reject_nonfinite_retinal_scores(self):
        target = np.array([[True, False]])
        field = np.ones_like(target)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(FloatingPointError, "Nonfinite MA pixel scores"):
                    pixel_counts(np.array([[value, .1]]), target, field, .5)

    def test_thresholds_distinguish_empty_from_low_probability(self):
        target = np.zeros((16,16), bool)
        target[3,3] = target[12,12] = True
        score = np.zeros(target.shape, dtype=float)
        score[3,3], score[12,12], score[6,6] = .018, .030, .010
        cuts = np.array([.005, .015, .025, .05, np.inf])
        counts = component_counts(score, target, cuts)
        np.testing.assert_array_equal(counts, [[2,1,2], [2,0,2], [1,0,2], [0,0,2], [0,0,2]])
        self.assertEqual(matched_ids(score, target, .025), {2})
        self.assertEqual(operating_indices(counts, 1, cuts), [1]*len(BUDGETS))

    def test_one_prediction_cannot_match_two_lesions(self):
        mask = np.array([[True, False, True]])
        counts = component_counts(np.ones((1,3)), mask, [.5])
        np.testing.assert_array_equal(counts, [[1,0,2]])

    def test_pixel_metric_and_cluster_delta(self):
        target = np.array([[True,False],[False,True]])
        score = np.array([[.9,.1],[.2,.7]])
        results = pixel_summary(*pixel_counts(score,target,np.ones_like(target),.5))
        self.assertEqual(results["pixel_pr_auc_binned"], 1.)
        self.assertEqual(results["pixel_dice"], 1.)
        a = np.array([[[1,0,1]],[[1,0,1]],[[1,0,1]]])
        b = a.copy()
        b[:,:,0] = 0
        delta, ci = paired_sensitivity_delta(a,b,["p1","p1","p2"],50,11)
        np.testing.assert_array_equal(delta,[1])
        np.testing.assert_array_equal(ci,[[1],[1]])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                     "PyTorch and torchvision required")
class NativeModelTests(unittest.TestCase):
    def test_native_crop_preserves_one_pixel(self):
        from dr.ma_native import load_eye
        with tempfile.TemporaryDirectory() as temp:
            photo = np.zeros((80,100,3), np.uint8)
            photo[10:70,20:80] = [200,100,70]
            label = np.zeros(photo.shape[:2],np.uint8)
            label[12,24] = 255
            x, y = Path(temp)/"photo.png", Path(temp)/"ma.png"
            Image.fromarray(photo).save(x)
            Image.fromarray(label).save(y)
            im, mask, n = load_eye(str(x), str(y))
            self.assertEqual(im.shape, (60,60,3))
            self.assertEqual(n, 1)
            self.assertTrue(mask[2,4])

    def test_model_and_overlap_preserve_shape_and_gradients(self):
        import torch
        from dr.ma_native import MAUNet, focal_dice, native_map
        torch.set_num_threads(1)
        model = MAUNet().eval()
        for patch in (128,256):
            x = torch.rand(1,3,patch,patch)
            y = torch.zeros(1,1,patch,patch)
            y[:, :, 15, 18] = 1
            z = model(x)
            self.assertEqual(z.shape,y.shape)
            loss = focal_dice(z,y)
            loss.backward()
            self.assertTrue(torch.isfinite(model.out.weight.grad).all())
            self.assertGreater(float(model.out.weight.grad.norm()),0.)
            model.zero_grad()
        class Constant(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]*0
        view = np.full((109,145,3),127,np.uint8)
        pred = native_map(Constant(),view,128,2,torch.device("cpu"))
        self.assertEqual(pred.shape, view.shape[:2])
        np.testing.assert_allclose(pred,.5)

    def test_native_map_disables_autocast_and_rejects_nonfinite_logits(self):
        import torch
        from dr.ma_native import native_map

        class InvalidTile(torch.nn.Module):
            def forward(self, x):
                if torch.is_autocast_enabled("cpu"):
                    raise AssertionError("Native inference must disable autocast")
                return torch.full_like(x[:, :1], float("nan"))

        view = np.full((128, 128, 3), 127, np.uint8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(FloatingPointError, "in FP32 at tile"):
                native_map(InvalidTile(), view, 128, 1, torch.device("cpu"))

    def test_fusion_substitution_preserves_haemorrhage_features(self):
        from argparse import Namespace
        from unittest.mock import patch
        import pandas as pd
        import torch

        from dr.biomarker_fusion import local_table

        class Photos:
            size = 8
            frame = pd.DataFrame([dict(path="fixture.png")])
            items = [(0, "clean", 0)]

            def __len__(self):
                return 1

            def view(self, index):
                image = Image.new("RGB", (8,8), color=(110,50,70))
                return image, {"image":"fixture", "variant":"original"}

        with tempfile.TemporaryDirectory() as temp:
            ck = Path(temp)/"red.pt"
            torch.save(dict(kind="red", arch="compact", canvas=8, patch=8, state={}), ck)
            def maps(*args):
                return np.stack([np.full((8,8), .1), np.full((8,8), .8)])
            with (patch("dr.biomarker_fusion.Specialist"),
                  patch("dr.biomarker_fusion.heatmaps", side_effect=maps),
                  patch("dr.ma_native.restore_ma", return_value=(None, {})),
                  patch("dr.ma_native.infer_replacement", return_value=np.full((8,8), .9))):
                args = Namespace(device="cpu", patch_batch=1)
                old = local_table(Photos(), [ck], args)
                new = local_table(Photos(), [ck], args, ma_checkpoint=Path("native.pt"))
            for col in old:
                if "_ma_" in col:
                    self.assertGreater(new[col].iloc[0], old[col].iloc[0])
                else:
                    self.assertEqual(new[col].iloc[0], old[col].iloc[0])
