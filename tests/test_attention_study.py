import argparse
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dr.attention_cache import checked_cache
from dr.attention_evaluation import evaluate, outcomes
from dr.attention_fit import calibrate, fit_neural, neural_scores, train_old_probes
from dr.attention_model import LESIONS, Reliability, TILES
from dr.attention_tokens import EncoderPool, raster_tokens


class AttentionStudyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.rng = np.random.default_rng(4)
        torch.set_num_threads(1)

    def test_parameter_matching_empty_masks_and_backward(self):
        b = torch.randn(2, len(LESIONS), TILES, 20)
        d = torch.randn(2, TILES, 9)
        field = torch.zeros(2, TILES)
        field[1, -3:] = 1
        g = torch.randn(2, 24)
        args = (20, 9, 24, 6)
        models = [Reliability(*args, arm) for arm in ("F", "G", "I", "J")]
        self.assertEqual(len({sum(p.numel() for p in m.parameters()) for m in models}), 1)
        for model in models:
            risk, retained = model(b, d, field, g, g[:, :6])
            self.assertEqual(risk.shape, (2, 2))
            self.assertEqual(retained.shape, (2, len(LESIONS), TILES))
            self.assertTrue(torch.isfinite(risk).all())
            (risk.square().mean() + retained.square().mean()).backward()
            self.assertTrue(torch.isfinite(model.biomarker.weight.grad).all())
        model = models[1].eval()
        changed = d.clone()
        changed[:, :8] += 200
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(b, d, field, g, g[:, :6])[0],
                                           model(b, changed, field, g, g[:, :6])[0]))

    def test_spatial_registration_rectangular_native_crop(self):
        layer = torch.nn.Identity()
        with ExitStack() as stack:
            gather = EncoderPool((layer,), 80, 40, 80, stack)
            layer(torch.ones(1, 8, 4, 4))
            gather([(0, 0)], 40)
            result = gather.output().reshape(8, 8, 8)
        self.assertEqual(len(layer._forward_hooks), 0)
        self.assertEqual(result[0].sum(), 0)
        self.assertGreater(result[2:6, :4].sum(), 0)
        self.assertEqual(result[:, 4:].sum(), 0)

    def test_raster_keeps_low_proba_field(self):
        rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        rgb[:8] = 0
        maps = {k: np.full((64, 64), .01) for k in LESIONS}
        pooled = {k: np.ones((64, 16)) for k in LESIONS}
        data = raster_tokens(Image.fromarray(rgb), maps, pooled)
        self.assertEqual(data["field"].sum(), 56)
        self.assertTrue(np.all(data["bio"][:, 8:, 0] > 0))
        self.assertEqual(data["bio"][:, :, 2].sum(), 0)

    def fake(self, n=12):
        data = dict(
            bio=self.rng.random((n, 5, 64, 20), dtype=np.float32),
            deg=self.rng.random((n, 64, 9), dtype=np.float32),
            field=np.ones((n, 64), np.float32),
            global_features=self.rng.random((n, 21), dtype=np.float32),
            embedding=self.rng.random((n, 10), dtype=np.float32),
            grade=np.arange(n) % 5, prediction=np.arange(n) % 4,
            patient=np.array([str(i//2) for i in range(n)]),
        )
        return data

    def test_cpu_mini_fit_and_matched_metrics(self):
        args = argparse.Namespace(device="cpu", layers=1, lr=.0005, amp=False, epochs=1,
                                  batch=4, aux_weight=.5)
        data = self.fake()
        pairs = self.fake()
        pairs.update(retained=np.arange(12) % 2,
                     lesion_index=np.zeros(12, int), tile=np.arange(12))
        probes = train_old_probes(pairs)
        self.assertIsNotNone(probes[0])
        model, norm, profile = fit_neural(args, "I", data, pairs, 7)
        self.assertGreater(profile["parameters"], 0)
        score, _, _ = neural_scores(model, norm, data, args)
        _, cuts = calibrate(data, score)
        sigmoid = 1/(1+np.exp(-score))
        reports = evaluate(data, {"I": sigmoid, "F": sigmoid}, {"I": cuts, "F": cuts}, 10, 7)
        candidate = reports["paired"]
        self.assertTrue((candidate.loc[candidate.metric == "missed_rate", "difference"].dropna() == 0).all())
        held = reports["operating"].query("mode=='matched' and nominal_coverage==.90")
        self.assertEqual(set(held.accepted), {11})

    def test_epoch_recovery_matches_uninterrupted_fit(self):
        args = argparse.Namespace(device="cpu", layers=1, lr=.0005, amp=False, epochs=1,
                                  batch=4, aux_weight=.5)
        data = self.fake()
        pairs = self.fake()
        pairs.update(retained=np.arange(12) % 2, lesion_index=np.zeros(12, int), tile=np.arange(12))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recovery.pt"
            fit_neural(args, "I", data, pairs, 7, path)
            args.epochs = 2
            resumed, _, _ = fit_neural(args, "I", data, pairs, 7, path)
            full, _, _ = fit_neural(args, "I", data, pairs, 7)
            for key, value in resumed.state_dict().items():
                torch.testing.assert_close(value, full.state_dict()[key])

    def test_missed_denominator_and_provenance_guard(self):
        error = np.array([[1, 1], [0, 1], [0, 0]], bool)
        ref = np.array([True, True, False])
        decision = outcomes(error, ref, np.zeros(3, bool), np.array([True, False, True]))
        self.assertEqual(decision["missed"], 1)
        self.assertEqual(decision["missed_rate"], .5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checked_cache(root, {"hash":"a"})
            checked_cache(root, {"hash":"a"})
            with self.assertRaisesRegex(ValueError, "Cache inputs changed"):
                checked_cache(root, {"hash":"b"})
