"""Artificial masks and stub detector only. No IDRiD data needed."""
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
import sys
import numpy as np
import pandas as pd
from PIL import Image

from dr import blur_validation as v
from dr import blur_audit as a


class PlacementTests(unittest.TestCase):
    def setUp(self):
        im = np.full((128, 128, 3), 100, np.uint8)
        im[64, 64] = 255
        self.photo = Image.fromarray(im)
        self.masks = np.zeros((2, 128, 128), bool)
        self.masks[1, 64, 64] = True
        self.expected = {1: {(s, arm): int(arm == "control")
                             for arm in ["target", "control"] for s in (2, 5)}}

    @staticmethod
    def predict(photo):
        return (np.asarray(photo)[:, :, 0] > 170).astype(float)

    def test_replay_guard(self):
        args = (self.photo, self.masks, self.predict, v.BASE, .5, self.expected, "replay")
        res = v.evaluate_eye(*args, [1, 1, 0])
        self.assertEqual(len(res["views"]), 4)
        self.assertEqual(sum(r["fp"] for r in res["views"]), 0)
        self.assertRaises(ValueError, v.evaluate_eye, *args, [1, 0, 1])
        self.expected[1][2, "target"] = 1
        self.assertRaises(ValueError, v.evaluate_eye, *args, [1, 1, 0])

    def test_geometry_and_comparisons(self):
        views = []
        for name in [v.BASE, "A"]:
            r = v.evaluate_eye(self.photo, self.masks, self.predict, name, .5,
                               self.expected, "sweep")
            views.extend(dict(patient="x", image="eye", model=name, **d) for d in r["views"])
        frame = pd.DataFrame(views)
        radius = frame.query("analysis == 'radius' and arm == 'control'")
        self.assertEqual(radius.radius.nunique(), 3)
        self.assertEqual(len(radius[["y","x"]].drop_duplicates()), 1)
        multi = frame.query("analysis == 'multiple' and level == 5 and arm == 'control'")
        self.assertEqual(len(multi), 5)
        coords = multi[["y","x"]].to_numpy()
        self.assertTrue((np.linalg.norm(coords-64, axis=1) >= 8).all())
        models = {m:dict(tau=.5) for m in [v.BASE, "A", "B"]}
        result = v.summarize_sweeps(frame, models, 4)
        self.assertEqual(len(result.query("analysis == 'sigma'")), 5)
        self.assertEqual(result.query("analysis == 'detector' and cohort == 'shared'").lesions.sum(), 0)
        self.assertEqual(result.query("analysis == 'detector' and cohort == 'own'").lesions.sum(), 4)
        self.assertTrue((result.draws == 0).all())
        result = v.summarize_sweeps(frame, {k:models[k] for k in [v.BASE,"A"]}, 4)
        self.assertTrue((result.lesions == 1).all())
        with TemporaryDirectory() as d:
            svg = Path(d)/"dose.svg"
            v.dose_figure(result, svg)
            self.assertEqual(len(ET.parse(svg).findall(".//{*}polyline")), 2)

    def test_multiple_controls_weighted_once(self):
        rows = []
        for eye, controls in [("X",[1]), ("Y",[0,0,0,0,0])]:
            for i, value in enumerate([0]+controls):
                rows.append(dict(patient=eye, image=eye, component=1, control_index=i,
                                 arm="control" if i else "target", retained=value))
        result = v.paired_summary(pd.DataFrame(rows))
        self.assertEqual(result["delta_pp"], -50)
        self.assertEqual(result["draws"], 10000)
        self.assertRaises(ValueError, v.paired_summary, pd.DataFrame(rows[1:]))

    def test_archive_binding(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            f = root/"unusual.csv"
            f.write_text("fixture")
            self.assertEqual(v.find_manifest(root, a.sha(f), None), f.resolve())
            self.assertRaises(FileNotFoundError, v.find_manifest, root, "wrong", None)
            v.lock(root/"cfg.json", dict(seed=11))
            v.lock(root/"cfg.json", dict(seed=11))
            self.assertRaises(ValueError, v.lock, root/"cfg.json", dict(seed=17))

    def test_variant_hash(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            path = root/"base.pt"
            path.write_text("fixture")
            digest = a.sha(path)
            v.write(root/"winners.json", {"red":dict(arch="r18", checkpoint=path.name, sha256=digest)})
            cfg = dict(artifacts={"old":digest}, paired_thresholds={"haemorrhage":.5},
                       cohorts={"annotations":"x"})
            folder = root/"A"
            folder.mkdir()
            ck = folder/"red.pt"
            ck.write_text("variant")
            v.write(folder/"run.json", dict(config=dict(arm="A", annotations_sha256="x",
                    frozen_checkpoint_sha256=digest), training={"sha256":a.sha(ck)}))
            (folder/"froc_at_one_fp.csv").write_text(
                "lesion,threshold,fp_per_image\nhaemorrhage,0.83,0.9\n")
            models, missing = v.specs(root, root, cfg)
            self.assertEqual(models["A"]["tau"], .83)
            self.assertEqual(len(missing), 9)
            ck.write_text("modified")
            self.assertRaises(ValueError, v.specs, root, root, cfg)

    def test_stage_round_trip_and_resume(self):
        frame = pd.DataFrame([dict(image="eye", patient="group")])
        clean = frame.assign(annotated=1, hits=1, fp=0).set_index("image")
        p = a.pivot(pd.DataFrame([dict(image="eye", patient="group", component=1,
                        level=k[0], arm=k[1], retained=w) for k,w in self.expected[1].items()]))
        module = Mock()
        module.canonical.return_value = self.photo, self.masks
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"dr.specialists":module}), \
                patch.object(v, "detector", return_value=self.predict) as factory:
            for _ in range(2):
                counts, views = v.stage_run("replay", Path(folder), {v.BASE:{"tau":.5}},
                                           frame, 128, p, clean, "cpu", 2)
                self.assertTrue(a.pivot(views).equals(p))
                self.assertEqual(counts.clean_hits.sum(), 1)
            self.assertEqual(factory.call_count, 1)
