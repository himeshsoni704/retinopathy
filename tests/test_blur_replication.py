import unittest
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from unittest.mock import patch
from PIL import Image
from dr import blur_replication as r


class Replication(unittest.TestCase):
    def test_threshold_guard_rejects_dense_masks(self):
        table = pd.DataFrame([
            dict(tau=.025, hits=20, fp=0, fppi=0.0, max_foreground=1.0,
                 max_component_fraction=1.0, images_component_over_half=27),
            dict(tau=.95, hits=5, fp=27, fppi=1.0, max_foreground=.01,
                 max_component_fraction=.05, images_component_over_half=0),
        ])
        points = r.choose(table)
        self.assertEqual([v["budget"] for v in points], [1.0, 2.0, 4.0, 8.0])
        self.assertTrue(all(v["tau"] == .95 for v in points))

    def test_threshold_guard_requires_one_fppi(self):
        table = pd.DataFrame([
            dict(tau=.95, hits=5, fp=54, fppi=2.0, max_foreground=.01,
                 max_component_fraction=.05, images_component_over_half=0),
        ])
        with self.assertRaises(ValueError):
            r.choose(table)

    def test_training_sampler(self):
        im = np.zeros((r.W,r.W,3),np.uint8)
        m = np.zeros((r.W,r.W),bool)
        m[25,35] = True
        train = [(im,m,np.array([[25,35]]))]
        patches = list(r.samples(train,11,1))
        self.assertEqual(len(patches),24)
        self.assertGreaterEqual(sum(b.any() for a,b in patches),12)

    def test_locked_froc(self):
        y = np.zeros((30,30),bool)
        y[1,1]=True
        p = y.astype(float)*.4
        p[4,4] = p[6,6] = .6
        points = r.choose(r.totals(r.curve(p,ndi.label(y)[0],"eye")))
        self.assertEqual(points[1]["hits"],0)
        self.assertEqual(points[2]["hits"],1)

    def test_complete_sweep_and_shared(self):
        mask = np.zeros((2,512,512),bool)
        mask[1,250:260,250:260]=1
        photo = Image.new("RGB",(512,512),"white")
        with patch.object(r,"predict",return_value=mask[1].astype(float)):
            d = r.eye(None,photo,mask,.5,"cpu","eye1")
        self.assertEqual(d["clean_ids"],[1])
        views = d["views"]
        self.assertEqual(len([v for v in views if v["kind"]=="fixed"]),10)
        views = views + [dict(v,image="eye2") for v in views]
        old = pd.DataFrame([[1,1,0,1]],index=pd.MultiIndex.from_tuples([("eye1",1)],names=["image","component"]))
        result = pd.DataFrame(r.report_views(views,old))
        k = result[(result.cohort=="shared_unet_minus_original") & (result.level==5)]
        self.assertEqual(k.delta_pp.item(),100)
        self.assertEqual(k.n.item(),1)
        self.assertEqual(set(result.kind),{"fixed","multiple","matched_fixed","half","equal","one_half"})
        self.assertEqual(r.report_views([],old)[0]["n"],0)

    def test_model_if_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch absent")
        torch.set_num_threads(1)
        model = r.build(False).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.zeros(1,3,256,256)).shape),(1,1,256,256))
