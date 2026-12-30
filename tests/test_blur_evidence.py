"""Numerical and spatial fixtures with no clinical data."""
import unittest
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

from dr import blur_evidence as e
from dr.paper_benchmark import tiles


class EvidenceTests(unittest.TestCase):
    def test_coverage(self):
        pts = np.array([[0,0],[0,4],[0,-4],[0,3],[0,-3]])
        center, frac, alpha = e.spatial(pts,4)
        self.assertEqual(center,(0,0))
        self.assertAlmostEqual(frac,.6)
        self.assertAlmostEqual(alpha,.6)

    def test_covariates(self):
        im = Image.fromarray(np.random.default_rng(2).integers(0,256,(64,64,3),dtype=np.uint8))
        q = e.quality(im,np.s_[8:16,16:24])
        tile = tiles(im,np.zeros((2,64,64))).query("tile_y==1 and tile_x==2").iloc[0]
        for name in e.LOCAL:
            self.assertAlmostEqual(tile[name],q[name])

    def test_resample(self):
        w = e.weights(["a","a","b","c","d"],100)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        np.testing.assert_array_equal(w[:,1:].sum(1),4)
        x = np.arange(5.)[:,None]
        b = e.slopes(w,x,3*x[:,0]+2)
        np.testing.assert_allclose(b[np.isfinite(b)],3)
        self.assertTrue(np.isnan(e.slopes(w,x*0,x[:,0])).all())
        self.assertEqual(e.interval(np.r_[1,np.full(10,np.nan)])["draws"],0)

    def test_fold_and_rank(self):
        rows = []
        for k in range(6):
            for level in [2,5]:
                for arm in ["target","control"]:
                    rows.append(dict(patient=str(k),image=str(k),component=1,level=level,arm=arm,
                                lost=int(arm=="target" and k!=0),area=50+k,alpha=.5,**{
                                c: .1+k for c in e.LOCAL+e.GLOBAL+e.HEAT}))
        df = pd.DataFrame(rows)
        perf, diff, ranks, scores = e.benchmark(df)
        self.assertTrue(np.allclose(scores.train_prevalence[:4],.5))
        self.assertTrue((ranks.query("model=='train_prevalence'").concordance == .5).all())
        self.assertEqual(len(diff),16)
        self.assertEqual(len(perf),4*len(e.MODELS))

    def test_geometry_join(self):
        with TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            manifest = root/"manifest.csv"
            im = Image.new("RGB",(128,128),(200,50,50))
            im.save(root/"im.png")
            mask = Image.new("L",(128,128))
            mask.putpixel((64,64),255)
            mask.save(root/"mask.png")
            m = pd.DataFrame([dict(image=f"IDRID_{i}",patient=f"E{i}",path="im.png",
                                ma="-",haemorrhage="mask.png") for i in range(55,82)])
            m.to_csv(manifest,index=False)
            data = pd.DataFrame([dict(image="IDRID_55",patient="E55",component=1,
                 level=l,arm=a,retained=1,tile_y=4,tile_x=4,field_fraction=1,contrast=0,sharpness=0)
                 for l in (2,5) for a in ("control","target")])
            # All spatial comparisons pass, then the full cohort size check must reject this mock.
            with self.assertRaisesRegex(ValueError,"Size bins changed"):
                e.reconstruct(manifest,128,m.assign(annotated=1,hits=1),e.pivot(data),data)
            data["contrast"]=.5
            with self.assertRaisesRegex(ValueError,"statistics disagree"):
                e.reconstruct(manifest,128,m.assign(annotated=1,hits=1),e.pivot(data),data)

    def test_report_export_with_stub_geometry(self):
        # Stress only table arithmetic and export with generated observations.
        from unittest.mock import patch
        import json
        import zipfile
        with TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            manifest = root/"idrid_test.csv"
            manifest.write_text("fixture")
            meta = dict(canvas=1536,pair_cap=12,paired_thresholds=dict(haemorrhage=.45),
                        cohorts=dict(fresh_lesions=e.sha(manifest)))
            (root/"protocol.json").write_text(json.dumps(meta))
            rows = []
            for k in range(114):
                for j,(s,a) in enumerate([(2,"target"),(2,"control"),(5,"target"),(5,"control")]):
                    rows.append(dict(image=str(k%23),patient=str(k%23),component=1+k//23,
                        lesion="haemorrhage",level=s,arm=a,retained=k<[88,113,33,111][j],
                        **{c:k/114 for c in e.HEAT+e.LOCAL}))
            data = pd.DataFrame(rows)
            data.to_csv(root/"paired_views.csv",index=False)
            clean = pd.DataFrame(dict(annotated=[20]*26+[16],hits=[5]*26+[14],fp=[2]*26+[7],
                                  model="ma_replacement",lesion="haemorrhage"))
            clean.to_csv(root/"clean_by_image.csv",index=False)
            fixture = {name:e.sha(root/name) for name in e.HASHES}
            keys = e.pivot(data).index
            geo = pd.DataFrame(dict(area=np.arange(114)+1,alpha=np.linspace(.9,.4,114),
                                   fraction=1,bin=np.repeat([0,1,2],38)),index=keys)
            q = data[e.VIEW].assign(**{c:.1 for c in e.GLOBAL})
            with patch.dict(e.HASHES,fixture), patch.object(e,"find_manifest",return_value=manifest), \
                    patch.object(e,"reconstruct",return_value=(geo,q,{})):
                e.execute(root,root,root/"out")
            with zipfile.ZipFile(root/"out/report.zip") as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertIn("size_interactions.csv",bundle.namelist())
                self.assertFalse(any("private" in n for n in bundle.namelist()))
