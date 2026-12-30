import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from dr.biomarker_fusion import ablations, evidence
from dr.networks import build, tune_grader
from dr.specialists import Specialist, annotation_rows, canonical, detection_counts, heatmaps
from run_biomarkers import reserve_fusion


class BiomarkerTests(unittest.TestCase):
    def test_candidate_channels_and_tiling(self):
        image = Image.new("RGB",(73,65),"gray")
        for kind,arch,n in (("red","compact",2),("red","r18",2),("bright","googlenet",2),
                             ("bright","efficientnetb0",2),("vessel","r50",1)):
            net = Specialist(kind,arch).eval()
            maps = heatmaps(net,image,64,2,torch.device("cpu"))
            self.assertEqual(maps.shape,(n,65,73))
            self.assertTrue(np.isfinite(maps).all())
            self.assertEqual(evidence(image,maps,kind)[f"bio_{kind}_q3_field_fraction"],1)

    def test_finetuning(self):
        for arch in ("r18","vit"):
            net = build("grade",arch,64)
            tune_grader(net,arch,"late",1)
            net.train()
            params = dict(net.encoder.named_parameters())
            self.assertFalse(next(iter(params.values())).requires_grad)
            self.assertTrue(any(p.requires_grad for p in params.values()))
            if arch=="r18":
                self.assertFalse(net.encoder.bn1.training)
                self.assertTrue(net.encoder.layer4[0].bn1.training)
            tune_grader(net,arch,"head",1)
            self.assertFalse(any(p.requires_grad for p in net.encoder.parameters()))
            self.assertTrue(net.primary.weight.requires_grad)

    def test_mask_registration_and_confirmed_absence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            a = np.zeros((28,60),np.uint8)
            a[3:15,10:38] = 160
            a[4:6,21:23] = 255
            Image.fromarray(a).save(path/"photo.png")
            Image.fromarray((a==255).astype("uint8")).save(path/"mask.png")
            row = pd.Series(dict(path=path/"photo.png",image="x",ma=path/"mask.png",haemorrhage="-"))
            im,m = canonical(row,"red",28)
            self.assertTrue(np.array_equal(np.asarray(im)[:,:,0]==255,m[0]))
            self.assertFalse(m[1].any())
            Image.new("L",(15,15)).save(path/"mask.png")
            with self.assertRaisesRegex(ValueError,"Unregistered"):
                canonical(row,"red",28)

    def test_annotation_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d)/"ann.csv"
            pd.DataFrame(dict(image=["a","b"],patient=["p","q"],path=["a","b"],
                              split=["train","select"],ma=["-","-"],haemorrhage=["-","-"])).to_csv(csv,index=False)
            dev = pd.DataFrame([dict(image="z",patient="p",path="z",split="test")])
            with self.assertRaisesRegex(ValueError,"conflicts"):
                annotation_rows(csv,"red",dev)

    def test_reserve_fusion_by_patient(self):
        frame = pd.DataFrame([dict(patient=str(p),grade=p%5,split="select") for p in range(20) for eye in range(2)])
        result = reserve_fusion(frame,11)
        self.assertEqual(result.groupby("patient").split.nunique().max(),1)
        self.assertEqual(set(result[result.split=="fusion"].grade),set(range(5)))
        self.assertEqual(set(frame.split),{"select"})

    def test_one_to_one_lesions_and_arms(self):
        mask = np.zeros((8,8),bool)
        mask[2,2] = mask[2,5] = True
        score = np.zeros_like(mask,dtype=float)
        score[2,2:6] = score[6,6] = 1
        self.assertEqual(detection_counts(score,mask,.5).tolist(),[1,1,2])
        self.assertEqual(len(list(ablations(["red","bright","vessel"]))),9)
