import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from argparse import Namespace
from dr.biomarker_controlled import compare
from dr.shared_biomarker_data import annotations
from dr.biomarker_dev_diagnostics import diagnose
from dr.biomarker_lesion_recovery import recover
from dr.networks import build
from dr.shared_biomarker import BRANCH_WIDTH, CHANNELS, SharedBiomarker, segmentation_loss
from dr.shared_biomarker_eval import native_lesion_counts, predict
from dr.shared_biomarker_study import main
from dr.training import digest


class SharedBiomarkerTests(unittest.TestCase):
    def test_ma_is_green_only(self):
        torch.manual_seed(11)
        model = SharedBiomarker().eval()
        image = torch.rand(1, 3, 32, 32)
        changed = image.clone()
        changed[:, (0,2)] = 1 - image[:, (0,2)]
        with torch.inference_mode():
            latent, masks = model(image)
            other, other_masks = model(changed)
        torch.testing.assert_close(latent[:,:BRANCH_WIDTH],other[:,:BRANCH_WIDTH],rtol=0,atol=0)
        torch.testing.assert_close(masks[:,0],other_masks[:,0],rtol=0,atol=0)
        self.assertFalse(torch.equal(latent[:,BRANCH_WIDTH:], other[:,BRANCH_WIDTH:]))

    def test_missing_masks_excluded_from_loss(self):
        logits = torch.zeros(1, 2, 16, 16, requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[:,:,3,3] = 1
        segmentation_loss(logits, targets, torch.tensor([[True,False]])).backward()
        self.assertGreater(float(logits.grad[:,0].abs().sum()),0)
        self.assertEqual(float(logits.grad[:,1].abs().sum()),0)

    def test_lesion_outside_crop_remains_in_denominator(self):
        with TemporaryDirectory() as tmp:
            mask_path = Path(tmp)/"mask.png"
            mask = np.zeros((12,15),np.uint8)
            mask[0,0] = 255
            mask[6,8] = 255
            Image.fromarray(mask).save(mask_path)
            score = np.zeros((6,8),np.float32)
            score[3,4] = .9
            counts, outside = native_lesion_counts(score,mask_path,(15,12),(4,3,12,9))
            self.assertEqual(outside,1)
            np.testing.assert_equal(counts[0],[1,0,2])
            with self.assertRaisesRegex(ValueError,"Mask geometry"):
                native_lesion_counts(score,mask_path,(14,12),(4,3,12,9))

    def test_study_resume_and_standalone_prediction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root/"study"
            selected = study/"selected"
            selected.mkdir(parents=True)
            grader = selected/"grader.pt"
            torch.save(dict(task="grade",arch="r18",size=32,state=build("grade","r18",32).state_dict(),
                            temperatures=[1.,1.]),grader)
            (study/"selection.json").write_text(json.dumps(
                dict(arm="selected/arm",files={"selected/grader.pt":digest(grader)})))
            (study/"config.json").write_text(json.dumps(dict(options=dict(size=32,canvas=32,view_seed=11))))
            rng = np.random.default_rng(12)

            def row(role, i):
                key = f"{role}-{i}"
                photo = root/f"{key}.png"
                Image.fromarray(rng.integers(40,180,(40,40,3),dtype=np.uint8)).save(photo)
                return dict(image=key,patient=key,path=str(photo),split=role,grade=i,quality=0)

            development = [row(role,i) for role in ("train","fusion","policy","cal") for i in range(5)]
            pd.DataFrame(development).to_csv(study/"development.csv",index=False)
            test = [row("external",i) for i in range(5)]
            pd.DataFrame(test).to_csv(root/"test.csv",index=False)
            mask = root/"mask.png"
            pixels = np.zeros((40,40),np.uint8)
            pixels[17:21,18:21] = 255
            Image.fromarray(pixels).save(mask)
            labels = dict.fromkeys(CHANNELS,str(mask))
            annotated = [dict(**row(role,i),**labels) for role in ("train","select") for i in range(2)]
            pd.DataFrame(annotated).to_csv(root/"annotations.csv",index=False)
            pd.DataFrame([dict(**row("external_lesions",i),**labels) for i in range(2)]).drop(
                columns="split").to_csv(root/"lesion_test.csv",index=False)
            out = root/"run"
            args = ["shared_biomarker","--study",str(study),"--annotations",str(root/"annotations.csv"),
                    "--test",str(root/"test.csv"),"--out",str(out),"--device","cpu","--green","green",
                    "--lesion-test",str(root/"lesion_test.csv"),
                    "--patch","32","--patches","10","--batch","4","--workers","0",
                    "--seg-epochs","1","--head-epochs","1","--bootstrap","5"]
            with patch.object(sys,"argv",args), contextlib.redirect_stdout(io.StringIO()):
                main()
                main()
                recover(out,"cpu")
                recover(out,"cpu")
                diagnose(out,root/"diagnostics","cpu")
            self.assertTrue((root/"diagnostics"/"ma.png").is_file())
            curves = pd.read_csv(root/"diagnostics"/"development_froc.csv")
            self.assertEqual(set(curves.images),{2})
            self.assertTrue((out/"reports"/"lesion-recovery"/"complete.json").is_file())
            trial_args = Namespace(seed=11,patch=32,patches=10,green="green",batch=4,workers=0,
                                   epochs=1,patience=2,bootstrap=5,stride=0,tile_batch=4)
            development_masks = annotations([root/"annotations.csv"])
            with contextlib.redirect_stdout(io.StringIO()):
                for separate in (False,True):
                    trial = root/f"controlled-{separate}"
                    trial.mkdir()
                    compare(development_masks,trial_args,torch.device("cpu"),trial,separate)
                    compare(development_masks,trial_args,torch.device("cpu"),trial,separate)
                    self.assertTrue((trial/"select"/"complete.json").exists())
            grades = pd.read_csv(out/"reports"/"grading.csv")
            self.assertEqual(len(grades),4)
            self.assertEqual(set(grades.evaluable),{5})
            self.assertEqual(set(pd.read_csv(out/"reports"/"lesion_operating.csv").lesion),set(CHANNELS[:4]))
            prediction = predict(test[0]["path"],out/"heads"/"biomarker_grader.pt",torch.device("cpu"))
            self.assertAlmostEqual(sum(prediction["grade_probabilities"]),1.,places=6)
