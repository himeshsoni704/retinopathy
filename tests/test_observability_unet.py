from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys
import contextlib
import io
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from dr.biomarker_unet import build_segmenter
from dr.ma_metrics import _matches, component_counts
from dr.missing_evidence import MissingEvidenceModel, QUALITY_FEATURES, posterior_moments, validate_table
from dr.shared_biomarker import segmentation_loss
from dr.shared_biomarker_eval import native_outputs
from dr.shared_biomarker_train import atomic_save, checkpoint_payload, restore
from dr.observation_study import run as fit_observations
from dr.evidence_risk import selective_metrics, run as risk_experiment

torch.set_num_threads(1)


class MetricAndPoolingTests(unittest.TestCase):
    def test_maximum_matching_repairs_greedy_counterexample(self):
        pred = np.array([[1,1,1,1,1,2]])
        y,x = np.zeros(6,int),np.arange(6)
        truth = np.array([1,1,1,2,2,1])
        self.assertEqual(len(_matches(pred,y,x,truth)),1)
        self.assertEqual(_matches(pred,y,x,truth,"max_cardinality_v2"),{1,2})
        # Even the corrected metric cannot count one merged prediction twice.
        np.testing.assert_equal(component_counts(np.ones((1,3)),np.array([[1,0,1]],bool),[.5],
                                matching="max_cardinality_v2"),[[1,0,2]])

    def test_empty_predictions_and_reviewed_negative(self):
        target = np.zeros((4,4),bool)
        score = target.astype(float)
        score[1,1] = 1
        np.testing.assert_equal(component_counts(score,target,[.5,np.inf],matching="max_cardinality_v2"),
                                [[0,1,0],[0,0,0]])

    def test_spatial_pool_counts_each_native_pixel_once(self):
        class Pointwise(torch.nn.Module):
            def forward(self,rgb,green=None,*,masks=True):
                return rgb[:,:1].repeat(1,80,1,1),rgb[:,:1].repeat(1,5,1,1) if masks else None
        image = np.full((71,93,3),80,np.uint8)
        image[:,:,0] = np.arange(93)[None,:]+40
        expected = image[:,:,0].astype(float)/255
        for stride in (16,24,32):
            args = Namespace(patch=32,stride=stride,green="green",tile_batch=3,pooling="spatial_v2")
            vector,maps = native_outputs(Pointwise(),image,args,torch.device("cpu"),masks=True)
            np.testing.assert_allclose(vector[:80],expected.mean(),atol=1e-6)
            np.testing.assert_allclose(vector[80:],expected.max(),atol=1e-6)
            self.assertEqual(maps.shape,(5,71,93))

    def test_background_launcher_lock_and_exit_status(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"source"
            source.mkdir()
            (source/"provenance.json").write_text("{}")
            executable=root/"python-stub"
            executable.write_text("#!/usr/bin/env bash\nsleep 1\nexit 7\n")
            executable.chmod(0o755)
            destination=root/"run"
            env=dict(os.environ,PYTHON=str(executable),SOURCE_RUN=str(source),RUN_DIR=str(destination),WAIT_GPU="0")
            script=Path(__file__).resolve().parents[1]/"scripts"/"run_research_background.sh"
            start=subprocess.run(["bash",str(script)],env=env,capture_output=True,text=True,timeout=5)
            self.assertEqual(start.returncode,0,start.stderr)
            duplicate=subprocess.run(["bash",str(script)],env=env,capture_output=True,text=True,timeout=5)
            self.assertNotEqual(duplicate.returncode,0)
            deadline=time.monotonic()+5
            while not (destination/"exit_code").exists() and time.monotonic()<deadline:
                time.sleep(.05)
            self.assertEqual((destination/"exit_code").read_text().strip(),"7")


class UNetTests(unittest.TestCase):
    def test_variants_have_equal_common_initialization_and_roundtrip(self):
        common = None
        with TemporaryDirectory() as tmp:
            for name in ("unet_plain","unet_scse","unet_gated"):
                torch.manual_seed(11)
                model = build_segmenter(name).eval()
                weight = model.backbone.decode[0][0][0].weight.detach().clone()
                if common is None:
                    common = weight
                torch.testing.assert_close(weight,common,rtol=0,atol=0)
                rgb = torch.rand(1,3,64,64)
                latent,logits = model(rgb)
                self.assertEqual(latent.shape,(1,80,32,32))
                self.assertEqual(logits.shape,(1,5,64,64))
                target = torch.zeros_like(logits)
                target[:,:,20,21] = 1
                segmentation_loss(logits,target,torch.ones(1,5,dtype=torch.bool)).backward()
                self.assertGreater(float(model.backbone.detail[0].weight.grad.abs().sum()),0)
                if name=="unet_gated":
                    self.assertGreater(float(model.backbone.skip_gates[0].score.weight.grad.abs().sum()),0)
                path = Path(tmp)/(name+".pt")
                atomic_save(checkpoint_payload(model,1),path)
                restored = restore(path,torch.device("cpu"))
                with torch.no_grad():
                    torch.testing.assert_close(restored(rgb)[1],logits.detach())
                del restored,model

    def test_closed_skip_gates_do_not_disconnect_detail_path(self):
        model = build_segmenter("unet_gated").eval()
        for gate in model.backbone.skip_gates:
            torch.nn.init.zeros_(gate.score.weight)
            torch.nn.init.constant_(gate.score.bias,-100)
        rgb = torch.rand(1,3,64,64)
        model(rgb)[1].square().mean().backward()
        self.assertGreater(float(model.backbone.detail[0].weight.grad.norm()),0)
        self.assertGreater(float(model.green_detail[0].weight.grad.norm()),0)

    def test_detail_ablation_restores(self):
        with TemporaryDirectory() as tmp:
            model=build_segmenter("unet_gated",detail=False)
            path=Path(tmp)/"ablated.pt"
            atomic_save(checkpoint_payload(model,1),path)
            self.assertFalse(restore(path,torch.device("cpu")).detail_enabled)


def observations():
    rows=[]
    for split,offset in (("fit",0),("cal",12),("test",24)):
        for i in range(offset,offset+12):
            for variant,blur in (("clean",0),("blur3",1)):
                for lesion in ("ma","haemorrhage","hard_exudate","soft_exudate"):
                    n=3+i%3
                    tp=max(0,n-1-blur*2)
                    fp=i%2
                    features=dict(zip(QUALITY_FEATURES,(.3+i*.001,.2-.08*blur,.1-.05*blur,.2-.1*blur,.8)))
                    rows.append(dict(patient=f"p{i}",image=f"i{i}",variant=variant,lesion=lesion,split=split,
                                     annotated=n,detected=tp,false_positives=fp,observed=tp+fp,**features))
    return pd.DataFrame(rows)


class ObservationTests(unittest.TestCase):
    def test_posterior_limits_and_invalid_inputs(self):
        values=posterior_moments([0,3],[0,1],[4,4],[0,0])
        np.testing.assert_equal(values["expected_count"],[4,3])
        np.testing.assert_equal(values["expected_missing"],[4,0])
        np.testing.assert_equal(values["count_variance"],[4,0])
        for args in ((1,0,0,0),(1,1.2,2,1),(-1,.5,2,1),(1,.5,-2,1)):
            with self.assertRaises(ValueError):
                posterior_moments(*args)

    def test_no_annotations_required_for_predictions_and_patient_guard(self):
        table=observations()
        validate_table(table)
        model=MissingEvidenceModel().fit(table[table.split=="fit"],table[table.split=="cal"])
        deployment=table[table.split=="test"].drop(columns=["annotated","detected","false_positives"])
        self.assertTrue(np.isfinite(model.predict(deployment).expected_missing).all())
        leaked=table.copy()
        leaked.loc[leaked.split=="test","patient"]="p0"
        with self.assertRaisesRegex(ValueError,"crosses"):
            validate_table(leaked)

    def test_observation_cli_resume_and_risk_oracle_separation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            targets=root/"targets"
            targets.mkdir()
            table=observations()
            table.to_csv(targets/"observations.csv",index=False)
            fit_observations(targets/"observations.csv",root/"observation")
            fit_observations(targets/"observations.csv",root/"observation")
            grades=table.drop_duplicates("image")[["image","patient","split"]].copy()
            ix=np.arange(len(grades))
            grades["grade"]=np.where(ix%2,2,0)
            # Both correct and incorrect frozen-grader outcomes in every role.
            correct=ix%3!=0
            positive=grades.grade.to_numpy()>=2
            grades["global_ref"]=np.where(np.where(correct,positive,~positive),.8,.2)
            for k in range(5):
                grades[f"global_p{k}"]=.2
            grades.to_csv(targets/"natural_grades.csv",index=False)
            self.assertTrue(risk_experiment(targets,root/"observation",root/"risk",bootstrap=20))
            info=json.loads((root/"risk"/"complete.json").read_text())
            self.assertIn("diagnostic",info["oracle"])
            metric=pd.read_csv(root/"risk"/"metrics.csv")
            self.assertEqual(set(metric.arm),{"global_quality","observed_counts","missing_evidence","oracle_counts"})
            # Equal scores use expected, order-independent inclusion within ties.
            m=selective_metrics(np.ones(4),[0,1,0,1],[0,1,0,0],[1,1,0,0],coverage=.5)
            self.assertAlmostEqual(m["accepted_error"],.5)
            self.assertAlmostEqual(m["accepted_false_negatives"],.5)


class SuiteIntegrationTests(unittest.TestCase):
    def test_audit_and_three_variants_train_resume_and_export(self):
        from PIL import Image
        from dr.networks import build
        from dr.shared_biomarker_study import main as shared_main
        from dr.research_suite import main as suite_main
        from dr.biomarker_metric_audit import audit
        from dr.observation_targets import generate
        from dr.training import digest
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            study=root/"study"
            (study/"selected").mkdir(parents=True)
            ck=study/"selected"/"grader.pt"
            torch.save(dict(task="grade",arch="r18",size=32,state=build("grade","r18",32).state_dict(),
                            temperatures=[1.,1.]),ck)
            (study/"selection.json").write_text(json.dumps(dict(arm="selected/arm",files={"selected/grader.pt":digest(ck)})))
            (study/"config.json").write_text(json.dumps(dict(options=dict(size=32,canvas=32,view_seed=11))))
            rng=np.random.default_rng(5)
            def row(role,i):
                key=f"{role}-{i}"
                path=root/(key+".png")
                Image.fromarray(rng.integers(40,180,(40,40,3),dtype=np.uint8)).save(path)
                return dict(image=key,patient=key,path=str(path),split=role,grade=i,quality=0)
            development=pd.DataFrame([row(role,i) for role in ("train","select","fusion","policy","cal") for i in range(5)])
            development.to_csv(study/"development.csv",index=False)
            external=pd.DataFrame([row("external",i) for i in range(5)])
            external.to_csv(root/"test.csv",index=False)
            mask=root/"mask.png"
            pixels=np.zeros((40,40),np.uint8)
            pixels[17:20,18:21]=255
            Image.fromarray(pixels).save(mask)
            seg=development[development.split.isin(["train","select"])].copy()
            held=external.copy()
            for channel in ("ma","haemorrhage","hard_exudate","soft_exudate","vessel"):
                seg[channel]=str(mask)
                held[channel]=str(mask)
            seg.to_csv(root/"annotations.csv",index=False)
            held.to_csv(root/"lesion_test.csv",index=False)
            source=root/"source"
            args=["shared","--study",str(study),"--annotations",str(root/"annotations.csv"),"--test",str(root/"test.csv"),
                "--lesion-test",str(root/"lesion_test.csv"),"--out",str(source),"--device","cpu","--green","green",
                "--patch","32","--patches","2","--batch","2","--workers","0","--seg-epochs","1","--head-epochs","1","--bootstrap","5"]
            with patch.object(sys,"argv",args),contextlib.redirect_stdout(io.StringIO()):
                shared_main()
                original=digest(source/"segmenter"/"best.pt")
                result=audit(source,root/"audit","cpu")
                audit(source,root/"audit","cpu")
                self.assertEqual(result["role"],"selection_only")
                self.assertEqual(digest(source/"segmenter"/"best.pt"),original)
                generate(source,root/"audit",root/"targets","cpu")
                generate(source,root/"audit",root/"targets","cpu")
                fit_observations(root/"targets"/"observations.csv",root/"observation")
            table=pd.read_csv(root/"targets"/"observations.csv")
            self.assertEqual(set(table.variant),{"clean","blur1.5","blur3","jpeg60","jpeg30"})
            self.assertEqual(table.groupby("patient").split.nunique().max(),1)
            self.assertTrue((root/"targets"/"natural_grades.csv").exists())
            # Exercise the real subprocess runner and its resume signatures, not a mock trainer.
            args=["suite","--source-run",str(source),"--out",str(root/"suite"),"--only","unet","--device","cpu",
                  "--seeds","11","--seg-epochs","1","--head-epochs","1","--patch","32","--batch","2",
                  "--tile-batch","2","--workers","0","--bootstrap","5","--no-pretrained"]
            with patch.object(sys,"argv",args),contextlib.redirect_stdout(io.StringIO()):
                suite_main()
                suite_main()
            summary=pd.read_csv(root/"suite"/"unet_grading_comparison.csv")
            self.assertEqual(set(summary.architecture),{"unet_plain","unet_scse","unet_gated"})
            self.assertEqual(len(summary),12)
