import unittest
import tempfile
from pathlib import Path
from argparse import Namespace
import numpy as np
import pandas as pd
import torch
from PIL import Image
from dr.evidence_linkage_audit import paired_effects
from dr.biomarker_learning_gate import balanced_loss, train_gate
from dr.shared_biomarker import SharedBiomarker
from dr.shared_biomarker_eval import native_outputs
from dr.shared_biomarker_data import tensor

class EvidenceTests(unittest.TestCase):
    def pairs(self):
        return pd.DataFrame([dict(patient=str(p),image=str(p),lesion='ma',component=1,level=2,
          arm=arm,grade=2,clean_grade_correct=True,clean_referral_correct=True,
          retained=int(arm=='control'),true_grade_probability_change=-.1 if arm=='target' else 0,
          ref_probability_change=0,prediction_change=0,confidence_change=0,
          new_grade_error=False,new_referral_error=False) for p in range(4) for arm in ['target','control']])
    def test_paired_direction_and_denominator(self):
        r=paired_effects(self.pairs(),100).set_index('metric')
        self.assertEqual(r.loc['retained','target_minus_control'],-1)
        self.assertEqual(r.loc['new_referral_error','pairs'],4)
        self.assertEqual(r.loc['new_referral_error','target_minus_control'],0)
    def test_reject_incomplete_pairs(self):
        with self.assertRaises(ValueError): paired_effects(self.pairs().iloc[:-1])
    def test_unknown_grade_excluded(self):
        x=self.pairs(); x['grade']=-1
        r=paired_effects(x,100).set_index('metric')
        self.assertEqual(r.loc['new_grade_error','status'],'no_eligible_pairs')
    def test_unknown_channels_have_zero_gradient(self):
        x=torch.randn(1,5,16,16,requires_grad=True); y=torch.zeros_like(x); y[:,0,4:7,4:7]=1
        known=torch.tensor([[True,False,False,False,False]])
        balanced_loss(x,y,known).backward()
        self.assertTrue(torch.isfinite(x.grad).all()); self.assertEqual(float(x.grad[:,1:].abs().sum()),0)
    def test_tile_agreement(self):
        torch.manual_seed(1); model=SharedBiomarker().eval()
        rgb=np.random.default_rng(1).integers(30,255,(32,32,3),dtype=np.uint8)
        args=Namespace(patch=32,stride=16,green='green',tile_batch=2)
        _,heat=native_outputs(model,Image.fromarray(rgb),args,torch.device('cpu'),masks=True)
        with torch.no_grad(): _,logits=model(tensor(rgb)[None])
        np.testing.assert_allclose(heat,logits[0].sigmoid().numpy(),atol=1e-6)
    def test_gate_failure_is_recorded(self):
        class Tiny:
            def __len__(self): return 1
            rows=[0]; count=1
            def __getitem__(self,i):
                r=torch.ones(3,16,16)*.5; t=torch.zeros(5,16,16); t[:,5:7,5:7]=1
                return r,r[1:2],t,torch.ones(5,dtype=torch.bool)
        a=Namespace(seed=11,steps=1,dice_gate=.99,patch=16,stride=8,green='green',tile_batch=1)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(train_gate(Tiny(),a,torch.device('cpu'),Path(tmp),balanced_loss))
            self.assertTrue((Path(tmp)/'gate-latest.pt').exists())

if __name__=='__main__': unittest.main()
