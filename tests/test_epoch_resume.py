import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dr.epoch_resume import load_epoch, save_epoch


class EpochResumeTests(unittest.TestCase):
    def test_restored_next_update_and_rng(self):
        def setup():
            m = torch.nn.Linear(2,1)
            opt = torch.optim.AdamW(m.parameters())
            scheduler = torch.optim.lr_scheduler.StepLR(opt,1,.9)
            return m,opt,scheduler

        def update(m,opt,scheduler):
            opt.zero_grad()
            m(torch.rand(2,2)).sum().backward()
            opt.step()
            scheduler.step()

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,DR_STAGE_EPOCH_FILE=str(Path(d)/"epoch.pt")):
            device = torch.device("cpu")
            scaler = torch.amp.GradScaler("cuda",enabled=False)
            m,opt,scheduler = setup()
            update(m,opt,scheduler)
            save_epoch(m,opt,scaler,device,{"history":[1]},scheduler)
            expected = random.random(),np.random.random()
            update(m,opt,scheduler)
            new,optimizer,schedule = setup()
            progress = load_epoch(new,optimizer,scaler,device,schedule)
            self.assertEqual(progress,{"history":[1]})
            self.assertEqual(expected,(random.random(),np.random.random()))
            update(new,optimizer,schedule)
            self.assertTrue(torch.equal(m.weight,new.weight))
            self.assertEqual(scheduler.state_dict(),schedule.state_dict())

    def test_other_settings_are_refused(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,DR_STAGE_EPOCH_FILE=str(Path(d)/"epoch.pt")):
            device, scaler = torch.device("cpu"), torch.amp.GradScaler("cuda",enabled=False)
            m = torch.nn.Linear(2,1)
            opt = torch.optim.AdamW(m.parameters())
            save_epoch(m,opt,scaler,device,{"history":[1]},identity=dict(manifest="a"))
            self.assertEqual(load_epoch(m,opt,scaler,device,identity=dict(manifest="a")),{"history":[1]})
            with self.assertRaises(ValueError):
                load_epoch(m,opt,scaler,device,identity=dict(manifest="b"))
