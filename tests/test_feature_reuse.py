from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from dr.features import collect


class FixedViews(torch.utils.data.Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, i):
        return dict(image=str(i), patient=str(i), grade=i, quality=0, split="fit",
                    family="original", variant="original", x=torch.full((3,4,4),float(i)))


class Stub(nn.Module):
    def __init__(self, task, offset):
        super().__init__()
        self.encoder = nn.AdaptiveAvgPool2d(1)
        self.width = {"grade":5, "quality":3, "damage":8}[task]
        self.offset = offset

    def forward(self, x):
        z = self.encoder(x).flatten(1).mean(1,keepdim=True)
        logits = z + torch.arange(self.width) * self.offset
        return logits, logits if self.width==8 else z


class FeatureReuseTests(unittest.TestCase):
    def test_reuse_preserves_full_precision_rows_embeddings_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("g1","g2","quality","damage"):
                (Path(d)/name).write_text(name)
            a = Namespace(batch=2,workers=0,size=4,device="cpu",graders=[Path(d)/"g1"],
                          damage=Path(d)/"damage",quality=Path(d)/"quality")
            calls = []
            def restore(path, device):
                name = Path(path).name
                task = "grade" if name.startswith("g") else name
                calls.append(task)
                return Stub(task,2 if name=="g2" else 1),dict(task=task,size=4,run_id="a",
                        arch="r18",seed=11,temperatures=[1,1])
            views, cache = FixedViews(), {}
            with patch("dr.features.restore",side_effect=restore):
                collect(views,a,auxiliary_cache=cache)
                a.graders = [Path(d)/"g2"]
                expected_z, actual_z = [],[]
                expected, meta = collect(views,a,expected_z)
                calls.clear()
                actual, cached_meta = collect(views,a,actual_z,cache)
                self.assertEqual(calls,["grade"])
                pd.testing.assert_frame_equal(expected,actual,check_exact=True)
                np.testing.assert_array_equal(np.concatenate(expected_z),np.concatenate(actual_z))
                self.assertEqual(meta,cached_meta)
                calls.clear()
                collect(FixedViews(),a,auxiliary_cache=cache)
                self.assertEqual(calls,["grade","damage","quality"])
                calls.clear()
                a.damage.write_text("different weights")
                collect(views,a,auxiliary_cache=cache)
                self.assertEqual(calls,["grade","damage","quality"])
