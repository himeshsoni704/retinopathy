import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from dr.biomarker_fusion import permute_local_evidence, policy_summary, split_policy
from dr.training import data_for
from dr.conditioning import eligible_recipes


class SelectionTests(unittest.TestCase):
    def test_disjoint_natural_policy_patients(self):
        rows = pd.DataFrame([dict(patient=p, image=f"{p}-{eye}", variant=v)
                             for p in "abcdefgh" for eye in (0,1) for v in ("original","dark-1")])
        a,b = split_policy(rows, 42)
        self.assertEqual(set(a.variant) | set(b.variant), {"original"})
        self.assertFalse(set(a.patient) & set(b.patient))
        aa,bb = split_policy(rows.sample(frac=1, random_state=7), 42)
        self.assertEqual(list(a.image), list(aa.image))
        self.assertEqual(list(b.image), list(bb.image))

    def test_fixed_accepts_cutoff_ties(self):
        t = pd.DataFrame(dict(grade=[0,1,2,3,4], prediction=[0,1,2,3,0],
                              ref_probability=[0.,0.,1.,1.,0.]))
        with patch("dr.biomarker_fusion.scores", return_value={"P6":np.full(5,.3)}):
            row = policy_summary(t, {"thresholds":{"P6":{.8:.3}}}, .8)
        self.assertEqual(row["coverage_all"], 1.)
        self.assertEqual(row["rank_coverage_all"], .8)

    def test_originals_retained_by_eligibility(self):
        frame = pd.DataFrame(dict(grade=[0,2,1,-1], quality=[0,1,-1,0], split=["train"]*4))
        args = SimpleNamespace(task="grade", robust=True, size=32, seed=11, exclude=None)
        self.assertEqual(len(data_for(frame, "train",args)), 2)
        args.grade_eligibility = "all-labeled"
        self.assertEqual(len(data_for(frame, "train",args)), 4)
        self.assertEqual(list(data_for(frame,"train",args).frame.grade), [0,2,1])

    def test_precompiled_donor_draws_preserve_seeded_distribution(self):
        donors = [dict(spec=[dict(operator=op, level=k)]) for op,k in
                  [("dark", 2), ("noise", 4), ("defocus", 1), ("dark", 2)]]
        recipes = eligible_recipes({"donors": donors}, exclude="defocus")
        original = [[("dark", 2)], [("noise", 4)], [("dark", 2)]]
        a,b = np.random.default_rng(42),np.random.default_rng(42)
        self.assertEqual([recipes[int(a.integers(len(recipes)))] for _ in range(30)],
                         [original[int(b.integers(len(original)))] for _ in range(30)])

    def test_shuffled_control_preserves_strata_and_vectors(self):
        t = pd.DataFrame(dict(patient=list("abcd"), grade=[0,0,2,2], quality=[0]*4,
                              a=[1,2,3,4], b=[11,12,13,14]))
        shuffled,moved = permute_local_evidence(t, ["a","b"], 11)
        self.assertEqual(moved, 4)
        self.assertEqual(list(shuffled.a), [2,1,4,3])
        self.assertEqual(list(shuffled.b - shuffled.a), [10]*4)
