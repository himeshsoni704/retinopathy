import unittest

import numpy as np
import pandas as pd

from dr.features import D
from dr.lesion_visibility import (accept_order, compare, fit_detectability, matched_components,
                                  visibility_features)


class VisibilityTests(unittest.TestCase):
    def test_connected_prediction_cannot_match_both_lesions(self):
        mask = np.zeros((5,6),dtype=bool)
        mask[2,1] = mask[2,4] = True
        clean = mask.astype(float)
        damaged = clean.copy()
        damaged[2,1:5] = 1
        self.assertEqual(matched_components(clean,mask,.5),{1,2})
        self.assertEqual(len(matched_components(damaged,mask,.5)),1)

    def test_visibility_uses_predicted_damage_and_supports_constant_channel(self):
        pairs = pd.DataFrame([{**dict.fromkeys(D,level),"annotated":2,
                               "detected":count,"lesion":name}
                              for name,level,count in [("ma",0,2),("ma",1,0),("he",0,0)]])
        features = visibility_features(pairs.drop(columns=["lesion","detected","annotated"]),
                                       fit_detectability(pairs))
        self.assertGreater(features.visibility_ma.iloc[0],features.visibility_ma.iloc[1])
        self.assertTrue((features.visibility_he==0).all())

    def test_matched_and_fixed_coverage_and_paired_difference(self):
        t = pd.DataFrame(dict(patient=["a","a","b","c"],grade=[3,0,4,0],
                              prediction=[0,0,4,0],ref_probability=[.1,.1,.9,.1]))
        scores = {"baseline":np.array([.1,.2,.3,.4]),"visibility":np.array([.4,.1,.2,.3])}
        out = pd.DataFrame(compare(t,scores,dict.fromkeys(scores,.3),.5,40,11))
        matched = out[(out["mode"]=="matched") & (out.metric=="coverage_all")]
        self.assertTrue((matched.value==.5).all())
        delta = out[(out["mode"]=="matched") & (out.metric=="selective_risk") & (out.baseline=="baseline")]
        self.assertEqual(delta.value.iloc[0],-.5)
        self.assertEqual(delta.valid_bootstraps.iloc[0],40)
        np.testing.assert_array_equal(accept_order(np.ones(4),.5),[True,True,False,False])
