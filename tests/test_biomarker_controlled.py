import unittest
import torch
from dr.biomarker_controlled import SeparateEncoders
from dr.shared_biomarker import SharedBiomarker


class SharingTests(unittest.TestCase):
    def test_initial_predictions_match_and_encoders_are_independent(self):
        torch.manual_seed(11)
        shared = SharedBiomarker().eval()
        torch.manual_seed(11)
        separate = SeparateEncoders().eval()
        rgb = torch.rand(2,3,32,32)
        with torch.no_grad():
            original = shared(rgb)
            copied = separate(rgb)
        for a,b in zip(original,copied):
            torch.testing.assert_close(a,b)
        separate.zero_grad(set_to_none=True)
        _, masks = separate(rgb)
        masks[:,1].mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                            for p in separate.rgb_encoders[0].parameters()))
        for encoder in separate.rgb_encoders[1:]:
            self.assertTrue(all(p.grad is None or p.grad.abs().sum()==0 for p in encoder.parameters()))
