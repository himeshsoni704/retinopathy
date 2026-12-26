import importlib.util
import unittest
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_blur_reconciliation.py"
spec = importlib.util.spec_from_file_location("audit_blur_reconciliation", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReconciliationTests(unittest.TestCase):
    def make_views(self):
        rows = []
        for image in range(6):
            for component in (1, 2):
                for rule in audit.RULES:
                    if rule == "centroid" and image == 5:
                        continue
                    if rule == "iou25" and image in (4, 5):
                        continue
                    for level in ("2", "5"):
                        rows.append(dict(
                            image=f"eye-{image}", group=f"eye-{image}", component=component,
                            family="defocus", level=level, budget=1.0, rule=rule,
                            target=int(image % 2 == 0 and level == "2"),
                            nearby=1, target_fp=0, nearby_fp=0,
                        ))
        return pd.DataFrame(rows)

    def test_pairwise_cohort_is_identical_for_both_rules_and_levels(self):
        views = self.make_views()
        paired = audit.paired_levels(views, "overlap", "iou25", "defocus", 1.0)
        self.assertEqual(len(paired), 8)
        self.assertEqual(paired.group.nunique(), 4)
        self.assertTrue((paired.delta_a_2 == paired.delta_b_2).all())
        self.assertTrue((paired.delta_a_5 == paired.delta_b_5).all())

    def test_cluster_interval_reports_group_count_and_adjusted_interval(self):
        frame = pd.DataFrame({
            "group": ["a", "a", "b", "b", "c", "c"],
            "value": [1, 0, 0, 1, 1, 1],
        })
        result = audit.cluster_interval(frame, "value", draws=2000, seed=5, family_size=27)
        self.assertEqual(result["n"], 6)
        self.assertEqual(result["groups"], 3)
        self.assertEqual(result["draws"], 2000)
        self.assertLessEqual(result["family_low"], result["ci_low"])
        self.assertGreaterEqual(result["family_high"], result["ci_high"])

    def test_one_group_does_not_emit_confidence_interval(self):
        frame = pd.DataFrame({"group": ["one", "one"], "value": [0, 1]})
        result = audit.cluster_interval(frame, "value", draws=1000, seed=5, family_size=27)
        self.assertEqual(result["status"], "one_group")
        self.assertTrue(pd.isna(result["ci_low"]))

    def test_pairwise_outputs_flag_one_group(self):
        views = self.make_views()
        views = views[views.image == "eye-0"]
        rows = audit.pairwise_rows(11, views, 1000)
        self.assertTrue(rows)
        self.assertTrue(all(r["status"] == "one_group" for r in rows if r["n"] > 0))


if __name__ == "__main__":
    unittest.main()
