"""Checks that the published numbers, tables, figures and entry point agree. Needs no images or weights."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_figures  # noqa: E402
import reproduce  # noqa: E402
import reproduce_statistics as stats  # noqa: E402

RESULTS = ROOT / "results"


class Statistics(unittest.TestCase):
    def test_main_endpoints_match_stored_table(self):
        new = stats.primary(RESULTS).assign(endpoint=lambda d: d.endpoint.astype(str))
        old = pd.read_csv(RESULTS / "primary_effects_adjusted.csv", dtype={"endpoint": str})
        both = new.merge(old, on=["seed", "family", "endpoint"], suffixes=("", "_old"))
        self.assertEqual(len(both), 27)
        for c in ("n", "groups", "estimate", "ci_low", "ci_high", "family_low", "family_high"):
            np.testing.assert_allclose(both[c], both[c + "_old"], atol=1e-9, err_msg=c)

    def test_effects_follow_from_paired_counts(self):
        o = pd.read_csv(RESULTS / "paired_outcomes.csv")
        self.assertTrue((o[["both", "target_only", "nearby_only", "neither"]].sum(axis=1) == o.lesions).all())
        e = pd.read_csv(RESULTS / "primary_effects_adjusted.csv", dtype={"endpoint": str})
        e = e[e.endpoint != "5m2"].assign(level=lambda d: d.endpoint.astype(int)).merge(o, on=["seed", "family", "level"])
        np.testing.assert_allclose(e.estimate, 100 * (e.target_only - e.nearby_only) / e.lesions, atol=1e-9)

    def test_reported_claims(self):
        e = pd.read_csv(RESULTS / "primary_effects_adjusted.csv", dtype={"endpoint": str})
        level, change = e[e.endpoint != "5m2"], e[e.endpoint == "5m2"]
        self.assertEqual(int((level.family_high < 0).sum()), 18)
        self.assertEqual(int((change.family_high < -1e-9).sum()), 4)
        c = pd.read_csv(RESULTS / "cohort_cascade.csv").set_index("seed")
        self.assertEqual(c.detected.tolist(), [51, 42, 46])
        self.assertEqual(c.eligible.tolist(), [51, 40, 42])

    def test_rule_comparison_counts(self):
        s = pd.read_csv(RESULTS / "rule_pairwise_adjusted.csv").status.value_counts()
        self.assertEqual(s.to_dict(), dict(ok=324, few_clusters=63, one_group=42, no_common_cohort=21))

    def test_interval_with_one_image_is_not_reported(self):
        self.assertNotIn("ci_low", stats.interval([-100.0], [1], 0, 27))

    def test_interval_covers_estimate(self):
        r = stats.interval([-200.0, 0.0, -100.0, -300.0], [4, 2, 1, 3], 1, 27)
        self.assertAlmostEqual(r["estimate"], -60)
        self.assertTrue(r["family_low"] <= r["ci_low"] <= -60 <= r["ci_high"] <= r["family_high"])


class Release(unittest.TestCase):
    def test_tables_match_manifest(self):
        reproduce.check()

    def test_no_image_names_or_private_paths(self):
        for f in [p for p in ROOT.rglob("*") if p.suffix in (".csv", ".json", ".md", ".svg", ".txt", ".cff")]:
            text = f.read_text(errors="ignore")
            self.assertIsNone(re.search(r"IDRI?D_\d\d|/home/|/root/|/Users/", text), f.name)

    def test_protocol(self):
        c = json.loads((ROOT / "configs/study_protocol.json").read_text())
        self.assertEqual(len(c["data"]["selection_ids"]), 10)
        cascade = pd.read_csv(RESULTS / "cohort_cascade.csv")
        self.assertTrue((cascade.annotated == c["data"]["haemorrhages"]["test"]).all())

    def test_missing_data_is_reported(self):
        from idrid import validate
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(len(validate(d)), 81)
            (Path(d) / "IDRiD_01.jpg").touch()
            self.assertIn("haemorrhage mask 01 is missing", validate(d))

    def test_figures_are_drawn(self):
        t = {f.stem: pd.read_csv(f) for f in RESULTS.glob("*.csv")}
        with tempfile.TemporaryDirectory() as d:
            make_figures.forest(t, Path(d))
            make_figures.operating_points(t, Path(d))
            self.assertEqual(len(list(Path(d).glob("*"))), 6)


class LongerTraining(unittest.TestCase):
    def test_exploratory_detector_tables(self):
        clean = pd.read_csv(RESULTS / "adequacy_clean.csv")
        self.assertTrue((clean.images == 27).all() and (clean.annotated == 536).all())
        effects = pd.read_csv(RESULTS / "adequacy_effects.csv", dtype={"endpoint": str})
        counted = effects.dropna(subset=["target_kept"])
        np.testing.assert_allclose(counted.estimate, 100 * (counted.target_kept - counted.nearby_kept) / counted.n)
        whole = pd.read_csv(RESULTS / "adequacy_global.csv")
        hits = clean.query("limit == 2 and rule == 'overlap'").hits.item()
        self.assertTrue((whole.clean_detections == hits).all())


class Revision(unittest.TestCase):
    def test_shared_labels_hold_the_same_totals(self):
        key = ["seed", "family", "endpoint"]
        a, b = (pd.read_csv(RESULTS / f"clusters_primary{x}.csv", dtype={"endpoint": str}).groupby(key)[["sum_pp", "lesions"]].sum() for x in ("", "_shared"))
        np.testing.assert_allclose(a, b)

    def test_small_cluster_checks(self):
        d = pd.read_csv(RESULTS / "robust_intervals.csv", dtype={"endpoint": str})
        main = pd.read_csv(RESULTS / "primary_effects_adjusted.csv", dtype={"endpoint": str})
        both = d.merge(main, on=["seed", "family", "endpoint"])
        np.testing.assert_allclose(both.estimate_x, both.estimate_y)
        level, change = d[d.endpoint != "5m2"], d[d.endpoint == "5m2"]
        self.assertTrue((level.p_exchange_adjusted < .05).all())
        self.assertEqual(int((change.p_exchange_adjusted < .05).sum()), 4)
        self.assertEqual(int((level[["adjusted_high", "jackknife_high", "boot_t_high"]].max(axis=1) < 0).sum()), 17)

    def test_exchange_test_on_known_data(self):
        import robust_inference
        rows = [dict(image=f"P{i}", sum_pp=-100., lesions=1, seed=1, family="defocus", endpoint="2") for i in range(4)]
        p = robust_inference.exchange(pd.DataFrame(rows), np.random.default_rng(0), 50000).p_exchange.item()
        self.assertAlmostEqual(p, 2 / 16, delta=.01)

    def test_converged_tables(self):
        c = pd.read_csv(RESULTS / "converged_clean.csv")
        self.assertTrue((c.annotated == 536).all())
        np.testing.assert_allclose(c.sensitivity, c.hits / c.annotated)
        e = pd.read_csv(RESULTS / "converged_effects.csv")
        np.testing.assert_allclose(e.estimate, e.target_kept - e.control_kept, atol=1e-9)
        self.assertTrue((e.estimate[e.rule.isin(["overlap", "iou25"])] < 0).all())
        self.assertEqual(set(zip(e.arch, e.seed)), set(zip(c.arch, c.seed)))

    def test_external_tables(self):
        for name, detectors in (("external", 6), ("stronger", 6)):
            for data, photographs, annotated in (("ddr", 225, 6664), ("tjdr", 113, 688)):
                c = pd.read_csv(RESULTS / f"{name}_{data}_clean.csv")
                self.assertTrue((c.annotated == annotated).all())
                self.assertEqual(len(set(zip(c.arch, c.seed))), detectors)
                np.testing.assert_allclose(c.sensitivity, c.hits / c.annotated)
                e = pd.read_csv(RESULTS / f"{name}_{data}_effects.csv")
                np.testing.assert_allclose(e.estimate, e.target_kept - e.control_kept, atol=1e-3)
                self.assertTrue((e.photographs <= photographs).all())
                self.assertEqual(int(e.main.sum()), 6)
                self.assertTrue((e[e.main].adjusted_high < 0).all() and e[e.main].interpretable.all())
                s = pd.read_csv(RESULTS / f"{name}_{data}_single.csv")
                mean = s.groupby(["cut", "rule", "family", "level", "control"]).estimate.mean().reset_index()
                both = e.merge(mean, on=["cut", "rule", "family", "level", "control"])
                np.testing.assert_allclose(both.estimate_x, both.estimate_y, atol=1e-3)

    def test_added_training_runs(self):
        for data in ("ddr", "tjdr"):
            whole = pd.read_csv(RESULTS / f"stronger_{data}_single.csv").query("rule == 'iou25' and control == 'matched' and cut == 'validation1'")
            e = pd.read_csv(RESULTS / f"more_{data}_effects.csv").query("main")
            new = whole[~whole.detector.str.endswith("-11")]
            self.assertEqual(new.detector.nunique(), 4)
            both = e.merge(new.groupby(["family", "level"]).estimate.mean().reset_index(), on=["family", "level"])
            np.testing.assert_allclose(both.estimate_x, both.estimate_y, atol=1e-3)
            self.assertEqual(len(both), 6)

    def test_measured_strength_tables(self):
        for data in ("ddr", "tjdr"):
            e = pd.read_csv(RESULTS / f"measured_{data}_effects.csv")
            self.assertEqual(int(e.main.sum()), 1)
            np.testing.assert_allclose(e.estimate, e.target_kept - e.control_kept, atol=1e-3)
            self.assertTrue((e.adjusted_low <= e.ci_low).all() and (e.adjusted_high >= e.ci_high).all())
        h = pd.read_csv(RESULTS / "real_blur_scale_histogram.csv")
        np.testing.assert_allclose(h.groupby("measure").share.sum(), 1)
        b = pd.read_csv(RESULTS / "real_blur_scale.csv").set_index(["unit", "measure"]).loc[("location", "sigma")]
        self.assertAlmostEqual(h[(h.measure == "sigma") & (h.value >= 2)].share.sum(), b.share_at_least_moderate, places=6)

    def test_repeat_photograph_tables(self):
        r = pd.read_csv(RESULTS / "real_detail_repeats.csv")
        np.testing.assert_allclose(r.estimate, r.found_sharper - r.found_other, atol=1e-3)
        main = r[r.main]
        self.assertEqual(len(main), 1)
        self.assertLess(main.ci_low.item(), 0)     # not confirmed
        self.assertGreater(main.exchange_p.item(), .05)

    def test_repeat_photograph_analysis_on_known_data(self):
        from real_detail_summary import difference
        d = pd.DataFrame(dict(eye=np.repeat(range(12), 2), pair=np.repeat(range(12), 2), s_a=1.0, o_a=0.0))
        e = difference(d, ["a"])
        self.assertAlmostEqual(e["estimate"], 100)
        self.assertLess(e["exchange_p"], .01)
        self.assertAlmostEqual(difference(d.assign(o_a=1.0), ["a"])["exchange_p"], 1)

    def test_score_of_pixels(self):
        from external_summary import pixel_ap
        counts = np.array([[0, 0, 5], [5, 0, 0]])
        self.assertAlmostEqual(pixel_ap(counts)["pixel_ap"], 1)
        self.assertAlmostEqual(pixel_ap(counts[:, ::-1])["pixel_ap"], .5)

    def test_refined_mask_tables(self):
        e = pd.read_csv(RESULTS / "refined_effects.csv")
        key = ["arch", "seed", "rule", "family", "level"]
        same = e[(e.training_masks == "original") & (e.scoring_masks == "original")]
        c = pd.read_csv(RESULTS / "converged_effects.csv").query("limit == 1 and control == 'nearby'")
        both = same.merge(c, on=key)
        self.assertEqual(len(both), len(same))
        np.testing.assert_allclose(both.estimate_x, both.estimate_y)
        main = e[e.rule.isin(["overlap", "iou25"])]
        self.assertTrue((main.ci_high < 0).all())
        self.assertGreater(pd.read_csv(RESULTS / "refined_mask_agreement.csv").set_index("partition").pooled_iou["test"], .95)

    def test_average_precision_on_known_ranking(self):
        import converged_summary
        ranked = pd.DataFrame(dict(score=[3., 2., 1.], correct=[1, 0, 1]))
        self.assertAlmostEqual(converged_summary.average_precision(ranked, 2)[0], .5 + .5 * 2 / 3)


class SafeRuns(unittest.TestCase):
    def test_other_settings_are_refused(self):
        from safe_runs import same_run, write
        with tempfile.TemporaryDirectory() as d:
            new, old = Path(d) / "new", Path(d) / "old"
            same_run(new, "*.json", checkpoint="a", cuts={"1": .5})
            write(new / "photograph.json", "{}")
            same_run(new, "*.json", checkpoint="a", cuts={"1": .5})
            with self.assertRaises(SystemExit):
                same_run(new, "*.json", checkpoint="b", cuts={"1": .5})
            self.assertEqual(sorted(p.name for p in new.iterdir()), ["photograph.json", "run.settings"])
            old.mkdir()
            write(old / "photograph.json", "{}")
            with self.assertRaises(SystemExit):
                same_run(old, "*.json", checkpoint="a")

    def test_recomputing_leaves_the_published_tables_alone(self):
        for f in ("reproduce_statistics.py", "robust_inference.py"):
            self.assertIn('ROOT / "output" / "recomputed"', (ROOT / "scripts" / f).read_text())


if __name__ == "__main__":
    unittest.main()
