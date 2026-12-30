# Tables

Effects are target minus nearby, in percentage points. A negative value means more loss when the degradation is on the haemorrhage.

| File | Content |
|---|---|
| `adequacy_clean.csv` | Longer-trained detector, clean performance |
| `adequacy_effects.csv` | Longer-trained detector, exploratory |
| `adequacy_global.csv` | Longer-trained detector, extra views |
| `adequacy_training.csv` | Longer-trained detector, loss by epoch |
| `baseline_diagnosis.csv` | Detectors trained for 16 epochs: sensitivity of the same maps scored by pixel threshold and by region, and what false regions lie on |
| `clusters_defocus_levels.csv` | Per-photograph sums for each strength and radius |
| `clusters_pairwise_rules.csv` | Per-photograph sums for the rule comparisons |
| `clusters_primary.csv` | Per-photograph sums for the main endpoints |
| `clusters_primary_shared.csv` | As `clusters_primary`, with photograph labels P01 to P23 shared by the three seeds |
| `clusters_radius.csv` | Per-photograph sums for the radius contrasts |
| `cohort_cascade.csv` | Annotated, detected and eligible haemorrhages |
| `cohort_diagnostics.csv` | Cohort size and status by rule and limit (archived table) |
| `control_count.csv` | One against up to five nearby locations |
| `converged_average_precision.csv` | Same detectors: lesion-level average precision |
| `converged_clean.csv` | Detectors trained for 16 epochs: clean performance by limit and matching rule |
| `converged_control_match.csv` | Same detectors: distance in tissue statistics between the haemorrhage surroundings and each control |
| `converged_effects.csv` | Same detectors: target minus nearby and minus tissue-matched control, with bootstrap and jackknife intervals |
| `converged_precision_recall.csv` | Same detectors: lesion-level precision-recall curves |
| `converged_whole_image.csv` | Same detectors: detections kept when the whole image is degraded |
| `effects_by_size.csv` | Effects by third of area at the main limit |
| `external_ddr_clean.csv` | DDR test set, six unchanged detectors: clean performance at each score cut |
| `external_ddr_effects.csv` | DDR test set, six unchanged detectors: mean differences; `main` marks the prespecified endpoints |
| `external_ddr_severity.csv` | DDR test set, six unchanged detectors: severe minus moderate |
| `external_ddr_single.csv` | DDR test set, six unchanged detectors: differences for each detector |
| `external_sensitivity.csv` | External test, six unchanged detectors: two checks added after the results |
| `external_tjdr_clean.csv` | TJDR test set, six unchanged detectors: clean performance at each score cut |
| `external_tjdr_effects.csv` | TJDR test set, six unchanged detectors: mean differences; `main` marks the prespecified endpoints |
| `external_tjdr_severity.csv` | TJDR test set, six unchanged detectors: severe minus moderate |
| `external_tjdr_single.csv` | TJDR test set, six unchanged detectors: differences for each detector |
| `historical_resnet18.csv` | Older ResNet-18 detector |
| `margin_split.csv` | Retention below and above the median margin |
| `measured_ddr_effects.csv` | DDR test set, six stronger detectors, blur and contrast loss of measured strength: mean differences |
| `measured_ddr_single.csv` | DDR test set, six stronger detectors, blur and contrast loss of measured strength: differences for each detector |
| `measured_tjdr_effects.csv` | TJDR test set, six stronger detectors, blur and contrast loss of measured strength: mean differences |
| `measured_tjdr_single.csv` | TJDR test set, six stronger detectors, blur and contrast loss of measured strength: differences for each detector |
| `more_ddr_effects.csv` | DDR test set, the four stronger detectors added later (seeds 17 and 29) alone: mean differences |
| `more_tjdr_effects.csv` | TJDR test set, the four stronger detectors added later (seeds 17 and 29) alone: mean differences |
| `operating_point_effects.csv` | Defocus effects at looser limits |
| `paired_outcomes.csv` | Both kept, target only, nearby only, neither; false positives and pixel change |
| `peak_probability.csv` | Change in highest probability |
| `primary_effects_adjusted.csv` | 27 main endpoints with 95% and adjusted intervals (archived table) |
| `real_blur_scale.csv` | Real Fundus pairs: added blur (sigma, pixels) and contrast left in failed photographs, with the share that reaches the levels of the study |
| `real_blur_scale_histogram.csv` | Real Fundus pairs: share of places by added blur and by contrast left |
| `real_detail_gap.csv` | TJDR repeat photographs: gap in local detail next to the fall caused by the blur of the study (natural logarithm) |
| `real_detail_model.csv` | TJDR: linear models of detection on local detail, in percentage points per doubling |
| `real_detail_repeats.csv` | TJDR repeat photographs: haemorrhages found in the photograph with more local detail and in the other one |
| `refined_effects.csv` | Target minus nearby differences when scored with the original and the refined masks, and for a U-Net trained on the refined masks |
| `refined_mask_agreement.csv` | Original against refined IDRiD haemorrhage masks, by partition |
| `robust_intervals.csv` | 27 main endpoints: 1,000,000-draw bootstrap, spread of 10,000-draw limits, studentized bootstrap, jackknife and exchange test |
| `rule_effects.csv` | Effects within each rule |
| `rule_pairwise_adjusted.csv` | 450 matching-rule comparisons (archived table) |
| `scoring_by_epoch.csv` | U-Net seed 17: the same comparison on the selection images after each saved epoch |
| `sensitivity_by_size.csv` | Clean detection by third of area |
| `size_effects_loose_limit.csv` | Defocus effects by size at the limit of 8 |
| `stronger_ddr_clean.csv` | DDR test set, six detectors trained on IDRiD and DDR: clean performance at each score cut |
| `stronger_ddr_effects.csv` | DDR test set, six detectors trained on IDRiD and DDR: mean differences; `main` marks the prespecified endpoints |
| `stronger_ddr_severity.csv` | DDR test set, six detectors trained on IDRiD and DDR: severe minus moderate |
| `stronger_ddr_single.csv` | DDR test set, six detectors trained on IDRiD and DDR: differences for each detector |
| `stronger_sensitivity.csv` | External test, six detectors trained on IDRiD and DDR: two checks added after the results |
| `stronger_tjdr_clean.csv` | TJDR test set, six detectors trained on IDRiD and DDR: clean performance at each score cut |
| `stronger_tjdr_effects.csv` | TJDR test set, six detectors trained on IDRiD and DDR: mean differences; `main` marks the prespecified endpoints |
| `stronger_tjdr_severity.csv` | TJDR test set, six detectors trained on IDRiD and DDR: severe minus moderate |
| `stronger_tjdr_single.csv` | TJDR test set, six detectors trained on IDRiD and DDR: differences for each detector |
| `superseded_first_run.csv` | First U-Net run, replaced |
| `test_froc.csv` | Sensitivity against false positives |
| `test_operating_points.csv` | Clean test performance at each limit and rule (archived table) |
| `training_epochs.csv` | Training loss and selection score |

## Columns

- `seed`: detector (11, 17 or 29). `family`: defocus, motion or contrast. `rule`: definition of a detection.
- `endpoint` or `level`: 2 is moderate, 5 is severe, `5m2` is severe minus moderate.
- `budget`: development limit on false positives per image. `tau`: probability threshold. `fppi`: rate achieved on the test photographs.
- `arch`: `unet34` (U-Net, ResNet-34) or `fpn50` (feature pyramid network, ResNeXt-50). `control`: `nearby` or tissue-`matched`. `limit`: development limit on false positives per image. `cut`: cut on the summed probability of a region.
- `n` or `lesions`: haemorrhages. `images` or `groups`: photographs that contribute them.
- `cluster`, `sum_pp`, `lesions`: photograph label, sum of paired differences, number of haemorrhages.
- `ci_low`, `ci_high`: 95% interval. `family_low`, `family_high`: adjusted interval.
- `adjusted_low`, `adjusted_high`: interval adjusted for six endpoints (external test), two (`measured_*`) or 27 (small-cluster checks).
- `found_sharper`, `found_other`: percentage found in the photograph with more and with less local detail. `exchange_p`: exchange test by eye.
- `status`: `ok`, `few_clusters` (2 to 9 photographs), `one_group` (one photograph, no interval), `no_common_cohort` (not estimable).
