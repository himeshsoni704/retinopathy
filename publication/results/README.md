# Tables

Effects are target minus nearby, in percentage points. A negative value means more loss when the degradation is on the haemorrhage.

| File | Content |
|---|---|
| `adequacy_clean.csv` | Longer-trained detector, clean performance |
| `adequacy_effects.csv` | Longer-trained detector, exploratory |
| `adequacy_global.csv` | Longer-trained detector, extra views |
| `adequacy_training.csv` | Longer-trained detector, loss by epoch |
| `clusters_defocus_levels.csv` | Per-photograph sums for each strength and radius |
| `clusters_pairwise_rules.csv` | Per-photograph sums for the rule comparisons |
| `clusters_primary.csv` | Per-photograph sums for the main endpoints |
| `clusters_radius.csv` | Per-photograph sums for the radius contrasts |
| `cohort_cascade.csv` | Annotated, detected and eligible haemorrhages |
| `cohort_diagnostics.csv` | Cohort size and status by rule and limit (archived table) |
| `control_count.csv` | One against up to five nearby locations |
| `effects_by_size.csv` | Effects by third of area at the main limit |
| `historical_resnet18.csv` | Older ResNet-18 detector |
| `margin_split.csv` | Retention below and above the median margin |
| `operating_point_effects.csv` | Defocus effects at looser limits |
| `paired_outcomes.csv` | Both kept, target only, nearby only, neither; false positives and pixel change |
| `peak_probability.csv` | Change in highest probability |
| `primary_effects_adjusted.csv` | 27 main endpoints with 95% and adjusted intervals (archived table) |
| `rule_effects.csv` | Effects within each rule |
| `rule_pairwise_adjusted.csv` | 450 matching-rule comparisons (archived table) |
| `sensitivity_by_size.csv` | Clean detection by third of area |
| `size_effects_loose_limit.csv` | Defocus effects by size at the limit of 8 |
| `superseded_first_run.csv` | First U-Net run, replaced |
| `test_froc.csv` | Sensitivity against false positives |
| `test_operating_points.csv` | Clean test performance at each limit and rule (archived table) |
| `training_epochs.csv` | Training loss and selection score |

## Columns

- `seed`: detector (11, 17 or 29). `family`: defocus, motion or contrast. `rule`: definition of a detection.
- `endpoint` or `level`: 2 is moderate, 5 is severe, `5m2` is severe minus moderate.
- `budget`: development limit on false positives per image. `tau`: probability threshold. `fppi`: rate achieved on the test photographs.
- `n` or `lesions`: haemorrhages. `images` or `groups`: photographs that contribute them.
- `cluster`, `sum_pp`, `lesions`: photograph label, sum of paired differences, number of haemorrhages.
- `ci_low`, `ci_high`: 95% interval. `family_low`, `family_high`: adjusted interval.
- `status`: `ok`, `few_clusters` (2 to 9 photographs), `one_group` (one photograph, no interval), `no_common_cohort` (not estimable).
