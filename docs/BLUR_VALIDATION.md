# Haemorrhage placement revision

This is a retrospective analysis of the previously inspected IDRiD segmentation test images.
There is no training, grading or referral endpoint. Keep the historical 1,000-draw results
separate from this revision. Do not choose an operating point or model from these sweeps.

## Launch

From the validation branch run `bash scripts/run_blur_validation.sh`. Set REPO to the
original absolute checkout path if running the code in a separate directory.
The launcher uses $HOME/Downloads/.venv/bin/python by default. It locks the output,
runs CPU unit tests and then starts the study. Use --core-only for the original paired
CSV analysis or --replay-only to stop after validating the detector and counting FPs.
DEVICE defaults to cuda. No new downloads are required if the archived inputs remain available.

Default locations under REPO/runs and environment overrides follow.

| Variable | Default |
| --- | --- |
| SOURCE_RUN | deferral-retry-20261129-182905 |
| STUDY | deepdrid-visibility-full-s11-20261128-213921/study |
| VARIANTS | deepdrid-visibility-full-s11-20261128-213921/red-ablation-20261129-135030 |
| RUN_DIR | blur-validation-v1 |
| MANIFEST | search for the original CSV matching the protocol SHA-256 |

Use absolute paths for overrides. Restore missing files at their original paths.
The original photograph and mask bytes are hashed now for restart checks. The original
manifest digest authenticates the CSV, not the historical bytes of the images.
Do not substitute a newer cohort or relabel an old CSV. Keep paths and eye IDs private.

The core requires paired_views.csv. The remaining work needs protocol.json,
clean_by_image.csv, IDRiD images and MA and haemorrhage masks, study config.json,
winners.json and the winning red checkpoint. MA masks determine control clearance.
Only the unchanged red haemorrhage channel is used. The MA replacement weights
are unnecessary. Optional variants require red.pt, run.json and froc_at_one_fp.csv
for each of A through D. Missing variants produce a partial status with explicit paths.
A hash mismatch aborts processing. Use a fresh RUN_DIR for changed models, files,
code or environment. Restart with the same command for interrupted runs.
Each completed photo/model/stage is saved atomically. The current photo restarts.

## P0 and replay

* core/paired_cells.csv contains both retained, target only, nearby only and neither.
  core/joint_bootstrap.csv contains percentages and differences in percentage points.
  For each of 10,000 draws, sample 23 source-eye IDs with replacement and take all
  lesions and both severities together. Use pooled lesion denominators, percentile
  95% intervals, seed 11. The interaction is the level 5 difference minus level 2.
  These image-derived identifiers do not establish patient independence.
  influence.csv gives equal-eye point estimates and leave-one-eye-out ranges.
* sizes/size_strata.csv uses eligible-component area on the intervention canvas.
  Tertiles keep ties together and use fixed cutpoints in bootstrap draws.
  These strata are exploratory. The JSON records cutpoints in square pixels.
* Check clean_replay.csv against the historical clean component procedure on all 27
  images. The benchmark clean counter orders overlap ties differently from the
  paired matcher. Inspect changed_ids, legacy_fp and legacy_retained in the
  replay files. Paired outcomes and per-view FP use the stable truth-first matcher.
  Each unmatched prediction counts once across the full perturbed image.
  p0/fp_by_arm.csv has repeated views of the same eyes. Do not count those as
  independent patients or compare their totals directly with 59 clean FPs on 27 images.
* The original 144/536 clean hits and 59 FPs are checked per photograph.
  Use the archived 114 eligible component IDs with the original cap of 12 per photo,
  recheck clean detectability and control geometry, and verify all 456 outcomes.
  This reproduces the archived membership, without redrawing a new random subset.
  p0/ holds the combined audit. reproducibility.csv and settings.json describe the run.

## P1 frozen sensitivity analyses

Use the intervention canvas recorded in protocol.json for every detector.
The benchmark crops the field at maximum RGB intensity above 12, pads to square,
resizes photos with Lanczos and masks with nearest neighbour. Score on each network's
own canvas, bilinearly mapping output back to the common grid when needed.
The standard radius R is round(canvas / 32). Use the annotated pixel nearest
the component centroid. Require full field support and control clearance from both
red lesion masks. A control need not be clear of other pathology.

* sigma uses Gaussian standard deviations 1, 2, 3, 4 and 6 canvas pixels on the
  archived cohort with original nearest control at distance 2R through 4R.
  The two historical points are 2 and 6. See dose_response.svg.
* multiple uses up to five controls including the nearest. Greedily add the nearest
  remaining candidate at least 2R from previous centres. Average within lesion first.
* radius uses rounded 0.75R, R and 1.25R at levels 2 and 5. Both centres remain fixed
  across radii. Keep lesions with one control satisfying all three annuli and clearances.
  This may reduce the denominator and change the R comparator.
* threshold uses the archived threshold and offsets ±0.05 and ±0.10 inside (0,1).
  detector uses the original at its archived threshold plus available ResNet-18
  checkpoints at their own development-selected thresholds for at most one FP/image.
  A/B use standard sampling, C/D use modified sampling, and B/D use the larger canvas.
  These models share development data. Report achieved clean FP/image separately.
  For these two analyses only, use every pairable clean hit without a cap, reporting
  both own eligibility and the intersection across all available settings in that
  comparison. An empty intersection has undefined retention. It is not zero retention.
* sensitivity.csv gives lesion and eye denominators, point estimates and pointwise
  cluster intervals for target minus control. No interval with fewer than two groups.
  No multiplicity correction or independent confirmation. Compare point estimates
  descriptively. The intervals do not test differences between models.
  clean_summary.csv lists achieved clean performance. sweep_views.csv contains
  per-condition records. Some views serve multiple analyses. Never pool across them.
  status.json reports completion or missing variants.

P2 requires a separately approved dataset with matching grades and masks, a locked
grader and a new analysis plan. No clinical or human-visibility inference follows
from this experiment.
