# Retrospective haemorrhage evidence benchmark

Run with bash scripts/run_blur_evidence.sh from this source tree. REPO points
to the original checkout, PYTHON to its Python executable, RUN_DIR to a **new**
output directory. No red weights are used. Keep this separate from the optional
CNN replay in run_blur_validation.sh. No P1 dose or detector sweep is implied.

## Population and checks

This analysis reuses archived IDRiD segmentation test outcomes from
deferral-retry-20261129-182905. Of 536 haemorrhages, 144 were detected on clean
images with 59 false positives. Eligibility also required a valid control and
was capped at 12 pairs per image. The 114 components represent 23 source eye
identifiers. The 456 perturbations are repeated observations. Distinct patient
identity is unverified. Original historical outcomes were already inspected.

Validate three file hashes, the manifest hash, component counts, fixed margins,
discordance and tile identity. Recreate the 1536 square retinal canvas including
the original field crop, square padding, Lanczos photos and nearest masks.
Use 4-connected haemorrhage components, the component pixel closest to its
centroid and the nearest valid control at 2 to 4 disk radii with field and
annotated red-lesion clearance. Use the original 48-pixel disk, Gaussian sigmas
2 and 6 canvas pixels and a linear feather on the outer quarter of its radius.
Recheck the stored local image features against every reconstructed view.
Detector flags and heatmap summaries come from the archive. These checks cannot
verify the missing detector weights or recompute false positives per view.

## Estimands

* Placement is target retention minus nearby retention in percentage points.
  Discordance, pooled estimates and leave-one-eye-out ranges use all pairs.
  Reuse one draw of complete eyes across arms, severities and groups, preserving
  all lesions. Percentile intervals use 10,000 draws with seed 11. These
  resamples quantify between-eye uncertainty conditional on this fitted detector.
* Bins 0, 1 and 2 use observed eligible-area tertiles at 905 and 2183 squared
  canvas pixels, inclusive on the right. Breakpoints remain fixed. The key
  three-way comparison is the smaller-minus-large difference in the severe
  placement effect minus the corresponding difference at moderate blur.
  Negative values indicate greater amplification in smaller lesions.
* Coverage fraction counts annotated pixels strictly inside the disk. Alpha is
  mean blending weight over all pixels of the component, including unaffected
  pixels. Neither measures clinical visibility. Linear regressions estimate
  change in placement effect per doubling of area or 10 percentage points
  of mean alpha, separately and together with intercept. Check collinearity
  via area_alpha_correlation and coverage variation before interpretation.
  OLS is descriptive. A fixed disk couples size and exposure. Adjustment
  neither identifies mediation nor separates causal mechanisms.
* ci_low/high are pointwise 95% intervals. family_ci_low/high use Bonferroni
  percentile endpoints 0.025/K and 1-0.025/K within each exploratory family
  (9 size contrasts, 12 slopes, 16 Brier differences). Singular or undefined
  draws are discarded, valid counts shown. Intervals require at least 95%
  valid draws. Tail estimates with 23 clusters are approximate. These corrections
  do not address earlier model selection or all analyses across the project.

## Within-study prediction benchmarks

The outcome is loss of an initially detected component. Leave one entire
source eye out per fold. Fit standardisation and regularised logistic regression
(C=0.1, L2 default, no class weighting) on all views of the remaining eyes,
without tuning. No CNN fitting. Pool predictions, then evaluate on all views,
targets only and each targeted severity. No refitting on subgroups.

* train_prevalence is the training fold loss frequency, a calibration reference.
  Its ordering across folds is an artefact of leaving out different eyes.
* global uses whole-field intensity standard deviation, Laplacian variance
  and field fraction. local uses corresponding metrics on the lesion tile
  of the 8 by 8 grid. Both use the eroded retinal field. These inexpensive
  features are proxies, not a validated fundus quality network.
* heatmap uses the same detector's tile maximum, mean and proportion at least
  0.5. This is a diagnostic of detector behaviour with direct dependence on
  the target. local_heatmap and global_local concatenate the stated inputs.
  Tile lookup requires a known lesion location. No mask-free clinical claim.
* known_severity and known_protocol are experimental references. The latter
  adds placement and its interaction with severe blur. protocol_area adds
  log2 area and its target and severe-target interactions. protocol_coverage
  adds applied mean alpha (zero for controls) and its interaction with severe
  blur. These oracle inputs require intervention metadata or masks.
* Lower Brier and higher failure AUROC and average precision are preferable.
  Brier differences are model minus baseline with paired eye resampling of
  fixed out-of-fold losses. Intervals omit training-fold uncertainty.
  For discordant pairs, concordance is the fraction assigning more loss risk
  to the lost view, with half credit for ties. All observed discordances
  favour nearby blur, so knowing placement alone solves this limited ranking
  task. Use target-only rows to assess discrimination beyond placement.

## Scope and outputs

report.zip contains aggregate tables, provenance and these notes. Keep
private_geometry.csv and private_predictions.csv local. All comparisons are
internal to the same experimental population. No head-to-head comparison
with published detectors, replication dataset, actual grading endpoint,
patient outcome or deployment gain is established.
