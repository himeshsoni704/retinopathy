# Frozen haemorrhage robustness extension

From the workstation clone, use the same command after a disconnect or interruption.
The launcher runs a detached Git snapshot, without switching branches or changing weights.

```bash
git fetch origin research/blur-placement-validation && git show FETCH_HEAD:scripts/launch_blur_extension.sh | bash
tail -n 35 -F runs/blur-extension-v1/service.log
```

The default BASE_RUN is runs/blur-replication-full-v1. The new RUN_DIR is
runs/blur-extension-v1. Export absolute overrides before launch. Device defaults to
cuda. The launcher expects ~/Downloads/.venv/bin/python or an exported PYTHON.
A lock excludes concurrent writers. Only completed eyes are reused. Use a new
RUN_DIR after changing source, inputs or device. The run is read-only with respect
to the old study. No training, automatic downloads or grade predictions.

## Input and interpretation

- Preserve the three seed folders (11, 17, 29), locked.json, specialist.pt, per-eye
  JSON or private_views.csv, operating.csv and placement.csv, plus the original
  IDRiD test manifest and files. Digests bind the previously selected checkpoint
  and threshold sets. The old red specialist is not needed.
- The report-only ZIP excludes per-eye files. For a descriptive check on its
  extracted contents run python -m dr.blur_extension --points-only --base PATH
  --out NEW_FOLDER. Never use this folder for inference. Marginal differences
  alone cannot establish paired uncertainty.
- Radius analysis uses matched centres at 0.5, 1 and 1.5 times the equal-area
  radius. Negative differences mean a larger placement penalty for the larger
  disk. For each seed report three radius contrasts at levels 2 and 5 and
  severe-minus-moderate interactions. Preserve each source photograph as one
  bootstrap cluster. Report 10,000 percentile draws (seed 11), equal-cluster
  weighting and leave-one-cluster-out ranges. Bonferroni intervals cover 27
  radius tests. Two secondary families of six tests each cover paired
  false-positive differences and multiple versus single controls. These are
  retrospective, conditional analyses. Extreme interval tails have limited
  Monte Carlo precision. Seeds are correlated fits, not independent samples.
- On reused IDRiD images compare five development FP/image budgets (0.5 to 8)
  at the archived thresholds, even when two coincide. The test FP rate can
  differ. Use four-connected components. Require any overlap, 25% reference
  coverage, IoU at least 0.10 or 0.25, or the rounded prediction centroid in
  the annotation with positive overlap. Filter edges before greedy one-to-one
  assignment by decreasing overlap, using stable label ties. For each condition
  report both its own eligible lesions and the intersection with that seed's
  original one-FP overlap cohort. This is a robustness check, not recalibration.
  Inspect foreground area and giant components in clean.csv. Empty cohorts
  remain empty. Baseline counts and placement must reproduce before export.
- Matched pairs use a 48-pixel feathered disk on the 1536 canvas. Gaussian
  sigma 2/6, motion kernel length 7/21 with one deterministic angle per lesion,
  and contrast factors 0.70/0.25 relative to the field RGB mean. Reuse each
  degraded source across target and nearby arms. Motion and contrast use
  only the one-FP overlap cohort. Equal labels do not imply equal physical
  strength. Report mean absolute change over the entire canvas in 8-bit units,
  lesion peak probability difference and FP per view. Intervals on placement
  are pointwise. Do not pool images or seeds across studies.

## Independent replication

Set FGADR to an extracted Seg-set directory containing 1842 matching image stems
in Original_Images, Hemorrhage_Masks and Microaneurysms_Masks or a reviewed CSV
with columns image,path,haemorrhage,ma and optional patient. Supply real mask
files including confirmed empty masks. Relative paths resolve beside the CSV.
Use an authorized release, confirm spatial registration and consistent lesion
definitions, and identify subset CSVs as such. The runner also checks the usual
~/Downloads/FGADR and ~/Downloads/retinopathy-data/FGADR locations. If absent,
status is pending_data. To resume, export FGADR and repeat the launch command.

FGADR uses only frozen one-FP development cuts and the two fixed Gaussian
levels. Controls clear annotated microaneurysms and haemorrhages. All source
eyes enter clean evaluation. Only initially matched, pairable components enter
retention. Exact photo byte comparisons exclude IDRiD overlap but cannot detect
all transformations or establish patient independence. Supply patient IDs where
available. Without them bootstrap grouping is by source photograph.

## Outputs

Read status.json and service.log. summary.zip contains aggregate CSVs and status
only. Check radius/paired_contrasts.csv, then idrid/seed-*/clean.csv and
placement.csv and corresponding fgadr tables. The estimate column in placement
is the target-minus-nearby percentage-point difference or its level 5 minus 2
change. Detailed manifests, coordinates and per-eye cache files stay local.
Keep previous results and do not select checkpoints from these evaluations.

