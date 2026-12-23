# Haemorrhage detector replication

From this code snapshot run bash scripts/run_blur_replication.sh. REPO points to
the workstation checkout. RUN_DIR defaults to runs/blur-replication-full-v1.
Use the workstation venv or set PYTHON. Epoch and test-eye restart are automatic
with the same inputs. Keep model and per-eye files local. Do not mix changed
sources or manually edited checkpoints with an interrupted study.

The test images and archived results must remain available. Use development
specialists.csv if complete, otherwise the checksum-verified IDRiD segmentation
archive (IDRID_ARCHIVE or repository setup download URL). Only training folders
are extracted. Missing HE masks in the archive are excluded from development.
A literal dash in an existing manifest means reviewed absence. The earlier
test manifest convention, including dashes, is retained for comparability.
Development IDs 01–54 with selection IDs 04,05,11,21,29,31,35,36,43,48,53.
Disjoint photo IDs and file hashes do not certify patient independence.

Train a separate RGB haemorrhage-only U-Net with torchvision ImageNet ResNet34,
decoder widths 256/128/64/32/16, bilinear upsampling, concatenated encoder and
RGB skips, group normalization and two convolutions per stage. All weights
trainable. Canvas 1536, patches 256, 24 per training image per epoch. Half
sample components uniformly when present and half sample context. Random
flips, batch 4, FP32, AdamW 0.0003, sigmoid focal loss gamma 2 plus soft Dice.
At most 30 epochs, patience 7. Uniform overlap averaging at stride 192 plus
edge tiles. Threshold grid in protocol.json, inclusive cuts and 1.01 empty
sentinel. Choose highest mean development sensitivity over 0.5,1,2,4,8 FP/image
budgets, first epoch wins ties. Per-budget ties favour fewer FP then higher
threshold. Freeze all seeds before inference on IDs 55–81. Report achieved
test FP/image separately from development budget. Unusable thresholds yield
empty cohorts. No post-test threshold rescue.

* RQ1. Primary replication estimate is severe fixed-radius target minus nearest
  control retention per seed on every pairable clean hit at the development
  1 FP/image operating point. Stable one-to-one overlap matching. Same local
  defocus and red mask clearance as archived. No cap for the new specialist.
  Negative delta_pp means lower target retention. multiple averages up to
  five separated controls within each lesion before estimating the difference.
* RQ2. Fixed radius 48 at levels 1–5 corresponds to Gaussian sigma 1,2,3,4,6.
  Level 5-2 is the paired severe minus moderate difference in placement gaps.
  Negative implies amplification.
* RQ3. Compare matched_fixed against half, equal and one_half at 0.5,1,1.5
  times sqrt(area/pi), rounded to at least one pixel. Both centres fixed across
  all four settings. Control selected using the largest disk, so smaller disks
  can have a more distant relative control. Compare on the common eligible set.
  Mean alpha is feather-weighted lesion coverage. Area rows report estimate in
  points per area doubling, alone or adjusted for mean alpha. Inspect equal
  radius at severe blur first. Relative radius does not guarantee equal exposure.
  family_ci columns adjust 30 exploratory slopes per seed. Singular fits may
  have missing estimates. Do not infer intrinsic size sensitivity from a
  difference in significance.
* RQ4. historical_placement.csv describes the original 114. Shared rows
  intersect those archived IDs with each seed's clean eligible set. Compare
  original and new placement penalties and their paired difference. The
  original checkpoint was unavailable. Differences may reflect training,
  operating points or architecture. A shared subset selects easier lesions.
  This is replication across detectors on reused test photographs, not external
  validation, proof of equivalence, or evidence of grading or referral harm.

Intervals are percentile intervals with 10,000 draws resampling complete
source-eye identifiers within each seed, conditional on fits. Pointwise 95%
unless explicitly adjusted. The three seeds reuse the images. Seed means
and sample SDs summarize training variability only. Report every seed including
empty or small cohorts. Empty rows mean unavailable, never zero effect.
Report ZIP excludes weights, original photos and per-view predictions.
