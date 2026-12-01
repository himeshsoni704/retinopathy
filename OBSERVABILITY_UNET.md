# Observability audit and U-Net attention comparison

This branch implements two runnable experiments. It does not contain new trained weights or claims of improved clinical performance.

1. Audit saved segmentation checkpoints, compare legacy/corrected lesion matching, reselect by whole-image development FROC, fit an image-level missing-evidence pilot, and compare simple fixed-grader error predictors with a ground-truth-count oracle where compatible labels exist.
2. Train three matched ResNet-34 U-Nets: plain decoder, scSE decoder and attention-gated encoder skips. Each has full-resolution RGB detail and green detail paths, four lesion outputs and an auxiliary vessel output. Full-resolution detail skips are not attention-gated. `--no-detail` is an optional ablation, not part of the default comparison.

## Start on the Linux workstation

Run these commands from this branch's checkout. The launcher reads the original study/data paths from the completed shared run's `provenance.json`; it does not guess a new dataset layout.

```bash
export PYTHON="$HOME/Downloads/.venv/bin/python"
"$PYTHON" -m pip install -r requirements-observability.txt
SOURCE_RUN="$HOME/Downloads/retinopathy/runs/shared-biomarker-s11" \
RUN_DIR="$HOME/Downloads/retinopathy/runs/observability-unet-v1" \
bash scripts/run_research_background.sh --device cuda --seeds 11 22 33
```

Default: 60 maximum segmentation epochs, 80 maximum grading-head epochs, early stopping, native 256-pixel patches, stride 192, batch/tile-batch 4, FP32. U-Nets use ImageNet-pretrained ResNet-34 encoders and matching RGB normalization, with encoder/decoder learning rates 3e-5/3e-4. Weights may download once if not cached. Three seeds × three U-Net variants run **sequentially**. Runtime depends on native image sizes and the number of grading images; no wall-clock estimate is asserted.

For a one-seed pilot, use a different output directory and append `--seeds 11`. Keep the epoch limits unchanged initially; stopping a long run and resuming is preferable to interpreting a two-epoch comparison as converged performance. For a CPU smoke test use `WAIT_GPU=0`, `--device cpu --no-pretrained` and tiny fixture data.

The launcher waits while `nvidia-smi` lists Python/torchrun compute jobs, including the earlier Inria jobs. It does not kill them. Set `WAIT_GPU=0` only if intentional concurrent GPU use is appropriate. The GPU check is best-effort scheduling, not a system-wide reservation against unrelated launchers.

The process uses `nohup` and a per-run `flock`; terminal closure does not send it SIGHUP. Machine reboot, shutdown, or a system policy that kills all user processes can still stop it. Re-run the identical command to resume completed epochs and cached stages. Do not change code, seeds, data or configuration in an existing output directory: provenance guards reject that. New configurations need new output directories.

```bash
run="$HOME/Downloads/retinopathy/runs/observability-unet-v1"
tail -n 30 -F "$run/service.log" "$run/metric_audit.log"
```

Each training stage has a separate log, for example:

```bash
tail -n 30 -F "$HOME/Downloads/retinopathy/runs/observability-unet-v1/unet_gated-s11.log"
```

`pid` identifies the worker; `exit_code` is written when it exits. A successful launcher message confirms process creation, not successful training. Check `suite_status.json` and individual reports. `requires_data` explicitly means an experiment was not completed, not that its hypothesis failed.

## Run the experiments separately

```bash
# Audit + observation model + optional oracle/risk comparison only
RUN_DIR="$HOME/Downloads/retinopathy/runs/observability-only-v1" \
bash scripts/run_research_background.sh --only audit --device cuda --seeds 11

# U-Net comparison only
RUN_DIR="$HOME/Downloads/retinopathy/runs/unet-comparison-v1" \
bash scripts/run_research_background.sh --only unet --device cuda --seeds 11 22 33
```

To launch the supervised observation experiment on a different completed detector run, set `SOURCE_RUN` to that run. This is how to compare observability from the newly trained U-Nets after their segmentation/grading studies finish.

## Evaluation changes

- `max_cardinality_v2` uses sparse maximum-cardinality bipartite matching, one predicted component to at most one truth component, with any overlap and four-connectivity. Equal-cardinality assignments follow SciPy's deterministic graph ordering; no maximum-overlap secondary objective is claimed. Historical functions still default to `legacy_greedy`. New shared/U-Net studies explicitly default to v2 and record it in their protocol.
- A dense upper-tail threshold grid resolves `.999`, `.9995`, `.9999` and `.99999`. Repeated thresholds and the infinite empty-detection endpoint remain valid.
- Checkpoint selection averages per-lesion sensitivity across 0.5/1/2/4/8 FP/image on **whole selection images**, excluding lesion types without positive selection annotations. Vessel pixel AP is not part of the detection-selection target. The exact available classes and scores are in `history.csv`.
- Patch AP remains an optional secondary/legacy selection mode, with 65,536 bins instead of 256. It is still a histogram approximation, not exact AP.
- `spatial_v2` bilinearly projects latent features to their native tile coordinates, blends them with a normalized Hanning window, then computes mean/max once per in-field pixel. A streaming strip limits feature memory to approximately channels × patch height × image width rather than an entire feature canvas. Context differences from changing tile geometry remain possible; overlap weighting itself is normalized.
- Old checkpoints and standalone bundles without architecture/pooling metadata load with their original shared/legacy defaults. Existing historical output directories are never migrated or silently resumed under the new protocol.

`metric_audit/` contains both matching versions, full curves, per-image counts, locked development thresholds and `selected.pt`. It checks all **available** `best.pt`, `latest.pt` and `epoch-*.pt` checkpoints. It cannot recover unsaved epochs. The source checkpoint remains unchanged. New training can opt into `--save-epochs N` through `dr.shared_biomarker_study`, at additional disk cost.

The three U-Nets have the same data, patch geometry, optimizer, training budget, selection metric, seeds and grading heads. Their common convolutional weights have identical initialization for a given seed. Attention adds parameters; no equal-parameter-capacity claim is made. All variants are configured in `dr.biomarker_unet`.

## Missing-evidence implementation: scope and inputs

The runnable MVP is **image-level and lesion-specific**, not the full spatial/size-stratified proposal in the research report. It is intended as an inexpensive falsification baseline before introducing region attention, hierarchical priors or new annotations.

`observation_targets` produces clean, Gaussian-blurred and JPEG-compressed views of development-selection and, when available, independent external lesion images. It counts every reference lesion, including clean misses. It never restricts the denominator to lesions the clean detector found. It retains false positives and explicit negative masks. Thresholds are fixed from development before external inference.

The table schema is:

| Column | Meaning |
|---|---|
| `patient,image,variant,lesion,split` | Identity, intervention and disjoint `fit/cal/test` role |
| `annotated,detected,false_positives` | Supervised reference counts, used for fitting/evaluation only |
| `observed` | Detector count; required separately at inference |
| `green_mean,green_std,laplacian_log_variance,gradient_mean,field_fraction` | Measured image features |

The model fits per-lesion q using patient-balanced binomial outcomes; its count prior is a patient-balanced mean of training annotation counts. False-positive intensity is a quality-dependent Poisson regression. Calibration uses separate patients. Its working observation model is `K ~ Poisson(q λ + μ)`; expected missed count is `(1−q)λ`. Count priors do not consume observed counts. Prediction accepts no annotation columns, and tests enforce that distinction. Parameter uncertainty, spatial detectability and reliable clinical interval coverage are not implemented or claimed.

Development-selection eyes have already participated in detector checkpoint selection. Their reuse for this small q pilot is recorded as exploratory. External masks are preferred for its test role. Without external masks, the tool explicitly labels its test as a development subset. This does not meet the report's eventual independent natural paired-acquisition standard.

No lesion-positive fit supervision, or insufficient disjoint patients, produces an actionable `requires_data` stage status. The pipeline does not invent negative labels or silently choose splits based on favorable downstream results.

## Oracle and fixed-grader risk study

The optional experiment uses only the verified intersection of mask annotations and grades. It excludes frozen-grader training patients/images. Add `--grade-manifest /absolute/path/to/grades.csv` to the suite if matching grades are absent from the original development/test manifests. The standard manifest columns are `image,patient,path,grade,quality,split`; use -1 only for unknown labels. Image and patient identifiers must agree with the mask registry.

All compared arms use the same natural images and frozen grade≥2 referral predictions:

1. Global probabilities + measured quality.
2. Baseline + observed lesion counts.
3. Baseline + observed counts and estimated missing evidence.
4. Baseline + ground-truth lesion counts (**oracle diagnostic only**).

These fit regularized error-prediction models on `fit`, calibrate on `cal` where both outcomes exist, and report test AUGRC, Brier score, error AUROC and accepted false negatives. Fixed-coverage summaries average inclusion within ties. Operational thresholds are selected on calibration scores and their actual test coverage is reported separately. Patient-paired bootstrap intervals condition on fitted models; they are not uncertainty over retraining or a clinical guarantee. The first MVP is referral-error prediction, not a replacement five-grade classifier.

Cases with missing lesion labels are not treated as disease-free. The oracle comparison requires complete four-lesion supervision and reports dropped rows. If there are too few labelled patients or no error-class variation in fitting data, it writes `risk/status.json` with `requires_data`. The U-Net training comparison can continue independently.

## Outputs and checks

| Output | Contents |
|---|---|
| `metric_audit/selection.csv` | Saved-checkpoint scores under both matching rules |
| `metric_audit/locked_thresholds.csv` | Development-selected operating points |
| `targets/observations.csv` | All-lesion clean/degradation outcomes and identities |
| `observation/metrics.csv` | Held-out q/count performance by split and lesion |
| `risk/metrics.csv`, `risk/paired.csv` | Error-prediction controls and paired uncertainty, if eligible |
| `unet_grading_comparison.csv` | Grading results for each U-Net/seed/head |
| `unet_lesion_comparison.csv` | Lesion sensitivity and actual external FP/image at locked thresholds |
| `suite_status.json` | Finished and data-blocked stages |

Full FROC curves remain under each model's `reports/lesion_froc.csv`. A development FP cap does not guarantee the same actual external FP rate. Use curves for matched-rate comparisons; do not retune deployment thresholds on test labels.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" -m pytest \
  tests/test_observability_unet.py tests/test_ma_native.py \
  tests/test_shared_biomarker.py tests/test_epoch_resume.py -q
```

Tests cover the greedy counterexample, merged/empty detections, overlap-normalized mean/max, all three U-Net gradients and checkpoint round trips, an ungated detail gradient with closed attention gates, observation limits/leakage checks, a synthetic risk/oracle experiment, and real CPU subprocess training/resume of all three variants. Synthetic tests establish implementation behavior, not retinal accuracy.
