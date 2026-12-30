# Lesion–degradation attention for diabetic retinopathy reliability

## Question and evidence

Can aligned lesion and degradation information rank errors of a frozen DR grader better than confidence, quality, global damage and raw local evidence? Existing workstation results motivate the test. On official IDRiD test images the previous study retained 88/114 versus 113/114 clean-detected haemorrhages under moderate lesion-centred versus nearby blur, and 33/114 versus 111/114 under severe blur (23 eye groups). These are lesion-detector outcomes under controlled synthetic blur. The previous learned-visibility checker did not improve over raw local evidence, and native MA and old MA review each missed 14/33 in the second historical EyePACS subset. On the adverse low-FP native MA operating point, a development-selected infinite cutoff emitted no lesions. This branch leaves that cutoff intact by default. The looser, preregisterable `MA_BUDGET=4` is a sensitivity arm, not a replacement chosen from test outcomes.

The parent is `research/lesion-local-blur` at `b14aa98` (including the FP32 MA fix). Its ancestor `research/degradation-reliability` at `2cf9e79` supplies the frozen models and earlier deferral baselines. Prior outputs are described as workstation-reported evidence. This branch has no measured new clinical or natural-image performance.

## Methods

- `dr.ma_study train` uses the existing native mask audit, overlays, component-positive sampling, retinal negative checks, hard-negative mining, focal plus Dice and small-subset overfit/gradient gate. Default training compares RGB/CLAHE and 128/256 native patches on development only. `--resume` checks configuration and resumes native candidate training at epoch boundaries. Existing locked checkpoints can be reused with their metadata. Native FP32 tiled inference remains in place for numerical stability.
- `dr.ma_study evaluate` accepts a frozen MA-only R18 and optional R18 U-Net alongside original joint red and native R34-scSE. It scores the same original MA mask grid for each model. Per-detector FROC files use a dense finite threshold grid plus an explicit no-detections endpoint. Operating points .5/1/2/4/8 are locked using development. Reports include achieved external FP/image, lesion counts, pixel metrics and cluster bootstrap intervals. Model-specific and common clean-detected MA cohorts are reported for paired blur, when eligible. Haemorrhage is measured separately with the shared red detector because the MA swap leaves that channel unchanged. IDRiD eye IDs are proxies where patient linkage is unavailable.
- `dr.attention_cache` aligns five biomarker families and degradation to the same 8×8 retinal canvas. The native MA heatmap and shallow/deep features use the geometry of the native crop projected into the square field. Other specialist features use the shared canvas. An encoder hook pools eight channel summaries at each of two depths into the grid using activation centres. Heatmap maximum, mean, high-probability fraction and local peak density are detector statistics, not anatomical lesion counts. Low-probability tiles stay in the tensor. Retinal field fraction masks pooling. Regional image features include Laplacian variance, gradient strength, contrast, intensity, under/overexposure, saturation, median-residual magnitude and field fraction. The residual feature is a noise proxy and can also respond to anatomy.
- Paired synthetic views use the existing matched nearby control placement, equal radius/severity within each detector, and component overlap matching. `paired_views.csv` records per-component retention, confidence, grade/referral changes and newly introduced errors. A grade ledger is joined by registered path and a matching image ID. Missing grades are explicit and excluded from the grading analysis. `grade_linkage.csv` tests grouped held-out development association beyond severity, treatment arm, image quality, global damage and whole-field Laplacian change. It is conditional on clean correctness and clean lesion detection. An optional paired confirmation applies a development-frozen association model without fitting to confirmation labels. This is an analysis of predictive association, not proof that the observed detector event mediates grader error.
- `dr.attention_model` uses 64-dimensional spatial/type embeddings, four heads, one block by default, a 3×3 neighbourhood mask, residuals, layer normalisation and dropout 0.1. A development-paired auxiliary head estimates existing detector retention, not true lesion absence. Grade-conditioned pooling receives the frozen grade/referral probabilities. Reliability combines pooled regional evidence with the frozen global embedding, probabilities, uncertainty, quality and damage. Outputs predict exact-grade and referral errors separately. The grader's original predictions stay unchanged.
- A/B/C add confidence, quality and global damage. D adds aggregate raw local evidence. E refits the existing regional logistic approach with registered image/heatmap summaries and paired tile-probe inputs. F uses same-cell factorised MLP interaction with exactly the same parameter inventory as G's neighbouring cross-attention. H adds paired retention, I adds grade-conditioned pooling, and J reverses only in-field degradation tile correspondence while preserving marginals and the field mask. Heatmap-only and image-feature-only use the same spatial head with the other regional inputs masked. The simple fixed referral-score ranking is also included as an extra control. Both MLP and attention include unused auxiliary and conditioning parameters for equal inventory. One- or two-layer selection is a development decision; the launcher freezes one layer.
- Natural fit and policy-calibration patients are separate. Each seed is trained and locked before test extraction. Matched ranking and calibration-frozen coverage are separate. Nominal coverage is 70/80/90/95%. Reports store accepted grading/referral errors, misses, false referrals, discrimination/calibration and paired patient intervals. Raw scores determine matched ranks, even if calibration ties probabilities. The rule for retake candidates is exploratory and does not change acceptance. Report per-seed intervals and between-seed descriptive spread separately.

## Quickstart and resumption

Run from the repository root. Install the existing requirements and matched CUDA PyTorch/torchvision first. Known project paths are for the original workstation.

```bash
export PYTHON="$HOME/Downloads/.venv/bin/python"
export STUDY="$PWD/runs/deepdrid-visibility-full-s11-20261128-213921/study"
export ANNOTATIONS="$PWD/runs/deepdrid-full-s11-20261128-211012/specialists.csv"
export NATIVE_MA="$PWD/runs/native-ma-fp32-sfJZrMbk/training/specialist.pt"
export TEST_MANIFEST="$(find "$PWD/runs" -maxdepth 1 -name 'eyepacs-second-subset-*.csv' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
export RUN_DIR="$PWD/runs/lesion-attention-pilot"
mkdir -p "$RUN_DIR"
nohup bash scripts/run_lesion_attention.sh pilot all >>"$RUN_DIR/service.log" 2>&1 </dev/null &
```

Use the same command and directory to resume. `flock` prevents competing jobs in one run. The stages `cache`, `fit`, `evaluate`, or `all` can be run separately. Cache shards resume by image, model heads by epoch, and external reporting by completed seed. The optional stand-alone lesion evaluation restarts the incomplete report stage in a new temporary directory and retains previous attempts. A completed MA checkpoint skips retraining. Unset `NATIVE_MA` explicitly to run the development sweep. Set `RUN_LESION_TEST=1` together with `IDRID_ARCHIVE`, `DEDICATED_MA` and `R18_UNET` for a four-detector official test. A failed sanity gate is fatal. Inspect failure artifacts and correct the cause before starting a new native run.

```bash
tail -n 25 -F "$RUN_DIR/service.log"
watch -n 2 nvidia-smi
```

Full study uses five seeds and an independently specified new directory. Set `GRADE_LEDGER` to a normal labelled manifest whose IDs and resolved paths match the registered lesion images. Set `TEST_MANIFEST` to untouched natural data and `COHORT_PROVENANCE` to a file describing its source, patient linkage, acquisition conditions and previous use. `PRIOR_MANIFESTS` is a colon-separated list of previously examined cohort manifests; include the prior EyePACS partition(s) and both inspected subsets when relevant. A flag and automated ID/path/exact-byte checks cannot establish genuine external independence on their own. Perceptual duplicates and verified identity across datasets still need review. To run paired confirmation, additionally set `CONFIRM_LESIONS` and `CONFIRM_GRADES` to registered held-out masks and matched grades.

```bash
export RUN_DIR="$PWD/runs/lesion-attention-full"
mkdir -p "$RUN_DIR"
nohup bash scripts/run_lesion_attention.sh full all >>"$RUN_DIR/service.log" 2>&1 </dev/null &
```

The primary comparison is arm I against F and E at 90% matched review workload. Report the referral miss rate, accepted false referrals and exact-grade error together. The historical pilot can refine engineering or hypotheses. It cannot establish generalisation to an untouched cohort.

## Outputs, runtime and status

- Native training: mask overlays, `mask_audit.csv`, candidate `sanity.json`, `history.csv`, locked checkpoint and `run.json`. Reuse costs no training. A new sweep has four development arms; estimate from their measured profiles rather than a GPU model name.
- Lesion test: `locked_comparison.csv`, `paired_sensitivity_delta.csv`, per-model `froc.csv` and `pixel_metrics.csv`, paired MA and haemorrhage outputs, runtime and hashes.
- Feature extraction: `reliability/cache/*/profile.json`. Timing is measured separately for natural regional views and paired extraction. Pair cost scales roughly with images × eligible lesions × two severities × two placements. Native inference is the dominant candidate bottleneck; CPU/GPU transfers use one specialist at a time. Estimate with the measured mean regional seconds per image and paired views per eye before increasing the cap.
- Head fitting: `reliability/models/locked.json`, retention support, calibration bundles, checkpoints. CUDA uses AMP for heads only. Compute cost is bounded by seeds × spatial arms × epochs; `resources.csv` records measured head fit/scoring times, parameter counts and evaluation memory.
- External evaluation: `reliability/evaluation/<cohort>-<hash>/seed-*/{operating,paired,ranking,curves,resources,routing_fixed90}.csv`, plus `all_seeds.csv`, `seed_summary.csv` and `summary.json`. This stage includes frozen feature extraction, head scoring and patient bootstrap. Retake is an acquisition candidate label only.
- No NVIDIA RTX 2000 benchmark or end-to-end real-data results were available in the implementation environment. The 24h pilot / 48h full-study goals require workstation measurements. Head tests use generated arrays and are software checks only.

## Related work and contribution boundaries

- Dai et al., DeepDR, *Nature Communications* (2021), [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163820/), already combines quality assessment, lesion detection and DR grading.
- Mok et al., ACCV 2024, [paper](https://openaccess.thecvf.com/content/ACCV2024/papers/Mok_Cross_Feature_Fusion_of_Fundus_Image_and_Generated_Lesion_Map_ACCV_2024_paper.pdf), already uses cross-attention on fundus and lesion-map features for referable classification.
- [Quality-guided dynamic routing for DR grading](https://pmc.ncbi.nlm.nih.gov/articles/PMC13259753/) uses spatial quality guidance and scale-specialised experts. [Leibig et al.](https://www.nature.com/articles/s41598-017-17876-z) established uncertainty-based referral for DR.
- The specific hypothesis tested here is that aligning lesion with measured degradation and supervising retention improves error ranking of an unchanged grader. A literature screen supports framing this as an experimental distinction. Priority and performance claims remain open.
