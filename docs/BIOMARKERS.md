# Running the retinal biomarker experiment

Use the existing matched PyTorch/torchvision environment. Install the project requirements.
Run commands from the repository root. Output directories must be new or empty.
Models, images and annotations are supplied separately. ImageNet initialisation may
download torchvision weights on first use. Supply the **colour-fundus RETFound-MAE
ViT-L/16 checkpoint** locally. The runner does not fetch foundation weights.

## Inputs

1. Supply the existing patient-level grading manifest, or prepare one from the
   extracted photographs and both EyeQ CSV files. The following uses Bash.

~~~bash
labels=(data/EyeQ/data/Label_EyeQ_train.csv data/EyeQ/data/Label_EyeQ_test.csv)
python -m dr.audit --labels "${labels[@]}" --images data/EyePACS --out runs/audit.json &&
python -m dr prepare-eyeq --labels "${labels[@]}" --images data/EyePACS --seed 42 --out data/manifest.csv
~~~

2. Supply a second CSV of registered pixel annotations. Resolve paths relative to
   this CSV. The following illustrates the schema. Replace every example row with
   actual verified mappings. Each positive or negative specialist training example
   needs a complete set of examined channels for that specialist.

~~~csv
image,patient,split,path,ma,haemorrhage,hard_exudate,soft_exudate,vessel,beading
idrid_001,idrid_patient_A,train,images/001.jpg,masks/001_MA.tif,masks/001_HE.tif,masks/001_EX.tif,-,,
idrid_002,idrid_patient_B,select,images/002.jpg,masks/002_MA.tif,-,masks/002_EX.tif,masks/002_SE.tif,,
vessel_001,vessel_patient_A,train,images/v001.png,,,,,masks/v001.png,
~~~

Use original-resolution single-channel masks registered to the photograph. Positive
pixels have values above zero. A dash means an annotator or the dataset protocol
confirms absence. An empty cell means unknown and excludes that eye from training
that specialist. Supply positive validation examples for every lesion class and
independent train/select patients. Vessel and beading columns are required only
when enabling those specialists. Red, bright and vessel annotations can come from
different datasets. Use verified, consistently namespaced patient IDs for both eyes
and any repeat visits. Reconcile cross-dataset aliases and duplicates before
training. The code checks identifiers, resolved paths and split conflicts.
EyeQ grade and quality CSVs alone cannot supervise lesion masks.

3. The runner retains the grading test, calibration, checker-fit and policy
   partitions. It subdivides the original selection patients into separate
   checkpoint-selection and fusion-training sets, grouping on each patient's
   maximum grade. An explicit patient-disjoint `fusion` partition is also
   supported. Fusion needs all five reference grades. The resolved assignment
   is saved in `development.csv`. Reserve the same manifest, seed and subdivision
   for every arm. Specialist selection images overlapping the automatic fusion
   subdivision are removed from specialist training/selection.

## Run the complete comparison

For the 4090, first profile each whole-image configuration at its intended
resolution, precision and trainable depth. Use a fresh profile path. The benchmark
uses random tensors and includes optimizer state. Full-image decoding, CPU
augmentation and specialist tiling add wall-clock time in the actual study.

~~~bash
python -m dr.benchmark --arch retfound --tune late --last 2 --size 320 --batch 2 --accumulate 4 --precisions fp16 --device cuda --out runs/retfound-320-profile.json
~~~

Start with two annotated lesion specialists. This command runs the quality and
damage networks, donor profile, candidate specialist selection, both augmentation
arms, three global graders, specialist ablations, checker fitting and evaluation.

~~~bash
python run_biomarkers.py --manifest data/manifest.csv --annotations data/lesion_annotations.csv --retinal-weights weights/RETFound_cfp_weights.pth --out runs/biomarkers-4090-s11 --archs r50 vit retfound --specialists red bright --global-tunes default late --specialist-tunes full late --last 2 --augmentation random conditioned --exposure-operator dark --noise-operator noise --size 320 --canvas 1536 --patch 256 --patch-batch 4 --batch 2 --accumulate 4 --workers 2 --epochs 30 --specialist-epochs 20 --device cuda --precision fp16 --seed 11 --test-mode balanced-real --bootstrap 1000
~~~

Add `vessel` to `--specialists` with verified vessel masks and `--vessel-patch 512`.
Add `beading` with specific beading masks. A vessel mask provides a morphology
baseline. It does not supervise beading, branching pathology or neovascularisation.
Vessel ridge diameter is an approximate measurement in canvas pixels. Camera scale,
field of view and segmentation errors affect it. Local contrast and visible-field
fraction are proxy features without clinical visibility annotations.

For a shorter first comparison, use `--specialists red --red-archs compact r18
--global-tunes late --specialist-tunes full --augmentation conditioned --bootstrap 0`.
Use `--augmentation clean random conditioned` for a clean-only training control.
Add `r18 mobilenetv3 efficientnetb0` to the architecture list for efficiency arms.
For resolution comparisons, change only `--size` and the output path. Keep the
canvas and split fixed. A 1536 canvas resamples some source images. The local
patches are extracted before the much smaller whole-image grading resize.
Use `--test-mode suite` for the larger fixed corruption severity sweep.
Set `--cache-dir` only when sufficient disk space is available.

## What is trained and how to interpret it

* Red compares a shallow CNN and ResNet-18. Bright compares GoogLeNet and
  EfficientNet-B0. Vessel and beading each compare ResNet-18 and ResNet-50.
  Each specialist has its own encoder, spatial decoder, supervised masks and
  checkpoint. The decoder combines early spatial features with deeper context.
  Half of the patch sampling opportunities target a positive label when available.
  Lesion selection uses mean per-class component sensitivity at up to one false
  positive per eye per class on selection images, sweeping thresholds 0.05–0.95.
  Vessel segmentation uses Dice at 0.5. Candidate and epoch selection on the
  same selection set is exploratory. Independent annotated tests are required
  for published lesion-localisation performance.
* Head training updates the segmentation decoder or global grading heads.
  Late training also updates the last K architecture stages and the transformer
  output norm where applicable. Full updates the entire model. Frozen stages
  keep evaluation-mode running statistics. The compact encoder starts from
  random weights, including in a head-only comparison.
* The quality ResNet-50 learns real EyeQ categories. The damage ResNet-18
  learns synthetic operations on Good photographs. Its predictions on real
  Usable/Reject training photographs form an estimated donor distribution.
  Exposure direction and noise versus JPEG require explicit operator choices.
  Replaying donor profiles on Good training photos augments the grader.
  All study arms use the same held-out original and synthetic test conditions.
* Each global model sees a resized copy of the same retinal field tiled for the
  specialists. Frozen specialist maps yield quadrant peaks, affected fractions
  and visibility proxies. A PCA projection of the global embedding, calibrated
  global scores and the selected local features feed regularized five-grade and
  binary logistic fusion heads. Both temperatures are refit on calibration
  patients. Fusion is trained after the encoders. This design allows comparisons
  using the same cached representations for every specialist subset.
* The original grader, a global-only learned fusion control, and every nonempty
  subset of enabled specialists are evaluated separately. P6 refits the original
  logistic error checker for that arm. P6B also uses biomarker features and
  global/fused disagreement and governs routing when available. Ensemble and
  flip uncertainty are from the global grader. The runner uses one grading
  seed per invocation, making ensemble mutual information zero for these runs.
  Repeat with independent model seeds for uncertainty in training outcomes;
  use the same input manifests, `--split-seed 42` and `--view-seed 42` to retain
  identical fusion patients and synthetic evaluation views across training seeds.
* Inspect `specialist_selection.json`, `winners.json` and the checkpoint sidecars
  for chosen architectures, depth, scores, parameter counts, time and peak
  memory. `policy_selection.csv` ranks systems on natural policy eyes at 90%
  ranked coverage by missed referable rate, then accepted-case error, then
  QWK. This is a development choice. Report the chosen system on untouched
  test patients using the saved fixed thresholds and their achieved coverage.
  Each arm's `reports/` contains grading, deferral, calibration, decisions and
  natural/synthetic subgroup results. Bootstrap intervals are patient-level.
  Between-grader confirmatory comparisons need paired analyses on identical
  test eyes. Size, latency and performance can favor different candidates.

## Predict one eye

~~~bash
python -m dr.biomarker_predict --arm runs/biomarkers-4090-s11/retfound-late-conditioned/red+bright --image data/example.jpg --device cuda --coverage 0.9 --maps runs/example-maps
~~~

Map files contain per-channel probabilities in canonical canvas coordinates.
Provide the complete experiment directory structure and use the same inference
precision. Repeated CPU-only execution can be checked without external datasets
or pretrained downloads with `python smoke_biomarkers.py --out runs/biomarker-smoke`.
The generated pictures and masks validate software behavior only.
