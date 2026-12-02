# Shared biomarker grader

The study trains a single patch network with five segmentation heads on native
retinal crops. The microaneurysm branch receives only the green plane, with
optional green-only CLAHE. The RGB branches share a shallow and a deep feature
extractor and use separate haemorrhage, hard and soft exudate, and vessel
features. The network concatenates 80 latent channels before any segmentation
output. Tiled inference pools the latent channels into 160 image features.
Each grading head has three hidden layers and returns five DR grade logits
and a separate referable DR logit.

Mask training uses AdamW, focal plus Dice loss, and early stopping on
macro pixel average precision from fixed development patches. Grading
heads are fit on cached features. They use cross-entropy plus binary
cross-entropy, select by development QWK, and fit temperatures on the
calibration split. The bundled biomarker-only grader runs from one checkpoint.
Four arms use identical evaluation photographs.

| Arm | Inputs |
| --- | --- |
| Frozen grader | Original chosen whole-retina checkpoint |
| Global MLP | Frozen global embeddings and probabilities |
| Biomarker only | Shared biomarker features |
| Global and biomarker | Same global inputs plus biomarker features |

The primary contribution comparison is global and biomarker versus global
MLP. Both MLPs have the same architecture, development data and early-stopping
criteria. The standalone comparison asks whether biomarker features can
replace the original grader. Referral errors use the calibrated 0.5 threshold
before any deferral. This study adds grading heads and does not retune the
existing deferral policy.

## Start or resume

Set inputs to existing files from the completed study. Use the same
configuration and run directory to resume. Change the directory for a
different configuration.

```bash
export STUDY=runs/deepdrid-visibility-full-s11-20261128-213921/study
export ANNOTATIONS=runs/deepdrid-full-s11-20261128-211012/specialists.csv
export TEST_MANIFEST=/path/to/graded_external_split.csv
export RUN_DIR=runs/shared-biomarker-s11
export PYTHON="$HOME/Downloads/.venv/bin/python"
bash scripts/run_shared_biomarker.sh --seg-epochs 60 --head-epochs 80 --patience 8
```

The annotation CSV takes the existing specialist schema, with
`image,patient,path,split,ma,haemorrhage,hard_exudate,soft_exudate,vessel`.
Blank masks are unknown and excluded from the loss. A dash indicates verified
absence. Mask geometry must match the image before cropping. Add qualified
mask-annotated data with `--extra-annotations`. Use `--extra-grading` for a
separate patient-disjoint grade manifest. Only its train rows join grading
fit. Image-level DR labels do not supervise the segmentation heads.

The graded evaluation manifest uses the standard project columns with split
`external`. Use the default historical cohort designation for a previously
inspected test set. Use `--cohort external` only with independently established
cohort provenance. For lesion FROC, optionally set `LESION_TEST` to the
official IDRiD mask manifest prepared by `dr.prepare_independent`. FROC
operating points are selected on development masks and achieved FP/image is
reported on the separate mask cohort. Previously inspected official test
images should be described as reused.

Reports are in `reports/`, including grading metrics, per-image predictions,
patient-paired differences, and optional FROC. Segmenter and grading-head
histories log each epoch. The standalone blinded prediction entry point is

```bash
python -m dr.shared_biomarker_eval --checkpoint "$RUN_DIR/heads/biomarker_grader.pt" \
  --image /path/to/fundus.jpg --device cuda
```

### Recover an interrupted lesion evaluation

A study that stopped during lesion scoring can finish from the locked
segmenter, annotation manifests and saved run configuration. This command
keeps grading reports and checkpoints intact.

```bash
python -m dr.biomarker_lesion_recovery --run runs/shared-biomarker-s11 --device cuda
```

The output goes to `reports/lesion-recovery/`. It retains every annotated
component on the original image grid and assigns zero probability outside
the crop computed from the photograph. The crop audit lists annotated
pixels outside that crop. The evaluator rejects masks with mismatched
native dimensions.

### Controlled development tests

Run `python -m dr.biomarker_controlled --run runs/shared-biomarker-s11 --out runs/biomarker-controlled-s11 --device cuda`.
Reuse identical options and output directory to resume completed stages and
epoch checkpoints. The fixed-positive-patch test reports whether all five
channels reach Dice >=0.75 within 500 updates. This engineering diagnostic
is saved by class in overfit.csv. A score below target is recorded and the
development comparisons continue. Runs stopped by the original gate can
reuse their saved patch results with the same command.

The locked checkpoint is evaluated on training and selection eyes, with all
thresholds selected on selection eyes. Then fresh shared and separate RGB
encoder models train for 15 epochs with identical seeds, patch schedules,
losses and optimiser settings. Both start with equal function outputs.
The separate model increases parameter count and therefore combines capacity
and sharing changes. The green MA branch stays independent in both models.
All training is FP32 for the numerical diagnostic. None of these results
constitute independent confirmation. comparison.csv contains the final
development metrics; per-arm history.csv and train/select reports provide
the underlying counts and curves.
