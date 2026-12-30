# Diabetic retinopathy grading: when should the model defer?

A fundus photograph can be degraded — blurred, dark, poorly centred — and a
grading model will still output a confident disease grade. This project asks
which signal best predicts that the model is about to be wrong, so the case
can be deferred to a human or retaken instead of silently mis-graded:
image **quality**, model **uncertainty**, or a **task-specific reliability**
model trained to predict this grader's own errors.

> **Status:** research pipeline implemented and smoke-tested end-to-end on
> synthetic images. The repo contains source code only — no trained weights,
> no benchmark or clinical results are claimed here. Supply data and train
> before using the prediction command. This is not a medical device.

## Pipeline

```mermaid
flowchart LR
    A[Fundus photo] --> B[Quality assessor<br/>Good / Usable / Reject]
    A --> C[Degradation estimator<br/>8 defect families]
    A --> D[DR grader ensemble<br/>5 grades + referable]
    B --> E[Error checker<br/>predicts grader failure]
    C --> E
    D --> E
    E --> F{Accept / review / retake}
```

## Localized degradation study

[`publication/`](publication/README.md) holds the tables, code and tests of the
haemorrhage study *Localized Image Degradation and Retention of Retinal
Haemorrhage Detections*. Its numbers and figures can be checked without images,
a model or a GPU:

```bash
python -m pip install -r publication/environment/requirements-analysis.txt
python publication/scripts/reproduce.py all
```

The rest of this page describes the grading and deferral pipeline.

## What is implemented

- **Grader:** ResNet-50 / ViT-B/16 / RETFound-MAE options, two heads
  (five-grade + binary referable), per-seed temperature calibration,
  test-time augmentation, ensemble averaging.
- **Quality assessor** (EyeQ Good/Usable/Reject) and **degradation
  estimator** (presence × severity for eight synthetic defect families,
  including mixtures).
- **Error checkers:** logistic regressions that predict exact-grade and
  binary-referral errors from uncertainty features (confidence, entropy,
  ensemble disagreement, TTA entropy), quality, and degradation features.
- **Deferral policies P0–P7** compared at matched coverage: random,
  confidence, TTA entropy, quality, combined uncertainty, learned
  uncertainty+quality, learned +degradation, and an oracle bound — evaluated
  by AUGRC and risk–coverage, with optional paired patient bootstrap.
- **Leakage controls:** patient-grouped partitions (both eyes together) for
  train / select / calibration / checker-fitting / policy-selection / test;
  thresholds frozen on policy patients before touching test.
- **External evaluation** on a supplied cohort CSV (e.g. DeepDRiD, DDR,
  APTOS, IDRiD, Messidor-2) with the same feature/policy machinery.

## Data

EyePACS photographs with EyeQ quality labels (distributed separately; not
included here). The adapter builds a patient-partitioned manifest and checks
label ranges, IDs, and missing/duplicate images:

```bash
python -m dr prepare-eyeq --images data/EyePACS \
  --labels data/EyeQ/data/Label_EyeQ_train.csv data/EyeQ/data/Label_EyeQ_test.csv \
  --out data/eyeq.csv
```

## Run it

Python 3.11/3.12. Install a CUDA-matched `torch`/`torchvision` first via the
[PyTorch selector](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/himeshsoni704/retinopathy.git
cd retinopathy
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

# No-download verification: unit tests + synthetic end-to-end smoke run
python -m unittest discover -s tests -v
python smoke.py --out runs/smoke
```

Smoke metrics have no medical interpretation; they verify the machinery.
A first real-data pilot (one seed, reduced epochs):

```bash
python run_pipeline.py --manifest data/eyeq.csv --out runs/pilot \
  --arch r50 --seeds 11 --epochs 5 --device cuda --test-mode natural
```

Full ensemble, other architectures, single-image prediction, and external
cohorts are covered by `python -m dr --help` and the stage commands in
`run_pipeline.py`, and in the [full guide](docs/DEFERRAL_GUIDE.md). Prediction returns grade probabilities, referable
probability, quality/degradation scores, estimated error risk, and an
accept/review/retake route (retake is exploratory).

## Results and limitations

- Verified: CPU smoke run (generated images, random-init ResNets) exercising
  training, calibration, feature extraction, checker fitting, policy
  evaluation, and single-image routing; unit tests cover all 50 corruption
  settings, patient isolation, and AUGRC ties.
- Not yet verified: real retinal cohorts, five-seed training, the official
  RETFound checkpoint, and target-GPU profiling.
- Synthetic degradations are a model of real acquisition defects, not a
  substitute for them; retake thresholds are implementation choices, not
  validated clinical targets.
- A separate study in this repository asks whether damage on a haemorrhage
  matters more than the same damage nearby. See
  [Localized degradation study](#localized-degradation-study).

## Repository structure

```text
dr/               package: data, images (corruptions), networks,
                  training, features, policy, evaluation, CLI
run_pipeline.py   end-to-end runner (prints every stage command)
smoke.py          synthetic no-download verification
tests/            unit tests
publication/      localized degradation study: tables, code, protocol, tests
docs/             full deferral guide and notes on each experiment
scripts/          launch scripts of the experiments
research50/       cohort preparation utilities
requirements.txt  dependencies (install torch separately, see above)
```
