# Localized degradation and retinal haemorrhage detection: publication release

This folder supports the study *Localized Image Degradation and Retention of Retinal Haemorrhage Detections: A Matched-Control Study in Fundus Photographs* (Himesh Soni, Aryan Venugopalan, Neil Laturkar, Arjav Geyal Bhatt; Department of Computer Science, BITS Pilani, Dubai Campus).

The study asks whether a detector loses a haemorrhage more often when a small region **on** it is degraded than when the same degradation is placed **nearby**. Three ResNet-34 U-Nets were tested on 27 IDRiD photographs with defocus, motion blur and contrast reduction. Six better detectors were then tested, unchanged, on the DDR and TJDR test sets under a [protocol](EXTERNAL_TEST_PROTOCOL.md) published before those data were opened, and six stronger detectors after them. Later extensions of the same protocol compare the synthetic degradation with real failed photographs and use repeat photographs of the same eye.

## Quick start

From the repository root, with Python 3.11 or later:

```bash
python -m pip install -r publication/environment/requirements-analysis.txt
python publication/scripts/reproduce.py all
python -m unittest discover -s publication/tests -v
```

This takes about a minute on a laptop. It checks the tables, recomputes the intervals from per-image totals, repeats the small-cluster checks with a million resamples, redraws the figures into `publication/output/` and writes a provenance report. It needs no images and no model.

## What can be reproduced

| Result | From this folder alone | Also needs |
|---|---|---|
| Main effects and intervals (Table 3, Figures 4 and S14) | Yes | |
| Matching rules, 450 comparisons (Figure S15) | Yes | |
| Small-cluster checks of the 27 main intervals (Table S18) | Yes | |
| Detectors trained for 16 epochs (Figures 5 and 6, Tables S19 to S23) | Figures redrawn from aggregate tables | IDRiD images and ImageNet weights to train and test again |
| Real loss of detail (Figure 8, Tables S33 to S38) | Figure redrawn from aggregate tables | TJDR and Real Fundus photographs and the checkpoints |
| External test (Figure 7, Tables 5 and S27 to S32) | Figure redrawn from aggregate tables | DDR and TJDR images and the checkpoints |
| Radius and strength (Figures S9 and S3) | Yes | |
| Other figures and tables | Redrawn from stored aggregate tables | Per-lesion records to rebuild the tables |
| Detector predictions | No | IDRiD images and the authors' checkpoints |
| Detector training | No | IDRiD images, ImageNet weights, a GPU |

The release reproduces the **analysis of stored results**. It does not by itself reproduce the predictions.

## Contents

| Path | Content |
|---|---|
| `scripts/reproduce.py` | Entry point: `check`, `tables`, `robust`, `figures`, `data`, `report`, `all` |
| `scripts/reproduce_statistics.py` | Bootstrap and jackknife intervals |
| `scripts/make_figures.py` | All figures except the example photograph |
| `scripts/evaluate_detector.py` | Paired test with a supplied checkpoint and local IDRiD copy |
| `scripts/train_longer_detector.py` | Exploratory longer training |
| `scripts/detectors.py`, `converged_analysis.py`, `converged_summary.py` | Training and testing of the 16-epoch detectors with region scoring and tissue-matched controls |
| `scripts/baseline_diagnosis.py` | Pixel-threshold against region scoring of the same maps |
| `scripts/refined_masks.py`, `refined_summary.py` | Alignment of the refined IDRiD masks and comparison of the two versions |
| `scripts/external_data.py`, `external_test.py`, `external_summary.py`, `external_sensitivity.py` | External test on DDR and TJDR |
| `scripts/stronger_detectors.py` | Training on IDRiD and DDR photographs |
| `scripts/real_blur_scale.py` | Strength of blur and contrast loss in real failed photographs |
| `scripts/repeat_photographs.py`, `real_detail_summary.py`, `repeat_gap_scale.py` | Repeat photographs of the same eye in TJDR |
| `scripts/robust_inference.py` | Million-draw bootstrap, studentized and jackknife intervals, exchange test |
| `scripts/safe_runs.py` | Stops a script from mixing results of different settings in one folder |
| `scripts/export_*.py` | How the authors made the public tables from private records |
| `results/` | Aggregate and per-image tables; see `results/README.md` |
| `configs/study_protocol.json` | All settings |
| `METHODS.md`, `REPRODUCIBILITY.md`, `DATA_AVAILABILITY.md` | Details |

The model, degradations and matching live in the main package: `dr/blur_replication.py`, `dr/blur_extension.py`, `dr/images.py` and `dr/blur_evidence.py`. The other modules in `dr/` belong to earlier, separate workstreams and are not needed for this study.

## Please read before use

- The three detectors of the main analysis are weak: 7.8% to 9.5% sensitivity at the main threshold. The later 16-epoch detectors are better, exploratory and tested on the same photographs.
- The three seeds share all images and are not independent patient samples.
- The 27 main endpoints were defined after the experiments.
- The external tests cover two more public datasets with synthetic degradation. Repeat photographs without synthetic change did not confirm the effect; they differed little in sharpness. There is no clinical evaluation. This is not a medical device.

## Licence

No licence has been chosen yet. Until the authors add one, the usual copyright rules apply. See `LICENSE_PENDING.md`.
