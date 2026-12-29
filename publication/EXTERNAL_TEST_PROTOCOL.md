# External test protocol

Written on 28 December 2026, before any DDR or TJDR image, mask or result was opened in this project. Changes after this commit must be listed at the end with their date and reason.

## Question

Do the location effects found on 27 IDRiD photographs hold on photographs that nobody in the project has seen, taken elsewhere with other cameras?

## Data

| Set | Use | Split |
|---|---|---|
| DDR, lesion segmentation part (Li et al. 2019, https://doi.org/10.1016/j.ins.2019.06.011, CC BY-NC-SA 4.0) | Main external test | Published test split, 225 images expected |
| TJDR (Mao et al. 2023, https://arxiv.org/abs/2312.15389) | Second external test, never used for training or thresholds | Published test split, 113 images expected |
| DDR training and validation splits (383 and 149 images expected) | Validation: secondary score cuts and model choice. Training: part B only | Published splits |

Exact duplicates between sets (same file hash or same small grey thumbnail) are removed from the test sets and counted. Images whose mask cannot be read or does not match the image size are excluded and listed. Nothing else is excluded. An image without haemorrhages stays in the count of false positives.

## Part A. Current detectors, unchanged

- **Detectors.** The six 16-epoch detectors (U-Net and feature pyramid network, seeds 11, 17 and 29) with their stored weights.
- **Main score cut.** The cut chosen on the 10 IDRiD selection images for 1 false positive per image. It is not adjusted to the new data.
- **Preparation, detection and matching.** As in the paper: 1536-pixel canvas, regions at a pixel threshold of 0.5, summed probability as score, one-to-one matching. A haemorrhage is one 4-connected component of the mask on the canvas.
- **Views.** Defocus, motion and contrast at the moderate and severe levels, in a disk of 48 pixels on the haemorrhage, at the nearby location, and at the single best tissue-matched location (96 to 192 pixels away). Fewer controls are used than on IDRiD to limit computing time.
- **Sampling.** If more than 10 haemorrhages in an image are detected and have a valid control, 10 are drawn at random with a fixed seed.

### Main outcome

Percentage still detected in the target view minus percentage still detected at the tissue-matched location, at an intersection over union of at least 0.25, averaged over the six detectors. There are six main endpoints: three degradations at two levels, on DDR.

### Analysis

- Whole images are resampled 100,000 times. One draw is used for all detectors, so their dependence is kept.
- Bonferroni adjustment for the six endpoints. An endpoint counts as confirmed if its adjusted interval lies below zero.
- The same endpoints on TJDR form a second family of six, reported next to DDR whatever the result on DDR.
- If fewer than 10 images contribute to an endpoint for any detector, that endpoint is reported as not interpretable.

### Secondary

Each detector alone; any overlap; the nearby control; severe minus moderate; score cuts set again on the DDR validation images for limits of 1 and 4 false positives per image; clean sensitivity, false positives per image, lesion-level average precision and pixel-level average precision.

## Part B. Stronger detectors

- **Training data.** The 43 IDRiD training images and the DDR training split. TJDR is not used.
- **Models.** The same two architectures with ImageNet encoders, a longer schedule, and flips, right-angle turns and scaling. No blur, contrast or brightness augmentation, because these would train the detector on the degradations under test.
- **Choices.** The recipe, the final model and the score cuts are fixed on the DDR validation split. The DDR and TJDR test splits are run once with the result.
- **Order.** Part A on the test sets is finished before any Part B model is run on them.
- **Benchmark.** Pixel-level average precision for haemorrhages is compared with published DDR test scores. A detector that does not reach them is described as below the published level.
- **Analysis.** As in part A. TJDR is the external test for these detectors, because DDR images from the same source are in their training data.

## Reporting

All endpoints are reported, whatever their direction. The IDRiD results are not changed. The external result does not make the study clinical: the degradation stays synthetic.

## Changes after this commit

**29 December 2026, part B, before any part B detector was run on a test set.**

- *Recipe.* A first U-Net was trained for 9000 steps on 384-pixel patches from both training sets. On the DDR validation photographs its pixel-level average precision was 0.34, and it marked dark peripheral retina as haemorrhage where a patch showed no context. The protocol leaves the recipe to be chosen on the validation photographs, so it was replaced: whole photographs at 1024 pixels, one per step, 4000 steps, starting from detectors trained on training photographs only (the patch U-Net above, and the seed 11 feature pyramid network of part A).
- *Inference.* The part B detectors read the whole photograph at two thirds of the canvas size, and their output is returned to the canvas. Degradation, matching and controls still work on the canvas.
- *Main score cut of part B.* The cut for 1 false positive per image on the DDR validation photographs, as the protocol says. The IDRiD cut does not exist for these detectors.

- *Fixed detectors.* Written after the test had started and before any of its results were read.

| Detector | SHA-256 of the weights, start | Pixel average precision, DDR validation | Score cut, limit 1 | Score cut, limit 4 |
|---|---|---|---|---|
| U-Net | `f7dd3b9952d17d8a` | 0.596 | 104.33 | 0.50 |
| Feature pyramid network | `170992392ed7a34d` | 0.712 | 85.71 | 0.50 |

**29 December 2026, part A, after the run.** Nothing was changed. The bootstrap code was made faster without changing its random draws. In the TJDR masks the haemorrhage label is 2. The labels are not documented, so they were identified from size and brightness: 1 and 4 are brighter than the retina around them (hard and soft exudates), and 2 and 3 are darker (haemorrhages, and the much smaller microaneurysms).

**29 December 2026, after both parts.** Two checks were added once the results were known (`external_sensitivity.py`). In 22 DDR test photographs the background is grey and not black, so the retinal field was located too generously. They were kept in the main analysis, because the protocol excludes nothing for this reason, and left out in the check. Two pairs of TJDR test photographs show the same eye, although no two files are identical; the check treats each pair as one unit. All endpoints stayed confirmed.

## Extension 1: more training runs of the stronger detectors

Written on 29 December 2026, before any of these detectors was trained. Part B trained each architecture once. The results of those two runs are known, so this extension can show how much the result varies between training runs, but it is not a new external test.

- **Runs.** U-Net and feature pyramid network, seeds 17 and 29. The recipe of part B is unchanged: whole photographs at 1024 pixels, 4000 steps, the same optimiser, augmentation and weight averaging. Each run starts from the part A detector of the same architecture and seed. The seed 11 U-Net started from the patch U-Net instead, which has no counterpart for the other seeds.
- **Score cuts.** For 1 and 4 false positives per image on the DDR validation photographs, for each detector.
- **Test.** The DDR and TJDR test splits, once for each detector, with the views, sampling and matching of part A. No run is dropped or repeated because of its result.
- **Main outcome.** As in part B, now averaged over all six stronger detectors, with the same bootstrap and an adjustment for six endpoints in each dataset. The mean of the four new detectors alone and every single detector are also reported.

- **Fixed detectors.** Written on 29 December 2026 after training and before any of these detectors was run on a test split.

| Detector | Seed | SHA-256 of the weights, start | Pixel average precision, DDR validation | Score cut, limit 1 | Score cut, limit 4 |
|---|---|---|---|---|---|
| U-Net | 17 | `362314148f934497` | 0.637 | 86.50 | 0.51 |
| U-Net | 29 | `00057bed4c4808f7` | 0.629 | 80.99 | 1.01 |
| Feature pyramid network | 17 | `0ae9ce5f368e6248` | 0.688 | 107.42 | 0.50 |
| Feature pyramid network | 29 | `667eb2f30c9a6648` | 0.696 | 89.10 | 0.50 |

## Extension 2: real loss of detail

Written on 29 December 2026. The disks in all earlier tests were degraded by computer. This extension asks whether the same dependence is seen when the camera made one photograph worse than another, and how strong the synthetic degradations are next to real failures.

What was known when this was written: the photographs and masks had been examined and the pairs below had been registered, linked and measured. **No detector had been run for this question.** The TJDR test photographs had been used in parts A and B, but no result had been related to local detail.

### A. Repeat photographs with real haemorrhages (main)

- **Data.** All 561 TJDR photographs, training and test part. TJDR was never used to train or choose a detector here. Photographs of the same eye were found by matching image features: 144 candidate pairs, of which 123 could be registered with a second-order map (at least 25 matched points; median error 1.8 pixels). A haemorrhage enters if annotators marked it in both photographs, at most 15 pixels or one radius apart and with areas within a factor of four. This gives 238 linked haemorrhages in 59 pairs from 24 eyes, 78 of them in one pair. DDR was searched in the same way and has only about eight repeat pairs, so it is not used.
- **Local detail.** Root mean square of a band of 1 to 2.5 pixels in the green channel, divided by the mean brightness, in a disk of 48 pixels on the haemorrhage. Marked lesions are left out. For a linked haemorrhage, the photograph with more local detail is called the sharper one. The gap is the difference of the natural logarithms.
- **Detectors.** The six stronger detectors (part B and extension 1) form the main group and the six of part A the second. Weights and main score cuts stay as they are.
- **Main outcome.** Among linked haemorrhages with a gap of at least 0.1: percentage found in the sharper photograph minus percentage found in the other one, at an IoU of at least 0.25, averaged over the six stronger detectors. Eyes are resampled 100,000 times. The effect counts as confirmed if the 95% interval lies above zero and at least 10 eyes contribute.
- **Secondary.** Any overlap; the six first detectors; each detector; thirds of the gap; every eye with the same weight; without the largest pair; and a linear model of the difference on the local gap and on the median gap over the whole photograph, to separate the place from the photograph.

### B. All marked haemorrhages in TJDR (secondary)

Within each photograph, a linear model relates whether a haemorrhage was found to the local detail on it, the local detail at a point 96 to 192 pixels away, and the logarithm of its area, with one intercept for each photograph. If place matters, the first coefficient exceeds the second. The six stronger detectors are averaged, and eyes are resampled. This is observational: real detail varies with the tissue.

### C. Strength of the synthetic degradations (descriptive)

The Real Fundus set (Deng et al. 2022, https://arxiv.org/abs/2201.00466) has 120 pairs of a good and a failed photograph of the same eye, with out-of-focus blur as the main fault. Its eyes have few visible haemorrhages, so it is used only to measure degradation. On a grid of points, `real_blur_scale.py` finds the added Gaussian blur and the loss of contrast that turn the good photograph into the failed one. The method was checked on four pairs and on synthetic examples before the full run. The table gives the share of places and of photographs that reach the moderate and severe levels of the study.

All results are reported whatever their direction. With few eyes, a wide interval is likely, and it will be reported as inconclusive if it includes zero.

## Extension 3: degradation of measured strength

Written on 29 December 2026, after part C of extension 2 and before any detector was run on these views. In the failed photographs of the Real Fundus set the added blur had a median standard deviation of 3 pixels (5th to 95th percentile 0 to 8) and the remaining contrast a median of 0.66 (0.32 to 1). The moderate blur of the study is therefore milder than most real failures. The severe blur is reached in 17% of places and the severe loss of contrast in only 1%.

- **Views.** For each haemorrhage, one measured pair of blur and contrast is drawn at random from the 18,931 places. Both changes are applied together in the 48-pixel disk, on the haemorrhage and at the nearby and tissue-matched locations. Selection of haemorrhages, matching and main score cut are those of part A.
- **Detectors and data.** The six stronger detectors on the DDR and TJDR test splits.
- **Main outcome.** Target minus tissue-matched control at an IoU of at least 0.25, averaged over the six detectors, for each dataset. Photographs are resampled 100,000 times. The effect counts as confirmed in a dataset if the 97.5% interval lies below zero (two datasets).

The strength of the change is measured, but its form stays simple: a Gaussian blur and a uniform loss of contrast inside a disk.

**Amendment to extension 2, part A, 29 December 2026, before any detector was run for it.** The analysis code was tried on simulated detections. With about 21 eyes, the bootstrap interval lay above zero in 5% of simulations without an effect, against the intended 2.5%. The effect therefore counts as confirmed only if an exchange test also gives p below 0.05. The test swaps the two photographs of whole eyes at random 100,000 times.

**29 December 2026, after the run of extension 2, part A.** The effect was not confirmed. The run for the U-Net with seed 11 of part A stopped at first because of a wrong file path and was repeated with the right weights; its clean detections agree with part A in all 114 comparisons on the TJDR test photographs. One descriptive check was added once the result was known (`repeat_gap_scale.py`): it compares the difference in local detail between the two photographs with the fall that the blur of the study causes at the same places.
