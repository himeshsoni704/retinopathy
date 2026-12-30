# Methods in brief

All settings are in `configs/study_protocol.json`.

1. **Canvas.** Crop the retinal field (maximum channel above 12), pad to a square, resize to 1536 pixels.
2. **Haemorrhage.** One 4-connected component of the resized mask.
3. **Detector.** ResNet-34 U-Net on 256-pixel patches; focal and Dice loss; AdamW. The epoch is chosen on 10 photographs by mean sensitivity at 1, 2, 4 and 8 false positives per image.
4. **Threshold.** Chosen on the same 10 photographs: most haemorrhages found with at most 1 false positive per image. Thresholds that mark more than 5% of a photograph, or give a region above 10%, are excluded.
5. **Match.** One to one, in order of overlap. The main rule accepts any overlap.
6. **Eligible haemorrhage.** Detected in the clean photograph, with a valid nearby location.
7. **Views.** A 48-pixel disk with a soft edge is degraded on the haemorrhage, or at the closest valid point 96 to 192 pixels away that is clear of the field edge and of annotated haemorrhages and microaneurysms.
8. **Outcome.** Percentage still detected in the target view minus percentage still detected in the nearby view.
9. **Uncertainty.** 10,000 resamples of whole photographs; Bonferroni adjustment for 27 main endpoints and, separately, 450 matching-rule comparisons; leave-one-out and jackknife checks.

10. **Small-cluster checks.** 1,000,000 resamples, a studentized bootstrap, a jackknife and an exchange test that swaps target and nearby for whole photographs.
11. **Detectors trained for 16 epochs (exploratory).** Final weights; regions at a pixel threshold of 0.5 ranked by summed probability; any overlap and IoU of 0.25; nearby and tissue-matched controls.
12. **External test (prespecified).** DDR and TJDR test splits; main outcome against one tissue-matched location at an IoU of 0.25, averaged over the detectors; 100,000 resamples of photographs; six endpoints per dataset. See `EXTERNAL_TEST_PROTOCOL.md`.
13. **Stronger detectors.** Two architectures with three seeds each, trained on IDRiD and DDR photographs. Seeds 17 and 29 were planned after the results of seed 11.
14. **Real loss of detail.** Strength of blur and contrast loss in 116 real failed photographs; the external test repeated at that strength; 238 haemorrhages marked in two photographs of the same eye (main outcome at a gap in local detail of at least 0.1, resampled by eye, with an exchange test).

The outcome is conditional on clean detection. It is not a sensitivity.
