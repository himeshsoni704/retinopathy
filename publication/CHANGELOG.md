# Changelog

## External test, 29 December 2026

- Published `EXTERNAL_TEST_PROTOCOL.md` and the test code before DDR and TJDR were opened, then ran the six 16-epoch detectors once, unchanged.
- Trained two stronger detectors on IDRiD and DDR photographs and tested them in the same way.
- Added two checks after the results: 22 DDR photographs with a grey background left out, and TJDR photographs of the same eye treated as one unit. No conclusion changed.
- Added `external_*.csv`, `stronger_*.csv` and Figure 10. The IDRiD tables are unchanged.

## Revision, 28 December 2026

- Added small-cluster checks of the 27 main intervals.
- Added a diagnosis of the low sensitivity: raising the pixel threshold discards most haemorrhages that ranking whole regions keeps.
- Added exploratory detectors trained for 16 epochs, in two architectures, with stricter matching, tissue-matched controls, lesion-level precision-recall and whole-image degradation.
- Added a comparison with the refined IDRiD masks. They differ mainly in the training images.
- Renumbered figures. Retention, radius, looser limits and the first longer-training check moved to the supplement (S8 to S11). The main results tables are unchanged.

## Release candidate, 27 December 2026

- Added this folder on top of commit `ca075f4`. No existing file in the repository was changed.
- Added de-identified tables, recomputation of all intervals, figures, tests and an entry point.
- Added a command to test any compatible checkpoint on a local IDRiD copy.
- Added results at looser false-positive limits, which earlier drafts had not reported.
- Added an exploratory detector trained for 16 epochs. No threshold met the planned limit of 1 false positive per image, so limits of 2 and 8 were used.

Before a version is tagged, the authors need to choose a licence, confirm the citation details and decide where checkpoints are stored.
