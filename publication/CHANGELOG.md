# Changelog

## Code review, 30 December 2026

No result changed. Tables rebuilt with the corrected scripts are identical to the published ones.

- A script could continue in an output folder that held results of another checkpoint, threshold or seed, and mix the two. It now stops (`safe_runs.py`). Result files are written in one step, so an interrupted run leaves no broken file.
- `reproduce.py tables` and `robust_inference.py` wrote inside `results/`; the second replaced a published table. Both now write to `output/`. `reproduce.py all` also repeats the small-cluster checks and compares them.
- Missing folders, masks, score cuts and options now give a clear message. Summary scripts create their output folder.
- Outside this folder: `research50/run.py` again grades on all labelled photographs and continues interrupted training stages, as it did on `main`. Saved epochs are refused if the settings or the manifest changed. The front page of `main` is kept, and the longer guide moved to `docs/DEFERRAL_GUIDE.md`.

## More training runs and real loss of detail, 29 December 2026

- Trained four more stronger detectors (seeds 17 and 29 for both architectures) with a plan published before training. `stronger_*.csv` now covers all six; `more_*.csv` covers the four new ones alone.
- Measured blur and contrast loss in 116 real failed photographs (`real_blur_scale*.csv`) and repeated the external test at that strength (`measured_*.csv`).
- Tested all detectors on haemorrhages photographed twice in TJDR (`real_detail_*.csv`). The planned effect was not confirmed. One descriptive check was added afterwards (`real_detail_gap.csv`).
- Added Figure 8 and redrew Figure 1. Moved the severity, matching-rule and margin figures to the supplement as S14, S15 and S16. Figures 8, 9 and 10 became 5, 6 and 7.
- Corrected the statement on TJDR: its repository has an Apache 2.0 licence, which does not say whether it covers the photographs.

## External test, 29 December 2026

- Published `EXTERNAL_TEST_PROTOCOL.md` and the test code before DDR and TJDR were opened, then ran the six 16-epoch detectors once, unchanged.
- Trained two stronger detectors on IDRiD and DDR photographs and tested them in the same way.
- Added two checks after the results: 22 DDR photographs with a grey background left out, and TJDR photographs of the same eye treated as one unit. No conclusion changed.
- Added `external_*.csv`, `stronger_*.csv` and Figure 7. The IDRiD tables are unchanged.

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
