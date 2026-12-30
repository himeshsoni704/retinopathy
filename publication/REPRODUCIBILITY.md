# Reproducibility

## 1. Statistics and figures (no data needed)

```bash
python publication/scripts/reproduce.py all
```

The intervals are recomputed with the bootstrap seeds of the original analysis. The same command repeats the small-cluster checks of `robust_intervals.csv` with a million resamples. Everything it writes goes to `publication/output/`, and no published table is changed. All 27 main rows and all 429 estimable matching-rule rows agree with the stored tables to rounding error. NumPy's `default_rng` keeps its stream between versions in practice, but this is not guaranteed. A future change would alter interval limits slightly and leave the estimates unchanged.

## 2. Detector evaluation (needs data and a checkpoint)

1. Obtain IDRiD as described in `DATA_AVAILABILITY.md`.
2. Check the copy: `python publication/scripts/reproduce.py data --data /path/to/idrid`
3. Obtain the checkpoints from the authors. The first eight characters of their SHA-256 values are in `configs/study_protocol.json`.
4. Run, for example for seed 11:

```bash
python publication/scripts/evaluate_detector.py --data /path/to/idrid --checkpoint seed-11.pt \
  --threshold 0.80 --out runs/publication-seed-11 --device cuda
```

Use a GPU or several `--workers`: on one CPU core, a photograph with 34 tested haemorrhages took about 11 minutes. The output folder holds per-photograph records. Keep it out of version control.

## 3. Training (needs data and a GPU)

The original runs used `python -m dr.blur_replication` followed by `python -m dr.blur_extension`, as in `scripts/run_blur_extension_audit_v2.sh`. That script also expects the archived ResNet-18 records, which are not public.

GPU training is not deterministic. New training will give different weights, thresholds and cohorts, so results will differ in size. The seeds fix sampling order and initialization of the decoder only.

## 4. Detectors trained for 16 epochs (needs data)

```bash
python publication/scripts/detectors.py --help
python publication/scripts/converged_analysis.py --help
python publication/scripts/converged_summary.py --help
```

`detectors.py` trains one architecture and seed, `converged_analysis.py` tests one checkpoint, and `converged_summary.py` joins the runs into the `converged_*.csv` tables. The feature pyramid network also needs the `timm` package and its ResNeXt-50 ImageNet weights. The reported runs used four CPU cores with 16-bit brain floating point; about 25 minutes of training for each detector. These checkpoints are not distributed here.

For the refined masks, extract `Train.tar` and `Test.tar` from https://doi.org/10.5281/zenodo.18676805, run `refined_masks.py`, copy the `cuts.json` of the original run into a new output folder, run `converged_analysis.py --refined`, and join the runs with `refined_summary.py`.

For the external test, download DDR (https://github.com/nkicsl/DDR-dataset) and TJDR (https://github.com/NekoPii/TJDR), build the canvases with `external_data.py`, set the secondary cuts with `external_test.py --set ddr_valid`, run `--set ddr_test` and `--set tjdr_test`, and join the runs with `external_summary.py`. `stronger_detectors.py` trains the detectors of part B, which are tested with `--patch 1536`. On four CPU cores, part A took about three hours. Training a stronger detector took about 80 minutes.

For the real loss of detail, download the Real Fundus pairs (https://github.com/dengzhuo-AI/Real-Fundus) and run `real_blur_scale.py`; its `--points` file is the input of `external_test.py --measured`. Build canvases of all TJDR photographs, then run `repeat_photographs.py pairs`, `measure` and, for each detector, `detect`. `real_detail_summary.py` and `repeat_gap_scale.py` write the tables.

Every script that tests or trains a detector records its settings and the checkpoint hash in `run.settings` in its output folder. An interrupted run continues when it is started again with the same settings. With other settings the script stops and asks for a new folder.

## Environment

| | Reported runs | Analysis checked with |
|---|---|---|
| Python | 3.12.3 | see `environment/tested.json` |
| PyTorch, torchvision | 2.14.1, 0.29.2 | |
| NumPy, SciPy, pandas | 2.5.3, 1.18.1, 3.0.5 | |
| scikit-learn, Pillow | 1.9.1, 12.3.0 | |
| OpenCV | Not used, except to train the detectors of part B | 5.1.0 |
| System | Linux, NVIDIA RTX 4500 Ada | Linux, 4 CPU cores |

## Known limits

- The stored protocol of the reported run names the code of an earlier commit (`eddc1f3`). The results carry the hash of `513cefe`.
- The checkpoint of the older ResNet-18 detector is lost. Its results rest on stored records.
- The figure with example photographs is not included here.
