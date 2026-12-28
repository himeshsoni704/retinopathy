# Publication code release audit

| Item | Value |
|:---|:---|
| Repository | https://github.com/himeshsoni704/retinopathy |
| Branch | `publication/reproducibility-release-v2` |
| Base commit | `ca075f456b572086a64c36a661ce18edcfc4cbf5` (the branch head before this work, unchanged since) |
| Last commit that changed code, tests, tables or figures | `9168630241cbb5823ead35fa0f35ea1a71bbc65c` |
| Pull request | https://github.com/himeshsoni704/retinopathy/pull/2 |
| Files outside `publication/` changed by this work, apart from three `research50/` files merged from `main` | 0 |

The branch already existed at the base commit. No history was rewritten, nothing was force-pushed, and `main` and the other branches were left alone.

## Commits

| Commit | Change |
|:---|:---|
| `01a424b` | Add de-identified result tables and study configuration |
| `7bf9e0e` | Add statistics, figure and evaluation scripts with an entry point |
| `a88437d` | Add regression tests for reported results |
| `0a58b87` | Add publication figures |
| `78996ca` | Add publication documentation |
| `9168630` | Add exploratory longer-trained detector results |
| `bec8beb` | Add publication code release audit |
| `6a0a1c5` | Merge main into the release branch, keeping the research training code |

## Files added

105 files, all in `publication/`:

- `scripts/`: 10 scripts. `reproduce.py` is the entry point.
- `tests/`: 1 test file.
- `results/`: 30 files, including SHA-256 values in `MANIFEST.json`.
- `figures/`: 51 files (PNG, SVG and PDF of each figure).
- `configs/` and `environment/`: study settings, package lists and tested versions.
- Documentation: README, reproducibility guide, methods, data, change log, citation file, licence note and manuscript note.

## Tests run

| Test | Result |
|:---|:---|
| Publication tests (`python -m unittest discover -s publication/tests`) | 12 of 12 passed |
| Existing blur tests, 7 files | 32 of 32 passed |
| Other existing tests, 17 files | Passed; one test skipped itself because of its own requirements |
| `reproduce.py all` | Passed |
| `reproduce.py data` on a local IDRiD copy | 81 photographs and 80 haemorrhage masks found |
| Inference with the reported checkpoints | **Not run.** The checkpoint files were not supplied |

Tests were run on a CPU with the versions in `environment/tested.json`, which differ from the training versions.

## Reproduction commands

```
python -m pip install -r publication/environment/requirements-analysis.txt
python publication/scripts/reproduce.py all
python -m unittest discover -s publication/tests -v
python publication/scripts/reproduce.py data --data /path/to/IDRiD
```

`publication/REPRODUCIBILITY.md` has the commands for detector training and evaluation.

## Data requirements

The statistics and figures need only the files in `results/`. Training and evaluation need the IDRiD segmentation subset from its source. Rebuilding the tables from lesion-level records needs the private archive held by the authors.

## Left out on purpose

- IDRiD images and masks. Their licence permits sharing with credit, but the repository does not need them.
- Figure 2, which contains cropped IDRiD images. The script that draws it is included.
- Per-lesion files such as `private_views.csv`. They hold image names and lesion locations.
- Model checkpoints, raw predictions, caches and private paths.
- Records from DeepDRiD and EyePACS.

A text search found no credentials. Notebooks name two token variables but hold no values.

## Known limits

- The release reproduces the analysis of stored results. It does not reproduce training or inference for the three reported detectors.
- Some interval limits depend on the bootstrap seed and generator version in the last digits.
- The original commit history contains an author email address, which was already public.

## Needs approval from the authors

1. A licence. `LICENSE_PENDING.md` explains the choices; no licence is in force until one is added.
2. Names, order and identifiers in `CITATION.cff`.
3. Whether to share the checkpoints and the per-lesion records.
4. The choice of `dr/training.py` and `README.md`. `main` was merged into this branch and the branch versions were kept provisionally. The pull request says what `main` would lose and how to reverse it.
5. Merging the pull request, then making a tagged release with a DOI.

