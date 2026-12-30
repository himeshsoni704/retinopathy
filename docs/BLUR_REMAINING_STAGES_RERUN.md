# Re-run plan for the remaining blur-paper stages

This document distinguishes rerunnable analyses from stages that require missing,
licensed or independently labelled inputs. Nothing here retrains the three U-Net
replications.

## A. ResNet-18 checkpoint recovery and replay

The exact archived haemorrhage checkpoint is required. The metadata currently records:

- File: red-r18-late.pt
- SHA-256: 6ac68d1bb6328d964c526180454a40c190239ebabaa155867791c796d94eb9a5

The repository branches, GitHub releases and Actions artifacts were checked; no model
binary was found there. Search all likely local mounts and archive backups. Do not use
a different ResNet-18 weight file.

From the workstation repository root:

    cd ~/Downloads/retinopathy
    STUDY="$PWD/runs/deepdrid-visibility-full-s11-20261128-213921/study"
    EXPECTED=6ac68d1bb6328d964c526180454a40c190239ebabaa155867791c796d94eb9a5

    find "$HOME" /mnt /media /data /workspace /srv /tmp \
      -type f \( -iname 'red-r18-late.pt' -o -iname '*red*r18*.pt' \
      -o -iname '*red*r18*.pth' -o -iname '*red*r18*.ckpt' \) \
      -print 2>/dev/null

For any candidate, verify before copying:

    sha256sum /path/to/candidate

Only an exact match may be restored to:

    "$STUDY/red-r18-late.pt"

If it is recovered, replay with a fresh output directory:

    PYTHON="$HOME/Downloads/.venv/bin/python"
    "$PYTHON" -u -m dr.blur_validation \
      --root "$PWD" \
      --run "$PWD/runs/deferral-retry-20261129-182905" \
      --out "$PWD/runs/blur-validation-recovered-resnet-v1" \
      --study "$STUDY" \
      --variants "$PWD/runs/deepdrid-visibility-full-s11-20261128-213921/red-ablation-20261129-135030" \
      --device cuda

A successful replay must write status.json with replay_verified=true. If the exact
checkpoint is not recovered, close this stage as unrecoverable and exclude historical
ResNet-18 findings from primary evidence. Do not retrain a substitute and call it a
replay; a separately trained ResNet-18 would be a new experiment.

## B. FGADR external validation

The official FGADR Seg-set contains 1,842 fundus images with pixel-level lesion masks,
including haemorrhages. Access is by signed IIAI Research Use Agreement and email
registration; the data are restricted to non-commercial research and must not be
redistributed. Follow the official instructions at:
https://github.com/csyizhou/FGADR/blob/gh-pages/index.md

Once the authorized release is downloaded and extracted, locate the Seg-set directory:

    find "$HOME" /mnt /media /data -type d -iname 'Seg-set' -print 2>/dev/null

Then execute:

    cd ~/Downloads/retinopathy
    PYTHON="$HOME/Downloads/.venv/bin/python"
    FGADR_DIR="/absolute/path/to/authorized/Seg-set"
    test -d "$FGADR_DIR" || { echo "Invalid FGADR directory"; exit 1; }

    "$PYTHON" -u -m dr.blur_extension \
      --root "$PWD" \
      --base "$PWD/runs/blur-replication-audit-v2" \
      --out "$PWD/runs/blur-extension-audit-v2" \
      --device cuda \
      --fgadr "$FGADR_DIR" \
      2>&1 | tee runs/final-blur-workplan/fgadr-rerun.log

The existing per-eye caches should be reused for completed IDRiD/radius work. The
FGADR stage is complete only when extension status.json reports fgadr=complete.
Review all 1,842 image/mask triplets for registration, lesion mask polarity, duplicated
images, image overlap with IDRiD and haemorrhage definition compatibility. If patient
identifiers are unavailable, source-image clustering is the unit and must be stated.

The public FGADR-143-9 repository is a separate 143-image subset with additional
annotations. It is not the official 1,842-image Seg-set and must not be presented as
equivalent external validation. Any use would require a protocol amendment and
separate annotation/registration audit.

## C. Clinical grading/referral impact

This is optional only if the paper makes no claims about clinical grading, referral,
patient outcomes or clinical harm. Lesion-retention loss by itself is not a clinical
endpoint.

Before running a clinical impact study, establish all of the following:

1. Frozen whole-image grading model, exact checkpoint hash, architecture and
   preprocessing/inference metadata.
2. Independent labelled natural-image cohort with patient IDs, grades and referral
   labels; confirm no overlap with training, calibration, IDRiD test or FGADR.
3. A predeclared perturbation protocol, grading/referral cutoffs and inclusion
   rule (for example, baseline-correctly graded images).
4. A tested evaluator that compares clean and perturbed whole-image predictions and
   reports paired grade changes, referral changes, denominators and patient-clustered
   intervals.

The repository contains a separate attention/reliability study, but it is not a
drop-in replacement for this predeclared clinical endpoint. Do not launch it with
unverified or guessed paths. Until the four inputs and evaluator are verified, mark
this stage not run. For a detector-robustness manuscript, omit this stage and explicitly
exclude clinical-impact claims.

## D. Statistical reconciliation from existing IDRiD outputs

This is the stage that can be rerun now without training or external data. Pull the
branch, run tests and execute:

    git pull --ff-only origin research/blur-extension-audit-v2
    PYTHON="$HOME/Downloads/.venv/bin/python"
    "$PYTHON" -m py_compile scripts/audit_blur_reconciliation.py
    "$PYTHON" -m unittest discover -s tests -p 'test_blur_reconciliation.py' -v
    "$PYTHON" scripts/audit_blur_reconciliation.py \
      --root "$PWD" \
      --extension runs/blur-extension-audit-v2 \
      --out runs/blur-statistical-reconciliation-v1 \
      --draws 10000

Outputs:

- primary_effects_adjusted.csv: overlap/budget-1 paired effects for defocus, motion
  and contrast at levels 2, 5 and the paired severity contrast (5−2), with
  source-image bootstrap intervals and Bonferroni family intervals.
- rule_pairwise_adjusted.csv: pairwise comparisons between all five matching rules,
  on each pair's identical lesion intersection across both blur levels. Matching-rule
  comparisons are limited to defocus because the existing extension only evaluated
  all five rules for defocus. Each budget has its own comparison family.
- cohort_diagnostics.csv: eligibility and cluster counts from the existing output.
- test_operating_points.csv: achieved test FPPI and sensitivity for each seed, rule
  and development-selected budget.
- audit.json: input hashes, row counts, status and claim guardrails.

A pairwise row with no common cohort or only one source-image cluster is not evidence
of robustness. The three model seeds remain separate model replications, not independent
patient cohorts. The intervals quantify image/eye cluster uncertainty conditional on
the fitted seed-specific models; they do not capture training randomness.

## E. Manuscript release

A working manuscript can be written using the verified U-Net results while the
ResNet-18 and FGADR stages remain explicitly unavailable. It is not submission-ready
until all tables are regenerated from these CSVs, statistical claims are reconciled,
the code/data/checkpoint hashes and splits are frozen, limitations and declarations
are complete, and the target venue template is applied.

Recommended detector-robustness scope:
- Primary evidence: three-seed U-Net replication plus corrected IDRiD paired
  local-degradation analysis.
- Sensitivity: radius effects, degradation families and pairwise matching-rule
  comparisons where common cohorts are estimable.
- Do not claim external validation until FGADR has been run.
- Do not claim clinical grading/referral impact without Stage C.
- Do not present the historical ResNet-18 result as reproduced unless replay passes.
