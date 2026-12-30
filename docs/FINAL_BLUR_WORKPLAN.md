# Final local-degradation paper workplan

The evidence-gated runner executes the reproducible stages in sequence and never
fabricates missing model weights, patient identifiers, licensed data or clinical
outcomes. It does not retrain the completed three-seed U-Net replication.

## Stage 1 — Corrected IDRiD analysis

Use the completed corrected replication. Run paired radius contrasts, defocus,
motion and local-contrast degradation, five matching rules (overlap, centroid,
IoU-10%, IoU-25%, and 25% coverage), shared eligibility diagnostics, foreground
diagnostics and achieved test FP/image. Do not describe development FPPI budgets as
achieved test FPPI.

## Stage 2 — Recover and verify the original ResNet-18 detector

Verify the exact checkpoint in winners.json against its SHA-256, architecture,
configuration and threshold, then replay archived clean counts and paired outcomes.
The expected checkpoint currently recorded in metadata is
red-r18-late.pt (SHA-256
6ac68d1bb6328d964c526180454a40c190239ebabaa155867791c796d94eb9a5).
If it cannot be recovered, exclude historical ResNet-18 numbers from primary
evidence. Do not substitute another checkpoint or describe a new training run as
a replay.

## Stage 3 — External validation on FGADR

The official FGADR Seg-set contains 1,842 fundus images with pixel-level lesion
annotations. Obtain it through the official research-use agreement and comply with
the non-commercial and no-redistribution terms:
https://github.com/csyizhou/FGADR/blob/gh-pages/index.md

Supply the authorized Seg-set or a reviewed manifest with image,path,haemorrhage,ma
and optional patient. Check triplet registration, annotation polarity, IDRiD overlap
and lesion-definition compatibility. If patient IDs are unavailable, source images
are the cluster proxy and must be described as such. FGADR-143-9 is a separate
143-image annotated subset and is not equivalent to the official Seg-set.

## Stage 4 — Clinical grading/referral impact (optional)

This stage is required only if the paper makes clinical grading, referral, patient
outcome or clinical-harm claims. It requires a frozen whole-image grader with
architecture/preprocessing metadata, an independent labelled natural-image cohort
with patient IDs and referral labels, predeclared thresholds/perturbation design,
and a validated paired evaluator. Report denominators and patient-clustered
uncertainty. Lesion retention alone does not establish clinical impact. The
separate attention/reliability study is not a drop-in replacement for this endpoint.

A detector-robustness paper may omit Stage 4, but must explicitly avoid clinical
grading and referral claims.

## Stage 5 — Final manuscript

Reconcile every table, figure and claim to verified outputs; include the split,
checkpoint and code hashes, thresholds, patient/image grouping, uncertainty method,
ethics/data-use statement, funding, conflicts, author contributions and target
venue format. The manuscript remains a working draft until the statistical
reconciliation is complete and the missing-input stages are resolved or explicitly
excluded from the paper's scope.

## Stage 6 — Statistical reconciliation

Run scripts/audit_blur_reconciliation.py after Stage 1. It uses the preserved private
lesion-level CSVs and performs no training. Outputs include:

- primary_effects_adjusted.csv: overlap/budget-1 paired effects for defocus, motion
  and contrast at levels 2 and 5 plus their paired severity contrast.
- rule_pairwise_adjusted.csv: pairwise matching-rule comparisons on identical
  lesion cohorts across both levels. All-five-rule comparisons are limited to
  defocus because the existing extension runs all five rules only for defocus.
- cohort_diagnostics.csv and test_operating_points.csv: cohort sizes and achieved
  test FPPI.
- audit.json: provenance, multiplicity family sizes and inference guardrails.

The bootstrap resamples source images/eyes within each seed. The three seeds are
model replications, not independent patient cohorts. Do not call an empty or
one-cluster matching-rule comparison evidence of robustness. The intervals quantify
image/eye sampling uncertainty conditional on each fitted model; they do not fully
capture training randomness.

## Execution

    bash scripts/run_final_blur_workplan.sh
    bash scripts/check_final_blur_workplan.sh

The runner checks for an active extension/validation process, runs regression tests,
reuses the completed base U-Net training, reruns cached IDRiD/radius aggregation,
runs Stage 6 if the IDRiD outputs are complete, attempts the ResNet-18 replay only
when its original checkpoint is present, and leaves Stage 3 or Stage 4 gated when
their inputs are unavailable. Stage 5 is not automatically marked submission-ready.
