# Final local-degradation paper workplan

This document records the five evidence stages for the haemorrhage local-degradation paper.
The coordinator is evidence-gated and does not fabricate missing checkpoints, patient
identifiers, clinical outcomes or manuscript results.

## Stage 1 — Corrected IDRiD analysis

Use the completed corrected U-Net replication. Run paired radius contrasts, the three
synthetic degradation families (defocus, motion and local contrast), and five matching
rules (overlap, centroid, IoU-10%, IoU-25%, and 25% coverage). Report rule-specific
cohorts and shared_all_rules, the intersection across all five rules at the same
operating point. Report achieved test FP/image, foreground area, and giant components.
Do not describe development FPPI budgets as achieved test FPPI.

## Stage 2 — Recover and verify the primary detector

Use dr.blur_validation to verify the original ResNet-18 checkpoint from winners.json,
its SHA-256, architecture, configuration and threshold, then replay archived clean
counts and paired outcomes. If the checkpoint or metadata are missing, recover them
from the original run backup. Otherwise reproduce the detector from its original
training protocol and freeze it before test evaluation. Do not present old ResNet-18
numbers as fully reproduced until replay passes.

## Stage 3 — External validation on FGADR

Use frozen U-Net seeds and evaluation rules on an independently sourced FGADR
segmentation cohort. Supply the standard Seg-set layout (1842 aligned image/mask
triplets) or a reviewed CSV with image,path,haemorrhage,ma and an optional patient
field. Use patient IDs for bootstrap clusters where available; otherwise state that
source photographs are the cluster proxy. Check registration, annotations, IDRiD
overlap and lesion-definition compatibility. This is external detector validation,
not a clinical outcome analysis.

## Stage 4 — Clinical impact (only if making clinical claims)

This requires a frozen whole-image DR grader, architecture/preprocessing metadata,
and an independent labelled natural-image cohort with patient IDs. Apply a
predeclared local perturbation protocol to original and perturbed whole photographs,
then measure grade and referral changes among photographs correctly graded at
baseline. Report paired denominators and patient-clustered uncertainty. Lesion
retention alone does not establish clinical grading or referral harm. The coordinator
marks this stage blocked until these inputs and a validated evaluator exist.
This stage may be omitted for a detector-robustness paper, but then the manuscript
must explicitly avoid claims about patient grading, clinical decisions or referrals.

## Stage 5 — Final manuscript and submission

Update abstract, methods, results, limitations, figures and tables only from verified
CSV/JSON outputs. Keep IDRiD and FGADR denominators separate. Label synthetic
degradation as synthetic; do not call it naturally acquired blur. Separate model-seed
replication from independent-dataset validation. Include data/code version, source
commit, model hashes, thresholds, split manifests, patient grouping, uncertainty
method, ethics/data-use statement, funding, conflicts, author contributions and
target-journal formatting. The coordinator never marks the final paper ready by itself.

## Execution model

Run bash scripts/run_final_blur_workplan.sh. GPU-intensive stages are queued
sequentially to avoid memory contention. Stage 1 and Stage 3 run in the same extension
process because they use the same frozen checkpoints; FGADR runs after IDRiD. Stage 2
is a separate checkpoint/replay job. Stage 4 is reported as blocked until its independent clinical inputs and evaluator
are supplied; it is optional only when clinical claims are excluded. Stage 5 waits
for verified core results and an explicit decision about whether external validation
is included or clearly listed as a limitation. Use bash scripts/check_final_blur_workplan.sh to print all statuses and save
a machine-readable status JSON.
