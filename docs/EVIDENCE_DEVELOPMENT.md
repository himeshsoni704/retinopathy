# Development evidence and learning checks

This run tests two bottlenecks without inspecting external test images. It makes no novelty or performance claim.

## Paired loss versus grader errors
`dr.evidence_linkage_audit` reads the existing attention **development** `cache/pairs/paired_views.csv`. It rejects duplicates, unmatched pairs and inconsistent clean metadata. It reports target-minus-control differences in detector retention, true-grade probability, referral probability, predicted grade, confidence and newly introduced errors. Error denominators include only verified-grade pairs correctly classified when clean. Cluster bootstrap uses 2,000 patient resamples; effect estimates weight pairs. Zero-event intervals do not establish safety.

The existing group-held-out logistic analysis compares quality/global degradation/blur descriptors with and without measured retention. `development_linkage.joblib` freezes annotation-assisted models for future confirmation. This is association among clean-detected lesions, **not a mask-free detector or an annotation-based performance ceiling**. The cache's previously inspected selection eyes are not independent evidence. No new blur inference or external scoring is launched.

## Learning gate and loss comparison
`dr.biomarker_learning_gate` uses existing shared-study provenance and registered training/selection annotations. A minimal fixed subset contains positives for every channel (at most five native patches). Masks and RGB PNGs are saved. Geometry checks, nonzero finite gradients, finite losses, a declared 0.90 per-channel fixed-patch Dice gate, and one-tile/direct inference agreement are mandatory. The same small subset is used for current balanced focal+Dice and balanced BCE+Dice. Gate training runs at most 2,000 full-subset steps, AdamW 0.001, no weight decay, FP32. A failed arm is reported and cannot proceed to full training. Passing memorisation is necessary here, not proof of generalisation.

Each passing arm starts a fresh shared architecture with seed/config from the source run; AdamW 0.0003, weight decay 0.001, maximum 30 epochs, patience 8. Sampling and preprocessing are held fixed. The existing development pixel-AP checkpoint criterion is retained so only the loss changes. This remains a limitation; whole-image development FROC is reported afterwards, using dense thresholds including values close to 1. Actual FP/image is always reported. Identical achieved FP rates are not assumed. Other graders and specialists are untouched.

Gate checkpoint: `gate-latest.pt`, every 50 steps. Full training: `latest.pt` each epoch and `best.pt`. Same output directory resumes unchanged inputs. Input hashes and all Python source hashes guard against stale resumption. Each loss arm saves `gate.csv`, `gate.json`, `history.csv`, `training.json`, `lesion_froc.csv`, `lesion_operating.csv`, `lesion_per_image.csv`. The parent `status.json` lists passed arms; exit is nonzero if either gate fails.

## Launch
From the repository root, `bash scripts/run_evidence_development.sh`. Optional environment settings: `PYTHON`, `SOURCE_RUN`, `RUN_DIR`, `PAIR_CACHE`, `OVERFIT_STEPS`, `EPOCHS`. Defaults match the recorded workstation locations. The launcher has a process lock and does not install packages or replace data.

## Remaining work
- Inspect fixed patch/mask PNGs for semantic alignment: equal geometry alone cannot prove registration.
- Multi-tile/whole-image consistency remains to be measured; the automated check covers a single tile only.
- Do not tune on official IDRiD test results. Lock choices on development results before any further confirmation.
- Fresh grade-and-mask confirmation data, a practical predicted-location comparison, mask-free visibility validation and independent natural-photo deferral evaluation remain pending.
- Timings depend on the workstation. No GPU runtime guarantee or improvement is implied.
