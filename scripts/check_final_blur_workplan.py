#!/usr/bin/env python3
"""Summarise the evidence-gated local-blur paper workplan."""
import argparse
import json
from pathlib import Path


def read_json(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    root = a.root.resolve()
    plan = root / "runs/final-blur-workplan"
    base = root / "runs/blur-replication-audit-v2"
    ext = root / "runs/blur-extension-audit-v2"
    val = root / "runs/blur-validation-final-v2"
    clinical = root / "runs/clinical-impact-v1"
    stat = root / "runs/blur-statistical-reconciliation-v1"
    bs, es = read_json(base / "status.json"), read_json(ext / "status.json")
    vs, cs = read_json(val / "status.json"), read_json(clinical / "status.json")
    audit = read_json(stat / "audit.json")

    def marker(name):
        f = plan / (name + ".status")
        return f.read_text().strip() if f.exists() else "not_started"

    stages = []
    idrid_ok = es.get("idrid") == "complete" and (ext / "summary.zip").is_file()
    stages.append({
        "stage": "1. Corrected IDRiD analysis",
        "status": "COMPLETE" if idrid_ok else ("FAILED" if "failed" in marker("stage1_stage3_extension") else "PENDING"),
        "detail": f"radius={es.get('radius','unknown')}; idrid={es.get('idrid','unknown')}",
        "outputs": [str(ext / "radius/paired_contrasts.csv"),
                    str(ext / "idrid/seed-*/placement.csv"), str(ext / "summary.zip")],
    })

    replay_ok = vs.get("replay_verified") is True
    if replay_ok and vs.get("status") in ("complete", "partial_missing_variants"):
        s2 = "COMPLETE" if vs.get("status") == "complete" else "PARTIAL_OPTIONAL_VARIANTS_MISSING"
    else:
        m = marker("stage2_primary_detector")
        s2 = "BLOCKED" if m.startswith("blocked") else ("FAILED" if m.startswith("failed") else "PENDING")
    stages.append({
        "stage": "2. Primary ResNet-18 recovery/replay",
        "status": s2,
        "detail": f"validation status={vs.get('status','not_written')}; replay_verified={replay_ok}",
        "outputs": [str(val / "settings.json"), str(val / "clean_replay.csv"),
                    str(val / "sensitivity.csv")],
    })

    fg = es.get("fgadr", "unknown")
    s3 = "COMPLETE" if fg == "complete" else ("BLOCKED_DATA" if fg == "pending_data" else
                                               ("FAILED" if fg == "failed" else "PENDING"))
    stages.append({
        "stage": "3. External FGADR validation",
        "status": s3,
        "detail": f"extension FGADR status={fg}",
        "outputs": [str(ext / "fgadr/seed-*/clean.csv"),
                    str(ext / "fgadr/seed-*/placement.csv")],
    })

    s4 = "COMPLETE" if cs.get("complete") is True or cs.get("status") == "complete" else "BLOCKED_INPUTS_OR_NOT_RUN"
    stages.append({
        "stage": "4. Clinical grading/referral impact",
        "status": s4,
        "detail": f"clinical status={cs.get('status','not_written')}; requires a frozen grader, independent labelled cohort and a validated evaluator",
        "outputs": [str(clinical / "status.json")],
    })

    release = read_json(plan / "final_manuscript_release.json")
    s5 = "READY_FOR_FINAL_QA" if release.get("ready") is True else "WAITING_FOR_VERIFIED_RESULTS"
    stages.append({
        "stage": "5. Final manuscript/submission",
        "status": s5,
        "detail": "Reconcile claims to verified tables, complete declarations/reproducibility, and format for the target venue.",
        "outputs": [str(plan / "final_manuscript_release.json")],
    })

    if audit.get("status") == "complete":
        s6 = "COMPLETE"
    else:
        m = marker("stage6_statistical_reconciliation")
        s6 = "FAILED" if m.startswith("failed") else ("BLOCKED" if m.startswith("blocked") else "PENDING")
    stages.append({
        "stage": "6. Statistical reconciliation",
        "status": s6,
        "detail": (f"primary rows={audit.get('primary_rows','unknown')}; "
                   f"pairwise estimable={audit.get('pairwise_estimable_rows','unknown')}; "
                   f"pairwise no-common={audit.get('pairwise_no_common_cohort_rows','unknown')}"),
        "outputs": [str(stat / "primary_effects_adjusted.csv"),
                    str(stat / "rule_pairwise_adjusted.csv"),
                    str(stat / "test_operating_points.csv"), str(stat / "audit.json")],
    })

    result = {
        "base_replication_completed": bs.get("completed") is True,
        "runner_status": (plan / "runner.status").read_text().strip()
                         if (plan / "runner.status").exists() else "not_started",
        "stages": stages,
    }
    plan.mkdir(parents=True, exist_ok=True)
    (plan / "status.json").write_text(json.dumps(result, indent=2))
    for x in stages:
        print(f'{x["status"]:34} {x["stage"]}')
        print("  " + x["detail"])
        for f in x["outputs"]:
            print("  -> " + f)
    print("\nMachine-readable status:", plan / "status.json")


if __name__ == "__main__":
    main()
