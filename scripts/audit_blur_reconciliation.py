#!/usr/bin/env python3
"""Reconcile IDRiD local-degradation results without retraining or editing raw runs.

Writes primary paired effects, pairwise matching-rule comparisons on identical
lesion cohorts, cohort diagnostics, achieved test FPPI, and provenance.
Images are bootstrap clusters; model seeds are reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RULES = ("overlap", "centroid", "iou10", "iou25", "coverage25")
SEEDS = (11, 17, 29)
PRIMARY_BUDGET = 1.0
PRIMARY_RULE = "overlap"
PRIMARY_FAMILY_SIZE = 27  # 3 seeds x 3 degradation families x 3 endpoints
PAIRWISE_FAMILY_SIZE = 450  # 3 seeds x 5 budgets x 10 rule pairs x 3 endpoints
REQUIRED = {
    "image", "group", "component", "family", "level", "budget", "rule",
    "target", "nearby", "target_fp", "nearby_fp",
}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_head(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def read_seed(extension: Path, seed: int):
    folder = extension / "idrid" / f"seed-{seed}"
    views_path = folder / "private_views.csv"
    clean_path = folder / "clean.csv"
    placement_path = folder / "placement.csv"
    missing = [str(p) for p in (views_path, clean_path, placement_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required local analysis files:\n" + "\n".join(missing))
    views = pd.read_csv(views_path)
    missing_cols = REQUIRED - set(views.columns)
    if missing_cols:
        raise ValueError(f"{views_path} is missing columns: {sorted(missing_cols)}")
    views["level"] = views["level"].astype(str)
    for col in ("rule", "family", "image", "group"):
        views[col] = views[col].astype(str)
    views["budget"] = pd.to_numeric(views["budget"], errors="raise").astype(float)
    for col in ("target", "nearby", "target_fp", "nearby_fp"):
        views[col] = pd.to_numeric(views[col], errors="raise")
        if not np.isfinite(views[col]).all():
            raise ValueError(f"Non-finite values in {views_path}:{col}")
    if not views["target"].isin([0, 1]).all() or not views["nearby"].isin([0, 1]).all():
        raise ValueError(f"Non-binary retention values in {views_path}")
    if (views[["target_fp", "nearby_fp"]] < 0).any().any():
        raise ValueError(f"Negative false-positive counts in {views_path}")
    key = ["image", "component", "family", "level", "budget", "rule"]
    if views.duplicated(key).any():
        dup = views.loc[views.duplicated(key, keep=False), key].head(5)
        raise ValueError(f"Duplicate lesion-level intervention keys in {views_path}:\n{dup}")
    return views, pd.read_csv(clean_path), pd.read_csv(placement_path), views_path


def cluster_interval(frame: pd.DataFrame, value_col: str, draws: int, seed: int,
                     family_size: int) -> dict:
    vals = pd.to_numeric(frame[value_col], errors="raise").to_numpy(float)
    groups = frame["group"].astype(str).to_numpy()
    if len(vals) == 0:
        return dict(n=0, groups=0, estimate=np.nan, ci_low=np.nan, ci_high=np.nan,
                    family_low=np.nan, family_high=np.nan, draws=0, status="no_eligible")
    labels, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=vals)
    counts = np.bincount(inverse)
    estimate = float(vals.mean())
    out = dict(n=int(len(vals)), groups=int(len(labels)), estimate=estimate,
               ci_low=np.nan, ci_high=np.nan, family_low=np.nan, family_high=np.nan,
               draws=0, status="ok")
    if len(labels) < 2:
        out["status"] = "one_group"
        return out
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(labels), size=(draws, len(labels)))
    boot = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    out.update(
        ci_low=float(np.quantile(boot, .025)),
        ci_high=float(np.quantile(boot, .975)),
        family_low=float(np.quantile(boot, .025 / family_size)),
        family_high=float(np.quantile(boot, 1 - .025 / family_size)),
        draws=int(draws),
        status="few_clusters" if len(labels) < 10 else "ok",
    )
    return out


def indexed_rule(views: pd.DataFrame, rule: str, family: str, budget: float, level: str):
    g = views[(views.rule == rule) & (views.family == family)
              & (views.budget == float(budget)) & (views.level == str(level))].copy()
    if g.empty:
        return g
    g = g[["image", "group", "component", "target", "nearby", "target_fp", "nearby_fp"]]
    return g.set_index(["image", "component"]).sort_index()


def paired_levels(views: pd.DataFrame, rule_a: str, rule_b: str | None,
                  family: str, budget: float):
    """Identical lesions retained by each rule at both levels 2 and 5."""
    a2 = indexed_rule(views, rule_a, family, budget, "2").add_suffix("_a2")
    a5 = indexed_rule(views, rule_a, family, budget, "5").add_suffix("_a5")
    if a2.empty or a5.empty:
        return pd.DataFrame()
    merged = a2.join(a5, how="inner")
    if rule_b is not None:
        b2 = indexed_rule(views, rule_b, family, budget, "2").add_suffix("_b2")
        b5 = indexed_rule(views, rule_b, family, budget, "5").add_suffix("_b5")
        if b2.empty or b5.empty:
            return pd.DataFrame()
        merged = merged.join(b2, how="inner").join(b5, how="inner")
    if merged.empty:
        return merged
    group_cols = [c for c in merged.columns if c.startswith("group_")]
    if not group_cols:
        raise ValueError("Group column lost during paired join")
    ref = merged[group_cols[0]].astype(str)
    for col in group_cols[1:]:
        if not ref.equals(merged[col].astype(str)):
            raise ValueError("Source-image cluster IDs disagree across matched rows")
    merged["group"] = ref
    merged["delta_a_2"] = 100 * (merged.target_a2 - merged.nearby_a2)
    merged["delta_a_5"] = 100 * (merged.target_a5 - merged.nearby_a5)
    merged["delta_a_5m2"] = merged.delta_a_5 - merged.delta_a_2
    if rule_b is not None:
        merged["delta_b_2"] = 100 * (merged.target_b2 - merged.nearby_b2)
        merged["delta_b_5"] = 100 * (merged.target_b5 - merged.nearby_b5)
        merged["delta_b_5m2"] = merged.delta_b_5 - merged.delta_b_2
        for endpoint in ("2", "5", "5m2"):
            merged[f"difference_{endpoint}"] = merged[f"delta_a_{endpoint}"] - merged[f"delta_b_{endpoint}"]
    return merged.reset_index()


def primary_rows(seed: int, views: pd.DataFrame, draws: int):
    rows = []
    families = sorted(set(views.loc[
        (views.rule == PRIMARY_RULE) & (views.budget == PRIMARY_BUDGET), "family"
    ]))
    for family_i, family in enumerate(families):
        paired = paired_levels(views, PRIMARY_RULE, None, family, PRIMARY_BUDGET)
        for j, endpoint in enumerate(("2", "5", "5m2")):
            if paired.empty:
                rows.append(dict(seed=seed, budget=PRIMARY_BUDGET, rule=PRIMARY_RULE,
                                 family=family, endpoint=endpoint, family_size=PRIMARY_FAMILY_SIZE,
                                 n=0, groups=0, estimate=np.nan, ci_low=np.nan, ci_high=np.nan,
                                 family_low=np.nan, family_high=np.nan, draws=0,
                                 status="no_common_levels"))
                continue
            stats = cluster_interval(paired, f"delta_a_{endpoint}", draws,
                                     100000 * seed + 100 * family_i + j,
                                     PRIMARY_FAMILY_SIZE)
            rows.append(dict(seed=seed, budget=PRIMARY_BUDGET, rule=PRIMARY_RULE,
                             family=family, endpoint=endpoint, family_size=PRIMARY_FAMILY_SIZE,
                             **stats))
    return rows


def pairwise_rows(seed: int, views: pd.DataFrame, draws: int):
    rows = []
    # The extension only runs all five matching rules for defocus.
    available_families = ["defocus"] if "defocus" in set(views.family) else []
    available_budgets = sorted(float(x) for x in views.budget.unique())
    pair_index = 0
    for budget in available_budgets:
        for family in available_families:
            for rule_i, (a, b) in enumerate(combinations(RULES, 2)):
                paired = paired_levels(views, a, b, family, budget)
                for endpoint_i, endpoint in enumerate(("2", "5", "5m2")):
                    base = dict(seed=seed, budget=budget, family=family,
                                rule_a=a, rule_b=b, endpoint=endpoint,
                                cohort_definition="pairwise_intersection_both_levels",
                                family_size=PAIRWISE_FAMILY_SIZE)
                    if paired.empty:
                        rows.append(dict(**base, status="no_common_cohort", n=0, groups=0,
                                         estimate=np.nan, ci_low=np.nan, ci_high=np.nan,
                                         family_low=np.nan, family_high=np.nan, draws=0,
                                         rule_a_effect_pp=np.nan, rule_b_effect_pp=np.nan,
                                         effect_difference_pp=np.nan))
                        continue
                    stats = cluster_interval(paired, f"difference_{endpoint}", draws,
                                             1000000 * seed + 10000 * pair_index + endpoint_i,
                                             PAIRWISE_FAMILY_SIZE)
                    rows.append(dict(**base,
                                     rule_a_effect_pp=float(paired[f"delta_a_{endpoint}"].mean()),
                                     rule_b_effect_pp=float(paired[f"delta_b_{endpoint}"].mean()),
                                     effect_difference_pp=float(paired[f"difference_{endpoint}"].mean()),
                                     **stats))
                pair_index += 1
    return rows


def cohort_rows(seed: int, placement: pd.DataFrame):
    cols = [c for c in ["budget", "rule", "family", "cohort", "level", "n", "groups", "status"]
            if c in placement.columns]
    out = placement[cols].copy()
    out.insert(0, "seed", seed)
    if "groups" not in out:
        out["groups"] = np.nan
    return out.to_dict("records")


def operating_rows(seed: int, clean: pd.DataFrame):
    cols = [c for c in ["budget", "rule", "tau", "images", "annotated", "hits", "sensitivity",
                        "fp", "fppi", "max_component_fraction", "mean_foreground",
                        "images_component_over_half"] if c in clean.columns]
    if "fppi" not in cols:
        raise ValueError("clean.csv must contain achieved test FPPI")
    out = clean[cols].copy()
    out.insert(0, "seed", seed)
    return out.to_dict("records")


def run(args):
    root = args.root.resolve()
    extension = args.extension if args.extension.is_absolute() else root / args.extension
    out = args.out if args.out.is_absolute() else root / args.out
    out.mkdir(parents=True, exist_ok=True)
    status_path = extension / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"Missing extension status: {status_path}")
    extension_status = json.loads(status_path.read_text())
    if extension_status.get("idrid") != "complete" or extension_status.get("radius") != "complete":
        raise RuntimeError(f"IDRiD/radius extension is not complete: {extension_status}")
    if any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {out}; choose a fresh --out or --overwrite")

    primary, pairwise, cohorts, operating, provenance = [], [], [], [], []
    for seed in SEEDS:
        views, clean, placement, views_path = read_seed(extension, seed)
        primary.extend(primary_rows(seed, views, args.draws))
        pairwise.extend(pairwise_rows(seed, views, args.draws))
        cohorts.extend(cohort_rows(seed, placement))
        operating.extend(operating_rows(seed, clean))
        provenance.append(dict(seed=seed, private_views=str(views_path),
                               sha256=file_sha(views_path), rows=len(views),
                               images=int(views.image.nunique()),
                               source_groups=int(views.group.nunique())))

    primary_df = pd.DataFrame(primary)
    pairwise_df = pd.DataFrame(pairwise)
    cohorts_df = pd.DataFrame(cohorts)
    operating_df = pd.DataFrame(operating)
    primary_df.to_csv(out / "primary_effects_adjusted.csv", index=False)
    pairwise_df.to_csv(out / "rule_pairwise_adjusted.csv", index=False)
    cohorts_df.to_csv(out / "cohort_diagnostics.csv", index=False)
    operating_df.to_csv(out / "test_operating_points.csv", index=False)

    report = {
        "status": "complete",
        "interpretation": "Source images/eyes are bootstrap clusters; model seeds are separate model replications, not independent cohorts.",
        "bootstrap_draws": args.draws,
        "primary_family_size": PRIMARY_FAMILY_SIZE,
        "pairwise_rule_family_size": PAIRWISE_FAMILY_SIZE,
        "primary_rows": len(primary_df),
        "pairwise_rows": len(pairwise_df),
        "pairwise_scope": "defocus only; each rule pair uses its own identical lesion intersection across levels 2 and 5; Bonferroni family spans all 3 seeds, 5 budgets, 10 pairs and 3 endpoints",
        "pairwise_estimable_rows": int(pairwise_df.status.isin(["ok", "few_clusters"]).sum()),
        "pairwise_no_common_cohort_rows": int((pairwise_df.status == "no_common_cohort").sum()),
        "pairwise_one_group_rows": int((pairwise_df.status == "one_group").sum()),
        "seeds": provenance,
        "git_head": git_head(root),
        "extension_status": extension_status,
        "claim_guardrails": [
            "Use primary_effects_adjusted.csv for adjusted overlap/budget-1 paired effects.",
            "Use rule_pairwise_adjusted.csv for comparisons on each pair's identical lesion cohort.",
            "A pairwise comparison with an empty or one-image cohort is not evidence of robustness.",
            "Do not treat model seeds as independent patient cohorts.",
            "Report achieved test FPPI from test_operating_points.csv, not nominal development budgets.",
            "Rule comparisons cover defocus only; do not generalize them to motion or contrast.",
        ],
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))
    print(f"\nWrote reconciled statistics to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--extension", type=Path, default=Path("runs/blur-extension-audit-v2"))
    p.add_argument("--out", type=Path, default=Path("runs/blur-statistical-reconciliation-v1"))
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.draws < 1000:
        p.error("Use at least 1000 cluster-bootstrap draws")
    run(args)


if __name__ == "__main__":
    main()
