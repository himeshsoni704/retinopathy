"""Matched and calibration-locked deferral reports with paired patient resampling."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluation import augrc, ece
from .lesion_visibility import accept_order

COVERAGES = (.70, .80, .90, .95)
TARGETS = ("grade", "referral")
OUTCOMES = ("grade_risk", "referral_risk", "missed_rate", "false_referral_rate")


def labels(data):
    referable = data["grade"] >= 2
    positive = data["global_features"][:, 5] >= .5
    return np.column_stack((data["prediction"] != data["grade"], positive != referable)), referable, positive


def risk_stats(y, prob):
    return dict(augrc=augrc(y, prob), brier=float(np.mean((y-prob)**2)), ece=float(ece(prob, y)),
                nll=float(-np.log(np.where(y, prob, 1-prob).clip(1e-7,1)).mean()),
                auroc=roc_auc_score(y, prob) if np.unique(y).size == 2 else np.nan,
                auprc=average_precision_score(y, prob) if np.unique(y).size == 2 else np.nan)


def outcomes(errors, ref, positive, accepted):
    n = int(accepted.sum())
    missed = int((accepted & ref & ~positive).sum())
    false = int((accepted & ~ref & positive).sum())
    grade_errors, referral_errors = errors[accepted].sum(0)
    return dict(accepted=n, coverage=n/len(ref), grade_errors=int(grade_errors),
                referral_errors=int(referral_errors), missed=missed, false_referrals=false,
                referable=int(ref.sum()), grade_risk=grade_errors/n if n else np.nan,
                referral_risk=referral_errors/n if n else np.nan,
                missed_rate=missed/ref.sum() if ref.any() else np.nan,
                false_referral_rate=false/(~ref).sum() if (~ref).any() else np.nan)


def interval(samples):
    finite = np.asarray(samples, dtype=float)
    finite = finite[np.isfinite(finite)]
    return tuple(np.quantile(finite, [.025, .975])) + (len(finite),) if len(finite) else (np.nan, np.nan, 0)


def evaluate(data, risks, cutoffs, repetitions, seed, ranks=None):
    errors, ref, positive = labels(data)
    ranks = risks if ranks is None else ranks
    groups = list(pd.DataFrame({"patient": data["patient"]}).groupby("patient", sort=False).indices.values())
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
             for _ in range(repetitions)]
    operating, comparisons, ranking, curves = [], [], [], []
    ids = np.arange(len(ref))
    baselines = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "referral_score_only")
    for t, target in enumerate(TARGETS):
        target_risks = {k: v[:, t] for k, v in risks.items()}
        for arm, probability in target_risks.items():
            rank = ranks[arm][:, t]
            properties = risk_stats(errors[:, t], probability)
            properties.update(augrc=augrc(errors[:, t], rank),
                              auroc=roc_auc_score(errors[:, t], rank) if np.unique(errors[:, t]).size == 2 else np.nan,
                              auprc=average_precision_score(errors[:, t], rank) if np.unique(errors[:, t]).size == 2 else np.nan)
            ranking.append(dict(arm=arm, target=target, **properties))
            for coverage in np.linspace(.05, 1, 20):
                selected = accept_order(rank, coverage)
                curves.append(dict(arm=arm, target=target, nominal_coverage=coverage,
                                   **outcomes(errors, ref, positive, selected)))
        for j, coverage in enumerate(COVERAGES):
            for mode in ("matched", "fixed"):
                def evaluate_arm(arm, take):
                    p = target_risks[arm][take]
                    accepted = (accept_order(ranks[arm][take, t], coverage) if mode == "matched" else
                                p <= cutoffs[arm][t, j])
                    return outcomes(errors[take], ref[take], positive[take], accepted)
                points = {arm: evaluate_arm(arm, ids) for arm in risks}
                boot = {arm: [evaluate_arm(arm, take) for take in draws] for arm in risks}
                common = dict(target=target, mode=mode, nominal_coverage=coverage)
                for arm, result in points.items():
                    operating.append(dict(**common, arm=arm, **result))
                    for baseline in baselines:
                        if arm == baseline or baseline not in points:
                            continue
                        if arm != "I" and (arm, baseline) not in {
                            ("B","A"), ("C","B"), ("D","C"), ("E","D"), ("F","E"), ("G","F"),
                            ("H","G"), ("J","I"), ("heatmap","I"), ("image","I")
                        }:
                            continue
                        for key in OUTCOMES:
                            lower, upper, valid = interval([
                                a[key]-b[key] for a, b in zip(boot[arm], boot[baseline])])
                            comparisons.append(dict(**common, arm=arm, baseline=baseline, metric=key,
                                                    difference=result[key]-points[baseline][key],
                                                    ci_low=lower, ci_high=upper, valid_bootstraps=valid))
    return dict(operating=pd.DataFrame(operating), paired=pd.DataFrame(comparisons),
                ranking=pd.DataFrame(ranking), curves=pd.DataFrame(curves))
