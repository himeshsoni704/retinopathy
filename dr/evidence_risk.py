"""Fixed-grader risk experiment with quality, observed, missing-evidence and oracle controls."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .attention_cache import atomic_json, checked_cache
from .missing_evidence import QUALITY_FEATURES
from .shared_biomarker import CHANNELS
from .training import digest


def selective_metrics(score, error, missed, positive, coverage=.9):
    score,error,missed,positive = map(np.asarray,(score,error,missed,positive))
    order = np.argsort(score,kind="stable")
    s,e = score[order],error[order]
    ends = np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,len(s)]
    cov = np.r_[0,ends/len(s)]
    risk = np.r_[0,np.cumsum(e)[ends-1]/len(s)]
    # Expected selection within score ties, rather than favorable ID-based tie breaking.
    count = max(1,int(np.floor(coverage*len(s))))
    cut = s[count-1]
    below, tied = score<cut, score==cut
    weight = below.astype(float)+tied*((count-below.sum())/tied.sum())
    return dict(augrc=float(np.sum((risk[1:]+risk[:-1])*np.diff(cov)/2)),
        accepted_error=float(np.sum(weight*error)/count),
        accepted_false_negatives=float(np.sum(weight*missed)),
        missed_positive_fraction=float(np.sum(weight*missed)/positive.sum()) if positive.sum() else np.nan,
        coverage=count/len(s))


def run(targets, observation, out, seed=11, bootstrap=2000):
    if bootstrap<1:
        raise ValueError("Bootstrap repetitions must be positive")
    targets,observation,out = map(Path,(targets,observation,out))
    if not (targets/"natural_grades.csv").exists():
        out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/"status.json",dict(status="requires_data",reason="No verified mask/grade intersection. Supply --grade-manifest to observation_targets."))
        return False
    grades = pd.read_csv(targets/"natural_grades.csv",dtype={"image":str,"patient":str})
    raw = pd.read_csv(targets/"observations.csv",dtype={"image":str,"patient":str})
    pred = pd.read_csv(observation/"predictions.csv",dtype={"image":str,"patient":str})
    raw,pred = (frame[frame.variant=="clean"].copy() for frame in (raw,pred))
    keys = ["patient","image","split","lesion"]
    joined = raw.merge(pred[keys+["q","expected_count","expected_missing","count_variance"]],on=keys,validate="one_to_one")
    wide = joined.pivot(index=["patient","image","split"],columns="lesion",
                        values=["observed","annotated","q","expected_count","expected_missing","count_variance"])
    wide.columns = [f"{kind}_{lesion}" for kind,lesion in wide.columns]
    quality = raw.groupby(["patient","image","split"],as_index=False)[list(QUALITY_FEATURES)].first()
    table = grades.merge(wide.reset_index(),on=["patient","image","split"],validate="one_to_one").merge(
        quality,on=["patient","image","split"],validate="one_to_one")
    lesions = CHANNELS[:4]
    base = [f"global_p{i}" for i in range(5)]+["global_ref",*QUALITY_FEATURES]
    observed = ["observed_"+k for k in lesions]
    missing = [f"{stat}_{k}" for stat in ("q","expected_count","expected_missing","count_variance") for k in lesions]
    oracle = ["annotated_"+k for k in lesions]
    needed = base+observed+missing+oracle
    absent = set(needed)-set(table)
    if absent:
        out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/"status.json",dict(status="requires_data",reason="Missing complete four-lesion supervision",columns=sorted(absent)))
        return False
    original_n = len(table)
    table = table.dropna(subset=needed).reset_index(drop=True)
    if any(table.groupby(key).split.nunique().max()>1 for key in ("patient","image")):
        raise ValueError("Risk patients/images cross roles")
    table["positive"] = table.grade>=2
    table["error"] = (table.global_ref>=.5)!=table.positive
    table["missed"] = (table.global_ref<.5)&table.positive
    fit,cal,test = (table[table.split==r] for r in ("fit","cal","test"))
    if (min(len(fit),len(cal),len(test))==0 or fit.error.nunique()<2 or
            min(fit.patient.nunique(),test.patient.nunique())<2):
        out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/"status.json",dict(status="requires_data",
            reason="Need disjoint labelled fit/cal/test patients and both grader-error outcomes in fit",
            rows={r:int((table.split==r).sum()) for r in ("fit","cal","test")},
            dropped_incomplete=original_n-len(table)))
        return False
    signature = dict(files={str(p):digest(p) for p in (targets/"natural_grades.csv",targets/"observations.csv",observation/"predictions.csv")},
                     seed=seed,bootstrap=bootstrap,code=digest(__file__))
    checked_cache(out,signature)
    if (out/"complete.json").exists():
        return True
    arms = dict(global_quality=base,observed_counts=base+observed,
                missing_evidence=base+observed+missing,oracle_counts=base+oracle)
    models, scores, metrics = {},{},[]
    output = test[["patient","image","grade","positive","error","missed"]].copy()
    for arm,columns in arms.items():
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=seed))
        model.fit(fit[columns],fit.error)
        calibrator = None
        cal_score = model.predict_proba(cal[columns])[:,1]
        test_score = model.predict_proba(test[columns])[:,1]
        if cal.error.nunique()==2:
            calibrator = LogisticRegression(C=1,max_iter=1000,random_state=seed)
            calibrator.fit(logit(cal_score.clip(1e-6,1-1e-6))[:,None],cal.error)
            cal_score = calibrator.predict_proba(logit(cal_score.clip(1e-6,1-1e-6))[:,None])[:,1]
            test_score = calibrator.predict_proba(logit(test_score.clip(1e-6,1-1e-6))[:,None])[:,1]
        threshold = float(np.quantile(cal_score,.9))
        accepted = test_score<=threshold
        scores[arm] = test_score
        output[arm] = test_score
        models[arm] = dict(model=model,calibrator=calibrator,features=columns,
                           threshold=threshold,oracle_only=arm=="oracle_counts")
        metrics.append(dict(arm=arm,oracle_only=arm=="oracle_counts",calibrated=calibrator is not None,
            brier=float(np.mean((test_score-test.error.to_numpy())**2)),
            error_auroc=float(roc_auc_score(test.error,test_score)) if test.error.nunique()==2 else np.nan,
            locked_threshold=threshold,locked_coverage=float(accepted.mean()),
            **selective_metrics(test_score,test.error,test.missed,test.positive)))
    blocks = list(test.reset_index(drop=True).groupby("patient",sort=False).indices.values())
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]) for _ in range(bootstrap)]
    paired = []
    for arm in arms:
        if arm=="global_quality":
            continue
        differences = []
        for ix in draws:
            outcomes = [test[k].to_numpy()[ix] for k in ("error","missed","positive")]
            a = selective_metrics(scores[arm][ix],*outcomes)
            b = selective_metrics(scores["global_quality"][ix],*outcomes)
            differences.append([a[k]-b[k] for k in ("augrc","accepted_false_negatives")])
        bounds = np.quantile(differences,[.025,.975],axis=0)
        for i,name in enumerate(("augrc","accepted_false_negatives")):
            point = next(m for m in metrics if m["arm"]==arm)[name]-metrics[0][name]
            paired.append(dict(arm=arm,baseline="global_quality",metric=name,delta=point,
                               ci_low=bounds[0,i],ci_high=bounds[1,i]))
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    output.to_csv(out/"test_predictions.csv",index=False)
    joblib.dump(models,out/"models.joblib")
    atomic_json(out/"complete.json",dict(status="complete",target="fixed grade>=2 referral error",
        oracle="oracle_counts is diagnostic only and uses ground truth masks",
        test_patients=int(test.patient.nunique()),dropped_incomplete=original_n-len(table),
        limitation="Exploratory pilot; bootstrap conditions on fitted models. Detector-selection reuse is recorded in targets/complete.json."))
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("targets","observation","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--bootstrap",type=int,default=2000)
    a=p.parse_args()
    run(a.targets,a.observation,a.out,a.seed,a.bootstrap)
