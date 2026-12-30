"""Paired, group-bootstrap audit of existing development lesion/grader caches."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['patient', 'image', 'lesion', 'component', 'level']
METRICS = ['retained', 'true_grade_probability_change', 'ref_probability_change',
           'prediction_change', 'confidence_change', 'new_grade_error', 'new_referral_error']


def paired_effects(table, bootstrap=2000, seed=11):
    required = set(KEY + ['arm', 'grade', 'clean_grade_correct', 'clean_referral_correct'] + METRICS)
    if required-set(table):
        raise ValueError(f'Missing paired cache fields: {sorted(required-set(table))}')
    if table.duplicated(KEY+['arm']).any() or not set(table.arm).issubset({'target','control'}):
        raise ValueError('Expected exactly one target/control observation per pair')
    counts = table.groupby(KEY, dropna=False).arm.nunique()
    if not counts.eq(2).all():
        raise ValueError('Incomplete target/control pairs')
    for column in ['grade','clean_grade_correct','clean_referral_correct']:
        if table.groupby(KEY)[column].nunique(dropna=False).gt(1).any():
            raise ValueError(f'Inconsistent clean metadata: {column}')
    rng = np.random.default_rng(seed)
    records = []
    for (lesion,level), group in table.groupby(['lesion','level']):
        for metric in METRICS:
            take = group.copy()
            if metric != 'retained':
                take = take[take.grade.between(0,4)]
            if metric.startswith('new_'):
                endpoint = 'grade' if metric=='new_grade_error' else 'referral'
                take = take[take[f'clean_{endpoint}_correct'].eq(True)]
            wide = take.pivot(index=KEY,columns='arm',values=metric)
            if not len(wide):
                records.append(dict(lesion=lesion,level=level,metric=metric,status='no_eligible_pairs'))
                continue
            wide = wide.astype(float)
            if not np.isfinite(wide.to_numpy()).all():
                raise ValueError(f'Nonfinite {metric}')
            delta = wide.target-wide.control
            blocks = delta.groupby(level='patient').agg(['sum','count']).to_numpy()
            draws = blocks[rng.integers(len(blocks),size=(bootstrap,len(blocks)))].sum(1)
            low,high = np.quantile(draws[:,0]/draws[:,1],[.025,.975])
            records.append(dict(lesion=lesion,level=level,metric=metric,status='exploratory_cached_pairs',
                pairs=len(wide),groups=len(blocks),target_mean=wide.target.mean(),
                control_mean=wide.control.mean(),target_minus_control=delta.mean(),ci_low=low,ci_high=high))
    return pd.DataFrame(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    if a.bootstrap<1: p.error('bootstrap must be positive')
    a.out.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(a.pairs,dtype={'patient':str,'image':str})
    result=paired_effects(table,a.bootstrap)
    result.to_csv(a.out/'paired_grading_effects.csv',index=False)
    # Existing group-held-out logistic comparison; retention requires annotated pairs.
    from .attention_fit import grade_linkage, lock_linkage
    import joblib
    grade_linkage(table).to_csv(a.out/'retention_error_association.csv',index=False)
    joblib.dump(lock_linkage(table),a.out/'development_linkage.joblib')
    protocol=dict(source=str(a.pairs.resolve()),sha256=hashlib.sha256(a.pairs.read_bytes()).hexdigest(),
        bootstrap=a.bootstrap,seed=11,scope='Reused development pairs; not independent confirmation',
        primary='new_referral_error target minus control, conditional on clean-correct referral',
        limitations=['Pairs are selected among clean-detected lesions.',
                     'Retention association is an annotation-assisted diagnostic, not mask-free inference.',
                     'Effects are pair-weighted; bootstrap resamples full patient groups.',
                     'No independent natural-image deferral gain can be concluded from this audit.'])
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(result.to_string(index=False),flush=True)

if __name__=='__main__': main()
