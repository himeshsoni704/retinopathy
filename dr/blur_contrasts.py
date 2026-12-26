"""Post hoc paired contrasts from the frozen replication. Never bootstrap aggregate rows."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

from .blur_audit import check, read, sha
from .blur_validation import load, write
from .blur_replication import SEEDS

RADII = ('half', 'equal', 'one_half')
LEVELS = ('2', '5')
DRAWS = 10000
# Original exported lock files bind architecture, epoch, weights and all 5 development cuts.
LOCKS = {11:'183597e1dbe1b0527299e34ad020b081e6cd740336cea9a05f728e84093d2e47',
         17:'601f62c37a3c05a567a500ece930588dfc4827248ffb3b4ced953f02e482a244',
         29:'2abafa3c97d8c1de9ea606c2724360603ce9dc76c6e58c60311234b9c0d98c52'}


def summarize(groups, values, family=1):
    """Lesion-weighted mean, percentile intervals, equal-group mean and influence."""
    a = np.asarray(values, dtype=float)
    labels, idx = np.unique(groups, return_inverse=True)
    n = len(labels)
    check(len(idx) == len(a) and len(a) and np.isfinite(a).all(), 'Invalid cluster values')
    sums = np.bincount(idx, weights=a)
    counts = np.bincount(idx)
    out = dict(n=len(a), groups=n, estimate=a.mean(), equal_group=np.mean(sums/counts),
               family_size=family, draws=0, status='one_group' if n == 1 else 'ok')
    if n == 1:
        return out
    omit = (sums.sum()-sums)/(len(a)-counts)
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(DRAWS//100):
        ids = rng.integers(0, n, size=(100, n))
        draws.extend(sums[ids].sum(1)/counts[ids].sum(1))
    low, high = np.quantile(draws, [.025,.975])
    out.update(omit_min=omit.min(), omit_max=omit.max(), draws=len(draws),
               ci_low=low, ci_high=high)
    if family > 1:
        lo, hi = np.quantile(draws, [.025/family, 1-.025/family])
        out.update(family_low=lo, family_high=hi)
    return out


def contrasts(d):
    results = {}
    for a,b in combinations(RADII,2):
        name = b+'_minus_'+a
        for l in LEVELS:
            results[name,l] = d[b,l]-d[a,l]
        results[name,'5-2'] = results[name,'5']-results[name,'2']
    return results


def paired(frame, published, seed):
    key = ['image','component']
    views = {}
    for k in (*RADII, 'fixed','multiple','matched_fixed'):
        for l in LEVELS:
            f = frame[(frame.kind==k) & (frame.level.astype(str)==l)].copy()
            check(len(f)>0 and not f.duplicated(key+['control']).any(), 'Empty or duplicate view')
            check(f.kept.isin([0,1]).all() and (f.fp>=0).all() and (f.control>=0).all(),
                  'Invalid outcomes')
            check((f.groupby(key).radius.nunique()==1).all(), 'Within-pair radius mismatch')
            a = f[f.control==0].set_index(key).sort_index()
            g = f[f.control>0].groupby(key)
            check(g.size().index.equals(a.index) and g.size().max() <= (5 if k=='multiple' else 1),
                  'Unpaired control')
            a['delta'] = 100*(a.kept-g.kept.mean())
            a['fpdiff'] = a.fp-g.fp.mean()
            orig = published.loc[(k,l), :]
            check(len(a)==int(orig.n) and a.index.get_level_values(0).nunique()==int(orig.eyes)
                  and int(orig.control_views)==int(g.size().sum())
                  and all(np.isclose(x,y) for x,y in [
                      (a.delta.mean(),orig.delta_pp),(a.fp.mean(),orig.fp_target),
                      (g.fp.mean().mean(),orig.fp_control),(100*a.kept.mean(),orig.target_pct)]),
                  f'Private records differ from archive {seed}/{k}/{l}')
            views[k,l] = a
    for kinds in [(*RADII,'matched_fixed'),('fixed','multiple')]:
        ref = views[kinds[0],'2']
        for k in kinds:
            for l in LEVELS:
                f = views[k,l]
                check(ref.index.equals(f.index) and ref[['x','y','area']].equals(f[['x','y','area']]),
                      'Unmatched lesions or target centres')
    single = frame[(frame.kind.isin([*RADII,'matched_fixed'])) & (frame.control==1)]
    check((single.groupby(key)[['x','y']].nunique()==1).all().all(), 'Control moved across radii')
    rows = []
    def add(metric,level,series,family=1):
        rows.append(dict(seed=seed,metric=metric,level=level,
                         **summarize(series.index.get_level_values('image'),series,family)))
    for (name,l),values in contrasts({k:v.delta for k,v in views.items()}).items():
        add(name,l,values,27)  # 3 radii contrasts x 3 severity contrasts x 3 fits
    for l in LEVELS:
        a = views['fixed',l]
        add('placement_pp',l,a.delta)
        add('multiple_minus_single_pp',l,views['multiple',l].delta-a.delta,6)
        add('fp_target_minus_nearby',l,a.fpdiff,6)
    return rows


def run(base, out):
    out.mkdir(parents=True, exist_ok=True)
    check(load(base/'status.json')['completed'], 'Previous replication incomplete')
    points, rows, missing = [], [], []
    for seed in SEEDS:
        folder = base/f'seed-{seed}'
        meta = load(folder/'locked.json')
        check(int(meta.get('seed',-1))==seed and
              sha(folder/'specialist.pt')==meta.get('sha256'),
              f'Checkpoint metadata mismatch for seed {seed}')
        d = pd.read_csv(folder/'placement.csv',dtype={'level':str})
        d = d[d.cohort=='own'].set_index(['kind','level'])
        for (metric,l),val in contrasts(d.delta_pp).items():
            points.append(dict(seed=seed,metric=metric,level=l,delta_pp=val,
                               scope='marginal difference only'))
        path = folder/'private_views.csv'
        if path.exists():
            df = read(path)
        else:
            eyes = sorted(folder.glob('IDRID_*.json'))
            if len(eyes)!=27:
                missing.append(seed)
                continue
            df = pd.DataFrame([r for eye in eyes for r in load(eye)['views']])
        rows.extend(paired(df,d,seed))
    table = pd.DataFrame(points)
    table.to_csv(out/'radius_points.csv',index=False)
    print(table.groupby(['metric','level']).delta_pp.agg(['mean','std']).round(3))
    if rows:
        pd.DataFrame(rows).to_csv(out/'paired_contrasts.csv',index=False)
    write(out/'status.json',dict(paired_complete=not missing,missing_private_rows=missing,
                                draws=DRAWS if rows else 0, seed=11))
    if missing:
        print('PENDING paired intervals, need private_views.csv or per-eye JSON:', missing)
    return not missing
