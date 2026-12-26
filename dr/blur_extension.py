"""Frozen haemorrhage study. No fitting or external threshold selection."""
import argparse
import os
import re
import time
import zipfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from PIL import Image

from . import blur_replication as rep
from . import blur_contrasts as stats
from .blur_audit import check, read, sha
from .blur_validation import write, load, lock, find_manifest
from .blur_evidence import canonical, spatial
from .images import degrade, seed_for, field_box
from .local_blur import apply_disk, control_center

RULES = ('overlap','coverage25','iou10','iou25','centroid')
PRIMARY = (1., 'overlap')
R = 48


class Tiles:
    """Keep exact v1 batch positions. Recompute only batches touching the intervention."""
    def __init__(self, net, im, device):
        self.net, self.im, self.device = net, im, device
        p = rep.P
        w = im.shape[0]
        check(im.shape == (w,w,3) and w>=p, 'Bad canvas')
        starts = sorted(set([*range(0,w-p+1,192), w-p]))
        self.pos = [(y,x) for y in starts for x in starts]
        self.den = np.zeros((w,w),np.float32)
        for y,x in self.pos:
            self.den[y:y+p,x:x+p] += 1
        check(self.den.min()>0,'Uncovered pixels')
        self.cache = {}
        self.clean = self(im)

    def __call__(self, im, center=None):
        import torch
        p = rep.P
        prob = np.zeros_like(self.den)
        with torch.inference_mode():
            for j in range(0,len(self.pos),4):
                loc = self.pos[j:j+4]
                if center is None or any(y<=center[0]+R and y+p>center[0]-R and
                                         x<=center[1]+R and x+p>center[1]-R for y,x in loc):
                    z = rep.tensor([im[y:y+p,x:x+p] for y,x in loc],self.device)
                    maps = self.net(z).sigmoid()[:,0].cpu().numpy()
                    if center is None:
                        self.cache[j] = maps
                else:
                    maps = self.cache[j]
                for (y,x),m in zip(loc,maps):
                    prob[y:y+p,x:x+p] += m
        check(np.isfinite(prob).all(), 'Nonfinite heatmap')
        return prob/self.den


def score_rules(prob, labels, area, tau, rules):
    """Filter candidate edges first, then greedily assign by stable intersection order."""
    pred, n = ndi.label(prob>=tau)
    sizes = np.bincount(pred.ravel(),minlength=n+1)
    ok = (labels>0)&(pred>0)
    pairs, overlap = np.unique(np.column_stack((labels[ok],pred[ok])),axis=0,return_counts=True)
    candidates = []
    for i in np.argsort(-overlap,kind='stable'):
        k,j = map(int,pairs[i])
        candidates.append((k,j,int(overlap[i])))
    centroid = {}
    if 'centroid' in rules and candidates:
        ids = sorted({j for _,j,_ in candidates})
        centers = ndi.center_of_mass(prob>=tau, pred, ids)
        centroid = {j:int(labels[tuple(np.rint(c).astype(int))]) for j,c in zip(ids,centers)}
    results = {}
    for rule in rules:
        hits, used = set(),set()
        for k,j,v in candidates:
            if k in hits or j in used:
                continue
            if rule=='coverage25' and v < .25*area[k]:
                continue
            if rule.startswith('iou') and v < int(rule[3:])/100*(area[k]+sizes[j]-v):
                continue
            if rule=='centroid' and centroid[j]!=k:
                continue
            hits.add(k)
            used.add(j)
        results[rule] = (hits,int(n-len(hits)))
    return results,dict(components=int(n),foreground_fraction=float((pred>0).mean()),
                        largest_fraction=float(sizes[1:].max(initial=0)/pred.size))


def conditions(external):
    return [('defocus',2),('defocus',5)] if external else [
        (op,level) for op in ['defocus','motion','contrast'] for level in [2,5]]


def evaluate_eye(photo,masks,net,device,name,group,points,external):
    im = np.asarray(photo)
    truth, n = ndi.label(masks[1])
    area = np.bincount(truth.ravel())
    slices = ndi.find_objects(truth)
    tiles = Tiles(net,im,device)
    field = ndi.distance_transform_edt(np.pad(im.max(2)>12,1))[1:-1,1:-1]
    clear = ndi.distance_transform_edt(~masks.any(axis=0))
    selected = defaultdict(list)
    for pt in points:
        if not external or pt['budget']==1:
            selected[float(pt['tau'])].append(float(pt['budget']))
    spec, clean, views = {}, [], []
    rules = ('overlap',) if external else RULES
    for tau,budgets in selected.items():
        counts, diag = score_rules(tiles.clean,truth,area,tau,rules)
        for b in budgets:
            for rule,(ids,fp) in counts.items():
                spec[b,rule] = tau,ids
                clean.append(dict(image=name,group=group,budget=b,rule=rule,tau=tau,
                                  hits=len(ids),annotated=n,fp=fp,**diag))
    primary = spec[PRIMARY][1]
    shared_all = {}
    for b in sorted({key[0] for key in spec}):
        cohorts = [ids for (bb, _rule), (_tau, ids) in spec.items() if bb == b]
        shared_all[b] = set.intersection(*cohorts) if cohorts else set()
    for k in sorted(set.union(*(ids for _,ids in spec.values()))):
        sl = slices[k-1]
        mask = truth[sl]==k
        pts = np.argwhere(mask)+[s.start for s in sl]
        center,_,alpha = spatial(pts,R)
        if field[center]<=R:
            continue
        near = control_center(field,clear,center,R)
        if near is None:
            continue
        eligible = {key:tau for key,(tau,ids) in spec.items() if k in ids}
        for op,level in conditions(external):
            active = eligible if op=='defocus' else {key:t for key,t in eligible.items() if key==PRIMARY}
            if not active:
                continue
            # Same motion orientation across severities, arms and seeds for this lesion.
            seed = seed_for('motion-v1',name,k)
            altered = np.asarray(degrade(photo,op,level,np.random.default_rng(seed)))
            record = {}
            for arm,xy in [('target',center),('nearby',near)]:
                view = np.asarray(apply_disk(im,altered,xy,R))
                pred = tiles(view,xy)
                cache = {}
                sy,sx = (slice(u-R,u+R+1) for u in xy)
                change = np.abs(view[sy,sx].astype(float)-im[sy,sx]).sum()/im.size
                for key,tau in active.items():
                    b,rule = key
                    if tau not in cache:
                        cache[tau] = score_rules(pred,truth,area,tau,
                              {q[1] for q,t in active.items() if t==tau})[0]
                    hits,fp = cache[tau][rule]
                    rec = record.setdefault(key,dict(image=name,group=group,component=k,
                          family=op,level=level,budget=b,rule=rule,tau=tau,
                          primary_shared=int(k in primary),
                          shared_all_rules=int(k in shared_all.get(b,set())),
                          alpha=alpha,area=int(area[k]),
                          clean_peak=float(tiles.clean[sl][mask].max()),
                          angle_rad=float(np.random.default_rng(seed).uniform(0,np.pi)) if op=='motion' else None))
                    rec[arm] = int(k in hits)
                    rec[arm+'_fp'] = fp
                    rec[arm+'_peak'] = float(pred[sl][mask].max())
                    rec[arm+'_mae'] = float(change)
            views.extend(record.values())
    return dict(clean=clean,views=views)


def aggregate(clean,views,external):
    summaries, results = [], []
    for (b,rule),g in clean.groupby(['budget','rule']):
        key = dict(budget=b,rule=rule,tau=g.tau.iloc[0])
        total = int(g.annotated.sum())
        summaries.append(dict(**key,images=len(g),annotated=total,hits=int(g.hits.sum()),
            sensitivity=g.hits.sum()/total if total else np.nan,fp=int(g.fp.sum()),fppi=g.fp.mean(),
            max_component_fraction=g.largest_fraction.max(),mean_foreground=g.foreground_fraction.mean(),
            images_component_over_half=int((g.largest_fraction>.5).sum())))
        for op in (['defocus'] if (b,rule)!=PRIMARY or external else ['defocus','motion','contrast']):
            sub = views if views.empty else views[(views.rule==rule)&(views.budget==b)&(views.family==op)]
            for cohort in ('own','shared_primary','shared_all_rules'):
                if cohort == 'own' or sub.empty:
                    subset = sub
                elif cohort == 'shared_primary':
                    subset = sub[sub.primary_shared==1]
                else:
                    subset = sub[sub.shared_all_rules==1]
                base = dict(**key,family=op,cohort=cohort)
                if subset.empty:
                    results.append(dict(**base,status='no_eligible',n=0))
                    continue
                prev = None
                for level in [2,5]:
                    v = subset[subset.level==level].set_index(['image','component']).sort_index()
                    check(len(v)>0 and v.index.is_unique,'Invalid lesion keys')
                    diff = 100*(v.target-v.nearby)
                    results.append(dict(**base,level=str(level),target_pct=100*v.target.mean(),
                           nearby_pct=100*v.nearby.mean(),target_fp=v.target_fp.mean(),
                           nearby_fp=v.nearby_fp.mean(),target_mae=v.target_mae.mean(),
                           nearby_mae=v.nearby_mae.mean(),peak_difference=(v.target_peak-v.nearby_peak).mean(),
                           **stats.summarize(v.group,diff)))
                    if prev is not None:
                        check(diff.index.equals(prev.index),'Severity pairs differ')
                        results.append(dict(**base,level='5-2',**stats.summarize(v.group,diff-prev)))
                    prev = diff
    return pd.DataFrame(summaries),pd.DataFrame(results)


def verify_replay(folder,summary,placement):
    locked = pd.read_csv(folder/'operating.csv')
    for ref in locked.itertuples():
        row = summary[(summary.budget==ref.budget)&(summary.rule=='overlap')].iloc[0]
        check((row.hits,row.fp,row.annotated)==(ref.hits,ref.fp,ref.annotated),
              'Clean replay mismatch. Check images, weights and software.')
    old = pd.read_csv(folder/'placement.csv',dtype={'level':str})
    for level in ['2','5']:
        orig = old[(old.kind=='fixed')&(old.cohort=='own')&(old.level==level)].iloc[0]
        new = placement[(placement.rule=='overlap')&(placement.budget==1)&
                        (placement.family=='defocus')&(placement.level==level)].iloc[0]
        check(new.n==orig.n and new.groups==orig.eyes and
              np.allclose([new.target_pct,new.nearby_pct,new.target_fp,new.nearby_fp],
                          [orig.target_pct,orig.control_pct,orig.fp_target,orig.fp_control]),
              'Archive placement replay mismatch. Do not interpret this stage.')


def fgadr(source):
    """Accept a curated mapping or the unpacked standard Seg-set directories."""
    src = Path(source).expanduser().resolve()
    check(src.exists(),f'FGADR source missing: {src}')
    if src.is_file():
        df = read(src)
        check({'image','path','ma','haemorrhage'}<=set(df),'FGADR manifest columns missing')
        for k in ['path','ma','haemorrhage']:
            df[k] = df[k].map(lambda x:str(src.parent/x))
    else:
        data = defaultdict(dict)
        for p in sorted(src.rglob('*')):
            if p.suffix.lower() not in ('.png','.jpg','.jpeg','.tif','.tiff') or '__MACOSX' in p.parts:
                continue
            parent = re.sub('[^a-z]','',p.parent.name.lower())
            if parent.startswith(('originalimage','originalfundus')):
                col = 'path'
            elif parent.startswith(('hemorrhage','haemorrhage')):
                col = 'haemorrhage'
            elif parent.startswith('microaneurysm'):
                col = 'ma'
            else:
                continue
            stem = p.stem
            check(col not in data[stem],f'Duplicate FGADR {col}/{stem}')
            data[stem][col] = str(p)
        check(len(data)==1842 and all(len(v)==3 for v in data.values()),
              'Expected 1842 aligned Seg-set triplets. For another layout supply a reviewed FGADR CSV.')
        df = pd.DataFrame([dict(image=k,**v) for k,v in data.items()])
    check(len(df)>0 and df.image.is_unique and df.image.str.strip().ne('').all(),'Bad FGADR IDs')
    df['group'] = df['patient'] if 'patient' in df else df.image
    check(df.group.str.strip().ne('').all() and not df.group.isin(['-','-1']).any(),'Missing FGADR group')
    return df.sort_values('image').reset_index(drop=True)


def inputs(root,source,protocol):
    if source:
        df = fgadr(source)
    else:
        path = find_manifest(root/'runs','2b7bdc34d1fecce3a21c470c1e7a5049e52523fafb7516f7c562e63b60fc1eb9',None)
        df = read(path)
        check(len(df)==27 and set(df.image)=={f'IDRID_{k}' for k in range(55,82)},'Wrong IDRiD IDs')
        df['group'] = df.image
        for k in ['path','ma','haemorrhage']:
            df[k] = df[k].map(lambda x:str(path.parent/x) if x!='-' else x)
    seen = {v for k,v in protocol['files'].items() if k.endswith('/path')} if source else set()
    hashes = {}
    for row in df.itertuples():
        for k in ['path','ma','haemorrhage']:
            p = getattr(row,k)
            key = f'{row.image}/{k}'
            digest = sha(p) if p!='-' else None
            if not source:
                check(digest==protocol['files'].get(key),f'IDRiD mismatch: {key}')
            if k=='path':
                check(digest and digest not in seen,'Duplicate or overlapping photograph')
                seen.add(digest)
            hashes[key] = digest
        if source:
            check(len({row.path,row.ma,row.haemorrhage})==3,'Repeated FGADR file in a triplet')
    return df,hashes


def registered(row,external):
    if external:
        with Image.open(row.path) as im:
            rgb = im.convert('RGB')
            box = field_box(rgb,row.path)
        for k in ('ma','haemorrhage'):
            with Image.open(getattr(row,k)) as m:
                check(m.size==rgb.size, 'FGADR resolution mismatch')
                gray = m.convert('L')
                a = np.asarray(gray)
                check(np.count_nonzero(a)==np.count_nonzero(np.asarray(gray.crop(box))),
                      'FGADR crop cuts a lesion')
                check(np.count_nonzero(a)<a.size/2, 'Check FGADR mask polarity or compression')
    photo,masks = canonical(pd.Series(row._asdict()),Path('/'),rep.W,{})
    if external:
        for i,k in enumerate(['ma','haemorrhage']):
            with Image.open(getattr(row,k)) as m:
                check(bool(m.convert('L').getbbox())==bool(masks[i].any()),'FGADR mask lost on resize')
    return photo,masks


def study(root,base,out,source,device):
    import torch
    from torchvision import __version__ as vision
    external = bool(source)
    out.mkdir(parents=True,exist_ok=True)
    protocol = load(base/'protocol.json')
    df,hashes = inputs(root,source,protocol)
    lock(out/'protocol.json',dict(inputs=hashes,groups=df.group.tolist(),ids=df.image.tolist(),
         unit='patient as supplied' if external and 'patient' in df else 'source photograph',
         dataset='FGADR' if external else 'reused IDRiD test',code=sha(__file__),
         torch=str(torch.__version__),vision=vision,device=device,\n         locks={str(k):sha(base/f'seed-{k}'/'locked.json') for k in rep.SEEDS},
         rules=['overlap'] if external else list(RULES),radius=R,conditions=[list(x) for x in conditions(external)],
         draws=stats.DRAWS,bootstrap_seed=11))
    df.to_csv(out/'private_manifest.csv',index=False)
    for seed in rep.SEEDS:
        folder = base/f'seed-{seed}'
        meta = load(folder/'locked.json')
        weight = folder/'specialist.pt'
        check(sha(weight)==meta['sha256'] and int(meta.get('seed',-1))==seed,
              f'Checkpoint/seed mismatch {seed}')
        net = rep.build(False)
        net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
        net.to(device).eval()
        saved = out/f'seed-{seed}'
        saved.mkdir(exist_ok=True)
        clean,views = [],[]
        start = time.monotonic()
        for j,row in enumerate(df.itertuples(),1):
            dest = saved/f'private_eye_{j:05}.json'
            if not dest.exists():
                photo,masks = registered(row,external)
                data = evaluate_eye(photo,masks,net,device,row.image,row.group,meta['points'],external)
                write(dest,data)
            data = load(dest)
            check(data['clean'] and all(x['image']==row.image for x in data['clean']),'Bad cached eye')
            clean.extend(data['clean'])
            views.extend(data['views'])
            if not external or j%10==0 or j==len(df):
                print(out.name,seed,j,'/',len(df),'paired rows',len(views),'elapsed s',round(time.monotonic()-start))
        tab,rec = pd.DataFrame(clean),pd.DataFrame(views)
        tab.to_csv(saved/'private_clean.csv',index=False)
        rec.to_csv(saved/'private_views.csv',index=False)
        report,paired = aggregate(tab,rec,external)
        check(report.annotated.min()>0,'No reference lesions')
        if not external:
            verify_replay(folder,report,paired)
        report.to_csv(saved/'clean.csv',index=False)
        paired.to_csv(saved/'placement.csv',index=False)
        print(report[report.rule=='overlap'].to_string(index=False))
        del net


def archive(out,status):
    write(out/'status.json',status)
    temp = out/'summary.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(out/'status.json','status.json')
        for stage in ('radius','idrid','fgadr'):
            if status.get(stage) not in ('complete','points_only'):
                continue
            for path in (out/stage).rglob('*.csv'):
                if not path.name.startswith('private'):
                    z.write(path,path.relative_to(out))
    temp.replace(out/'summary.zip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(os.getenv('REPO','.')))
    parser.add_argument('--base',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    parser.add_argument('--fgadr',default=os.getenv('FGADR',''))
    parser.add_argument('--points-only',action='store_true',help='Allow descriptive summaries without private views')
    args = parser.parse_args()
    root = args.root.resolve()
    base = (args.base or root/'runs/blur-replication-full-v1').resolve()
    out = args.out.resolve()
    check(base!=out and base not in out.parents,'Keep old run read-only')
    out.mkdir(parents=True,exist_ok=True)
    lock(out/'run.json',dict(base=str(base),replication=sha(base/'protocol.json'),
         source={p:sha(Path(__file__).with_name(p+'.py')) for p in
                 ['blur_contrasts','blur_extension','blur_replication','blur_validation',
                  'blur_evidence','local_blur','images']},points_only=args.points_only))
    status = dict(radius='pending',idrid='pending',fgadr='pending',revision=os.getenv('REVISION','local'))
    stage = 'radius'
    try:
        complete = stats.run(base,out/'radius')
        status[stage] = 'complete' if complete else 'points_only'
        archive(out,status)
        if args.points_only:
            return
        check(complete,'Restore original per-eye outputs before continuing')
        stage = 'idrid'
        import torch
        check(args.device=='cpu' or torch.cuda.is_available(),'CUDA unavailable')
        torch.set_num_threads(2)
        study(root,base,out/'idrid','',args.device)
        status[stage] = 'complete'
        archive(out,status)
        stage = 'fgadr'
        if args.fgadr:
            study(root,base,out/'fgadr',args.fgadr,args.device)
            status[stage] = 'complete'
        else:
            status[stage] = 'pending_data'
            print('FGADR PENDING: set FGADR to extracted Seg-set or reviewed CSV and resume.')
        archive(out,status)
        print(status,out/'summary.zip')
    except Exception as e:
        if status[stage]!='points_only':
            status[stage]='failed'
        archive(out,status)
        print('STOPPED',stage,str(e))
        raise


if __name__=='__main__':
    main()
