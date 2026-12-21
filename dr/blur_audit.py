"""Reanalyse archived IDRiD placement data only. No network inference, no training.
Usage and schemas in docs/BLUR_VALIDATION.md. All outputs use a new directory.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

KEY=['patient','image','component']
VIEW=KEY+['level','arm']
def check(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()

def read(p):
    return pd.read_csv(p,dtype={'patient':str,'image':str},keep_default_na=False)

def pivot(df):
    if 'lesion' in df: df=df.loc[df.lesion=='haemorrhage'].copy()
    check(len(df)>0 and not df[VIEW].duplicated().any(),'missing data or duplicate view')
    check((df[VIEW].astype(str).apply(lambda s:s.str.strip())!='').all().all(),'empty key')
    check(set(df.arm)=={'target','control'} and set(df.level)=={2,5},'unexpected arms/levels')
    check(df.groupby('image').patient.nunique().max()==1,'multiple group IDs for one photo')
    df=df.copy()
    df['retained']=df.retained.astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0})
    p=df.pivot(index=KEY,columns=['level','arm'],values='retained')
    check(p.shape[1]==4 and not p.isna().any().any(),'incomplete four-view block or invalid retention')
    return p.loc[:,[(s,a) for s in (2,5) for a in ('target','control')]].astype(int)

def summarize(p,seed=11,draws=10000):
    # columns: target2, nearby2, target5, nearby5. Keep severities paired in each draw.
    arr=p.to_numpy()
    cell=[]
    for j,level in [(0,2),(2,5)]:
        a,b=arr[:,j],arr[:,j+1]
        cell.append(dict(level=level,n=len(p),groups=p.index.get_level_values('patient').nunique(),
            both=int(a@b),target_only=int(a@(1-b)),nearby_only=int((1-a)@b),
            neither=int((1-a)@(1-b)),target_hits=int(a.sum()),nearby_hits=int(b.sum())))
    g=p.groupby(level='patient',sort=True)
    totals=g.sum().to_numpy()
    sizes=g.size().to_numpy()
    check(len(sizes)>=2,'too few eye groups for bootstrap')
    idx=np.random.default_rng(seed).integers(0,len(sizes),size=(draws,len(sizes)))
    x=np.vstack((arr.mean(axis=0),totals[idx].sum(axis=1)/sizes[idx].sum(axis=1)[:,None]))
    d2=x[:,0]-x[:,1]
    d5=x[:,2]-x[:,3]
    z=100*np.column_stack([x,d2,d5,d5-d2])
    intervals=np.quantile(z[1:],[.025,.975],axis=0)
    names=['target2_pct','nearby2_pct','target5_pct','nearby5_pct','delta2_pp','delta5_pp','delta5_minus_delta2_pp']
    tab=pd.DataFrame(dict(metric=names,estimate=z[0],ci_low=intervals[0],ci_high=intervals[1],draws=draws))
    per_eye=totals/sizes[:,None]
    weights=100*np.array([[1,-1,0,0],[0,0,1,-1],[-1,1,1,-1]]).T
    bad=[]
    if len(sizes)>1:
        loo=((totals.sum(axis=0)-totals)/(len(arr)-sizes)[:,None])@weights
        for i,n in enumerate(names[-3:]):
            bad.append(dict(metric=n,equal_eye_point=(per_eye@weights)[:,i].mean(),
                            omit_one_min=loo[:,i].min(),omit_one_max=loo[:,i].max()))
    return pd.DataFrame(cell),tab,pd.DataFrame(bad)

def mask_areas(manifest,protocol,clean,p):
    # Reproduce specialists.canonical on the exact source grid, without PyTorch.
    from PIL import Image
    from scipy import ndimage
    check(sha(manifest)==protocol['cohorts']['fresh_lesions'],'manifest hash mismatch')
    W=int(protocol['canvas'])
    m=read(manifest)
    check(len(m)==27 and m.image.is_unique,'need unique 27-photo manifest')
    records={}
    for r in m.itertuples():
        with Image.open(manifest.parent/r.path) as f:
            im=f.convert('RGB')
        y,x=np.where(np.asarray(im).max(axis=2)>12)
        box=(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))
        if r.haemorrhage=='-':
            mask=np.zeros((W,W),bool)
        else:
            with Image.open(manifest.parent/r.haemorrhage) as f:
                check(f.size==im.size,'mask registration mismatch')
                crop=f.convert('L').crop(box)
            side=max(crop.size)
            canvas=Image.new('L',(side,side))
            canvas.paste(crop,((side-crop.width)//2,(side-crop.height)//2))
            mask=np.asarray(canvas.resize((W,W),Image.Resampling.NEAREST))>0
        lab,n=ndimage.label(mask)
        row=clean.loc[(clean.image==r.image)&(clean.patient==r.patient)]
        check(len(row)==1 and n==int(row.annotated.iloc[0]),'component count or group disagreement '+str(r.image))
        for j,area in enumerate(np.bincount(lab.ravel())[1:],1):
            records[(r.patient,r.image,j)]=int(area)
    return np.array([records[k] for k in p.index])

def verify_original(p):
    check(len(p)==114 and p.index.get_level_values('patient').nunique()==23,'unexpected cohort')
    check(p.groupby(level='image').size().max()<=12,'pair cap violated')
    check(list(p.sum())==[88,113,33,111],'unexpected observed margins')

def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--manifest',type=Path,help='original unmodified idrid_test.csv with accessible file paths')
    a.add_argument('--study',type=Path,help='optional parent study directory with winners.json')
    a.add_argument('--fp',type=Path,help='optional per-view unmatched haemorrhage counts')
    a.add_argument('--seed',type=int,default=11,help='new reanalysis seed, independent of the historical seed')
    args=a.parse_args(argv)
    check(not args.out.exists(),'output directory must be new')
    r=args.run
    info={'resampling_seed':args.seed,'draws':10000,'unit':'source eye ID','inputs':{},
          'size':'unavailable','per_arm_fp':'unavailable','tie_check':'requires original heatmaps or replay'}
    f=r/'paired_views.csv'
    p=pivot(read(f))
    verify_original(p)
    info['inputs'][f.name]=sha(f)
    cells,stats,influence=summarize(p,args.seed)
    tables={'paired_cells':cells,'joint_bootstrap':stats,'influence':influence}
    protocol=None
    if (r/'protocol.json').is_file():
        f=r/'protocol.json'
        info['inputs'][f.name]=sha(f)
        protocol=json.loads(f.read_text())
        info['protocol']={k:protocol.get(k) for k in ('seed','canvas','pair_cap','bootstrap','scope')}
        tau=protocol['paired_thresholds']['haemorrhage']
        info['protocol']['tau']=tau
        check(protocol['pair_cap']==12 and 0<tau<1,'protocol mismatch')
    clean=None
    if (r/'clean_by_image.csv').is_file():
        f=r/'clean_by_image.csv'
        info['inputs'][f.name]=sha(f)
        clean=read(f).query("lesion=='haemorrhage' and model=='ma_replacement'")
        check(len(clean)==27 and clean.image.is_unique and list(clean[['annotated','hits','fp']].sum())==[536,144,59],'clean counts disagree')
        check(clean.cut.nunique()==1,'ambiguous clean threshold')
        if protocol: check(np.isclose(tau,clean.cut.iloc[0]),'different paired & clean thresholds')
        info['clean_cut']=float(clean.cut.iloc[0])
    if args.study:
        check(protocol is not None,'missing protocol')
        f=args.study/'winners.json'
        info['inputs'][f.name]=sha(f)
        w=json.loads(f.read_text())['red']
        cfg=args.study/'config.json'
        if cfg.exists():
            info['inputs'][cfg.name]=sha(cfg)
            opts=json.loads(cfg.read_text())['options']
            info['parent_config']={k:opts.get(k) for k in ('seed','patch','canvas','patches_per_eye','patch_batch','specialist_epochs','last','scratch','precision')}
            check(protocol['seed']==opts['seed'],'study seed differs from protocol')
        ck=args.study/Path(w['checkpoint']).name
        check(w['sha256'] in protocol['artifacts'].values(),'winner digest not present in protocol')
        info['red']={k:w.get(k) for k in ('arch','tune','last','sha256','score','trainable_stages')}
        info['red']['checkpoint_name']=ck.name
        if ck.is_file():
            check(sha(ck)==w['sha256'],'checkpoint digest mismatch')
            import torch
            meta=torch.load(ck,map_location='cpu',weights_only=True)
            check(meta['kind']=='red' and meta['arch']==w['arch'],'inconsistent red checkpoint')
            info['red'].update(network_width=int(meta['canvas']),patch=int(meta['patch']),hash_verified=True)
            if 'parent_config' in info:
                check(meta['canvas']==opts['canvas'] and meta['patch']==opts['patch'],'checkpoint dimensions do not match study')
        else: info["red"]["hash_verified"]=False
    if args.manifest:
        check(protocol is not None and clean is not None,'need protocol.json and clean_by_image.csv')
        area=mask_areas(args.manifest,protocol,clean,p)
        info['inputs']['manifest']=sha(args.manifest)
        # Exploratory relative area bins based on eligible lesions only. Keep tied areas together.
        q=np.quantile(area,[1/3,2/3],method='inverted_cdf')
        info['size']={'definition':'eligible area tertiles in squared canvas pixels, right inclusive','breaks':q.tolist()}
        rows=[]
        for k in range(3):
            part=p.iloc[np.searchsorted(q,area,side='left')==k]
            groups=part.index.get_level_values('patient').nunique()
            for j,l in [(0,2),(2,5)]:
                row=dict(bin=k+1,level=l,eyes=groups,n=len(part),target=int(part.iloc[:,j].sum()),nearby=int(part.iloc[:,j+1].sum()))
                if len(part):
                    row.update(target_pct=100*row['target']/len(part),nearby_pct=100*row['nearby']/len(part),
                               delta_pp=100*(row['target']-row['nearby'])/len(part))
                if groups>=2:
                    line=summarize(part,args.seed)[1].iloc[4+j//2]
                    row.update(ci_low=line.ci_low,ci_high=line.ci_high)
                rows.append(row)
        tables['size_strata']=pd.DataFrame(rows)
    if args.fp:
        data=read(args.fp)
        base=read(r/'paired_views.csv').query("lesion=='haemorrhage'")
        join=base[VIEW].merge(data[VIEW+['fp']],on=VIEW,how='outer',indicator=True,validate='one_to_one')
        check((join['_merge']=='both').all() and (join.fp>=0).all() and (join.fp%1==0).all(),'invalid FP sidecar')
        tables['fp_by_arm']=join.groupby(['level','arm']).fp.agg(views='size',false_positives='sum',fp_per_view='mean').reset_index()
        info['inputs']['fp']=sha(args.fp)
        info['per_arm_fp']='unmatched haemorrhage predictions per full perturbed view'
        info['tie_check']='See replay views for tie diagnostics.'
    args.out.mkdir(parents=True,exist_ok=False)
    for name,t in tables.items(): t.to_csv(args.out/(name+'.csv'),index=False)
    (args.out/'audit.json').write_text(json.dumps(info,indent=2))
    print(cells.to_string(index=False),stats.to_string(index=False),json.dumps(info,indent=2),sep='\n')

if __name__=='__main__': main()
