"""Run a compact DeepDRiD, IDRiD and RETA grading and deferral study."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from argparse import Namespace

import numpy as np
import pandas as pd


def prepare_deepdrid(labels, caps):
    """Use official validation for testing and retain the first view of each eye."""
    parts = []
    for index, source in enumerate(labels):
        raw = pd.read_csv(source, dtype={"patient_id": str, "image_id": str})
        fields = raw.image_id.str.extract(r"^(\d+)_([lr])([1-9][0-9]*)$")
        if fields.isna().any().any() or not fields[0].equals(raw.patient_id):
            raise ValueError(f"Unexpected image/patient IDs in {source}")
        grade = raw.left_eye_DR_Level.where(fields[1]=="l", raw.right_eye_DR_Level)
        quality = raw["Overall quality"]
        if not set(grade.dropna()) <= set(range(5)) or not set(quality.dropna()) <= {0,1}:
            raise ValueError(f"Invalid grade or quality in {source}")
        subset = source.parent.name
        data = pd.DataFrame(dict(image=raw.image_id,patient="deepdrid_"+raw.patient_id,
            eye=fields[1],view=fields[2],grade=grade,quality=quality.map({1:0,0:2})))
        data = data.dropna().sort_values("view").drop_duplicates(["patient","eye"])
        data["grade"] = data.grade.astype(int)
        data["quality"] = data.quality.astype(int)
        images = {}
        for image in source.parent.rglob("*"):
            if image.suffix.lower() in {".jpg",".jpeg",".png"} and image.is_file():
                if image.stem in images:
                    raise ValueError(f"Duplicate file stem in {subset}: {image.stem}")
                images[image.stem] = str(image.resolve())
        data["path"] = data.image.map(images)
        if data.path.isna().any():
            raise ValueError(f"Missing {subset} images: {data.loc[data.path.isna(),'image'].tolist()[:5]}")
        if index:
            data["split"] = "test"
        else:
            patients = data.groupby("patient").grade.max()
            rng = np.random.default_rng(42)
            roles = ("fusion","train","select","cal","fit","policy","train","train","train","train")
            assignment = {pid:roles[i%len(roles)] for _, group in patients.groupby(patients)
                          for i,pid in enumerate(rng.permutation(group.index))}
            data["split"] = data.patient.map(assignment)
        parts.append(data)
    cohort = pd.concat(parts,ignore_index=True)
    if cohort.image.duplicated().any() or cohort.groupby("patient").split.nunique().max() != 1:
        raise ValueError("Overlapping DeepDRiD partitions or duplicate image IDs")
    selected = []
    for split, cap in caps.items():
        group = cohort[cohort.split==split]
        strata = group.groupby("patient").grade.max()
        mandatory = strata.groupby(strata).sample(n=1,random_state=42).index
        rest = strata.drop(mandatory)
        ids = mandatory.append(rest.sample(min(cap-len(mandatory),len(rest)),random_state=42).index)
        selected.append(group[group.patient.isin(ids)])
    out = pd.concat(selected)[["image","patient","path","grade","quality","split"]]
    if set(out.split) != set(caps) or set(out.loc[out.split=="fusion","grade"]) != set(range(5)):
        raise ValueError("The selected cohort needs every split and all five grades for fusion")
    train = out[out.split=="train"]
    if set(train.quality)!={0,2} or set(train.loc[train.quality==0,"grade"])!=set(range(5)):
        raise ValueError("Training needs both quality labels and all five gradable DR grades")
    return out


def merge_annotations(lesions, vessels, out):
    """Check explicit same-eye links and resolve each CSV relative to its own folder."""
    frames = []
    for source, required in ((lesions,{"ma","haemorrhage","hard_exudate","soft_exudate"}),
                             (vessels,{"vessel","idrid_image"})):
        table = pd.read_csv(source,dtype=str,keep_default_na=False)
        if not (required|{"image","patient","split","path"}) <= set(table):
            raise ValueError(f"Missing annotation columns in {source}")
        for col in {"path","ma","haemorrhage","hard_exudate","soft_exudate","vessel"} & set(table):
            table[col] = [str((source.parent/p).resolve()) if p not in ("","-") else p for p in table[col]]
        if table.image.duplicated().any():
            raise ValueError(f"Duplicate image IDs in {source}")
        frames.append(table)
    lesions, vessels = frames
    link = vessels.idrid_image.map(lambda s: Path(s).stem.casefold())
    index = lesions.image.map(lambda s: Path(s).stem.casefold())
    if index.duplicated().any():
        raise ValueError("Ambiguous IDRiD image keys")
    for col in ("patient","split"):
        if not link.map(dict(zip(index,lesions[col]))).equals(vessels[col]):
            raise ValueError(f"RETA idrid_image must link to an IDRiD row with the same {col}")
    combined = pd.concat(frames,ignore_index=True).fillna("")
    if combined.image.duplicated().any() or combined.groupby("patient").split.nunique().max()!=1:
        raise ValueError("Duplicate specialist image IDs or inconsistent patient assignments")
    # If RETA uses the identical photo, share its mask on the same row.
    for row in vessels.itertuples():
        match = combined.index[(combined.path==row.path)&(combined.image!=row.image)]
        if len(match):
            if len(match)!=1 or combined.loc[match[0],"image"] != lesions.loc[index==Path(row.idrid_image).stem.casefold(),"image"].iloc[0]:
                raise ValueError("Ambiguous duplicate specialist image paths")
            combined.loc[match[0],"vessel"] = row.vessel
            combined = combined[combined.image!=row.image]
    tmp = out.with_suffix(".tmp")
    combined.to_csv(tmp,index=False)
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deepdrid","lesions","vessels","weights","out"):
        parser.add_argument("--"+name,type=lambda s:Path(s).expanduser().resolve(),required=True)
    parser.add_argument("--canvas",type=int,choices=(768,1024),default=768)
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--device",default="cuda")
    cli = parser.parse_args()
    import torch
    from dr.data import read_manifest
    from dr.specialists import annotation_rows, train_candidate, CANDIDATES, CHANNELS
    from dr.biomarker_fusion import GlobalViews, local_table, make_views, experiment
    from dr.confirm import freeze_selection, confirm
    from dr.training import digest
    from dr.runtime import environment
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this PyTorch environment")
    from dr.training import device_for
    cli.device = str(device_for(cli.device))
    OUT, WEIGHTS = cli.out, cli.weights
    ANN = OUT/"specialists.csv"
    LABELS = [cli.deepdrid/"regular_fundus_images"/f"regular-fundus-{split}"/f"regular-fundus-{split}.csv"
              for split in ("training","validation")]
    REV = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()

    def cmd(*args):
        subprocess.run([sys.executable,"-u",*map(str,args)],check=True)

    a = Namespace(annotations=str(ANN),retinal_weights=str(WEIGHTS),seed=11,split_seed=42,view_seed=42,
        canvas=cli.canvas,size=224,patch=256,vessel_patch=512,patch_batch=4,patches_per_eye=4,batch=cli.batch,
        accumulate=4,workers=cli.workers,device=cli.device,precision='auto',last=2,epochs=3,specialist_epochs=2,
        scratch=False,cache_dir=None,coverage=.9,test_mode='balanced-real',bootstrap=100,shuffle_control=False,
        specialists=['red','bright','vessel'],archs=['r50','vit','retfound'],specialist_tunes=['full'],
        global_tunes=['head'],augmentation=['random','conditioned'],grade_eligibility=['good'])
    a.grader_epochs = 2
    a.grader_seeds = [11]
    caps = dict(train=150, select=30, fusion=40, cal=30, fit=30, policy=30, test=70)
    def save(path, obj):
        tmp=path.with_name(path.name+'.tmp')
        tmp.write_text(json.dumps(obj,indent=2))
        tmp.replace(path)
    identity=dict(revision=REV,options=vars(a).copy(),images=str(cli.deepdrid),labels={str(p):digest(p) for p in LABELS},
                  annotations={str(p):digest(p) for p in (cli.lesions,cli.vessels)},patient_caps=caps,weights_sha256=digest(WEIGHTS))
    OUT.mkdir(exist_ok=True,parents=True)
    signature=OUT/'pilot-config.json'
    if signature.exists():
        if json.loads(signature.read_text())!=identity: raise ValueError('Settings or inputs changed. Choose a new study folder.')
    elif any(OUT.iterdir()): raise ValueError('Use a fresh output folder.')
    else: save(signature,identity)

    def stage(name, action):
        """Publish a stage only after it finishes. Retain interrupted attempts separately."""
        dest=OUT/name
        if (dest/'done.json').is_file(): return dest
        if dest.exists(): raise ValueError(f'Unexpected incomplete published stage: {dest}')
        work=OUT/('.attempt-'+name+'-'+uuid.uuid4().hex[:8])
        work.mkdir()
        import time
        started=time.monotonic()
        print('Starting',name,flush=True)
        epoch_file = OUT/'.epochs'/(name+'.pt')
        previous = os.environ.get('DR_STAGE_EPOCH_FILE')
        try:
            os.environ['DR_STAGE_EPOCH_FILE'] = str(epoch_file)
            action(work)
        finally:
            if previous is None: os.environ.pop('DR_STAGE_EPOCH_FILE',None)
            else: os.environ['DR_STAGE_EPOCH_FILE'] = previous
        save(work/'done.json',dict(gpu=environment(torch.device(a.device))["gpu"],last_attempt_seconds=time.monotonic()-started))
        work.rename(dest)
        print(f'Finished {name}: {(time.monotonic()-started)/60:.1f} min this attempt',flush=True)
        epoch_file.unlink(missing_ok=True)
        return dest

    def prepare(work):
        frame = prepare_deepdrid(LABELS, caps)
        frame.to_csv(work/'manifest.csv',index=False)
        print(frame.groupby(['split','quality']).size().to_string(),flush=True)
    prep=stage('preparation',prepare)
    frame=read_manifest(prep/'manifest.csv')
    # Confirmation expects the resolved development manifest at study root.
    def publish(source,target):
        import shutil
        if target.exists():
            if digest(source)!=digest(target): raise ValueError(f'Artifact mismatch: {target}')
        else:
            tmp=target.with_suffix(target.suffix+'.tmp')
            shutil.copyfile(source,tmp)
            tmp.replace(target)
    publish(prep/'manifest.csv',OUT/'development.csv')
    a.manifest=str(OUT/'development.csv')
    if not ANN.exists():
        merge_annotations(cli.lesions,cli.vessels,ANN)
    if not (OUT/'config.json').exists():
        save(OUT/'config.json',dict(options=vars(a).copy(),runtime=environment(torch.device(a.device))))
    rows={}
    for kind in a.specialists:
        r=annotation_rows(ANN,kind,frame)
        if set(r.split)!={'train','select'}: raise ValueError(f'Missing {kind} train/select patients')
        for col in ['path',*CHANNELS[kind]]:
            for p in set(r[col])-{'-'}:
                if not Path(p).is_file(): raise FileNotFoundError(p)
        rows[kind]=r
    all_rows=pd.concat(rows.values())
    if any(all_rows.groupby(k).split.nunique().max()>1 for k in ('patient','path','image')):
        raise ValueError('Specialist split conflict')

    results=[]; winners={}
    for kind,r in rows.items():
        for arch in CANDIDATES[kind]:
            for tune in a.specialist_tunes:
                name=f'{kind}-{arch}-{tune}'
                def specialist(work):
                    record=train_candidate(r,kind,arch,tune,a,work/(name+'.pt'))
                    record['checkpoint']=str(OUT/name/(name+'.pt'))
                    save(work/'metrics.json',record)
                d=stage(name,specialist)
                rec=json.loads((d/'metrics.json').read_text())
                results.append(rec)
                scores=pd.DataFrame(results)[['kind','arch','tune','score','trainable']]
                tmp=OUT/'specialist_live.tmp'
                scores.to_csv(tmp,index=False)
                tmp.replace(OUT/'specialist_live.csv')
                print(scores.to_string(index=False),flush=True)
                if kind not in winners or rec['score']>winners[kind]['score']: winners[kind]=rec
    save(OUT/'specialist_selection.json',results)
    for rec in winners.values():
        f=Path(rec['checkpoint'])
        publish(f,OUT/f.name)
    save(OUT/'winners.json',winners)

    common=['--manifest',a.manifest,'--device',a.device,'--batch',a.batch,'--seed',a.seed,'--workers',a.workers]
    training=[*common,'--precision',a.precision,'--size',a.size,'--epochs',a.epochs,'--accumulate',a.accumulate]
    for task in ('damage','quality'):
        def base(work):
            extra=['--corruption-size',a.canvas] if task=='damage' else []
            cmd('-m','dr','train',*training,'--task',task,'--out',work/(task+'.pt'),*extra)
        d=stage('train-'+task,base)
        publish(d/(task+'.pt'),OUT/(task+'.pt'))
    a.damage=str(OUT/'damage.pt'); a.quality=str(OUT/'quality.pt')
    profile=stage('donors',lambda w:cmd('-m','dr.conditioning',*common,'--checkpoint',a.damage,
        '--exposure-operator','dark','--noise-operator','noise','--presence-threshold',.5,'--out',w/'profile.json'))/'profile.json'

    local={}; views={}; auxiliary={}
    for split in ('fusion','cal','fit','policy'):
        photos=make_views(frame,split,a)
        views[split]=GlobalViews(photos,a.size)
        def extract(work):
            table=local_table(photos,[v['checkpoint'] for v in winners.values()],a)
            table.to_pickle(work/'local.pkl')
        d=stage('evidence-'+split,extract)
        local[split]=pd.read_pickle(d/'local.pkl')  # produced by this run

    ranking=[]
    metrics=['coverage_shortfall','missed_referable_rate','selective_risk','qwk','macro_f1']
    sort_keys=metrics[:4]+['arch','augmentation','arm']
    ascending=[True,True,True,False,True,True,True]
    for seed in a.grader_seeds:
        for arch in a.archs:
            for aug in a.augmentation:
                name=f'{arch}-head-{aug}-s{seed}'
                def grader(work):
                    flags=list(training)
                    flags[flags.index('--seed')+1]=seed
                    flags[flags.index('--epochs')+1]=a.grader_epochs
                    extra=['--robust','--corruption-size',a.canvas]
                    if aug=='conditioned':
                        extra+=['--condition-profile',profile,'--condition-checkpoint',a.damage]
                    if arch=='retfound':
                        extra+=['--retinal-weights',WEIGHTS]
                    cmd('-m','dr','train',*flags,'--task','grade','--grade-eligibility','good',
                        '--arch',arch,'--tune','head','--last',a.last,'--out',work/'grader.pt',*extra)
                ck=stage('train-'+name,grader)
                opts=Namespace(**vars(a))
                opts.graders=[str(ck/'grader.pt')]
                opts.seed=seed
                def fusion(work):
                    records=experiment(views,local,opts,work,{k:v['sha256'] for k,v in winners.items()},auxiliary)
                    for rec in records:
                        rec.update(experiment=name,arch=arch,augmentation=aug,seed=seed)
                    save(work/'ranking.json',records)
                dest=stage(name,fusion)
                ranking.extend(json.loads((dest/'ranking.json').read_text()))
                board=pd.DataFrame(ranking)
                tmp=OUT/'validation_live.tmp'
                board.to_csv(tmp,index=False)
                tmp.replace(OUT/'validation_live.csv')
                print('Development validation only. Completed graders:',board.experiment.nunique(),'/',len(a.grader_seeds)*len(a.archs)*len(a.augmentation))
                print(board.pivot(index=['arch','augmentation'],columns='arm',values='qwk').round(3).to_string(),flush=True)
    # Require a valid measurement on every seed for every selection metric.
    valid=board.dropna(subset=metrics[:4])
    groups=valid.groupby(['arch','augmentation','arm'])
    means=groups[metrics].mean().join(groups.seed.nunique().rename('seed_count')).reset_index()
    means=means[means.seed_count==len(a.grader_seeds)].sort_values(sort_keys,ascending=ascending)
    if means.empty: raise ValueError('No candidate with evaluable selection metrics on every seed')
    if not (OUT/'selection.json').exists():
        means.to_csv(OUT/'policy_selection.csv',index=False)
        best=means.iloc[0]
        winner=board[(board.arch==best.arch)&(board.augmentation==best.augmentation)&
                     (board.arm==best.arm)&(board.seed==a.seed)].iloc[0]
        publish(OUT/('train-'+winner.experiment)/'grader.pt',OUT/winner.experiment/'grader.pt')
        freeze_selection(OUT,OUT/winner.experiment/winner.arm,a.coverage)
    print(means.head(10).to_string(index=False),flush=True)

    if not (OUT/'confirmation').exists():
        confirm(OUT)
    reports=OUT/'confirmation/reports'
    print('Held-out reports:',reports)
    print(pd.read_csv(reports/'grading.csv').head().to_string(index=False),flush=True)


if __name__=="__main__":
    main()
