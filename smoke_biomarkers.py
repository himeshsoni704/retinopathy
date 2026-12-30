from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import argparse
import json
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Run a CPU-only synthetic specialist, fusion and routing smoke test")
    parser.add_argument("--out", required=True)
    d = Path(parser.parse_args().out).resolve()
    d.mkdir(parents=True, exist_ok=False)
    rng=np.random.default_rng(8)
    rows=[]
    for split in ['train','select','cal','fit','policy','test']:
        for i in range(40 if split == 'fit' else 10):
            name=f'{split}-{i}'
            p=d/(name+'.png')
            a=rng.integers(25,210,(64,64,3),dtype='uint8')
            Image.fromarray(a).save(p)
            rows.append(dict(image=name,path=p.name,patient=name,split=split,grade=i%5,quality=0 if i<5 else 1+i%2))
    pd.DataFrame(rows).to_csv(d/'manifest.csv',index=False)
    ann=[]
    for r in rows:
        if r['split'] not in ('train','select'):continue
        mask=np.zeros((64,64),np.uint8)
        mask[9:15,8:13]=255
        p=d/(r['image']+'-mask.png')
        Image.fromarray(mask).save(p)
        ann.append(dict(**r,ma=p.name,haemorrhage=p.name,hard_exudate=p.name,soft_exudate=p.name,vessel=p.name))
    pd.DataFrame(ann).to_csv(d/'annotations.csv',index=False)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    run = d/"run"
    command = [sys.executable, str(Path(__file__).with_name("run_biomarkers.py")),
               "--manifest", d/"manifest.csv", "--annotations", d/"annotations.csv", "--out", run,
               "--archs","r18","--specialists","red","bright","vessel","--red-archs","compact",
               "--bright-archs","googlenet","--vessel-archs","r18","--augmentation","conditioned",
               "--grade-eligibility","good","all-labeled","--shuffle-control","--presence-threshold","0","--scratch","--size","32","--canvas","64","--patch","32",
               "--vessel-patch","64","--batch","5","--patch-batch","5","--workers","0","--epochs","1",
               "--specialist-epochs","1","--patches-per-eye","2","--device","cpu"]
    test_files = [d/r["path"] for r in rows if r["split"] == "test"]
    for path in test_files:
        path.rename(path.with_suffix(".held"))
    subprocess.run(command,check=True,env=env)
    assert len(pd.read_csv(run/"policy_selection.csv")) == 18
    assert (run/"selection.json").exists() and not list(run.rglob("test.csv"))
    for path in test_files:
        path.with_suffix(".held").rename(path)
    subprocess.run([sys.executable,"-m","dr.confirm","--run",run],check=True,env=env)
    arm = run/"r18-default-conditioned"/"red+bright+vessel"
    result = subprocess.run([sys.executable,"-m","dr.biomarker_predict","--arm",arm,"--image",d/"test-3.png",
                             "--device","cpu","--maps",d/"maps"],check=True,env=env,capture_output=True,text=True)
    prediction = json.loads(result.stdout)
    assert prediction["route"] in ("accept","review","retake")
    assert abs(sum(prediction["grade_probabilities"])-1)<1e-6
    report = pd.read_csv(run/"confirmation"/"reports"/"policies.csv")
    assert "P6" in set(report.policy)
    assert {"natural","synthetic"} <= set(report.group)
    assert (arm/"shuffled_policy_control.csv").is_file()
    assert len(list((d/"maps").glob("*.npz"))) == 3
    print("PASS: three specialists, donor replay, fusion, 18 development arms, frozen selection, routing and localization")


if __name__=="__main__":
    main()
