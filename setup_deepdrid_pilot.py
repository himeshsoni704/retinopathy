"""Fetch missing assets and prepare eye-linked specialist manifests for the workstation pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

DEEPDRID_REV = "56d8af71319803150d0e7b90533e0918c7bf85ee"
LESIONS = dict(ma="MA", haemorrhage="HE", hard_exudate="EX", soft_exudate="SE")


def fetch(url, path, md5=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix+".part")
        print(f"Downloading {path.name}", flush=True)
        subprocess.run(["curl","--fail","--location","--retry","3","--continue-at","-",
                        "--output",str(temp),url],check=True)
        if md5 and checksum(temp)!=md5:
            raise ValueError(f"Checksum mismatch: {temp}")
        temp.replace(path)
    if md5 and checksum(path)!=md5:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"md5").hexdigest()


def index_files(paths, key):
    index = {}
    for path in sorted(paths):
        value = key(path)
        if value in index:
            raise ValueError(f"Ambiguous dataset files for {value}: {path} and {index[value]}")
        index[value] = path
    return index


def eye_key(stem):
    value = re.fullmatch(r"(?:idrid[_-]?)?0*(\d+)",stem.casefold())
    return f"IDRiD_{int(value[1]):02d}" if value else None


def extract_idrid(root):
    archive = fetch("https://zenodo.org/records/17219542/files/A.%20Segmentation.zip?download=1",
                    root/"downloads/IDRiD-Segmentation.zip","bdf5cd10b8b14d62e1178dda245cff60")
    out = root/"IDRiD/official-training"
    with ZipFile(archive) as source:
        seen = set()
        for member in source.infolist():
            parts = Path(member.filename).parts
            if not any("train" in p.casefold() for p in parts[:-1]) or "__MACOSX" in parts:
                continue
            name = parts[-1]
            if not re.fullmatch(r"IDRiD_\d+(?:_(?:MA|HE|EX|SE))?\.(?:jpg|jpeg|tif|tiff|png)",name,re.I):
                continue
            if name.casefold() in seen:
                raise ValueError(f"Duplicate IDRiD member: {name}")
            seen.add(name.casefold())
            target = out/name
            if target.exists() and target.stat().st_size==member.file_size:
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temp = target.with_suffix(".part")
            with source.open(member) as inp, temp.open("wb") as dest:
                shutil.copyfileobj(inp,dest)
            temp.replace(target)
    photos = index_files((p for p in out.glob("*") if eye_key(p.stem) and p.suffix.lower() in (".jpg",".jpeg",".png")),
                         lambda p:eye_key(p.stem))
    masks = index_files((p for p in out.glob("*") if re.fullmatch(r"IDRiD_\d+_(MA|HE|EX|SE)",p.stem,re.I)),
                        lambda p:(eye_key(p.stem.rsplit("_",1)[0]),p.stem.rsplit("_",1)[1].upper()))
    if len(photos)!=54 or not all(any(k==code for _,k in masks) for code in LESIONS.values()):
        raise ValueError("Unexpected IDRiD release: expected 54 development photos and four lesion categories")
    return photos,masks


def extract_reta(root):
    with urlopen("https://api.figshare.com/v2/articles/16960855",timeout=60) as response:
        record = json.load(response)
    entries = [f for f in record["files"] if f["name"].casefold()=="images.rar"]
    if len(entries)!=1:
        raise ValueError("Expected images.rar in Figshare RETA release 16960855")
    entry = entries[0]
    url = entry.get("download_url")
    if not url:
        raise ValueError("Figshare RETA images.rar metadata is missing download_url")
    archive = fetch(url,root/"downloads/RETA-images.rar",entry.get("computed_md5"))
    out = root/"RETA"
    marker = out/".extracted"
    if not marker.exists():
        if not shutil.which("bsdtar"):
            raise RuntimeError("Install libarchive-tools, which supplies bsdtar for RETA images.rar")
        out.mkdir(parents=True,exist_ok=True)
        subprocess.run(["bsdtar","-xf",str(archive),"-C",str(out)],check=True)
        marker.touch()
    def members(folder):
        return [p for p in out.rglob("*") if p.is_file() and p.parent.name.casefold()==folder
                and p.parent.parent.name.casefold()=="train" and p.suffix.lower() in (".jpg",".jpeg",".png",".tif")]
    photos = index_files(members("img"),lambda p:eye_key(p.stem))
    masks = index_files(members("vessel"),lambda p:eye_key(p.stem.removesuffix("_vessel")))
    if len(photos)!=54 or set(photos)!=set(masks) or None in photos:
        raise ValueError("Expected 54 matching IDRiD-named RETA train photos and vessel masks")
    return photos,masks


def save_csv(table, path):
    temp = path.with_suffix(".tmp")
    table.to_csv(temp,index=False)
    temp.replace(path)


def prepare_specialists(root):
    lesion_csv, vessel_csv = root/"lesion_annotations.csv", root/"reta_registered.csv"
    if lesion_csv.is_file() and vessel_csv.is_file():
        return
    if not lesion_csv.is_file():
        photos,masks = extract_idrid(root)
        if vessel_csv.is_file():
            verified = pd.read_csv(vessel_csv,dtype=str,keep_default_na=False)
            keys = verified.idrid_image.map(lambda s:eye_key(Path(s).stem))
            identity = dict(zip(keys,zip(verified.patient,verified.split)))
            if set(photos)!=set(identity):
                raise ValueError("Existing RETA CSV must cover the IDRiD development eyes to rebuild aligned lesion splits")
        else:
            rng = np.random.default_rng(42)
            eyes = sorted(photos)
            for _ in range(200):
                selection = set(rng.choice(eyes,11,replace=False))
                # Each specialist needs jointly annotated examples in both subsets.
                pairs = (("MA","HE"),("EX","SE"))
                if all(any(all((eye,k) in masks for k in pair) for eye in group)
                       for pair in pairs for group in (selection,set(eyes)-selection)):
                    break
            else:
                raise ValueError("Failed to build an eye-disjoint specialist development split")
            identity = {eye:(f"source-eye-{eye}","select" if eye in selection else "train") for eye in eyes}
            print("Using shared IDRiD eye identifiers for exploratory specialist splits.",flush=True)
        lesions = []
        for eye,photo in sorted(photos.items()):
            patient,split = identity[eye]
            row = dict(image=eye,patient=patient,split=split,path=str(photo))
            row.update({col:str(masks.get((eye,code),"")) for col,code in LESIONS.items()})
            lesions.append(row)
        save_csv(pd.DataFrame(lesions),lesion_csv)
    if not vessel_csv.is_file():
        photos,masks = extract_reta(root)
        annotations = pd.read_csv(lesion_csv,dtype=str,keep_default_na=False)
        annotations["eye"] = annotations.image.map(lambda s:eye_key(Path(s).stem))
        if annotations.eye.isna().any() or annotations.eye.duplicated().any() or not set(annotations.eye)<=set(photos):
            raise ValueError("IDRiD CSV needs unique source image IDs from the RETA training set")
        vessels = []
        for row in annotations.itertuples():
            photo,mask = photos[row.eye],masks[row.eye]
            with Image.open(photo) as im, Image.open(mask) as label:
                if im.size!=label.size:
                    raise ValueError(f"Unregistered RETA mask: {mask}")
            vessels.append(dict(image=f"RETA-{row.eye}",idrid_image=row.image,
                                patient=row.patient,split=row.split,path=str(photo),vessel=str(mask)))
        save_csv(pd.DataFrame(vessels),vessel_csv)


def setup(root):
    root.mkdir(parents=True,exist_ok=True)
    deep = root/"DeepDRiD"
    if not deep.exists():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout",
                        "https://github.com/deepdrdoc/DeepDRiD.git",str(deep)],check=True)
    regular = deep/"regular_fundus_images"
    names = ("regular-fundus-training","regular-fundus-validation")
    if not all((regular/name/(name+".csv")).is_file() for name in names):
        subprocess.run(["git","-C",str(deep),"sparse-checkout","set",*(f"regular_fundus_images/{n}" for n in names)],check=True)
        subprocess.run(["git","-C",str(deep),"checkout","--detach",DEEPDRID_REV],check=True)
    prepare_specialists(root)
    weights = root/"RETFound_mae_natureCFP.pth"
    if not weights.is_file():
        from huggingface_hub import get_token, hf_hub_download, login
        if not get_token() and sys.stdin.isatty():
            login()
        hf_hub_download(repo_id="YukunZhou/RETFound_mae_natureCFP",filename=weights.name,local_dir=root)
    print(f"Inputs prepared in {root}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    setup(parser.parse_args().data.expanduser().resolve())
