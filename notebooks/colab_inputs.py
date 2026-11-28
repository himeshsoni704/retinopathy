"""Stage the EyeQ subset, IDRiD segmentation and optional RETFound weights on Drive."""
from bisect import bisect_right
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


def copy_to(stream, dest):
    """A partial transfer never becomes a dataset input."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as tmp:
        path = Path(tmp.name)
        try:
            shutil.copyfileobj(stream, tmp, 1024*1024)
            tmp.close()
            os.replace(path, dest)
        finally:
            path.unlink(missing_ok=True)


def download(url, dest):
    with urlopen(url, timeout=180) as stream:
        copy_to(stream, dest)


class Volumes(io.RawIOBase):
    """Read a ZIP split into numbered byte chunks without a second joined archive."""
    def __init__(self, parts):
        self.parts = parts
        self.ends = []
        total = 0
        for part in parts:
            total += part.stat().st_size
            self.ends.append(total)
        self.pos = 0
        self.part = None
        self.handle = None

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = max(0, (0, self.pos, self.ends[-1])[whence]+offset)
        return self.pos

    def read(self, size=-1):
        left = self.ends[-1]-self.pos
        remaining = left if size<0 else min(size,left)
        chunks = []
        while remaining>0:
            i = bisect_right(self.ends,self.pos)
            if self.part != i:
                if self.handle:
                    self.handle.close()
                self.handle = self.parts[i].open("rb")
                self.part = i
            self.handle.seek(self.pos-(self.ends[i-1] if i else 0))
            block = self.handle.read(min(remaining,self.ends[i]-self.pos))
            if not block:
                raise IOError("Truncated archive part")
            chunks.append(block)
            remaining -= len(block)
            self.pos += len(block)
        return b"".join(chunks)

    def close(self):
        if self.handle:
            self.handle.close()
        super().close()


def direct_competition(raw):
    """Keep the original ZIP and materialise only image archive volumes on Drive."""
    import subprocess
    from getpass import getpass
    from urllib.parse import urlsplit

    raw.mkdir(parents=True,exist_ok=True)
    bundle = raw.parent/"diabetic-retinopathy-detection.zip"
    if not bundle.exists():
        url = getpass("Paste the complete signed EyePACS download URL (hidden): ").strip()
        address = urlsplit(url)
        if address.scheme!="https" or address.hostname!="storage.googleapis.com" or not address.path.startswith("/kaggle-competitions-data/"):
            raise ValueError("Expected the Google Storage HTTPS address from Kaggle Download All")
        partial = bundle.with_suffix(".zip.part")
        # Never echo the bearer URL in notebook output or exception text.
        result = subprocess.run(["curl","--fail","--silent","--show-error","--retry","3","--continue-at","-",
                                 "--output",str(partial),url])
        if result.returncode:
            raise RuntimeError(f"Transfer failed (curl {result.returncode}); partial bytes retained. For HTTP 403 obtain a fresh link.")
        with ZipFile(partial):
            pass
        partial.replace(bundle)
    seen = set()
    with ZipFile(bundle) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if not re.fullmatch(r"(train|test)\.zip(?:\.\d+)?|[\w.-]+_(left|right)\.jpe?g",name,re.I):
                continue
            if name in seen:
                raise ValueError(f"Ambiguous competition bundle member: {name}")
            seen.add(name)
            target = raw/name
            if target.is_file() and target.stat().st_size==member.file_size:
                continue
            with archive.open(member) as src:
                copy_to(src,target)
    if not seen:
        raise ValueError("No train/test image ZIP volumes or eye photos in supplied bundle")
    return raw


def stage_eyes(root, images, labels, direct=False):
    wanted = set()
    for path in labels:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = row["image"]
                if not re.fullmatch(r"[\w.-]+",name) or name in {".",".."} or name in wanted:
                    raise ValueError(f"Invalid or duplicate EyeQ filename: {name}")
                wanted.add(name)
    if not wanted:
        raise ValueError("Empty EyeQ labels")
    existing = {p.name for p in images.rglob("*") if p.is_file() and p.stat().st_size}
    missing = wanted-existing
    if not missing:
        return
    raw = root/"downloads"/"eyepacs"
    raw.parent.mkdir(parents=True,exist_ok=True)
    if direct:
        folder = direct_competition(raw)
    else:
        import kagglehub
        folder = Path(kagglehub.competition_download("diabetic-retinopathy-detection",output_dir=str(raw)))
    print("Path to competition files:", folder, flush=True)
    inputs = list(folder.rglob("*")) if folder.is_dir() else [folder]
    seen = set()
    def consume(name, opener):
        if name not in wanted:
            return
        if name in seen:
            raise ValueError(f"Ambiguous EyePACS source: {name}")
        seen.add(name)
        if name in missing:
            with opener() as src:
                copy_to(src,images/name)
            missing.remove(name)
    groups = {}
    for p in inputs:
        if not p.is_file():
            continue
        consume(p.name,lambda: p.open("rb"))
        m = re.fullmatch(r"(train|test)\.zip(?:\.(\d+))?",p.name,re.I)
        if m:
            groups.setdefault((p.parent,m[1].lower()),[]).append((int(m[2] or 0),p))
    for group, entries in groups.items():
        entries.sort()
        indexes = [i for i,_ in entries]
        if indexes != [0] and indexes != list(range(1,len(entries)+1)):
            raise ValueError(f"Incomplete or mixed ZIP parts: {group}")
        with Volumes([p for _,p in entries]) as stream, ZipFile(stream) as archive:
            for entry in archive.infolist():
                consume(Path(entry.filename).name,lambda: archive.open(entry))
    if missing:
        raise ValueError(f"{len(missing)} EyeQ images missing after extraction. Examples: {sorted(missing)[:5]}")


def idrid(root, annotations):
    """Use expert masks plus a verified development-patient map when supplied."""
    if annotations.is_file():
        return
    base = root/"data"/"IDRiD"
    z = root/"downloads"/"IDRiD-Segmentation.zip"
    if not z.is_file():
        download("https://zenodo.org/records/17219542/files/A.%20Segmentation.zip?download=1",z)
    with z.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!="bdf5cd10b8b14d62e1178dda245cff60":
            raise ValueError(f"IDRiD checksum mismatch; move the damaged file and retry: {z}")
    photos, masks = {}, {}
    with ZipFile(z) as archive:
        for entry in archive.infolist():
            parts = Path(entry.filename).parts
            if "__MACOSX" in parts or any("test" in p.lower() for p in parts[:-1]):
                continue
            name = parts[-1]
            m = re.fullmatch(r"(IDRiD_\d+)(?:_(MA|HE|EX|SE))?\.(jpg|jpeg|tif|tiff|png)",name,re.I)
            if not m:
                continue
            eye, kind = m[1].lower(), (m[2] or "").upper()
            table, key = (masks,(eye,kind)) if kind else (photos,eye)
            if key in table:
                raise ValueError(f"Ambiguous IDRiD source: {name}")
            dest = base/("masks" if kind else "images")/name
            if not dest.is_file() or dest.stat().st_size!=entry.file_size:
                with archive.open(entry) as src:
                    copy_to(src,dest)
            table[key] = dest.resolve()
    if not photos or not masks:
        raise ValueError("No development photographs or lesion masks in IDRiD archive")
    mapping = root/"data"/"idrid_patients.csv"
    if not mapping.exists():
        template = base/"patient_map_template.csv"
        if not template.exists():
            with template.open("x",newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image","patient","split"])
                writer.writerows((p.stem,"","") for p in sorted(photos.values()))
        raise FileNotFoundError(f"Downloads ready. Fill {template} with verified patient IDs and train/select assignments, save as {mapping}, then rerun.")
    rows, seen, patients = [],set(),{}
    with mapping.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            eye = Path(row["image"].strip()).stem.lower()
            patient,split = row["patient"].strip(),row["split"].strip()
            if eye not in photos or eye in seen or not patient or split not in {"train","select"} or patients.setdefault(patient,split)!=split:
                raise ValueError(f"Invalid development mapping for {eye}")
            seen.add(eye)
            rows.append([photos[eye].stem,patient,split,str(photos[eye]),*[str(masks.get((eye,k),"")) for k in ("MA","HE","EX","SE")]])
    if set(patients.values())!={"train","select"}:
        raise ValueError("Both train and select patients required")
    buffer=io.StringIO(newline="")
    w=csv.writer(buffer)
    w.writerow(["image","patient","split","path","ma","haemorrhage","hard_exudate","soft_exudate"])
    w.writerows(rows)
    copy_to(io.BytesIO(buffer.getvalue().encode()),annotations)


def stage_inputs(root, images, labels, annotations, weights=None, direct=False):
    for dest in labels:
        if not dest.is_file():
            download("https://raw.githubusercontent.com/HzFu/EyeQ/master/data/"+dest.name,dest)
    if weights is not None and not weights.is_file():
        from google.colab import userdata
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id="YukunZhou/RETFound_mae_natureCFP",filename=weights.name,
                        token=userdata.get("HF_TOKEN"),local_dir=str(weights.parent))
    stage_eyes(root, images, labels, direct)
    idrid(root, annotations)
