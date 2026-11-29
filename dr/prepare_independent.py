"""Prepare the official IDRiD test and unused EyeQ/EyePACS patients."""
import argparse
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

IDRID = re.compile(r"(IDRiD_\d+)(?:_(MA|HE|EX|SE))?\.(jpg|jpeg|png|tif|tiff)", re.I)
EYE = r"^(\d+)_(?:left|right)$"


def extract(archive, member, destination):
    staging = destination.with_suffix(destination.suffix + ".partial")
    with archive.open(member) as source, staging.open("wb") as target:
        shutil.copyfileobj(source, target)
    with Image.open(staging) as image:
        image.load()
    staging.replace(destination)


def idrid_test(archive_path, out):
    folder = out / "idrid_test"
    folder.mkdir()
    photos, masks = {}, {}
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            p = Path(member.filename)
            if "__MACOSX" in p.parts or not any("testing" in part.lower() for part in p.parts[:-1]):
                continue
            match = IDRID.fullmatch(p.name)
            if not match:
                continue
            eye, lesion, _ = match.groups()
            eye = eye.upper()
            table, key = (masks, (eye, lesion.upper())) if lesion else (photos, eye)
            if key in table:
                raise ValueError(f"Duplicate official IDRiD test member: {p.name}")
            path = folder / p.name
            extract(archive, member, path)
            table[key] = str(path)
    if len(photos) != 27 or any((eye, "MA") not in masks or (eye, "EX") not in masks for eye in photos):
        raise ValueError("Expected the 27 official IDRiD test eyes, each with MA and hard-exudate masks")
    # The release identifies images, so record that the cluster key is an eye-ID proxy.
    return pd.DataFrame([
        dict(image=eye, patient=f"source-eye-{eye}", path=path, ma=masks[eye,"MA"],
             haemorrhage=masks.get((eye,"HE"), "-"), hard_exudate=masks[eye,"EX"],
             soft_exudate=masks.get((eye,"SE"), "-")) for eye, path in sorted(photos.items())
    ])


def pick_eyeq(labels, old_manifest, kaggle_grades, cap, seed):
    labels = labels.copy()
    labels["key"] = labels.image.map(lambda value: Path(value).stem.lower())
    labels["eye_patient"] = labels.key.str.extract(EYE, expand=False)
    old = old_manifest.image.map(lambda value: Path(value).stem.lower()).str.extract(EYE, expand=False)
    if (labels.eye_patient.isna().any() or old.isna().any() or labels.key.duplicated().any()
            or not set(labels.quality) <= {0, 1, 2} or not set(labels.DR_grade) <= set(range(5))):
        raise ValueError("Unexpected EyeQ labels or historical EyePACS manifest")
    labelled = labels.loc[~labels.eye_patient.isin(old) & labels.quality.isin([1, 2])]
    matched = labelled.merge(kaggle_grades, left_on="key", right_on="image", validate="one_to_one")
    if (matched.DR_grade != matched.level).any():
        raise ValueError("EyeQ and Kaggle grades differ for candidate photographs")
    patients = sorted(matched.eye_patient.unique())
    keep = np.random.default_rng(seed).permutation(patients)[:cap]
    matched = matched.loc[matched.eye_patient.isin(keep)].sort_values("key")
    if not {False, True} <= set(matched.level >= 2):
        raise ValueError("Unused EyePACS sample needs both referral classes")
    return matched


def eyeq_external(args, out):
    # Reuse the historical streaming reader for the competition's multipart ZIP.
    namespace = {"__name__": "archive_reader"}
    source = subprocess.check_output(
        ["git", "show", "origin/main:research50/extract_selected.py"], text=True)
    exec(compile(source, "research50/extract_selected.py", "exec"), namespace)
    folder = out / "eyeq_external"
    folder.mkdir()
    with ZipFile(args.eyepacs_archive) as outer:
        with ZipFile(io.BytesIO(outer.read("trainLabels.csv.zip"))) as inner:
            member = next(n for n in inner.namelist() if n.endswith(".csv"))
            grades = pd.read_csv(inner.open(member))
        selected = pick_eyeq(pd.read_csv(args.eyeq_labels),
                             pd.read_csv(args.prior_eyepacs, dtype={"image": str}),
                             grades, args.patients, args.seed)
        wanted = set(selected.key)
        parts = namespace["Parts"](outer, [f"train.zip.{i:03}" for i in range(1, 6)])
        try:
            with ZipFile(parts) as archive:
                entries = [(Path(i.filename).stem.lower(), i) for i in archive.infolist()
                           if Path(i.filename).suffix.lower() in {".jpg", ".jpeg"}
                           and Path(i.filename).stem.lower() in wanted]
                if len(entries) != len(wanted) or {key for key, _ in entries} != wanted:
                    raise ValueError("Missing or duplicate selected EyePACS images in archive")
                for i, (key, member) in enumerate(sorted(entries, key=lambda x:x[1].header_offset), 1):
                    extract(archive, member, folder / f"{key}.jpeg")
                    if i % 25 == 0 or i == len(entries):
                        print(f"Extracted and decoded {i}/{len(entries)} EyePACS images", flush=True)
        finally:
            for stream in parts.streams.values():
                stream.close()
            parts.close()
    return pd.DataFrame(dict(image=selected.key, patient="eyepacs_"+selected.eye_patient,
                             path=selected.key.map(lambda key: str(folder/f"{key}.jpeg")),
                             grade=selected.level, quality=selected.quality, split="external"))


def historical_eyeq(path, cap, seed):
    """Use originals from the old EyePACS test split for a cross-cohort check."""
    table = pd.read_csv(path, dtype={"image": str, "patient": str})
    table["eye_patient"] = table.image.map(lambda v: Path(v).stem.lower()).str.extract(EYE, expand=False)
    if table.eye_patient.isna().any() or table.groupby("eye_patient").split.nunique().max() != 1:
        raise ValueError("Historical EyePACS patients must have valid IDs and disjoint splits")
    test = table.loc[(table.split == "test") & table.quality.isin([1, 2]) & table.grade.between(0, 4)].copy()
    patients = sorted(test.eye_patient.unique())
    selected = np.random.default_rng(seed).permutation(patients)[:cap]
    test = test.loc[test.eye_patient.isin(selected)].sort_values("image")
    if set(test.grade >= 2) != {False, True}:
        raise ValueError("Historical test subset needs both referable and nonreferable images")
    test["path"] = test.path.map(lambda name: str((path.resolve().parent/name).resolve()))
    missing = [p for p in test.path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} selected original EyePACS images are missing, including {missing[0]}")
    return test.assign(split="external", patient="eyepacs_"+test.eye_patient)[
        ["image", "patient", "path", "grade", "quality", "split"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("idrid-archive", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    for name in ("eyepacs-archive", "eyeq-labels", "prior-eyepacs"):
        p.add_argument("--"+name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--historical-eyepacs-test", action="store_true")
    mode.add_argument("--idrid-only", action="store_true")
    p.add_argument("--patients", type=int, default=180)
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args()
    if args.patients < 1:
        p.error("--patients must be positive")
    required = ["idrid_archive"]
    if args.historical_eyepacs_test:
        required += ["prior_eyepacs"]
    elif not args.idrid_only:
        required += ["eyepacs_archive", "eyeq_labels", "prior_eyepacs"]
    for key in required:
        path = getattr(args, key)
        if path is None or not path.is_file():
            p.error(f"Missing {key}: {path}")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    idrid_test(args.idrid_archive, args.out).to_csv(args.out/"idrid_test.csv", index=False)
    if not args.idrid_only:
        table = (historical_eyeq(args.prior_eyepacs, args.patients, args.seed)
                 if args.historical_eyepacs_test else eyeq_external(args, args.out))
        table.to_csv(args.out/"eyeq_external.csv", index=False)
        note = ("Historical EyePACS test cohort previously analyzed by a different pipeline"
                if args.historical_eyepacs_test else "EyePACS patients outside the prior 50% cohort")
        (args.out/"eyeq_external.provenance.json").write_text(json.dumps(dict(
            source=note, historical_manifest=str(args.prior_eyepacs.resolve()),
            patients=table.patient.nunique(), images=len(table), seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
