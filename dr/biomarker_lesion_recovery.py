"""Finish lesion evaluation from a locked shared-biomarker run without training."""
import argparse
import json
from pathlib import Path

from .attention_cache import atomic_json, checked_cache, records_hash
from .shared_biomarker import CHANNELS
from .shared_biomarker_data import annotations
from .shared_biomarker_eval import lesion_reports
from .shared_biomarker_train import restore
from .training import device_for, digest


def recover(run, device_name):
    original = json.loads((run/"provenance.json").read_text())
    checkpoint = run/"segmenter"/"best.pt"
    expected = json.loads((checkpoint.parent/"complete.json").read_text())["sha256"]
    if digest(checkpoint) != expected:
        raise ValueError("Locked segmenter changed")
    config = original["config"]
    if not config["lesion_test"]:
        raise ValueError("This run has no locked lesion test manifest")

    def locked_rows(key, files, **options):
        for file in files:
            path = Path(file).resolve()
            if digest(path) != original["files"].get(str(path)):
                raise ValueError(f"Locked annotation manifest changed: {path}")
        rows = annotations(files,**options)
        if records_hash(rows,CHANNELS) != original[key]:
            raise ValueError(f"Locked annotation inputs changed: {key}")
        return rows

    dev = locked_rows("segmentation",[config["annotations"],*config["extra_annotations"]])
    test = locked_rows("lesion_test",[config["lesion_test"]],
                       allowed=("test","external"),default_split="external")
    reports = run/"reports"/"lesion-recovery"
    checked_cache(reports,dict(segmenter_sha256=expected,segmentation=original["segmentation"],
                               lesion_test=original["lesion_test"],
                               geometry="native grid, zero score outside the image-derived crop"))
    if not (reports/"complete.json").is_file():
        device = device_for(device_name)
        model = restore(checkpoint,device)
        lesion_reports(model,dev[dev.split=="select"],test,argparse.Namespace(**config),device,reports)
        atomic_json(reports/"complete.json",{"evaluation_images":len(test)})
    print(f"Lesion reports: {reports}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--device",default="auto")
    args = parser.parse_args()
    recover(args.run.resolve(),args.device)
