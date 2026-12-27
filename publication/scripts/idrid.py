"""Read the IDRiD segmentation subset from a local copy and build the canvases used in the study."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG = json.loads((ROOT / "publication/configs/study_protocol.json").read_text())
SELECT, EXCLUDED = set(CONFIG["data"]["selection_ids"]), set(CONFIG["data"]["excluded_ids"])
DEVELOPMENT = [k for k in range(1, 55) if k not in EXCLUDED]
TEST = list(range(55, 82))


def locate(folder):
    """Map each photograph number to its files. Works with the original or a flat folder layout."""
    found = {}
    for path in sorted(Path(folder).rglob("IDRiD_*")):
        parts = path.stem.split("_")
        if len(parts) in (2, 3) and parts[1].isdigit() and path.suffix.lower() in (".jpg", ".tif"):
            found.setdefault(int(parts[1]), {})[parts[2] if len(parts) == 3 else "image"] = path
    return found


def validate(folder):
    """List every problem that would stop the study from being rerun on this copy."""
    found, problems = locate(folder), []
    for k in range(1, 82):
        files = found.get(k, {})
        if "image" not in files:
            problems.append(f"photograph {k:02d} is missing")
        elif "HE" not in files and k not in EXCLUDED:
            problems.append(f"haemorrhage mask {k:02d} is missing")
    return problems


def canvas(files, k):
    """The 1536-pixel photograph and its (microaneurysm, haemorrhage) masks."""
    from dr.blur_evidence import canonical
    row = pd.Series(dict(image=f"IDRID_{k:02}", path=str(files["image"]), ma=str(files.get("MA", "-")),
                         haemorrhage=str(files.get("HE", "-"))))
    return canonical(row, Path("/"), CONFIG["preprocessing"]["canvas"], {})


def components(mask):
    return ndi.label(np.asarray(mask, bool))
