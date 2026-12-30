"""Keep results of different runs apart, and never leave a half-written result behind."""
import hashlib
import json
import os
from pathlib import Path

RECORD = "run.settings"     # not *.json, so that it is never read as a result


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def write(path, text):
    """Write a file in one step. An interrupted run leaves the old file or none."""
    path = Path(path)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(text)
    part.replace(path)


def same_run(folder, results, **settings):
    """Stop if the folder holds results made with other settings. Interrupted runs continue only with the same ones.

    results: glob pattern of the files that an earlier run would have left.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    record, now = folder / RECORD, json.loads(json.dumps(settings, default=str))
    if record.exists():
        old = json.loads(record.read_text())
        changed = [k for k in sorted(old.keys() | now.keys()) if old.get(k) != now.get(k)]
        if changed:
            raise SystemExit(f"{folder} holds a run with other settings ({', '.join(changed)}). Use a new output folder.")
    elif any(folder.glob(results)):
        raise SystemExit(f"{folder} holds results without a record of their settings. Use a new output folder.")
    else:
        write(record, json.dumps(now, indent=1))
