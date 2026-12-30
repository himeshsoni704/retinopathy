#!/usr/bin/env python3
"""Single entry point.

  check      confirm the published tables are complete and unchanged
  tables     recompute the intervals from the per-image totals and compare with the stored tables
  robust     repeat the small-cluster checks with a million resamples and compare
  figures    redraw the figures from the tables
  data       check a local IDRiD copy (--data)
  report     write a provenance report
  all        check, tables, robust, figures and report

Inference with a detector is a separate command, evaluate_detector.py, because it needs the
IDRiD images and a checkpoint, and neither is distributed here.
"""
import argparse
import hashlib
import importlib.metadata as meta
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
MANIFEST = ROOT / "results/MANIFEST.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables():
    return {p.name: digest(p) for p in sorted((ROOT / "results").glob("*.csv"))}


def check():
    stored, now = json.loads(MANIFEST.read_text())["files"], tables()
    bad = sorted(k for k in stored.keys() | now.keys() if stored.get(k) != now.get(k))
    if bad:
        raise SystemExit("Tables differ from the manifest: " + ", ".join(bad))
    print(f"{len(now)} tables match the manifest")


def run(name, *args):
    subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, args)], check=True)


def version(name):
    try:
        return meta.version(name)
    except meta.PackageNotFoundError:
        return None


def report(out):
    def git(*args):
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
        return r.stdout.strip() or None
    data = dict(commit=git("rev-parse", "HEAD"), uncommitted_changes=bool(git("status", "--porcelain")), python=platform.python_version(),
                system=platform.system(), packages={k: version(k) for k in ("numpy", "scipy", "pandas", "matplotlib", "torch", "torchvision")},
                tables=tables(), scope="Statistics, tables and figures from stored results. Detector inference was not rerun.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps(data, indent=1))
    print("Wrote", out / "provenance.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "tables", "robust", "figures", "data", "report", "all"])
    p.add_argument("--data", help="Local IDRiD folder")
    p.add_argument("--out", type=Path, default=ROOT / "output", help="Where figures and the report go")
    a = p.parse_args()
    if a.step in ("check", "all"):
        check()
    if a.step in ("tables", "all"):
        run("reproduce_statistics.py", "--out", a.out / "recomputed")
    if a.step in ("robust", "all"):
        run("robust_inference.py", "--out", a.out / "recomputed/robust_intervals.csv")
    if a.step in ("figures", "all"):
        run("make_figures.py", "--out", a.out / "figures")
    if a.step == "data":
        if not a.data:
            p.error("--data is required")
        from idrid import validate
        problems = validate(a.data)
        print("\n".join(problems) or "81 photographs and 80 haemorrhage masks found")
        sys.exit(bool(problems))
    if a.step in ("report", "all"):
        report(a.out)


if __name__ == "__main__":
    main()
