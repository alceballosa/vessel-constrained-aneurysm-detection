"""Check preprocessed scans against the grids the labels were made on (labels/scan_geometry.json).

Reports, per scan, a missing file or a different orientation, spacing (> 1e-4 mm) or shape.

Usage:
    python preprocessing/check_grid.py data/<dataset>/crop_0.4_compressed <dataset> [--geometry labels/scan_geometry.json]
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan_dir", type=Path)
    p.add_argument("dataset", help="key in scan_geometry.json, e.g. lia_internal_test")
    p.add_argument("--geometry", type=Path, default=Path("labels/scan_geometry.json"))
    args = p.parse_args()

    expected = json.loads(args.geometry.read_text())[args.dataset]
    bad = 0
    for uid, g in sorted(expected.items()):
        f = args.scan_dir / f"{uid}.nii.gz"
        if not f.exists():
            print(f"{uid}: missing")
            bad += 1
            continue
        img = nib.load(str(f))
        got = {"orientation": "".join(nib.aff2axcodes(img.affine)),
               "spacing": [float(z) for z in img.header.get_zooms()[:3]],
               "shape": list(img.shape[:3])}
        diffs = [k for k in ("orientation", "shape") if got[k] != g[k]]
        if np.abs(np.array(got["spacing"]) - np.array(g["spacing"])).max() > 1e-4:
            diffs.append("spacing")
        if diffs:
            print(f"{uid}: " + ", ".join(f"{k} {got[k]} (expected {g[k]})" for k in diffs))
            bad += 1
    print(f"{len(expected) - bad} / {len(expected)} scans match")


if __name__ == "__main__":
    main()
