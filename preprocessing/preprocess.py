"""Resample a folder of NIfTI scans onto the 0.4 mm grids that the released labels index into.

Per scan (SimpleITK, same steps and order as the grids the labels were made on):
  1. Resample to 0.4 mm isotropic with linear interpolation, keeping the original origin and direction. The output
     size along each axis is int(size * spacing / 0.4). CTA only: a scan whose spacing is already within 0.01 mm of
     0.4 mm on every axis is kept as it is (its header keeps the source spacing, e.g. 0.390625 x 0.390625 x 0.399994).
  2. Crop to 425 axial slices (170 mm, last array axis): taller stacks lose their lowest (most inferior) slices.
     Scans with 425 slices or fewer are unchanged.
  3. CTA: set every voxel <= -512 HU to -512. Both modalities are rounded and stored as int16.

Output files keep the input file names, so file name = series uid of the label CSVs.

Usage:
    python preprocessing/preprocess.py data/<dataset>/og data/<dataset>/crop_0.4_compressed --modality cta [-j 8]
    python preprocessing/preprocess.py data/<dataset>/og data/<dataset>/crop_0.4_compressed --modality mra [-j 8]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SPACING = 0.4
N_SLICES = 425
CTA_FLOOR = -512


def resample(image: sitk.Image, keep_close: bool, spacing: float = SPACING) -> sitk.Image:
    src = np.array(image.GetSpacing(), dtype=float)
    if keep_close and np.abs(src - spacing).max() < 0.01:
        return image
    size = (np.array(image.GetSize()) / (spacing / src)).astype(int)
    f = sitk.ResampleImageFilter()
    f.SetReferenceImage(image)
    f.SetOutputSpacing([spacing] * 3)
    f.SetSize(size.tolist())
    f.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    f.SetInterpolator(sitk.sitkLinear)
    return f.Execute(image)


def keep_top_slices(image: sitk.Image, n: int = N_SLICES) -> sitk.Image:
    nz = image.GetSize()[2]
    if nz <= n:
        return image
    f = sitk.CropImageFilter()
    f.SetLowerBoundaryCropSize([0, 0, nz - n])
    f.SetUpperBoundaryCropSize([0, 0, 0])
    return f.Execute(image)


def finish(image: sitk.Image, modality: str) -> sitk.Image:
    arr = sitk.GetArrayFromImage(image)
    if modality == "cta":
        arr = np.maximum(arr, CTA_FLOOR)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.round(arr)
    arr = np.clip(arr, -32768, 32767).astype(np.int16)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out


def process(src: Path, dst: Path, modality: str, overwrite: bool = False) -> str:
    if dst.exists() and not overwrite:
        return f"{src.name}: exists, skipped"
    image = sitk.ReadImage(str(src))
    if image.GetDimension() != 3:
        return f"{src.name}: not 3D, skipped"
    out = finish(keep_top_slices(resample(image, keep_close=modality == "cta")), modality)
    tmp = dst.with_name(dst.name + ".tmp.nii.gz")
    sitk.WriteImage(out, str(tmp), useCompression=True)
    tmp.rename(dst)
    return f"{src.name}: {list(image.GetSize())} -> {list(out.GetSize())}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("og_dir", type=Path, help="folder of <uid>.nii.gz scans")
    p.add_argument("out_dir", type=Path, help="output folder, data/<dataset>/crop_0.4_compressed")
    p.add_argument("--modality", choices=["cta", "mra"], required=True)
    p.add_argument("--cases", nargs="*", help="only these file names (default: every *.nii.gz)")
    p.add_argument("-j", "--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    files = sorted(args.og_dir.glob("*.nii.gz"))
    if args.cases:
        wanted = {c if c.endswith(".nii.gz") else c + ".nii.gz" for c in args.cases}
        files = [f for f in files if f.name in wanted]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} scans -> {args.out_dir}")
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        jobs = [ex.submit(process, f, args.out_dir / f.name, args.modality, args.overwrite) for f in files]
        for j in jobs:
            print(j.result(), flush=True)


if __name__ == "__main__":
    main()
