"""N4 bias-field correction of MRA scans (the COSTA input).

Per scan (SimpleITK, one thread): float32, Otsu foreground mask, N4 fitted on a 4x shrunk copy with
[50, 50, 30, 20] iterations, corrected image = exp(log(image) - log bias field) at full resolution.

Usage:
    python segmentation/n4_mra.py data/<dataset>/crop_0.4_compressed <work>/n4 [-j 8]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import SimpleITK as sitk


def n4(args):
    src, dst = args
    if dst.exists():
        return f"{src.name}: exists, skipped"
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    image = sitk.ReadImage(str(src), sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])
    corrector.Execute(sitk.Shrink(image, [4] * 3), sitk.Shrink(mask, [4] * 3))
    log_bias = corrector.GetLogBiasFieldAsImage(image)
    sitk.WriteImage(sitk.Exp(sitk.Log(image) - log_bias), str(dst))
    return f"{src.name}: ok"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("in_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("-j", "--workers", type=int, default=8)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(f, args.out_dir / f.name) for f in sorted(args.in_dir.glob("*.nii.gz"))]
    with Pool(max(1, args.workers)) as pool:
        for r in pool.imap(n4, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
