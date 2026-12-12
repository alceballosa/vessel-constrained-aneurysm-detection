"""CTA artery / vein segmentation with DynaVessel (nnU-Net v2, Dataset241_Dyn) on the crop_0.4 grid.

Per scan:
  1. crop_0.4_compressed scan -> 0.468 mm isotropic (SimpleITK linear, size round(n * spacing / 0.468), int16).
  2. nnU-Net v2 sliding-window prediction (3d_fullres, fold all, checkpoint_best.pth, step 0.5, Gaussian weighting).
  3. Labels back onto the crop_0.4 grid with nearest-neighbour interpolation.
  4. Connected components of the vessel mask (artery or vein) whose centre of mass lies more than 120 mm from the
     largest component's centre of mass are removed.
  5. Written as uint8 (0 background, 1 artery, 2 vein) with the scan's header.

Usage (one GPU):
    python segmentation/dynavessel_cta.py data/<dataset>/crop_0.4_compressed data/<dataset>/crop_0.4_vessel \
        --model weights/dynavessel
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage

SEG_SPACING = 0.468
DISTANCE_MM = 120.0


def to_isotropic(image: sitk.Image, spacing: float = SEG_SPACING) -> sitk.Image:
    src = image.GetSpacing()
    if all(abs(s - spacing) < 1e-4 for s in src):
        return sitk.Image(image)
    size = [int(round(n * s / spacing)) for n, s in zip(image.GetSize(), src)]
    return sitk.Resample(image, size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(), [spacing] * 3,
                         image.GetDirection(), 0, image.GetPixelID())


def filter_distant_components(binary: np.ndarray, max_dist_voxels: float) -> np.ndarray:
    """Keep the largest 6-connected component and every component whose centre of mass (voxel units) lies within
    max_dist_voxels of the largest one's."""
    labels, n_cc = ndimage.label(binary)
    if n_cc <= 1:
        return binary
    nz = np.flatnonzero(labels)
    lab = labels.ravel()[nz]
    sizes = np.bincount(lab, minlength=n_cc + 1)[1:].astype(np.float64)
    coords = np.unravel_index(nz, labels.shape)
    coms = np.stack([np.bincount(lab, weights=c, minlength=n_cc + 1)[1:] for c in coords], 1) / sizes[:, None]
    largest = int(np.argmax(sizes))
    remove = np.linalg.norm(coms - coms[largest], axis=1) > max_dist_voxels
    remove[largest] = False
    keep = np.ones(n_cc + 1, np.uint8)
    keep[0] = 0
    keep[1:][remove] = 0
    return keep[labels]


def load_predictor(model_dir: Path, device: torch.device, fold: str = "all", step_size: float = 0.5):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    pred = nnUNetPredictor(tile_step_size=step_size, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=device.type == "cuda", device=device,
                           verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(model_dir), use_folds=(fold if fold == "all" else int(fold),),
                                              checkpoint_name="checkpoint_best.pth")
    return pred


def segment(pred, crop: sitk.Image) -> np.ndarray:
    """Returns the filtered label map as a (z, y, x) uint8 array on the grid of `crop`."""
    iso = to_isotropic(crop)
    data = sitk.GetArrayFromImage(iso).astype(np.float32)[None]
    seg = pred.predict_single_npy_array(data, {"spacing": list(iso.GetSpacing())[::-1]}, None, None, False)
    seg_img = sitk.GetImageFromArray(np.asarray(seg, dtype=np.uint8))
    seg_img.CopyInformation(iso)
    back = sitk.Resample(seg_img, crop, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    lab = sitk.GetArrayFromImage(back)
    # the distance is measured in voxels of the first (x) axis, components are found on the (x, y, z) array
    max_dist = DISTANCE_MM / float(np.float32(crop.GetSpacing()[0]))
    keep = filter_distant_components((lab > 0).astype(np.uint8).transpose(2, 1, 0), max_dist).transpose(2, 1, 0)
    return lab * keep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("in_dir", type=Path, help="data/<dataset>/crop_0.4_compressed")
    p.add_argument("out_dir", type=Path, help="data/<dataset>/crop_0.4_vessel")
    p.add_argument("--model", type=Path, default=Path("weights/dynavessel"), help="nnU-Net model folder")
    p.add_argument("--fold", default="all", help="fold_<fold>/checkpoint_best.pth inside the model folder")
    p.add_argument("--cases", nargs="*", help="only these file names (default: every *.nii.gz)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    files = sorted(args.in_dir.glob("*.nii.gz"))
    if args.cases:
        wanted = {c if c.endswith(".nii.gz") else c + ".nii.gz" for c in args.cases}
        files = [f for f in files if f.name in wanted]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred = load_predictor(args.model, torch.device(args.device), args.fold)
    print(f"{len(files)} scans -> {args.out_dir}")
    for f in files:
        dst = args.out_dir / f.name
        if dst.exists() and not args.overwrite:
            print(f"{f.name}: exists, skipped")
            continue
        crop = sitk.ReadImage(str(f))
        lab = segment(pred, crop)
        out = sitk.GetImageFromArray(lab.astype(np.uint8))
        out.CopyInformation(crop)
        tmp = dst.with_name(dst.name + ".tmp.nii.gz")
        sitk.WriteImage(out, str(tmp), useCompression=True)
        tmp.rename(dst)
        print(f"{f.name}: artery {int((lab == 1).sum())} vox, vein {int((lab == 2).sum())} vox", flush=True)


if __name__ == "__main__":
    main()
