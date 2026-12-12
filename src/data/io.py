"""Reading volumes and labels, intensity normalisation and artery dilation."""

import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import binary_dilation


def image_path(cfg, dataset, uid):
    return os.path.join(cfg.DATA.ROOT, dataset, cfg.DATA.IMAGE_SUBDIR, f"{uid}.nii.gz")


def vessel_path(cfg, dataset, uid):
    return os.path.join(cfg.DATA.ROOT, dataset, cfg.DATA.VESSEL_SUBDIR, f"{uid}.nii.gz")


def is_mra(cfg, dataset):
    return dataset in list(cfg.DATA.MRA_SETS)


def read_scan_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def read_boxes(csv_path):
    """Label CSV (seriesuid, coordX, coordY, coordZ, w, h, d; array-axis voxels) ->
    {uid: (centres (N, 3), sizes (N, 3))}, both in (z, y, x) = reversed (X, Y, Z) order."""
    df = pd.read_csv(csv_path, dtype={"seriesuid": str})
    boxes = {}
    for uid, g in df.groupby("seriesuid", sort=False):
        loc = g[["coordX", "coordY", "coordZ"]].to_numpy(np.float32)[:, ::-1]
        size = g[["w", "h", "d"]].to_numpy(np.float32)[:, ::-1]
        boxes[uid] = (np.ascontiguousarray(loc), np.ascontiguousarray(size))
    return boxes


def read_volume(path):
    """NIfTI -> (array indexed [z, y, x] (SimpleITK order), spacing (z, y, x))."""
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img), tuple(img.GetSpacing()[::-1])


def normalize_cta(image, window):
    """Clip to the HU window, then z-score with the volume's own mean / std."""
    return normalize_mra(np.clip(image, *window))


def normalize_mra(image):
    return (image - image.mean()) / max(float(image.std()), 1e-6)


def dilate_arteries(vessel, radius):
    """Grow label 1 by a Euclidean ball of `radius` voxels into background (label 0) only."""
    if radius <= 0:
        return vessel
    r = int(radius)
    zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    ball = (zz ** 2 + yy ** 2 + xx ** 2) <= radius ** 2
    fill = binary_dilation(vessel == 1, structure=ball) & (vessel == 0)
    vessel = vessel.copy()
    vessel[fill] = 1
    return vessel


def vessel_bbox_crop(image, vessel, margin):
    """Cut both arrays to the bounding box of vessel > 0 plus `margin`; returns them and the crop origin."""
    nz = vessel > 0
    if not nz.any():
        return image, vessel, np.zeros(3, dtype=np.int64)
    lo, hi = [], []
    for ax in range(3):
        idx = np.where(nz.any(axis=tuple(i for i in range(3) if i != ax)))[0]
        lo.append(max(int(idx[0]) - margin, 0))
        hi.append(min(int(idx[-1]) + margin + 1, vessel.shape[ax]))
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    return np.ascontiguousarray(image[sl]), np.ascontiguousarray(vessel[sl]), np.array(lo, dtype=np.int64)


def load_case(cfg, dataset, uid, train=False, rng=None):
    """Image (normalised float32) and vessel labels (uint8, arteries dilated), both (D, H, W).

    train=True applies the training-only steps: CTA volumes are cut to the vessel bounding box
    (CTA_TRAIN_BBOX_MARGIN) and clipped to the window, then shifted by a random HU offset.
    Returns image, vessel, crop origin (z, y, x) and spacing.
    """
    image, spacing = read_volume(image_path(cfg, dataset, uid))
    vessel, _ = read_volume(vessel_path(cfg, dataset, uid))
    image = image.astype(np.float32)
    vessel = np.rint(vessel).astype(np.uint8)
    origin = np.zeros(3, dtype=np.int64)
    mra = is_mra(cfg, dataset)

    if train and not mra:
        if cfg.DATA.CTA_TRAIN_BBOX_MARGIN >= 0:
            image, vessel, origin = vessel_bbox_crop(image, vessel, int(cfg.DATA.CTA_TRAIN_BBOX_MARGIN))
        image = np.clip(image, *cfg.DATA.CTA_WINDOW)
    vessel = dilate_arteries(vessel, cfg.DATA.ARTERY_DILATION)

    if mra:
        image = normalize_mra(image)
    else:
        if train and rng is not None:
            hs = cfg.DETECTION.HU_SHIFT
            if rng.rand() < hs.P:
                image = image + float(rng.uniform(*hs.RANGE))
        image = normalize_cta(image, list(cfg.DATA.CTA_WINDOW))
    return image.astype(np.float32), vessel, origin, spacing
