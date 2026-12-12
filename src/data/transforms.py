"""Per-crop augmentations applied after the cropper.

A sample is a dict with image / vessel_seg (1, D, H, W), box centres `ctr` and sizes `size`
(N, 3) in crop voxels (z, y, x), classes `cls` (N,) and the crop's spacing factors (3,).
Intensity augmentations act on the normalised image and clip it to [-1, 1] grown to the crop's own
min / max.
"""

import random

import numpy as np
from scipy.ndimage import gaussian_filter


def _bounds(scan):
    """Clip range of the intensity augmentations: [-1, 1] grown to the crop's own min / max."""
    return min(-1.0, float(scan.min())), max(1.0, float(scan.max()))


class GaussianNoise:
    def __init__(self, p, std_range):
        self.p, self.std_range = p, std_range

    def __call__(self, scan):
        if random.random() > self.p:
            return scan
        std = random.uniform(*self.std_range)
        noise = np.random.normal(0, std, scan.shape).astype(scan.dtype)
        return np.clip(scan + noise, *_bounds(scan))


class GaussianBlur:
    def __init__(self, p, sigma_range):
        self.p, self.sigma_range = p, sigma_range

    def __call__(self, scan):
        if random.random() > self.p:
            return scan
        return gaussian_filter(scan, sigma=random.uniform(*self.sigma_range)).astype(scan.dtype)


class Brightness:
    def __init__(self, p, scale_range):
        self.p, self.scale_range = p, scale_range

    def __call__(self, scan):
        if random.random() > self.p:
            return scan
        return np.clip(scan * random.uniform(*self.scale_range), *_bounds(scan)).astype(scan.dtype)


class Contrast:
    def __init__(self, p, factor_range):
        self.p, self.factor_range = p, factor_range

    def __call__(self, scan):
        if random.random() > self.p:
            return scan
        factor = random.uniform(*self.factor_range)
        mean = scan.mean()
        return np.clip(mean + factor * (scan - mean), *_bounds(scan)).astype(scan.dtype)


class Gamma:
    """Gamma augmentation on the crop's intensity range mapped to [0, 1], keeping the mean and std;
    with probability p_invert the result is inverted over that range."""

    def __init__(self, p, gamma_range, p_invert):
        self.p, self.gamma_range, self.p_invert = p, gamma_range, p_invert

    def __call__(self, scan):
        if random.random() > self.p:
            return scan
        gamma = random.uniform(*self.gamma_range)
        invert = random.random() < self.p_invert
        mean, std = scan.mean(), scan.std()
        lo, hi = _bounds(scan)
        out = np.power(np.clip((scan - lo) / (hi - lo), 0.0, 1.0), gamma) * (hi - lo) + lo
        if std > 1e-8:
            new_std = out.std()
            if new_std > 1e-8:
                out = np.clip((out - out.mean()) / new_std * std + mean, lo, hi)
        if invert:
            out = lo + hi - out
        return out.astype(np.float32)


class IntensityAug:
    def __init__(self, aug):
        self.aug = aug

    def __call__(self, sample):
        sample["image"] = self.aug(sample["image"][0])[np.newaxis]
        return sample


class RandomFlip:
    """Flip each spatial axis with probability p."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        axes = [a for a in (-1, -2, -3) if random.random() < self.p]
        if axes:
            shape = sample["image"].shape
            sample["image"] = np.flip(sample["image"], axes).copy()
            sample["vessel_seg"] = np.flip(sample["vessel_seg"], axes).copy()
            ctr = sample["ctr"].copy()
            for a in axes:
                ctr[:, a] = shape[a] - 1 - ctr[:, a]
            sample["ctr"] = ctr
        return sample


class RandomTransposeXY:
    """Swap the two in-plane axes with probability p (boxes and spacing factors follow)."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        if random.random() < self.p:
            sample["image"] = np.transpose(sample["image"], (0, 1, 3, 2))
            sample["vessel_seg"] = np.transpose(sample["vessel_seg"], (0, 1, 3, 2))
            sample["ctr"] = sample["ctr"][:, [0, 2, 1]]
            if len(sample["size"]) > 0:
                sample["size"] = sample["size"][:, [0, 2, 1]]
            sample["spacing"] = np.asarray(sample["spacing"])[[0, 2, 1]]
        return sample


class FitToSize:
    """Pad (image -1, vessel 0) or crop a sample to exactly `size` voxels, shifting the boxes."""

    def __init__(self, size):
        self.size = list(size)

    def __call__(self, sample):
        shape = sample["image"].shape[1:]
        if list(shape) == self.size:
            return sample
        lo = [max(0, (s - t) // 2) for s, t in zip(shape, self.size)]
        image = sample["image"][:, lo[0]:lo[0] + self.size[0], lo[1]:lo[1] + self.size[1], lo[2]:lo[2] + self.size[2]]
        vessel = sample["vessel_seg"][:, lo[0]:lo[0] + self.size[0], lo[1]:lo[1] + self.size[1], lo[2]:lo[2] + self.size[2]]
        pad = [(0, 0)] + [((t - s) // 2, t - s - (t - s) // 2) for s, t in zip(image.shape[1:], self.size)]
        pad = [(max(a, 0), max(b, 0)) for a, b in pad]
        sample["image"] = np.pad(image, pad, constant_values=-1)
        sample["vessel_seg"] = np.pad(vessel, pad, constant_values=0)
        sample["ctr"] = sample["ctr"] - np.array(lo) + np.array([p[0] for p in pad[1:]])
        return sample


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


def build_train_transforms(cfg):
    ia = cfg.DETECTION.INTENSITY_AUG
    return Compose([
        IntensityAug(GaussianNoise(ia.NOISE_P, tuple(ia.NOISE_STD))),
        IntensityAug(GaussianBlur(ia.BLUR_P, tuple(ia.BLUR_SIGMA))),
        IntensityAug(Brightness(ia.BRIGHTNESS_P, tuple(ia.BRIGHTNESS_SCALE))),
        IntensityAug(Contrast(ia.CONTRAST_P, tuple(ia.CONTRAST_RANGE))),
        IntensityAug(Gamma(ia.GAMMA_P, tuple(ia.GAMMA_RANGE), ia.GAMMA_INVERT_P)),
        RandomFlip(p=0.5),
        RandomTransposeXY(p=0.5),
        FitToSize(cfg.DETECTION.DATA.PATCH_SIZE),
    ])
