"""Training crops: aneurysm-centred and random patches with random translation, rotation and
zoom, resampled with SimpleITK. Boxes are carried into each crop's voxel frame."""

import random

import numpy as np
import SimpleITK as sitk


class DetectionCropper:
    """Samples `sample_num` crops of `crop_size` voxels from one scan.

    With aneurysms present, ceil(sample_num * tp_ratio) crops are centred on aneurysms; the
    rest are drawn from a regular grid over the vessel envelope (the bounding box of the vessel
    mask grown by `envelope_margin` voxels; the whole volume when it is negative). With
    augmentation each crop is randomly translated (`rand_trans` voxels plus `trans_frac` of the
    crop size), rotated and zoomed; without it, crops are axis-aligned at the native spacing. A
    box is a target of a crop when `min_inside_frac` of its volume lies inside it (its centre
    when 0).
    """

    def __init__(self, crop_size, overlap, sample_num, tp_ratio,
                 rand_trans=None, rand_rot=None, rand_space=None, image_fill=-1.0,
                 envelope_margin=-1, trans_frac=0.0, min_inside_frac=0.0):
        self.crop_size = np.array(crop_size)
        self.overlap = np.array(overlap)
        self.sample_num = sample_num
        self.tp_ratio = tp_ratio
        self.rand_trans = None if rand_trans is None else np.array(rand_trans)
        self.rand_rot = None if rand_rot is None else np.array(rand_rot)
        self.rand_space = None if rand_space is None else np.array(rand_space)
        self.image_fill = image_fill
        self.envelope_margin = int(envelope_margin)
        self.trans_frac = float(trans_frac)
        self.min_inside_frac = float(min_inside_frac)

    def __call__(self, sample):
        """sample: image (D, H, W) float32, vessel_seg (D, H, W), all_loc / all_size (N, 3) in (z, y, x)
        voxels. Returns a list of crops with image / vessel_seg (1, d, h, w), ctr / size (M, 3) in crop
        voxels, cls (M,) and the per-axis spacing factor of the crop."""
        all_loc, all_size = sample["all_loc"], sample["all_size"]
        all_cls = np.zeros(len(all_loc), dtype=np.int64)
        shape = sample["image"].shape
        crop_size = self.crop_size.astype(float)
        overlap = self.overlap.astype(float)

        if len(all_loc) == 0:
            num_pos = 0
        elif self.sample_num > 1:
            num_pos = int(np.ceil(self.sample_num * self.tp_ratio))
        else:
            num_pos = np.random.choice([0, 1], p=[1 - self.tp_ratio, self.tp_ratio])
        num_rand = self.sample_num - num_pos

        stride = crop_size - overlap
        env_lo, env_ext = vessel_envelope(sample["vessel_seg"], shape, self.envelope_margin)
        ranges = [
            np.clip(np.arange(0, env_ext[a] - overlap[a], stride[a]) + crop_size[a] / 2,
                    a_max=env_ext[a] - crop_size[a] / 2, a_min=None) + env_lo[a]
            for a in range(3)
        ]
        grid = [np.array([z, y, x]) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        rand_idx = np.random.choice(len(grid), size=num_rand, replace=len(grid) < num_rand)
        rand_centers = np.array(grid)[rand_idx].reshape(-1, 3)

        if self.rand_trans is not None:
            instance_crop = all_loc + np.random.randint(low=-self.rand_trans, high=self.rand_trans, size=3)
        else:
            instance_crop = all_loc
        pos_idx = np.random.choice(len(instance_crop), size=num_pos, replace=True) if num_pos else []
        pos_centers = np.asarray(instance_crop, dtype=float).reshape(-1, 3)[pos_idx].reshape(-1, 3)
        centers = np.concatenate([pos_centers, rand_centers], axis=0)

        image_itk = sitk.GetImageFromArray(sample["image"])
        vessel_itk = sitk.GetImageFromArray(sample["vessel_seg"])
        crops = []
        for C in centers:
            matrix, space, ctr, size, cls = self.make_patch(C, crop_size, all_cls, all_loc, all_size)
            image = sitk.GetArrayFromImage(reorient(image_itk, matrix, list(space), sitk.sitkLinear, self.image_fill))
            vessel = sitk.GetArrayFromImage(reorient(vessel_itk, matrix, list(space), sitk.sitkNearestNeighbor, 0))
            if len(size) > 0:
                size = size / space
            crops.append({
                "image": image[None], "vessel_seg": vessel[None],
                "ctr": ctr, "size": size, "cls": cls, "spacing": space,
            })
        return crops

    def make_patch(self, C, crop_size, all_cls, all_loc, all_size):
        if self.rand_trans is not None:
            C = C + np.random.randint(low=-self.rand_trans, high=self.rand_trans, size=3)
        if self.trans_frac > 0:
            C = C + np.random.uniform(-1.0, 1.0, size=3) * self.trans_frac * crop_size
        O = C - crop_size / 2
        Z = O + np.array([crop_size[0] - 1, 0, 0])
        Y = O + np.array([0, crop_size[1] - 1, 0])
        X = O + np.array([0, 0, crop_size[2] - 1])
        matrix = np.array([O, X, Y, Z])
        if self.rand_rot is not None:
            matrix = rand_rot_coord(matrix, self.rand_rot, rot_center=C, p=0.8)
        if self.rand_space is not None and random.random() < 0.8:
            space = np.random.uniform(self.rand_space[0], self.rand_space[1], size=3)
        else:
            space = np.ones(3)

        O = matrix[0]
        for mark_idx, space_idx in [(1, 2), (2, 1), (3, 0)]:
            matrix[mark_idx] = O + (matrix[mark_idx] - O) * space[space_idx]
        matrix = matrix[:, ::-1]

        origin, to_index, patch_shape = patch_index_map(matrix, space)
        loc = np.asarray(all_loc, dtype=np.float64).reshape(-1, 3)
        loc_crop = ((loc[:, ::-1] - origin) @ to_index.T)[:, ::-1]
        inside = ((loc_crop <= patch_shape) & (loc_crop >= 0)).all(axis=1)
        if self.min_inside_frac > 0 and inside.size > 0:
            size_p = np.asarray(all_size, dtype=np.float64).reshape(-1, 3) / np.asarray(space, dtype=np.float64)
            lo, hi = loc_crop - size_p / 2, loc_crop + size_p / 2
            ext = np.asarray(patch_shape, dtype=np.float64).reshape(1, -1)
            vol_in = np.clip(np.minimum(hi, ext) - np.maximum(lo, 0.0), 0.0, None).prod(axis=1)
            inside = vol_in / np.clip(size_p.prod(axis=1), 1e-9, None) >= self.min_inside_frac
        if inside.size > 0:
            return matrix, space, loc_crop[inside], all_size[inside], all_cls[inside]
        return matrix, space, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64)


def vessel_envelope(vessel_seg, shape, margin):
    """(lo, extent) in voxels of the bounding box of vessel_seg > 0 grown by `margin` and clipped to
    the volume; the whole volume when the margin is negative or the mask is empty."""
    lo, hi = np.zeros(3), np.asarray(shape, dtype=np.float64)
    fg = np.asarray(vessel_seg) > 0
    if margin < 0 or not fg.any():
        return lo, hi
    for ax in range(3):
        idx = np.flatnonzero(fg.any(axis=tuple(a for a in range(3) if a != ax)))
        lo[ax] = max(int(idx[0]) - margin, 0)
        hi[ax] = min(int(idx[-1]) + margin + 1, shape[ax])
    return lo, hi - lo


def rotate_vecs_3d(vec, angle, axis):
    rad = np.deg2rad(angle)
    out = vec.copy()
    out[:, axis[0]] = vec[:, axis[0]] * np.cos(rad) - vec[:, axis[1]] * np.sin(rad)
    out[:, axis[1]] = vec[:, axis[0]] * np.sin(rad) + vec[:, axis[1]] * np.cos(rad)
    return out


def rand_rot_coord(coord, max_angles, rot_center, p):
    """Rotate the marker points about rot_center: per axis, with probability p, by U(-max, max) degrees."""
    params = []
    for max_angle, axes in zip(max_angles, [(-2, -1), (-3, -1), (-3, -2)]):
        if max_angle > 0 and random.random() < p:
            params.append((np.random.uniform(-max_angle, max_angle), axes))
    for angle, axes in params:
        coord = rotate_vecs_3d(coord - rot_center, angle, axes) + rot_center
    return coord


def patch_index_map(mark_matrix, spacing):
    """Affine map from the volume's (x, y, z) voxel frame to the crop's voxel frame, and the crop shape."""
    sp = np.asarray(spacing, dtype=np.float64)[::-1]
    m = np.asarray(mark_matrix, dtype=np.float64)
    origin = m[0]
    norms = np.array([np.linalg.norm(m[a] - origin) for a in (1, 2, 3)])
    step = np.stack([(m[a] - origin) / norms[a - 1] * sp[a - 1] for a in (1, 2, 3)], axis=1)
    to_index = np.linalg.inv(step)
    size = np.array([int(np.ceil(norms[a] / sp[a] + 0.5)) for a in range(3)])[::-1]
    return origin, to_index, size


def reorient(itk_img, mark_matrix, spacing, interp, default_pixel_value):
    """Resample the box spanned by the marker points (origin, x, y, z ends) at `spacing` (z, y, x)."""
    spacing = spacing[::-1]
    origin, x_mark, y_mark, z_mark = (np.array(mark_matrix[i]) for i in range(4))
    f = sitk.ResampleImageFilter()
    f.SetInterpolator(interp)
    f.SetOutputSpacing(spacing)
    axes = [(m - origin) / np.linalg.norm(m - origin) for m in (x_mark, y_mark, z_mark)]
    f.SetOutputDirection(np.stack(axes).transpose().reshape(-1).tolist())
    size = [int(np.ceil(np.linalg.norm(m - origin) / spacing[i] + 0.5)) for i, m in enumerate((x_mark, y_mark, z_mark))]
    f.SetDefaultPixelValue(default_pixel_value)
    f.SetOutputOrigin(mark_matrix[0])
    f.SetSize(size)
    f.SetOutputPixelType(itk_img.GetPixelID())
    return f.Execute(itk_img)
