"""Sliding-window split of a volume into overlapping patches, and the inverse box offsetting."""

import numpy as np
import torch
import torch.nn.functional as F


class Patches:
    """Patches as views into one padded (C, D, H, W) volume; materialised on demand."""

    def __init__(self, volume, boxes):
        self.volume = volume
        self.boxes = boxes

    def __len__(self):
        return len(self.boxes)

    def batch(self, indices, device=None, dtype=torch.float32):
        out = torch.stack([
            self.volume[:, sz:ez, sh:eh, sw:ew]
            for sz, ez, sh, eh, sw, ew in (self.boxes[int(i)] for i in indices)
        ])
        return out.to(device=device if device is not None else out.device, dtype=dtype)


class SplitComb:
    def __init__(self, crop_size, overlap):
        self.side_len = [c - o for c, o in zip(crop_size, overlap)]
        self.overlap = list(overlap)

    def split(self, data, pad_value=0.0):
        """(D, H, W) or (C, D, H, W) tensor -> (Patches, grid counts [nz, nh, nw], patch boxes).

        The volume is padded at the far end of every axis so that the patches tile it.
        """
        if data.ndim == 3:
            data = data[None]
        _, z, h, w = data.shape
        s, o = self.side_len, self.overlap
        nz, nh, nw = (int(np.ceil(float(n) / s[i])) for i, n in enumerate((z, h, w)))
        pad = (0, nw * s[2] + o[2] - w, 0, nh * s[1] + o[1] - h, 0, nz * s[0] + o[0] - z)
        data = F.pad(data, pad, mode="constant", value=pad_value)
        boxes = [
            [iz * s[0], (iz + 1) * s[0] + o[0], ih * s[1], (ih + 1) * s[1] + o[1], iw * s[2], (iw + 1) * s[2] + o[2]]
            for iz in range(nz) for ih in range(nh) for iw in range(nw)
        ]
        return Patches(data, boxes), [nz, nh, nw], boxes

    def combine(self, output, nzhw):
        """Shift per-patch detections (P, Q, 8) with columns (label, prob, z, y, x, ...) to volume voxels."""
        nz, nh, nw = nzhw
        idx = 0
        for iz in range(nz):
            for ih in range(nh):
                for iw in range(nw):
                    output[idx, :, 2] += iz * self.side_len[0]
                    output[idx, :, 3] += ih * self.side_len[1]
                    output[idx, :, 4] += iw * self.side_len[2]
                    idx += 1
        return output
