"""Training / validation datasets, the batch sampler that keeps CTA and MRA scans in separate
batches, and the collate function."""

import math
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.cropper import DetectionCropper
from src.data.io import load_case, read_boxes, read_scan_list
from src.data.transforms import FitToSize, build_train_transforms


def split_holdout(uids, fraction, seed):
    """Deterministic (train, held-out) split of a scan list."""
    uids = sorted(uids)
    n_val = int(round(len(uids) * fraction))
    held = set(random.Random(seed).sample(uids, n_val)) if n_val > 0 else set()
    return [u for u in uids if u not in held], [u for u in uids if u in held]


class CropDataset(Dataset):
    """One item = SAMPLES_PER_SCAN crops of one scan of `dataset`, with their boxes.

    train=True: random translation / rotation / spacing, HU shift (CTA) and the per-crop
    augmentations. train=False: axis-aligned crops at the native spacing (validation loss).
    """

    def __init__(self, cfg, dataset, uids, train=True):
        self.cfg = cfg
        self.dataset = dataset
        self.uids = list(uids)
        self.train = train
        self.boxes = read_boxes(os.path.join(cfg.DATA.LABEL_DIR, "train", f"{dataset}.csv"))
        dcfg = cfg.DETECTION
        aug = dcfg.CROP_AUG
        self.cropper = DetectionCropper(
            crop_size=list(dcfg.DATA.PATCH_SIZE),
            overlap=list(dcfg.DATA.OVERLAP),
            sample_num=dcfg.DATA.SAMPLES_PER_SCAN,
            tp_ratio=dcfg.DATA.TP_RATIO,
            rand_trans=list(aug.TRANSLATION) if train else None,
            rand_rot=list(aug.ROTATION) if train else None,
            rand_space=list(aug.SPACING) if train else None,
            envelope_margin=dcfg.DATA.ENVELOPE_MARGIN,
            trans_frac=aug.TRANSLATION_FRAC if train else 0.0,
            min_inside_frac=aug.MIN_INSIDE_FRAC if train else 0.0,
        )
        self.transforms = build_train_transforms(cfg) if train else FitToSize(dcfg.DATA.PATCH_SIZE)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        uid = self.uids[idx]
        image, vessel, origin, _ = load_case(self.cfg, self.dataset, uid, train=self.train, rng=np.random)
        loc, size = self.boxes.get(uid, (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)))
        crops = self.cropper({"image": image, "vessel_seg": vessel, "all_loc": loc - origin, "all_size": size})
        return {"uid": uid, "dataset": self.dataset, "samples": [self.transforms(c) for c in crops]}


class DomainGroupedBatchSampler(Sampler):
    """Batches drawn from one dataset at a time (so CTA and MRA scans never share a batch),
    shuffled per epoch and split across ranks; every rank yields the same number of batches."""

    def __init__(self, lengths, batch_size, seed=0, rank=0, world_size=1):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0
        self.ranges, offset = [], 0
        for n in lengths:
            self.ranges.append((offset, offset + n))
            offset += n

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return sum(math.ceil(n / self.world_size) // self.batch_size for n in self.lengths)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for start, end in self.ranges:
            idx = list(range(start, end))
            rng.shuffle(idx)
            mine = idx[self.rank::self.world_size]
            batches += [mine[i:i + self.batch_size] for i in range(0, len(mine) - self.batch_size + 1, self.batch_size)]
        while len(batches) < len(self):
            batches.append(rng.choice(batches))
        rng.shuffle(batches)
        return iter(batches)


class Collator:
    """Flattens the crops of all scans in a batch. Box centres and sizes are normalised by the
    crop size; `spacing` holds each crop's spacing in mm."""

    def __init__(self, cfg):
        self.base_spacing = (
            torch.tensor(list(cfg.DETECTION.DATA.SPACING), dtype=torch.float32)
            if cfg.MODEL.TRANSFORMER.ROPE_TRUE_SPACING else None
        )

    def __call__(self, batch):
        images, vessels, spacings, targets = [], [], [], []
        for item in batch:
            for s in item["samples"]:
                img = torch.from_numpy(np.ascontiguousarray(s["image"]))
                images.append(img)
                vessels.append(torch.from_numpy(np.ascontiguousarray(s["vessel_seg"])))
                spacings.append(torch.as_tensor(np.asarray(s["spacing"], dtype=np.float32)))
                scale = torch.tensor(img.shape[-3:], dtype=torch.float32)
                ctr = torch.from_numpy(np.asarray(s["ctr"], dtype=np.float32).reshape(-1, 3))
                size = torch.from_numpy(np.asarray(s["size"], dtype=np.float32).reshape(-1, 3))
                targets.append({
                    "center": ctr / scale,
                    "size": size / scale,
                    "labels": torch.from_numpy(np.asarray(s["cls"], dtype=np.int64).reshape(-1)),
                })
        spacing = torch.stack(spacings)
        if self.base_spacing is not None:
            spacing = spacing * self.base_spacing
        return {
            "image": torch.stack(images),
            "vessel_seg": torch.stack(vessels),
            "spacing": spacing,
            "targets": targets,
            "uids": [item["uid"] for item in batch],
        }


def build_scan_lists(cfg, out_dir=None):
    """Per training set: (train uids, held-out uids). Held-out lists are written to out_dir."""
    lists = {}
    for ds in cfg.DATA.TRAIN_SETS:
        uids = read_scan_list(os.path.join(cfg.DATA.LABEL_DIR, "scans", f"{ds}.txt"))
        train, held = split_holdout(uids, cfg.DATA.VAL_FRACTION, cfg.TRAIN.SEED)
        lists[ds] = (train, held)
        if out_dir is not None and held:
            with open(os.path.join(out_dir, f"holdout_{ds}.txt"), "w") as f:
                f.write("\n".join(held) + "\n")
    return lists
