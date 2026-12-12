"""Train the detector.

    python scripts/train.py --config configs/cta_mra.yaml
    torchrun --nproc_per_node 2 scripts/train.py --config configs/cta_mra.yaml
    python scripts/train.py --config configs/cta.yaml TRAIN.MAX_EPOCHS 100   # yacs overrides

Outputs go to OUTPUT_DIR/EXP_NAME: config.yaml, history.json, checkpoints, and the held-out
scan lists (holdout_<dataset>.txt) used for validation. A run resumes from
checkpoint_latest.pt when it exists.
"""

import argparse
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config  # noqa: E402
from src.data.dataset import Collator, CropDataset, DomainGroupedBatchSampler, build_scan_lists  # noqa: E402
from src.model.detector import DetectionModel  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="KEY VALUE config overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, args.opts)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    seed = cfg.TRAIN.SEED + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = os.path.join(cfg.OUTPUT_DIR, cfg.EXP_NAME)
    os.makedirs(out_dir, exist_ok=True)
    if rank == 0:
        with open(os.path.join(out_dir, "config.yaml"), "w") as f:
            f.write(cfg.dump())

    lists = build_scan_lists(cfg, out_dir if rank == 0 else None)
    train_sets = [CropDataset(cfg, ds, lists[ds][0], train=True) for ds in cfg.DATA.TRAIN_SETS]
    val_sets = [CropDataset(cfg, ds, lists[ds][1], train=False) for ds in cfg.DATA.TRAIN_SETS if lists[ds][1]]
    if rank == 0:
        for ds in cfg.DATA.TRAIN_SETS:
            logging.info("%s: %d training / %d held-out scans", ds, len(lists[ds][0]), len(lists[ds][1]))

    collate = Collator(cfg)
    nw = cfg.DATA.NUM_WORKERS
    train_loader = DataLoader(
        ConcatDataset(train_sets),
        batch_sampler=DomainGroupedBatchSampler(
            [len(d) for d in train_sets], cfg.TRAIN.BATCH_SIZE, seed=cfg.TRAIN.SEED, rank=rank, world_size=world_size,
        ),
        collate_fn=collate, num_workers=nw, pin_memory=True, persistent_workers=nw > 0,
    )
    val_loader = None
    if val_sets:
        val_data = ConcatDataset(val_sets)
        idx = list(range(rank, len(val_data), world_size))
        val_loader = DataLoader(
            torch.utils.data.Subset(val_data, idx), batch_size=1, shuffle=False,
            collate_fn=collate, num_workers=nw,
        )

    model = DetectionModel(cfg)
    if rank == 0:
        logging.info("DetectionModel: %.1f M parameters", sum(p.numel() for p in model.parameters()) / 1e6)
    Trainer(cfg, model, train_loader, val_loader, out_dir, device, rank, world_size).train()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
