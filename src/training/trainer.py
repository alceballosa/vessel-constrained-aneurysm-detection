"""Training loop: Muon + AdamW, linear warm-up and cosine decay, bf16 autocast, gradient
accumulation to EFFECTIVE_BATCH_SIZE crops, hold-out validation loss and checkpoints."""

import contextlib
import json
import logging
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam

logger = logging.getLogger(__name__)


def to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


def warmup_cosine(total_steps, warmup_steps, min_ratio):
    def fn(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return max(min_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return fn


def build_optimizer(model, cfg):
    """Muon for weight matrices / conv kernels; AdamW for the box heads, query / level /
    vessel-type embeddings, reference points and every parameter with fewer than 2 dims."""
    adamw_ids = set()
    dec = model.transformer.decoder
    for head in (dec.center_head, dec.size_head, dec.class_head):
        adamw_ids.update(id(p) for p in head.parameters())
    adamw_ids.add(id(model.query_embed.weight))
    adamw_ids.add(id(model.transformer.level_embed))
    adamw_ids.update(id(p) for p in model.transformer.reference_points.parameters())
    adamw_ids.update(id(p) for p in model.backbone.vessel_type_embed.parameters())

    muon_params = [p for p in model.parameters() if p.ndim >= 2 and id(p) not in adamw_ids]
    adamw_params = [p for p in model.parameters() if p.ndim < 2 or id(p) in adamw_ids]
    groups = [
        dict(params=muon_params, use_muon=True, lr=cfg.TRAIN.MUON_LR, weight_decay=cfg.TRAIN.WEIGHT_DECAY),
        dict(params=adamw_params, use_muon=False, lr=cfg.TRAIN.ADAMW_LR, betas=(0.9, 0.95),
             weight_decay=cfg.TRAIN.WEIGHT_DECAY),
    ]
    if dist.is_available() and dist.is_initialized():
        return MuonWithAuxAdam(groups)
    return SingleDeviceMuonWithAuxAdam(groups)


class Trainer:
    def __init__(self, cfg, model, train_loader, val_loader, out_dir, device, rank=0, world_size=1):
        self.cfg = cfg
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.is_main = rank == 0
        self.out_dir = out_dir
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Parameters are kept in bf16 (Muon); inference loads them into an fp32 model.
        model = model.to(device).bfloat16()
        self.raw_model = model
        self.model = (
            nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
            if world_size > 1 else model
        )
        self.optimizer = build_optimizer(model, cfg)

        crops_per_step = cfg.TRAIN.BATCH_SIZE * cfg.DETECTION.DATA.SAMPLES_PER_SCAN * world_size
        if cfg.TRAIN.EFFECTIVE_BATCH_SIZE % crops_per_step != 0:
            raise ValueError(
                f"EFFECTIVE_BATCH_SIZE {cfg.TRAIN.EFFECTIVE_BATCH_SIZE} is not a multiple of "
                f"BATCH_SIZE x SAMPLES_PER_SCAN x GPUs = {crops_per_step}"
            )
        self.accum = cfg.TRAIN.EFFECTIVE_BATCH_SIZE // crops_per_step
        steps_per_epoch = (len(train_loader) + self.accum - 1) // self.accum
        total_steps = steps_per_epoch * cfg.TRAIN.MAX_EPOCHS
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            warmup_cosine(total_steps, cfg.TRAIN.WARMUP_STEPS, cfg.TRAIN.MIN_LR / cfg.TRAIN.MUON_LR),
        )
        if self.is_main:
            logger.info("Effective batch %d crops = %d scans x %d crops x %d accumulation x %d GPUs",
                        cfg.TRAIN.EFFECTIVE_BATCH_SIZE, cfg.TRAIN.BATCH_SIZE,
                        cfg.DETECTION.DATA.SAMPLES_PER_SCAN, self.accum, world_size)

        self.start_epoch = 0
        self.global_step = 0
        self.history = []
        latest = os.path.join(out_dir, "checkpoint_latest.pt")
        if os.path.isfile(latest):
            self._load(latest)

    # ------------------------------------------------------------ checkpoints

    def _save(self, epoch, path):
        torch.save({
            "epoch": epoch,
            "global_step": self.global_step,
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "config": self.cfg.dump(),
        }, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _load(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.raw_model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.start_epoch = ckpt["epoch"] + 1
        self.global_step = ckpt.get("global_step", 0)
        hist = os.path.join(self.out_dir, "history.json")
        if os.path.isfile(hist):
            with open(hist) as f:
                self.history = json.load(f)
        if self.is_main:
            logger.info("Resumed from %s (epoch %d)", path, ckpt["epoch"])

    # --------------------------------------------------------------- training

    def _forward(self, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.TRAIN.AMP):
            losses = self.model(batch)
        return losses, sum(losses.values())

    def train(self):
        cfg = self.cfg
        for epoch in range(self.start_epoch, cfg.TRAIN.MAX_EPOCHS):
            sampler = getattr(self.train_loader, "batch_sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            self.raw_model.current_epoch = epoch
            metrics = {"epoch": epoch, **self._train_epoch(epoch)}
            last = epoch == cfg.TRAIN.MAX_EPOCHS - 1 or self._max_steps_reached()
            if self.val_loader is not None and ((epoch + 1) % cfg.TRAIN.VAL_EVERY == 0 or last):
                metrics.update(self._validate())
            if self.is_main:
                # checkpoint_best.pt: lowest held-out detection loss (token-head loss excluded)
                key = "val/detection_loss"
                seen = [h[key] for h in self.history if key in h]
                if key in metrics and (not seen or metrics[key] < min(seen)):
                    self._save(epoch, os.path.join(self.out_dir, "checkpoint_best.pt"))
                self.history.append(metrics)
                with open(os.path.join(self.out_dir, "history.json"), "w") as f:
                    json.dump(self.history, f, indent=1)
                self._save(epoch, os.path.join(self.out_dir, "checkpoint_latest.pt"))
                if (epoch + 1) % cfg.TRAIN.CHECKPOINT_EVERY == 0 or last:
                    self._save(epoch, os.path.join(self.out_dir, f"checkpoint_epoch{epoch + 1:04d}.pt"))
            if self._max_steps_reached():
                break

    def _max_steps_reached(self):
        return 0 < self.cfg.TRAIN.MAX_STEPS <= self.global_step

    def _train_epoch(self, epoch):
        self.model.train()
        sums, n = {}, 0
        t0 = time.time()
        n_batches = len(self.train_loader)
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(self.train_loader):
            batch = to_device(batch, self.device)
            boundary = (step + 1) % self.accum == 0 or step + 1 == n_batches
            sync = contextlib.nullcontext() if boundary or self.world_size == 1 else self.model.no_sync()
            with sync:
                losses, total = self._forward(batch)
                (total / self.accum).backward()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            sums["total_loss"] = sums.get("total_loss", 0.0) + float(total)
            n += 1
            if boundary:
                if self.cfg.TRAIN.GRAD_CLIP > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.TRAIN.GRAD_CLIP)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
            if self.is_main and (step + 1) % self.cfg.TRAIN.LOG_EVERY == 0:
                self._log(epoch, step + 1, n_batches, sums, n, t0)
            if boundary and self._max_steps_reached():
                break
        if self.is_main and n % self.cfg.TRAIN.LOG_EVERY != 0:
            self._log(epoch, n, n_batches, sums, n, t0)
        return {f"train/{k}": v / max(n, 1) for k, v in sums.items()}

    def _log(self, epoch, step, n_batches, sums, n, t0):
        parts = " | ".join(f"{k.replace('_loss', '')} {v / max(n, 1):.4f}" for k, v in sums.items())
        lr = self.optimizer.param_groups[0]["lr"]
        mem = torch.cuda.max_memory_allocated(self.device) / 2 ** 30 if torch.cuda.is_available() else 0.0
        logger.info("epoch %3d | step %4d/%d | %s | lr %.2e | mem %.1f GB | %.0f s",
                    epoch, step, n_batches, parts, lr, mem, time.time() - t0)

    @torch.no_grad()
    def _validate(self):
        """Mean loss on crops of the held-out training scans (no augmentation)."""
        self.model.eval()
        sums, n = {}, 0
        for batch in self.val_loader:
            batch = to_device(batch, self.device)
            losses, total = self._forward(batch)
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            sums["total_loss"] = sums.get("total_loss", 0.0) + float(total)
            n += 1
        if self.world_size > 1:
            keys = sorted(sums)
            t = torch.tensor([sums[k] for k in keys] + [n], device=self.device, dtype=torch.float64)
            dist.all_reduce(t)
            sums, n = dict(zip(keys, t[:-1].tolist())), int(t[-1].item())
        out = {f"val/{k}": v / max(n, 1) for k, v in sums.items()}
        out["val/detection_loss"] = out["val/total_loss"] - out.get("val/token_head_loss", 0.0)
        if self.is_main:
            logger.info("validation | %s", " | ".join(f"{k[4:]} {v:.4f}" for k, v in out.items()))
        self.model.train()
        return out
