"""Vessel-constrained query-based aneurysm detector."""

import logging
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.split_comb import SplitComb
from src.model.backbone import MedNeXtBackbone
from src.model.box_ops import background_ce_loss, diou_loss, nms_3d
from src.model.matcher import HungarianMatcher
from src.model.transformer import DetectionTransformer

logger = logging.getLogger(__name__)


class AneurysmTokenHead(nn.Module):
    """Aneurysm token head (ATH): one head per level with independent weights, depthwise
    3x3x3 conv -> GELU -> 1x1x1 pointwise conv to one logit per token."""

    def __init__(self, channels):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(c, c, kernel_size=3, padding=1, groups=c),
                nn.GELU(),
                nn.Conv3d(c, 1, kernel_size=1),
            )
            for c in channels
        ])

    def forward(self, feats):
        return [h(f) for h, f in zip(self.heads, feats)]


class DetectionModel(nn.Module):
    """MedNeXt features -> vessel tokens (+ tokens predicted by the aneurysm token head) ->
    RoPE transformer -> NUM_QUERIES boxes per 96^3 patch.

    Training batches carry `targets` (one dict per patch with normalised `center`, `size`
    and `labels`) and return a dict of losses. `detect` runs sliding-window inference on a
    whole volume.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dcfg = cfg.DETECTION
        hcfg = cfg.MODEL.TOKEN_HEAD
        self.num_queries = dcfg.NUM_QUERIES
        self.num_classes = dcfg.NUM_CLASSES
        self.patch_size = torch.tensor(list(dcfg.DATA.PATCH_SIZE), dtype=torch.float32)
        self.rope_true_spacing = bool(cfg.MODEL.TRANSFORMER.ROPE_TRUE_SPACING)

        self.backbone = MedNeXtBackbone(cfg)
        self.transformer = DetectionTransformer(cfg)
        self.query_embed = nn.Embedding(self.num_queries, cfg.MODEL.D_MODEL * 2)
        self.token_head = AneurysmTokenHead(self.backbone.layer_hidden_dims)

        self.coverage_thr = [float(x) for x in hcfg.COVERAGE_THR]
        self.token_head_loss_w = float(hcfg.LOSS_WEIGHT)
        self.pos_weight = float(hcfg.POS_WEIGHT)
        self.warmup_epochs = int(hcfg.WARMUP_EPOCHS)
        self.current_epoch = 0   # set by the trainer at every epoch
        self.gate_thr = float(hcfg.PRED_THR)

        lcfg = dcfg.LOSS
        self.loss_w = {"cls": lcfg.CLS_W, "offset": lcfg.OFFSET_W, "shape": lcfg.SHAPE_W, "iou": lcfg.IOU_W}
        self.class_weight = torch.tensor(list(lcfg.CLASS_WEIGHT))
        mcfg = dcfg.MATCHER
        self.matcher = HungarianMatcher(
            cost_class=mcfg.COST_CLASS, cost_center=mcfg.COST_CENTER,
            dist_threshold=mcfg.DIST_THRESHOLD, max_nearby_per_gt=mcfg.MAX_NEARBY_PER_GT,
        )
        self.split_comb = SplitComb(list(dcfg.DATA.PATCH_SIZE), list(dcfg.DATA.OVERLAP))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        for h in self.token_head.heads:
            nn.init.zeros_(h[-1].bias)

    def forward(self, batch):
        if "targets" in batch:
            return self.forward_train(batch)
        return self.detect(batch["image"], batch["vessel_seg"])

    # ------------------------------------------------------------------ tokens

    def _box_mask(self, shape, targets, device):
        """(B, 1, D, H, W) mask that is 1 inside the target boxes of each patch."""
        B, _, D, H, W = shape
        mask = torch.zeros(B, 1, D, H, W, device=device)
        grid = torch.tensor([D, H, W], dtype=torch.float32, device=device)
        for b, tgt in enumerate(targets):
            if len(tgt["center"]) == 0:
                continue
            c, s = tgt["center"].to(device), tgt["size"].to(device)
            lo = torch.floor((c - s / 2) * grid).clamp(min=0).long()
            hi = torch.minimum(torch.ceil((c + s / 2) * grid).long(), grid.long())
            for (z0, y0, x0), (z1, y1, x1) in zip(lo.tolist(), hi.tolist()):
                mask[b, 0, z0:z1, y0:y1, x0:x1] = 1.0
        return mask

    def tokens(self, x, vessel_seg, spacing, targets=None, generator=None):
        """Backbone features -> padded token sequence. With targets, also the token-head loss.

        Tokens predicted by the head (sigmoid >= PRED_THR) are combined with the vessel tokens.
        The head's decision is a straight-through gate (hard mask forward, sigmoid gradient
        backward), so the head is trained by its own loss plus the detection loss. During the
        first WARMUP_EPOCHS of training the head's tokens are the ground-truth coverage targets.
        """
        feats = self.backbone.encode_multiscale_feats(x)
        logits = self.token_head(feats)
        vessel_masks, vessel_info = self.backbone.compute_vessel_masks(vessel_seg, feats, generator)

        head_loss, cover = None, None
        if targets is not None:
            box_mask = self._box_mask(vessel_seg.shape, targets, x.device)
            head_loss, cover = 0.0, []
            pos_weight = torch.tensor(self.pos_weight, device=x.device)
            for lg, f, thr in zip(logits, feats, self.coverage_thr):
                tg = (F.adaptive_avg_pool3d(box_mask, f.shape[-3:]) >= thr).float()
                cover.append(tg)
                head_loss = head_loss + F.binary_cross_entropy_with_logits(lg, tg, pos_weight=pos_weight)
            head_loss = head_loss / len(logits) * self.token_head_loss_w
        warmup = self.training and cover is not None and self.current_epoch < self.warmup_epochs

        survival = []
        for i, (lg, vm) in enumerate(zip(logits, vessel_masks)):
            gate = torch.sigmoid(lg)
            hard = (gate >= self.gate_thr).float()
            head = cover[i] if warmup else gate + (hard - gate).detach()
            survival.append(torch.maximum(head, vm.detach().float()))
        gated = [f * m for f, m in zip(feats, survival)]
        keep = [(m.detach() > 0.5).float() for m in survival]
        coords = self.backbone.token_coordinates(gated, spacing)
        tok = self.backbone.mask_and_flatten(gated, keep, vessel_info, self.transformer.level_embed, coords)
        return tok, head_loss

    def _predict(self, x, vessel_seg, spacing, targets=None, generator=None):
        (feats, pos, pad_mask, coords), head_loss = self.tokens(x, vessel_seg, spacing, targets, generator)
        crop_vox = torch.tensor(x.shape[2:], device=x.device, dtype=torch.float32)
        patch_size_mm = crop_vox.unsqueeze(0) * spacing
        preds = self.transformer(feats, pos, self.query_embed.weight, pad_mask, coords, patch_size_mm)
        return preds, head_loss

    # ---------------------------------------------------------------- training

    def forward_train(self, batch):
        preds, head_loss = self._predict(batch["image"], batch["vessel_seg"], batch["spacing"], batch["targets"])
        losses = self.compute_losses(preds, batch["targets"])
        losses["token_head_loss"] = head_loss
        return losses

    def compute_losses(self, box_predictions, targets):
        out0 = box_predictions[0]
        zero = (out0["center"].sum() + out0["size"].sum() + out0["class_logits"].sum()) * 0.0
        losses = {k: zero.clone() for k in ("center_loss", "size_loss", "cat_loss", "iou_loss")}
        valid_loc = valid_cls = 0
        for out in box_predictions:
            matched, penalize = self.matcher(out, targets)
            for i in range(len(matched)):
                valid_cls += 1
                logits_i = out["class_logits"][i]
                if len(matched[i]) == 0:
                    losses["cat_loss"] += background_ce_loss(logits_i, self.class_weight) * self.loss_w["cls"]
                    continue
                q_idx, g_idx = matched[i]
                if len(q_idx) == 0:
                    continue
                valid_loc += 1
                c_pred, c_tgt = out["center"][i][q_idx], targets[i]["center"][g_idx]
                s_pred, s_tgt = out["size"][i][q_idx], targets[i]["size"][g_idx]
                losses["center_loss"] += (c_pred - c_tgt).abs().mean() * self.loss_w["offset"]
                losses["size_loss"] += (s_pred - s_tgt).abs().mean() * self.loss_w["shape"]

                matched_cls = targets[i]["labels"][g_idx].long()
                cls_target = torch.full(logits_i.shape[:1], self.num_classes, dtype=torch.int64, device=logits_i.device)
                cls_target[q_idx] = matched_cls
                ce = nn.CrossEntropyLoss(self.class_weight.to(matched_cls.device), reduction="none")
                per_query = ce(logits_i, cls_target)
                mask = penalize[i]
                losses["cat_loss"] += (per_query * mask).sum() / mask.sum() * self.loss_w["cls"]

                losses["iou_loss"] += diou_loss(
                    torch.cat([c_pred, s_pred], dim=-1), torch.cat([c_tgt, s_tgt], dim=-1),
                ) * self.loss_w["iou"]
        if valid_loc > 0:
            for k in ("center_loss", "size_loss", "iou_loss"):
                losses[k] = losses[k] / valid_loc
        if valid_cls > 0:
            losses["cat_loss"] = losses["cat_loss"] / valid_cls
        return losses

    # --------------------------------------------------------------- inference

    def eval_spacing(self, n, device):
        """Spacing fed to the token coordinates at inference: mm per voxel."""
        if self.rope_true_spacing:
            sp = torch.tensor(list(self.cfg.DETECTION.DATA.SPACING), device=device, dtype=torch.float32)
            return sp.unsqueeze(0).expand(n, -1)
        return torch.ones(n, 3, device=device, dtype=torch.float32)

    @staticmethod
    def vessel_bbox(vessel_seg):
        nz = np.nonzero(vessel_seg.cpu().numpy() > 0)
        if len(nz[0]) == 0:
            return None
        return tuple(v for ax in nz for v in (int(ax.min()), int(ax.max())))

    @staticmethod
    def patch_overlaps_bbox(box, bbox):
        sz, ez, sh, eh, sw, ew = box
        z0, z1, y0, y1, x0, x1 = bbox
        return not (ez <= z0 or sz > z1 or eh <= y0 or sh > y1 or ew <= x0 or sw > x1)

    def _parse_predictions(self, pred):
        """Decoder output -> (B, Q, 8) rows (label, prob, z, y, x, d, h, w) in patch voxels."""
        ps = self.patch_size.to(pred["center"].device)
        bs, nq = pred["class_probs"].shape[:2]
        dets = torch.empty(bs, nq, 8, device=ps.device)
        dets[..., 0] = 1
        dets[..., 1] = pred["class_probs"][..., 0]
        dets[..., 2:5] = pred["center"] * ps
        dets[..., 5:8] = pred["size"] * ps
        return dets

    @torch.no_grad()
    def detect(self, image, vessel_seg, seed=0):
        """Sliding-window detection on one volume.

        image, vessel_seg: (D, H, W) tensors (normalised image; vessel labels 0/1/2).
        Patches outside the bounding box of the vessel mask are skipped. Returns (N, 8)
        rows (label, prob, z, y, x, d, h, w) in voxels of the input, after NMS. `seed` fixes the
        random cell picked for patches without vessel tokens, so repeated runs give the same boxes.
        """
        icfg = self.cfg.DETECTION.INFERENCE
        device = next(self.parameters()).device
        patches, nzhw, boxes = self.split_comb.split(image, pad_value=-1)
        vessel_patches, _, _ = self.split_comb.split(vessel_seg, pad_value=0)

        bbox = self.vessel_bbox(vessel_seg)
        active = [j for j, b in enumerate(boxes) if bbox is not None and self.patch_overlaps_bbox(b, bbox)]

        outputs = torch.full((len(boxes), self.num_queries, 8), -1.0)
        bs = icfg.PATCHES_PER_ITER
        generator = torch.Generator().manual_seed(seed)
        for i in range(int(math.ceil(len(active) / bs))):
            idx = active[i * bs:(i + 1) * bs]
            x = patches.batch(idx, device)
            v = vessel_patches.batch(idx, device)
            preds, _ = self._predict(x, v, self.eval_spacing(len(idx), device), generator=generator)
            outputs[idx] = self._parse_predictions(preds[-1]).cpu()

        outputs = self.split_comb.combine(outputs, nzhw).view(-1, 8)
        outputs = outputs[outputs[:, 0] != -1]
        if len(outputs) > 0:
            keep = nms_3d(outputs[:, 1:8], overlap=icfg.NMS_OVERLAP, top_k=icfg.NMS_TOPK)
            outputs = outputs[keep]
        return outputs
