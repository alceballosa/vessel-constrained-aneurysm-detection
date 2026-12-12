"""Hungarian matching with extra positives near each ground-truth box.

Derived from DETR (https://github.com/facebookresearch/detr, Apache License 2.0,
Copyright (c) Facebook, Inc. and its affiliates) and its PARQ modification.
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


class HungarianMatcher(nn.Module):
    """One-to-one Hungarian assignment on class + L1 centre cost, plus every query whose
    reference point lies within `dist_threshold` (L1, patch units) of a GT centre
    (at most `max_nearby_per_gt` per GT, sampled at random).

    Returns per sample the matched (query, gt) index arrays and a mask of the queries that
    enter the classification loss: queries near a GT that were not selected are left out.
    """

    def __init__(self, cost_class=2.0, cost_center=0.25, dist_threshold=0.5, max_nearby_per_gt=8):
        super().__init__()
        self.cost_class = cost_class
        self.cost_center = cost_center
        self.dist_threshold = dist_threshold
        self.max_nearby_per_gt = max_nearby_per_gt

    @torch.no_grad()
    def forward(self, preds, targets):
        bs, num_queries = preds["class_logits"].shape[:2]
        out_prob = preds["class_logits"].softmax(-1)
        indices, penalize_masks = [], []
        for b in range(bs):
            pred_center = preds["pre_refinement_center"][b]
            tgt_cls = targets[b]["labels"]
            tgt_center = targets[b]["center"]
            n_gt = len(tgt_cls)
            if n_gt == 0:
                indices.append([])
                penalize_masks.append([])
                continue

            cost_center = torch.cdist(pred_center, tgt_center, p=1)
            cost = self.cost_center * cost_center - self.cost_class * out_prob[b][:, tgt_cls.long()]
            matched = list(linear_sum_assignment(cost.cpu()))

            nearby = torch.zeros(num_queries, dtype=torch.bool, device=cost_center.device)
            selected = torch.zeros(num_queries, dtype=torch.bool, device=cost_center.device)
            pred_idx, gt_idx = [], []
            for j in range(n_gt):
                q = torch.nonzero(cost_center[:, j] < self.dist_threshold).squeeze(1).cpu().numpy()
                nearby[q] = True
                if q.shape[0] > self.max_nearby_per_gt:
                    q = q[np.random.choice(q.shape[0], self.max_nearby_per_gt, replace=False)]
                selected[q] = True
                pred_idx.append(q)
                gt_idx.append(np.ones_like(q) * j)

            matched[0] = np.concatenate([matched[0], *pred_idx])
            matched[1] = np.concatenate([matched[1], *gt_idx])
            _, first = np.unique(matched[0], return_index=True)
            matched[0] = matched[0][first]
            matched[1] = matched[1][first]

            indices.append(matched)
            penalize_masks.append(~nearby | selected)
        return indices, penalize_masks
