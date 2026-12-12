"""Box utilities: DIoU loss, background-only classification loss and 3D NMS."""

import numpy as np
import torch


def diou_loss(box1, box2, eps=1e-7):
    """Mean (1 - IoU + normalised centre distance) between (N, 6) boxes (z, y, x, d, h, w)."""
    b1_lo, b1_hi = box1[:, :3] - box1[:, 3:] / 2, box1[:, :3] + box1[:, 3:] / 2
    b2_lo, b2_hi = box2[:, :3] - box2[:, 3:] / 2, box2[:, :3] + box2[:, 3:] / 2
    b1_z1, b1_y1, b1_x1 = b1_lo.unbind(-1)
    b1_z2, b1_y2, b1_x2 = b1_hi.unbind(-1)
    b2_z1, b2_y1, b2_x1 = b2_lo.unbind(-1)
    b2_z2, b2_y2, b2_x2 = b2_hi.unbind(-1)
    w1, h1, d1 = b1_x2 - b1_x1, b1_y2 - b1_y1, b1_z2 - b1_z1
    w2, h2, d2 = b2_x2 - b2_x1, b2_y2 - b2_y1, b2_z2 - b2_z1

    inter = (
        (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(0)
        * (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp(0)
        * (b1_z2.minimum(b2_z2) - b1_z1.maximum(b2_z1)).clamp(0)
    )
    union = w1 * h1 * d1 + w2 * h2 * d2 - inter
    iou = inter / (union + eps)

    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    cd = b1_z2.maximum(b2_z2) - b1_z1.minimum(b2_z1)
    c2 = cw ** 2 + ch ** 2 + cd ** 2 + eps
    rho2 = (
        (b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2
        + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2
        + (b2_z1 + b2_z2 - b1_z1 - b1_z2) ** 2
    ) / 4
    return (1 - iou + rho2 / c2).mean()


def background_ce_loss(class_logits, class_weight):
    """Cross-entropy of every query against the background class (patch without aneurysms)."""
    target = torch.zeros_like(class_logits)
    target[:, -1] = 1
    return torch.nn.CrossEntropyLoss(weight=class_weight.to(class_logits.device))(class_logits, target)


def nms_3d(dets, overlap=0.05, top_k=40):
    """Greedy NMS on (N, 7) rows (prob, z, y, x, d, h, w); returns kept row indices."""
    dd, hh, ww = dets[:, 4], dets[:, 5], dets[:, 6]
    z1, y1, x1 = dets[:, 1] - 0.5 * dd, dets[:, 2] - 0.5 * hh, dets[:, 3] - 0.5 * ww
    z2, y2, x2 = dets[:, 1] + 0.5 * dd, dets[:, 2] + 0.5 * hh, dets[:, 3] + 0.5 * ww
    areas = dd * hh * ww
    _, idx = dets[:, 0].sort(0, descending=True)
    keep = []
    while idx.size(0) > 0:
        i = idx[0]
        keep.append(int(i))
        if idx.size(0) == 1 or len(keep) == top_k:
            break
        rest = idx[1:]
        w = (torch.min(x2[rest], x2[i]) - torch.max(x1[rest], x1[i])).clamp(min=0.0)
        h = (torch.min(y2[rest], y2[i]) - torch.max(y1[rest], y1[i])).clamp(min=0.0)
        d = (torch.min(z2[rest], z2[i]) - torch.max(z1[rest], z1[i])).clamp(min=0.0)
        inter = w * h * d
        iou = inter / (areas[i] + areas[rest] - inter)
        idx = rest[iou <= overlap]
    return torch.from_numpy(np.array(keep, dtype=np.int64))
