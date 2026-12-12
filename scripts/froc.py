"""FROC scoring: sensitivity at 0.125-8 false positives per scan, a detection being a true
positive when its box reaches IoU >= 0.3 with a not yet matched ground-truth box.

    python scripts/froc.py --dataset lia_external_test \
        --predictions results/cta_mra/lia_external_test/predictions.csv

Ground truth: labels/test/<dataset>.csv (labels/train/<dataset>.csv when no test file exists,
e.g. for a held-out list passed with --scans). Every scan in labels/scans/<dataset>.txt (or
--scans) counts towards false positives per scan, including scans without aneurysms.
Writes froc.csv next to the predictions unless --output is given.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FPPI = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def to_corners(b):
    """(N, 6) centre / size -> (N, 6) min / max corners."""
    return np.concatenate([b[:, :3] - b[:, 3:] / 2, b[:, :3] + b[:, 3:] / 2], axis=1)


def pairwise_iou(a, b):
    """IoU between corner boxes a (N, 6) and b (M, 6) -> (N, M)."""
    wh = np.minimum(a[:, None, 3:], b[None, :, 3:]) - np.maximum(a[:, None, :3], b[None, :, :3])
    inter = np.clip(wh, 0.0, None).prod(axis=2)
    area_a = (a[:, 3:] - a[:, :3]).prod(axis=1)
    area_b = (b[:, 3:] - b[:, :3]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match_scan(pred_boxes, scores, gt_boxes, iou_thr):
    """Greedy matching in descending score order; returns (scores, is_tp) of the predictions."""
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    if len(gt_boxes) == 0 or len(scores) == 0:
        return scores, np.zeros(len(scores))
    ious = pairwise_iou(to_corners(gt_boxes), to_corners(pred_boxes[order]))
    free = np.ones(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(scores))
    for i in range(len(scores)):
        cand = np.where(free & (ious[:, i] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[cand, i])]
            free[j] = False
            tp[i] = 1.0
    return scores, tp


def froc(scores, tp, n_gt, n_scans, fppi=FPPI):
    """Sensitivity at the requested false positives per scan (linear interpolation of the curve)."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    s, y = scores[order], tp[order]
    idx = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    return np.interp(fppi, fps / n_scans, tps / n_gt)


def read_predictions(path):
    df = pd.read_csv(path, dtype={"seriesuid": str})
    df = df.rename(columns={"probability": "prob"})
    df["seriesuid"] = df["seriesuid"].str.replace(".nii.gz", "", regex=False)
    return df


def score(predictions, labels_csv, scans, iou_thr=0.3, fppi=FPPI):
    gt = pd.read_csv(labels_csv, dtype={"seriesuid": str})
    gt = gt[gt["seriesuid"].isin(set(scans))]
    preds = predictions[predictions["seriesuid"].isin(set(scans))]
    cols = ["coordX", "coordY", "coordZ", "w", "h", "d"]
    gt_by = {u: g[cols].to_numpy(np.float64) for u, g in gt.groupby("seriesuid")}
    all_s, all_tp = [], []
    for uid, p in preds.groupby("seriesuid"):
        s, t = match_scan(p[cols].to_numpy(np.float64), p["prob"].to_numpy(np.float64),
                          gt_by.get(uid, np.zeros((0, 6))), iou_thr)
        all_s.append(s)
        all_tp.append(t)
    if not all_s:
        return np.zeros(len(fppi)), len(gt), len(scans)
    scores, tp = np.concatenate(all_s), np.concatenate(all_tp)
    return froc(scores, tp, len(gt), len(scans), fppi), len(gt), len(scans)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", default=None, help="label CSV (default: labels/test/<dataset>.csv)")
    parser.add_argument("--scans", default=None, help="uid list (default: labels/scans/<dataset>.txt)")
    parser.add_argument("--label-dir", default="labels")
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--output", default=None, help="froc.csv path")
    args = parser.parse_args()

    labels = args.labels or os.path.join(args.label_dir, "test", f"{args.dataset}.csv")
    if not os.path.isfile(labels):
        labels = os.path.join(args.label_dir, "train", f"{args.dataset}.csv")
    scan_file = args.scans or os.path.join(args.label_dir, "scans", f"{args.dataset}.txt")
    with open(scan_file) as f:
        scans = [line.strip() for line in f if line.strip()]

    preds = read_predictions(args.predictions)
    missing = sorted(set(scans) - set(preds["seriesuid"]))
    if missing:
        print(f"note: {len(missing)} of {len(scans)} scans have no predictions")
    se, n_gt, n_scans = score(preds, labels, scans, args.iou)

    table = pd.DataFrame({"FPpI": FPPI, "sensitivity": se})
    print(f"{args.dataset}: {n_gt} aneurysms, {n_scans} scans, IoU >= {args.iou}")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Se@0.5 FPpI = {100 * se[FPPI.index(0.5)]:.1f}")
    out = args.output or os.path.join(os.path.dirname(os.path.abspath(args.predictions)), "froc.csv")
    table.to_csv(out, index=False)


if __name__ == "__main__":
    main()
