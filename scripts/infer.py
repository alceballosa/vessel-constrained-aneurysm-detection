"""Sliding-window inference on every scan of a dataset; writes predictions.csv.

    python scripts/infer.py --config configs/cta_mra.yaml \
        --checkpoint weights/cta_mra/checkpoint.pt \
        --dataset lia_external_test --output results/cta_mra/lia_external_test

Scans are read from DATA.ROOT/<dataset>/{IMAGE_SUBDIR,VESSEL_SUBDIR}/<uid>.nii.gz, for the
uids in labels/scans/<dataset>.txt (or --scans). Datasets listed in DATA.MRA_SETS are
z-scored, all others are clipped to the CTA window and z-scored. predictions.csv has one row per detection:
seriesuid, prob, coordZ, coordY, coordX, d, h, w, with coordX / coordY / coordZ / w / h / d
on the same array axes as the label CSVs (voxels of the 0.4 mm volumes).
"""

import argparse
import csv
import logging
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config  # noqa: E402
from src.data.io import load_case, read_scan_list  # noqa: E402
from src.model.detector import DetectionModel  # noqa: E402

FIELDS = ["seriesuid", "prob", "coordZ", "coordY", "coordX", "d", "h", "w"]


def load_model(cfg, checkpoint, device):
    model = DetectionModel(cfg)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).float().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True, help="folder name under DATA.ROOT")
    parser.add_argument("--scans", default=None, help="uid list (default: labels/scans/<dataset>.txt)")
    parser.add_argument("--output", required=True, help="output folder for predictions.csv")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="KEY VALUE config overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, args.opts)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg, args.checkpoint, device)
    uids = read_scan_list(args.scans or os.path.join(cfg.DATA.LABEL_DIR, "scans", f"{args.dataset}.txt"))

    os.makedirs(args.output, exist_ok=True)
    out_csv = os.path.join(args.output, "predictions.csv")
    with open(out_csv + ".tmp", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for i, uid in enumerate(uids):
            image, vessel, _, spacing = load_case(cfg, args.dataset, uid, train=False)
            if not np.allclose(spacing, cfg.DETECTION.DATA.SPACING, atol=1e-3):
                logging.warning("%s: spacing %s differs from DETECTION.DATA.SPACING", uid, spacing)
            dets = model.detect(torch.from_numpy(image), torch.from_numpy(vessel))
            for d in dets.tolist():
                writer.writerow([uid] + d[1:8])
            logging.info("[%d/%d] %s: %d detections", i + 1, len(uids), uid, len(dets))
    os.replace(out_csv + ".tmp", out_csv)


if __name__ == "__main__":
    main()
