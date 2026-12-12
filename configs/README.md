# Configs

`default.py` holds every setting; its defaults are the model and training recipe of the paper. Each YAML file
overrides only the training sets:

| Config | Training data | Weights |
|---|---|---|
| `cta_mra.yaml` | LIA Internal Train (CTA) + RSNA (MRA) | `weights/cta_mra/checkpoint.pt` |
| `cta.yaml` | LIA Internal Train (CTA) | |
| `mra.yaml` | RSNA (MRA) | |

## Data layout

```
data/<dataset>/crop_0.4_compressed/<uid>.nii.gz   # preprocessed scan
data/<dataset>/crop_0.4_vessel/<uid>.nii.gz       # vessel labels: 0 background, 1 artery, 2 vein (MRA: 0 / 1)
labels/{train,test}/<dataset>.csv                 # boxes, see labels/README.md
labels/scans/<dataset>.txt                        # every scan of the set
```

`DATA.ROOT`, `DATA.LABEL_DIR`, `DATA.IMAGE_SUBDIR` and `DATA.VESSEL_SUBDIR` change these locations. Datasets named in
`DATA.MRA_SETS` are z-scored per volume; all others are treated as CTA (window 0–800 HU mapped to [-1, 1]).

## Recipe

- MedNeXt encoder (stem 8, widths 8-64-128-256-512-512), features at strides 8 / 16 / 32 projected to 768 channels.
- Vessel tokens: arteries dilated by 1 voxel; a cell is kept when its artery + vein fraction reaches 0.1 / 0.01 / 0
  (strides 8 / 16 / 32), with an artery majority required at stride 8. Each token gets an artery / vein embedding
  weighted by its artery fraction.
- Aneurysm token head: one logit per cell, trained with BCE against aneurysm-box coverage (≥ 0.1 / 0.01 / 1e-4),
  positive weight min(n_neg / n_pos, 100), loss weight 0.5. Cells it predicts (p ≥ 0.5) are added to the vessel
  tokens through a straight-through gate.
- Transformer: 6 encoder and 3 decoder layers with 3D RoPE, level embeddings and a CLS token; 8 queries; Hungarian
  matching plus up to 8 extra positives per box near its centre. Losses: cross-entropy (weight 4, background class
  weight 0.2), L1 centre (1) and size (0.1), DIoU (1).
- Training: 96³ crops, 16 per scan (half on aneurysms), random translation (±20 voxels), rotation (±90° per axis),
  spacing (×0.9–1.2), flips, in-plane transposes, intensity augmentations and an HU shift (CTA). CTA training scans are
  cut to the vessel bounding box plus 5 voxels. CTA and MRA scans never share a batch. Muon (lr 1e-3) for weight
  matrices and AdamW (lr 1e-4) for heads, embeddings and 1-D parameters, weight decay 0.01, 500 warm-up steps, cosine
  decay to 1e-6, gradient clipping at 1, bf16, 256 crops per optimizer step, 300 epochs.
- Validation: loss on 5 % of the training scans of each set (`holdout_<dataset>.txt` in the run folder).
- Inference: sliding window 96³ with overlap 48 over the vessel bounding box, NMS (IoU 0.05, top 40).
