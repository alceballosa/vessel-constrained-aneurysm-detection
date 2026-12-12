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
`DATA.MRA_SETS` are z-scored per volume; all others are treated as CTA and clipped to [0, 800] HU.

## Recipe

- Backbone: MedNeXt-L encoder with its first block reduced from 32 to 8 channels; features at patch sizes 8, 16 and
  32 (levels l0, l1, l2).
- Vessel-guided token filtering on the vessel mask, with the artery mask dilated by 1 voxel; all l2 tokens are kept
  (`MODEL.VESSEL_TOKENS`).
- Aneurysm token head (ATH): one head per level with independent weights (depthwise 3×3×3 conv → GELU → 1×1×1
  pointwise conv). Its labels come from rasterising all GT boxes into a full-resolution binary mask, average-pooling
  it to each level's grid and thresholding the per-cell coverage against a level-specific value. Predicted tokens are
  combined with the vessel tokens through a straight-through gate (hard {0, 1} mask in the forward pass, sigmoid
  gradient in the backward pass), so the head is trained by its own loss plus the detection loss.
- RoPE: coupled 3D mixed RoPE with per-layer, per-head learnable frequency triples, magnitudes θ^(−2i/d) with θ = 10.
  The decoder reference points (linear + sigmoid in [0, 1]³) are scaled to the patch extent, so RoPE also rotates the
  queries.
- Encoder: 6 layers of full attention over the concatenated three levels (self-attention with RoPE and a two-layer
  FFN, residual + layer norm). Decoder: 3 layers, 8 learnable queries; class, centre and size heads, the centre head
  predicting a residual in inverse-sigmoid space that is added to the reference point.
- Optimisation: Muon at lr 1e-3 on the ≥ 2D weights; AdamW at lr 1e-4, betas (0.9, 0.95), for 1D tensors, the query,
  level and vessel-type embeddings, the reference-point projection and the three detection heads. Weight decay 0.01
  for both groups, cosine schedule with linear warm-up over the first 500 optimizer steps, 300 epochs, effective
  batch 256 patches (16 patches per scan, gradient accumulation adjusted to the GPU count).
- Sampling: 16 patches per scan per epoch, half of them aneurysm-centred in scans with aneurysms. CTA+MRA training
  uses domain-pure batches (`DATA.TRAIN_SETS`).
- Augmentation (`DETECTION.CROP_AUG`, `DETECTION.INTENSITY_AUG`, `DETECTION.HU_SHIFT`): random translation, rotation
  and zoom of each patch, then, in sequence, Gaussian noise (p 0.15, σ ∈ [0.05, 0.15]), blur (p 0.15,
  σ ∈ [0.5, 1.0]), brightness (p 0.2, scale ∈ [0.75, 1.25]), contrast (p 0.2, factor ∈ [0.75, 1.25]) and gamma
  (p 0.3, γ ∈ [0.7, 1.5]).
- Validation: 5 % of the training scans of each set are held out (`holdout_<dataset>.txt` in the run folder).
- Inference: sliding window of 96³ with stride 48, NMS. Evaluation: sensitivity at 0.125–8 false positives per scan;
  a detection is a true positive if its IoU with an unmatched GT box is ≥ 0.3.
