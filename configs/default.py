"""Default configuration (yacs). The defaults are the paper's model and training recipe;
the YAML files in this folder only choose the training data."""

from yacs.config import CfgNode as CN

_C = CN()
_C.EXP_NAME = "cta_mra"
_C.OUTPUT_DIR = "results"

# ----------------------------------------------------------------------------- data
_C.DATA = CN()
_C.DATA.ROOT = "data"                       # data/<dataset>/<IMAGE_SUBDIR>/<uid>.nii.gz
_C.DATA.LABEL_DIR = "labels"                # labels/{train,test}/<dataset>.csv, labels/scans/<dataset>.txt
_C.DATA.IMAGE_SUBDIR = "crop_0.4_compressed"
_C.DATA.VESSEL_SUBDIR = "crop_0.4_vessel"   # 0 background, 1 artery, 2 vein (MRA: 0 / 1)
_C.DATA.TRAIN_SETS = ["lia_internal_train", "rsna_mra"]
_C.DATA.MRA_SETS = ["rsna_mra", "adam", "brisbane", "lausanne"]   # every other dataset is read as CTA
_C.DATA.CTA_WINDOW = [0.0, 800.0]           # CTA is clipped to this HU range, then z-scored; MRA is z-scored (per volume)
_C.DATA.ARTERY_DILATION = 1                 # the artery mask is dilated by this many voxels
_C.DATA.CTA_TRAIN_BBOX_MARGIN = 5           # CTA training volumes are cut to the vessel envelope (bounding box + margin)
_C.DATA.VAL_FRACTION = 0.05                 # held-out part of each training set, used for validation
_C.DATA.NUM_WORKERS = 4

# ---------------------------------------------------------------------------- model
_C.MODEL = CN()
_C.MODEL.D_MODEL = 768

_C.MODEL.BACKBONE = CN()                    # MedNeXt-L encoder, first block reduced from 32 to 8 channels
_C.MODEL.BACKBONE.N_FILTERS_PER_STAGE = [8, 64, 128, 256, 512, 512]
_C.MODEL.BACKBONE.N_BLOCKS_PER_STAGE = [3, 4, 8, 8, 8, 4]
_C.MODEL.BACKBONE.STRIDES = [1, 2, 2, 2, 2, 2]
_C.MODEL.BACKBONE.EXP_R = [3, 4, 8, 8, 8, 8]
_C.MODEL.BACKBONE.KERNEL_SIZE = 3
_C.MODEL.BACKBONE.EXPOSE_STAGES = [3, 4, 5]  # levels l0, l1, l2 at patch sizes 8, 16, 32

_C.MODEL.VESSEL_TOKENS = CN()
# Vessel-guided token filtering, thresholds for l0, l1, l2 (all l2 tokens are kept): the exact fraction of a cell's
# voxels that are artery (l0) or artery + vein (l1).
_C.MODEL.VESSEL_TOKENS.MID_LEVEL_THRESHOLD = [0.1, 0.01, 0.0]

_C.MODEL.TOKEN_HEAD = CN()                  # aneurysm token head (ATH)
_C.MODEL.TOKEN_HEAD.COVERAGE_THR = [0.1, 0.01, 1e-4]   # per-level threshold on the GT-box coverage of a cell
_C.MODEL.TOKEN_HEAD.LOSS_WEIGHT = 0.5
_C.MODEL.TOKEN_HEAD.POS_WEIGHT = 100.0       # BCE weight of aneurysm tokens
_C.MODEL.TOKEN_HEAD.WARMUP_EPOCHS = 3        # ~1 % of training: the head's tokens are the ground-truth coverage
_C.MODEL.TOKEN_HEAD.PRED_THR = 0.5

_C.MODEL.TRANSFORMER = CN()
_C.MODEL.TRANSFORMER.N_LEVELS = 3
_C.MODEL.TRANSFORMER.N_ENC_LAYERS = 6
_C.MODEL.TRANSFORMER.N_HEADS = 8
_C.MODEL.TRANSFORMER.FFN_DIM = 1024
_C.MODEL.TRANSFORMER.DROPOUT = 0.1
_C.MODEL.TRANSFORMER.ACTIVATION = "relu"
_C.MODEL.TRANSFORMER.ROPE_BASE = 10.0      # theta: initial RoPE magnitudes theta^(-2i/d)
# Token and query coordinates in millimetres (voxel index x DETECTION.DATA.SPACING), following the model strides
# and the zoom augmentation.
_C.MODEL.TRANSFORMER.ROPE_TRUE_SPACING = True
# Level embeddings are added to queries and keys only. Decoder cross-attention rotates queries and keys with the same
# frequencies, so their phase depends only on the query-to-token offset.
_C.MODEL.TRANSFORMER.USE_CHECKPOINT = True  # gradient checkpointing of the encoder layers

# ------------------------------------------------------------------------ detection
_C.DETECTION = CN()
_C.DETECTION.NUM_QUERIES = 8
_C.DETECTION.NUM_CLASSES = 1

_C.DETECTION.DECODER = CN()
_C.DETECTION.DECODER.N_LAYERS = 3
_C.DETECTION.DECODER.HEAD_DROPOUT = 0.1

_C.DETECTION.LOSS = CN()
_C.DETECTION.LOSS.CLS_W = 4.0
_C.DETECTION.LOSS.OFFSET_W = 1.0
_C.DETECTION.LOSS.SHAPE_W = 0.1
_C.DETECTION.LOSS.IOU_W = 1.0
_C.DETECTION.LOSS.CLASS_WEIGHT = [1.0, 0.2]  # aneurysm, background

_C.DETECTION.MATCHER = CN()
_C.DETECTION.MATCHER.COST_CLASS = 2.0
_C.DETECTION.MATCHER.COST_CENTER = 0.25
_C.DETECTION.MATCHER.DIST_THRESHOLD = 0.5   # L1, patch units
_C.DETECTION.MATCHER.MAX_NEARBY_PER_GT = 8

_C.DETECTION.DATA = CN()
_C.DETECTION.DATA.PATCH_SIZE = [96, 96, 96]
_C.DETECTION.DATA.OVERLAP = [48, 48, 48]
_C.DETECTION.DATA.SPACING = [0.4, 0.4, 0.4]  # mm per voxel of the input volumes (z, y, x)
_C.DETECTION.DATA.SAMPLES_PER_SCAN = 16
_C.DETECTION.DATA.TP_RATIO = 0.5
_C.DETECTION.DATA.ENVELOPE_MARGIN = 5       # random crops are centred inside the vessel bounding box + margin (voxels)

_C.DETECTION.CROP_AUG = CN()
_C.DETECTION.CROP_AUG.ROTATION = [90.0, 90.0, 90.0]   # degrees
_C.DETECTION.CROP_AUG.SPACING = [0.9, 1.2]            # zoom factor range
_C.DETECTION.CROP_AUG.TRANSLATION = [20, 20, 20]      # voxels
_C.DETECTION.CROP_AUG.TRANSLATION_FRAC = 0.05         # plus U(-f, f) x patch size per axis
_C.DETECTION.CROP_AUG.MIN_INSIDE_FRAC = 0.5           # a box is a target only if this fraction lies inside the crop

_C.DETECTION.INTENSITY_AUG = CN()
_C.DETECTION.INTENSITY_AUG.NOISE_P = 0.15
_C.DETECTION.INTENSITY_AUG.NOISE_STD = [0.05, 0.15]
_C.DETECTION.INTENSITY_AUG.BLUR_P = 0.15
_C.DETECTION.INTENSITY_AUG.BLUR_SIGMA = [0.5, 1.0]
_C.DETECTION.INTENSITY_AUG.BRIGHTNESS_P = 0.2
_C.DETECTION.INTENSITY_AUG.BRIGHTNESS_SCALE = [0.75, 1.25]
_C.DETECTION.INTENSITY_AUG.CONTRAST_P = 0.2
_C.DETECTION.INTENSITY_AUG.CONTRAST_RANGE = [0.75, 1.25]
_C.DETECTION.INTENSITY_AUG.GAMMA_P = 0.3
_C.DETECTION.INTENSITY_AUG.GAMMA_RANGE = [0.7, 1.5]
_C.DETECTION.INTENSITY_AUG.GAMMA_INVERT_P = 0.1       # the gamma-corrected crop is inverted over its intensity range

_C.DETECTION.HU_SHIFT = CN()                # CTA training only: add U(RANGE) HU with probability P
_C.DETECTION.HU_SHIFT.P = 0.3
_C.DETECTION.HU_SHIFT.RANGE = [-50.0, 50.0]

_C.DETECTION.INFERENCE = CN()
_C.DETECTION.INFERENCE.PATCHES_PER_ITER = 16
_C.DETECTION.INFERENCE.NMS_TOPK = 40
_C.DETECTION.INFERENCE.NMS_OVERLAP = 0.05

# ------------------------------------------------------------------------- training
_C.TRAIN = CN()
_C.TRAIN.MAX_EPOCHS = 300
_C.TRAIN.BATCH_SIZE = 1                     # scans per GPU per step; each gives SAMPLES_PER_SCAN crops
_C.TRAIN.EFFECTIVE_BATCH_SIZE = 256         # crops per optimizer step (gradient accumulation fills the gap)
_C.TRAIN.MUON_LR = 1e-3                     # Muon: every >= 2D weight outside the AdamW group
_C.TRAIN.ADAMW_LR = 1e-4                    # AdamW: 1D tensors, embeddings, reference points, detection heads
_C.TRAIN.MIN_LR = 1e-6
_C.TRAIN.WARMUP_STEPS = 500
_C.TRAIN.WEIGHT_DECAY = 0.01
_C.TRAIN.GRAD_CLIP = 1.0
_C.TRAIN.AMP = True                         # bf16 autocast
_C.TRAIN.VAL_EVERY = 10                     # checkpoint_best.pt = lowest held-out detection loss
_C.TRAIN.CHECKPOINT_EVERY = 10
_C.TRAIN.LOG_EVERY = 20
_C.TRAIN.SEED = 42
_C.TRAIN.MAX_STEPS = 0                      # > 0: stop after this many optimizer steps (smoke tests)


def get_cfg_defaults():
    return _C.clone()
