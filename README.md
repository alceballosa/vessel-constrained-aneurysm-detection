# A unified, vessel-constrained architecture for detecting aneurysms in CTA and MRA scans

Code, labels and model weights for our vessel-constrained aneurysm detector.

We present a multi-domain architecture for aneurysm detection in 3D CTA and MRA scans, consisting of a strong CNN
backbone and a lightweight encoder-decoder detection transformer which operates on sparse, multi-scale feature maps. By
focusing only on the vascular territories in higher resolution features, the computational cost of processing such
dense 3D volumes is significantly reduced. To prevent failures resulting from incomplete vessel extractions, we
introduce an aneurysm token classification head before vessel-based filtering, which is used to recover tokens that
could target lesions. In addition to reducing the computational overhead, we find that this vessel-centric approach
enables straightforward training on CTA and MRA scans, despite the differences in contrast and vascular coverage
between both domains.

![Architecture](figures/architecture.png)

*Our vessel-constrained architecture for aneurysm detection in CTA and MRA. A MedNeXt backbone produces multi-scale
features at strides 8, 16, 32 based on a 96³ input patch at 0.4 mm spacing. The features are filtered using a vessel
mask obtained from a frozen model and a per-token aneurysm classification head that estimates whether a non-segmented
token could contain an aneurysm or part of it. The selected tokens are then fed into an encoder-decoder detector for
aneurysm localization.*

## Method

**Vessel-guided token filtering.** We use a pre-computed vessel mask with artery and vein channels to deterministically
select tokens that overlap with vessels and thus are likely to contain aneurysms. At the finest level (patch size 8) we
keep tokens that overlap in at least 10 % of their voxels with the (1-voxel dilated) artery mask; at patch size 16, any
token that overlaps in at least 1 % of its voxels with arteries or veins; at patch size 32, all tokens.

**Learnable aneurysm token selection.** Vessel segmentation models often fail to fully segment vessel segments with
aneurysms, infundibula, and other cerebrovascular abnormalities. A lightweight token-level aneurysm classification head
identifies the tokens that might contain an aneurysm, and these are combined with the vessel tokens before the
detection Transformer localizes the aneurysms on the sparsified volume.

![Vessel coverage](figures/vessel_coverage.png)

*Aneurysms captured versus missed by the vessel filter on the LIA Internal Test dataset. Each column shows a single
axial slice through the aneurysm center: top row, CTA; bottom row, vessel segmentation. Panels (a)–(c) are captured
cases where the aneurysm-centered token cell at stride 8 has ≥ 10 % vessel coverage, so the finest pyramid level
captures the lesion. Panels (d)–(f) are missed cases where vessel coverage at stride 8 falls below the threshold and
the finest level drops the token, so the transformer must rely on coarser levels (stride 16 or 32) to localize the
lesion.*

**Multi-domain training.** The same model is trained jointly on CTA and MRA scans, with domain-pure batches: each
batch holds either CTA or MRA patches.

## Datasets

We do not redistribute any images. Download each dataset from its source, then follow
[Preprocessing](#preprocessing). Labels for every set are in [`labels/`](labels).

| Dataset | Modality | Used for | Source | Access |
|---|---|---|---|---|
| LIA (Large Intracranial Aneurysm), internal set | CTA | Internal Train (1,186) / Internal Test (152) | [Zenodo 6801398](https://zenodo.org/records/6801398) | Request on Zenodo (institutional email, affiliation, intended use); non-commercial |
| LIA, external set | CTA | External Test (138) | [Zenodo 6801398](https://zenodo.org/records/6801398) | As above |
| CMHA | CTA | Test (143) | [figshare 26965450](https://doi.org/10.6084/m9.figshare.26965450) | Open, CC BY 4.0 |
| RSNA Intracranial Aneurysm Detection 2025 | MRA (TOF) | Train (1,248) | [Kaggle](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection) (series with `Modality == "MRA"`) | Kaggle account, accept the competition rules; non-commercial |
| Lausanne TOF-MRA Aneurysm Cohort | MRA (TOF) | Test (296) | [OpenNeuro ds003949](https://openneuro.org/datasets/ds003949/versions/1.0.1) | Open, CC0 |
| Royal Brisbane TOF-MRA Aneurysm Database | MRA (TOF) | Test (65) | [OpenNeuro ds005096 v1.0.3](https://openneuro.org/datasets/ds005096/versions/1.0.3) | Open, CC0 |
| ADAM (MICCAI 2020), public training set | MRA (TOF) | Test (113) | Challenge organisers ([Timmins et al., 2021](https://doi.org/10.1016/j.neuroimage.2021.118216)); the original website (adam.isi.uu.nl) is currently offline | Registration and data agreement with the organisers |
| Private | CTA | Test (143) | Not publicly available; the possibility of sharing it is being assessed | — |

## Model weights

Download the model weights from [Google Drive](https://drive.google.com/drive/folders/1-sbsr4NjnloTN2pUhb91LPQzoXortXrJ?usp=sharing)
into `weights/` at the repository root:

```
weights/
├── cta_mra/checkpoint.pt   # CTA+MRA detector (configs/cta_mra.yaml)
└── dynavessel/             # CTA artery/vein segmentation (nnU-Net v2 model folder)
    ├── dataset.json
    ├── dataset_fingerprint.json
    ├── plans.json
    └── fold_all/checkpoint_best.pth
```

MRA vessel masks come from the intracranial artery segmentation model of Mou et al. (COSTA), using the authors' weights
(see [`segmentation/README.md`](segmentation/README.md)).

<!-- REMAINING SECTIONS -->

## Results

![Predictions](figures/predictions.png)

*Predictions of our model on CTA (top row, LIA Int.) and MRA (bottom row, ADAM) at IoU ≥ 0.3 and 0.5 FPs per scan.
Blue = correct prediction, orange = ground truth, red = failed prediction. True positives: (a)–(c), (g)–(i). False
negatives: (d), (e), (j), (k). False positives: (f), (l), both likely unannotated aneurysms.*

## Citation

```bibtex
@inproceedings{ceballosarroyo2027vesselconstrained,
  title  = {A unified, vessel-constrained architecture for detecting aneurysms in CTA and MRA scans},
  author = {Ceballos-Arroyo, Alberto Mario and Lin, Chu-Hsuan and Kim, Jisoo and Arnett, Nathan and Qin, Lei and
            Young, Geoffrey S. and Jiang, Huaizu},
  note   = {Under review},
  year   = {2027}
}
```
