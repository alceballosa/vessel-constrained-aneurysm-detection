# Labels

Bounding-box labels for every training and evaluation set used in the paper. Each row is one aneurysm, annotated with a
tight bounding cuboid.

```
seriesuid,coordX,coordY,coordZ,w,h,d
```

- `seriesuid`: scan name, i.e. the file name of the preprocessed scan without `.nii.gz`.
- `coordX, coordY, coordZ`: box centre in voxel indices of the preprocessed scan
  (`crop_0.4_compressed/<seriesuid>.nii.gz`, 0.4 mm isotropic, top 425 axial slices), along array axes 0 / 1 / 2 as
  loaded by nibabel.
- `w, h, d`: full box extents in voxels along the same axes.

The boxes only line up with scans produced by [`preprocessing/`](../preprocessing).

`scans/<dataset>.txt` lists every scan of each set, including healthy scans (no rows in the label file). Training uses
all listed scans; the evaluation counts false positives over all listed scans.

`scan_geometry.json` gives, for every scan of every set, the grid the labels apply to: `orientation` (axis codes of
the NIfTI header, nibabel convention), `spacing` (mm, header zooms) and `shape` (cropped size, nibabel array axes
0 / 1 / 2). Use it to check that your preprocessed scans match before training or evaluating:

```json
{"lia_external_test": {"ExtA0001": {"orientation": "LPS", "spacing": [0.4, 0.4, 0.4], "shape": [...]}, ...}, ...}
```

| Set | File | Scans | Healthy / Diseased | Aneurysms |
|---|---|---|---|---|
| LIA Internal Train (CTA) | `train/lia_internal_train.csv` | 1,186 | 5 / 1,181 | 1,352 |
| RSNA (MRA) | `train/rsna_mra.csv` | 1,248 | 702 / 546 | 636 |
| LIA Internal Test (CTA) | `test/lia_internal_test.csv` | 152 | 50 / 102 | 126 |
| LIA External Test (CTA) | `test/lia_external_test.csv` | 138 | 46 / 92 | 101 |
| CMHA (CTA) | `test/cmha.csv` | 143 | 45 / 98 | 104 |
| ADAM (MRA) | `test/adam.csv` | 113 | 20 / 93 | 125 |
| Brisbane (MRA) | `test/brisbane.csv` | 65 | 0 / 65 | 77 |
| Lausanne (MRA) | `test/lausanne.csv` | 296 | 129 / 167 | 198 |
| Private (CTA) | `test/hospital140.csv` | 143 | 2 / 141 | 211 |

Notes:
- ADAM: the 33 treated aneurysms are excluded, to match the evaluation setup defined by the challenge authors.
- Brisbane: all 65 scans are from patients with aneurysms; 4 of them have no aneurysm label in the MRA scan, so they
  have no rows.
- Private (`hospital140`): a private CTA dataset from Boston, USA, intended to cover smaller and more challenging
  cases. The scans are not publicly available; the possibility of sharing them is being assessed. Its labels are
  included for completeness.
