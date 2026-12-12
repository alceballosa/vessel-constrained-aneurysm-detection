# Preprocessing

Input: one NIfTI per scan, named `<seriesuid>.nii.gz` as listed in `labels/scans/<dataset>.txt`, in
`data/<dataset>/og/`. Output: the scans the labels index into.

```
data/<dataset>/og/<seriesuid>.nii.gz                    original scan
data/<dataset>/crop_0.4_compressed/<seriesuid>.nii.gz   0.4 mm, top 425 slices, int16 (this step)
data/<dataset>/crop_0.4_vessel/<seriesuid>.nii.gz       vessel mask (../segmentation)
```

Requirements: Python 3.10+, `SimpleITK`, `numpy`, `nibabel`.

## 1. `og/` -> `crop_0.4_compressed/`

```bash
for d in lia_internal_train lia_internal_test lia_external_test cmha; do
    python preprocessing/preprocess.py data/$d/og data/$d/crop_0.4_compressed --modality cta -j 8
done
for d in rsna_mra adam brisbane lausanne; do
    python preprocessing/preprocess.py data/$d/og data/$d/crop_0.4_compressed --modality mra -j 8
done
```

Per scan: linear resample to 0.4 mm (output size `int(size * spacing / 0.4)`, origin and direction kept), keep the top
425 slices, clip CTA at -512 HU, round to int16. CTA scans already within 0.01 mm of 0.4 mm on every axis are not
resampled; their headers keep the original spacing (e.g. 0.390625 mm).

## 2. Check the grids

```bash
python preprocessing/check_grid.py data/lia_internal_test/crop_0.4_compressed lia_internal_test
```

Compares the orientation, spacing and shape of every scan with `labels/scan_geometry.json`.
