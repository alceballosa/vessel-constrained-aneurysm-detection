# Preprocessing

We resample all scans to 0.4 mm spacing and crop to 425 axial slices, which preserves the full brain for over 99% of
our data. We clip CTA scans to a HU range of [0, 800], after which we use Z-score normalization. Since MRI intensity
values are unbounded, we only use Z-score normalization on the MRA datasets.

Resampling and cropping are done once, by the commands below. Clipping and Z-score normalization happen in the data
loader.

Input: one NIfTI per scan, named `<seriesuid>.nii.gz` as listed in `labels/scans/<dataset>.txt`, in
`data/<dataset>/og/`.

```
data/<dataset>/og/<seriesuid>.nii.gz                    original scan
data/<dataset>/crop_0.4_compressed/<seriesuid>.nii.gz   0.4 mm, 425 axial slices, int16 (this step)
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

Per scan:
- Linear resampling to 0.4 mm. The output size is `int(size * spacing / 0.4)`; origin and direction are kept. For CTA,
  a spacing within 0.01 mm of 0.4 mm on every axis counts as 0.4 mm, and the scan keeps its own grid
  (e.g. 0.390625 x 0.390625 x 0.4 mm).
- The top (most superior) 425 axial slices are kept.
- The result is stored as int16, with CTA values below -512 HU set to -512.

## 2. Check the grids

```bash
python preprocessing/check_grid.py data/lia_internal_test/crop_0.4_compressed lia_internal_test
```

This compares the orientation, spacing and shape of every scan with `labels/scan_geometry.json`.
