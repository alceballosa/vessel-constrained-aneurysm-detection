# Vessel segmentation

For each CTA scan, we produce an artery/vein mask using DynaVessel. For MRA, we obtain an artery mask using the
intracranial artery segmentation model proposed by Mou et al. (COSTA).

Both commands below write `data/<dataset>/crop_0.4_vessel/<seriesuid>.nii.gz` (uint8) on the grid of
`data/<dataset>/crop_0.4_compressed/<seriesuid>.nii.gz`.

## CTA: DynaVessel (0 background, 1 artery, 2 vein)

Requirements: [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) (tested with 2.8.1, PyTorch 2.7), `SimpleITK`, `scipy`,
one GPU. The model folder goes in `weights/dynavessel/`:

```
weights/dynavessel/
  dataset.json
  plans.json
  dataset_fingerprint.json
  fold_all/checkpoint_best.pth
```

```bash
for d in lia_internal_train lia_internal_test lia_external_test cmha; do
    python segmentation/dynavessel_cta.py data/$d/crop_0.4_compressed data/$d/crop_0.4_vessel --model weights/dynavessel
done
```

Per scan: resample to 0.468 mm (linear), nnU-Net sliding-window prediction (step 0.5), labels back to the
`crop_0.4_compressed` grid (nearest neighbour), then removal of connected components whose centre of mass lies more than
120 mm from the centre of mass of the largest component.

## MRA: COSTA (0 background, 1 artery)

Requirements: [COSTA](https://github.com/iMED-Lab/COSTA) installed in its own environment (Python 3.9, nnU-Net v1);
one GPU. Weights: `Task099_COSTA.zip` from [Zenodo 10957925](https://zenodo.org/records/10957925).

```bash
export RESULTS_FOLDER=<costa_models> nnUNet_raw_data_base=<costa_tmp> nnUNet_preprocessed=<costa_tmp>
mkdir -p $RESULTS_FOLDER/COSTA/CESAR/Task099_COSTA
unzip Task099_COSTA.zip -d $RESULTS_FOLDER/COSTA/CESAR/Task099_COSTA   # -> COSTA__nnUNetPlansv2.1/fold_0/model_best.model

for d in rsna_mra adam brisbane lausanne; do
    bash segmentation/costa_mra.sh data/$d/crop_0.4_compressed data/$d/crop_0.4_vessel
done
```

Per scan, on the `crop_0.4_compressed` grid: COSTA histogram standardisation (`COSTA_plan_inference_input`), then
`COSTA_predict -t 99 -m CESAR -f 0 -chk model_best` with the scan and its standardised copy as the two input channels.
COSTA writes the masks on its input grid.
