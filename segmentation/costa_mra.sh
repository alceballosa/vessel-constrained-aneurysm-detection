#!/bin/bash
# MRA artery segmentation with COSTA (CESAR, Task099_COSTA, fold 0, model_best) on the crop_0.4 grid.
#   1. COSTA_plan_inference_input: histogram standardisation; COSTA input = scan (_0000) + standardised scan (_0001)
#   2. COSTA_predict, written straight onto the input grid (uint8, 0 background / 1 artery)
#
# Usage (COSTA environment active, RESULTS_FOLDER set, one GPU):
#   bash segmentation/costa_mra.sh data/<dataset>/crop_0.4_compressed data/<dataset>/crop_0.4_vessel [work_dir]
set -euo pipefail
IN=$(readlink -f "${1:?input folder}")
OUT=$(readlink -m "${2:?output folder}")
WORK=$(readlink -m "${3:-$OUT.costa_work}")

mkdir -p "$WORK/scans" "$OUT"
for f in "$IN"/*.nii.gz; do
    [ -e "$OUT/$(basename "$f")" ] || ln -sfn "$f" "$WORK/scans/"
done
COSTA_plan_inference_input -i "$WORK/scans"        # -> $WORK/scans_normed/, $WORK/costa_inputs/
COSTA_predict -i "$WORK/costa_inputs" -o "$WORK/pred" -t 99 -m CESAR -f 0 -chk model_best --disable_tta
mv "$WORK"/pred/*.nii.gz "$OUT"/
echo "$(ls "$OUT"/*.nii.gz | wc -l) masks in $OUT; $WORK can be deleted"
