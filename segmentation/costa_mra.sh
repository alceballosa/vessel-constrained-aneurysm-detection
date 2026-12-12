#!/bin/bash
# MRA artery segmentation with COSTA (CESAR, Task099_COSTA, fold 0, model_best) on the crop_0.4 grid.
#   1. N4 bias-field correction (n4_mra.py)
#   2. COSTA_plan_inference_input: histogram standardisation; COSTA input = N4 image (_0000) + standardised (_0001)
#   3. COSTA_predict, written straight onto the input grid (uint8, 0 background / 1 vessel)
#
# Usage (COSTA environment active, one GPU):
#   bash segmentation/costa_mra.sh data/<dataset>/crop_0.4_compressed data/<dataset>/crop_0.4_vessel [work_dir] [n_cpu]
set -euo pipefail
IN=$(readlink -f "${1:?input folder}")
OUT=$(readlink -m "${2:?output folder}")
WORK=$(readlink -m "${3:-$OUT.costa_work}")
JOBS=${4:-8}
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$WORK" "$OUT"
python "$HERE/n4_mra.py" "$IN" "$WORK/n4" -j "$JOBS"
COSTA_plan_inference_input -i "$WORK/n4"            # -> $WORK/n4_normed/, $WORK/costa_inputs/
COSTA_predict -i "$WORK/costa_inputs" -o "$WORK/pred" -t 99 -m CESAR -f 0 -chk model_best --disable_tta
mv "$WORK"/pred/*.nii.gz "$OUT"/
echo "$(ls "$OUT"/*.nii.gz | wc -l) masks in $OUT; delete $WORK when done"
