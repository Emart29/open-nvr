#!/usr/bin/env bash
# ROV model on Apache-2.0 code, step 2: YOLOX-s (Megvii) from its COCO
# weights at 1280 px, the aerial recipe, on the Seaclear split from 080.
# YOLO26n (062a) is scored on the same images; note it was trained on 062a's
# split, which differs slightly, so its scores here may be a little high.
export YX_TASK=rov
source "$(dirname "$0")/../tools/yolox_common.sh"
( cd "$SRC/images/train" && tar -chf "$OUT/calibration-200.tar" -T "$OUT/calibration.txt" )
ls -l "$OUT/calibration-200.tar"
score_yolo26n "$OUT/../062a-rov-seaclear-train/rov-seaclear-26n-1280.onnx"
train_and_report s "${YOLOX_S_BATCH:-16}"
