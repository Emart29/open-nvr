#!/usr/bin/env bash
# (073 again, after 076 re-merged the data; onnxruntime-gpu pin fixed.)
# The aerial model again, on Apache-2.0 code: YOLOX-m (Megvii) fine-tuned
# from its COCO weights at 1280 px, the same ten classes and the same
# train/val/test split as YOLO26n v1.0 (job 021). Then a plain ONNX (standard
# head, no decode), and both models scored by one script on the same images.
source "$(dirname "$0")/../tools/yolox_common.sh"

# 200 training pictures for 8-bit calibration, half sea, half land
# (SeaDronesSee is CC0; UAV-OBB is CC BY 4.0, Mendeley Data 6snrjwcpkh).
( cd "$WORK/data/aerial/images/train" && tar -chf "$OUT/calibration-200.tar" -T "$OUT/calibration.txt" )
ls -l "$OUT/calibration-200.tar"

score_yolo26n
train_and_report m "${YOLOX_M_BATCH:-8}"
