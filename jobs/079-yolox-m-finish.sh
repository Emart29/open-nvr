#!/usr/bin/env bash
# 077 stopped in epoch 56 of 60: YOLOX kept a full checkpoint per evaluated
# epoch and the disk filled. Delete those, resume from the last finished
# epoch for the remaining epochs (no augmentation, as planned), then export
# the best checkpoint and score it next to YOLO26n (scores in results/077).
source "$(dirname "$0")/../tools/yolox_common.sh"
resume_and_report m "${YOLOX_M_BATCH:-8}"
