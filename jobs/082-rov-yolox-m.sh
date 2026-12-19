#!/usr/bin/env bash
# ROV model on Apache-2.0 code, step 3: YOLOX-m, same recipe as 081.
export YX_TASK=rov
source "$(dirname "$0")/../tools/yolox_common.sh"
train_and_report m "${YOLOX_M_BATCH:-8}"
