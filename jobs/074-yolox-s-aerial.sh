#!/usr/bin/env bash
# The faster option: YOLOX-s, same recipe as 073.
source "$(dirname "$0")/../tools/yolox_common.sh"
train_and_report s "${YOLOX_S_BATCH:-16}"
