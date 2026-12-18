#!/usr/bin/env bash
# Is the merged aerial dataset (021) still on the box, for a YOLOX run on
# the same split? Lists what is there; changes nothing.
set -uo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
df -h "$HOME" | tail -1
du -sh "$WORK"/* 2>/dev/null
ls -la "$WORK/data" 2>/dev/null
for s in train val test; do
  echo "$s: $(ls "$WORK/data/aerial/images/$s" 2>/dev/null | wc -l) images, $(ls "$WORK/data/aerial/labels/$s" 2>/dev/null | wc -l) labels"
done
ls "$WORK/data/uavobb" "$WORK/data/seadronessee" 2>&1 | head
ls -la "$WORK"/big-results/* 2>/dev/null | head
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
