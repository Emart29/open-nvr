#!/usr/bin/env bash
# Merge SeaDronesSee + UAV-OBB into one YOLO dataset ($WORK/data/aerial),
# and move to Ultralytics 8.4.200 (YOLO26, the family OpenNVR's Tier-0 uses).
set -euo pipefail
PY="$WORK/venv/bin/python"; TOOLS="$(cd "$(dirname "$0")/../tools" && pwd)"
echo "== UAV-OBB data.yaml and readme (licence check)"
cat "$WORK"/data/uavobb/UAV-OBB/data.yaml; echo
for f in "$WORK"/data/uavobb/UAV-OBB/*.txt; do echo "--- $f"; head -c 1500 "$f"; echo; done
cp "$WORK"/data/uavobb/UAV-OBB/data.yaml "$OUT/uavobb_data.yaml"
echo "== merge"
rm -rf "$WORK/data/aerial"
"$PY" -I "$TOOLS/merge.py" "$WORK" "$OUT"
cp "$WORK/data/aerial/data.yaml" "$OUT/aerial_data.yaml"
echo "== ultralytics"
UV_NO_CACHE=1 VIRTUAL_ENV="$WORK/venv" "$WORK/bin/uv" pip install -q "ultralytics==8.4.200"
"$PY" -c "import ultralytics, torch; print('ultralytics', ultralytics.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
touch "$WORK/data/aerial/.ok"; du -sh "$WORK/data/aerial"; df -h "$WORK" | tail -1
