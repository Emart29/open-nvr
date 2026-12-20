#!/usr/bin/env bash
# ROV models: fold the leftover Shape nodes (onnxsim) so the Qualcomm head
# split works on them, and prove the output is unchanged. Writes *-sim.onnx
# next to this job's results; the originals stay as they are.
set -euo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
YV="$WORK/venv-yolox"; PYX="$YV/bin/python"
TOOLS="$(cd "$(dirname "$0")/../tools" && pwd)"
RES="$(cd "$OUT/.." && pwd)"
export UV_NO_CACHE=1 PATH="$WORK/bin:$PATH"
VIRTUAL_ENV="$YV" uv pip install -q onnxsim==0.4.36
for name in rov-yolox-s-1280 rov-yolox-m-1280; do
  src=""
  for d in "$RES/081-rov-yolox-s" "$RES/082-rov-yolox-m" "$WORK/big-results/082-rov-yolox-m"; do
    [ -f "$d/$name.onnx" ] && src="$d/$name.onnx" && break
  done
  [ -n "$src" ] || { echo "$name.onnx not found"; exit 3; }
  "$PYX" -I "$TOOLS/onnx_simplify.py" "$src" "$OUT/$name-sim.onnx" | tee -a "$OUT/simplify.jsonl"
done
cd "$OUT" && sha256sum ./*-sim.onnx | tee sha256.txt
