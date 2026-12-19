#!/usr/bin/env bash
# ROV model on Apache-2.0 code, step 1: the Seaclear Marine Debris data set
# again (TU Delft / SeaClear, CC BY 4.0, doi:10.4121/4f1dff25-e157-4399-a5d4-478055461689),
# converted with the fixed matcher (tools/seaclear2yolo.py). First frees the
# disk of the aerial training data: its results and fp16 weights are on the
# branch and the YOLOX-m ONNX stays in big-results (cleared with Varun).
set -uo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
export PATH="$WORK/bin:$PATH"
TOOLS="$(cd "$(dirname "$0")/../tools" && pwd)"
df -h "$HOME" | tail -1
rm -rf "$WORK/data/sds" "$WORK/data/uavobb" "$WORK/data/aerial" "$WORK/data/aerial-coco" \
       "$WORK/yolox-runs" "$WORK/m-ckpt-safe"
df -h "$HOME" | tail -1

if [ ! -x "$WORK/bin/7zz" ]; then
  curl -fsSL -o /tmp/7z.tar.xz https://github.com/ip7z/7zip/releases/download/24.09/7z2409-linux-x64.tar.xz
  tar -xJf /tmp/7z.tar.xz -C /tmp 7zz && cp /tmp/7zz "$WORK/bin/7zz"
fi

D="$WORK/data/seaclear"; RAR="$D/seaclear.rar"; MD5=1cfcf0c2fa3ef0dc219a66f063c2fe99
URL=https://data.4tu.nl/file/4f1dff25-e157-4399-a5d4-478055461689/e1240a2e-915e-4858-93ab-c004b26b5a5f
mkdir -p "$D"
if [ ! -f "$D/raw/.ok" ]; then
  # 1.7 GB; 4TU dropped job 064's transfer after 79 minutes, so resume (-C -)
  # instead of starting again, for up to 20 tries.
  for i in $(seq 1 20); do
    [ "$(stat -c %s "$RAR" 2>/dev/null || echo 0)" = 1711829309 ] && break
    echo "$(date -u +%H:%M) download try $i, have $(stat -c %s "$RAR" 2>/dev/null || echo 0) bytes"
    curl -fSL -sS -C - --retry 3 --connect-timeout 30 -o "$RAR" "$URL" || sleep 30
  done
  ls -l "$RAR"
  [ "$(md5sum "$RAR" | cut -d' ' -f1)" = "$MD5" ] || { echo "MD5 does not match the record"; exit 1; }
  echo "MD5 OK"
  rm -rf "$D/raw"; mkdir -p "$D/raw"
  "$WORK/bin/7zz" x -y -bsp0 -o"$D/raw" "$RAR" || exit 1
  rm -f "$RAR"; touch "$D/raw/.ok"
fi
df -h "$HOME" | tail -1

rm -rf "$WORK/data/rov" "$WORK/data/rov-coco"
python3 -I "$TOOLS/seaclear2yolo.py" "$D/raw" "$WORK/data/rov" "$OUT" || exit 1
touch "$WORK/data/rov/.ok"
