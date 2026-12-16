#!/usr/bin/env bash
# Fetch the approved datasets into $WORK/data and report what arrived.
#   SeaDronesSee ODv2 (CC0 1.0): official server, else the Hugging Face copy
#   dronefreak/SeaDronesSee (CC0, YOLO format, train 8,930 / val 1,547).
#   UAV-OBB v4 (CC BY 4.0): Mendeley Data 6snrjwcpkh.
set -uo pipefail
export PATH="$WORK/bin:$PATH"; PY="$WORK/venv/bin/python"
mkdir -p "$WORK/data"; cd "$WORK/data"

echo "== SeaDronesSee"
if [ ! -d sds/data/images ]; then
  if curl -sf --max-time 20 -o /dev/null https://seadronessee.cs.uni-tuebingen.de/dataset; then
    echo "official site reachable (downloads there need a form; using the CC0 Hugging Face copy anyway)"
  else
    echo "official site not reachable; using the CC0 Hugging Face copy"
  fi
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("dronefreak/SeaDronesSee", repo_type="dataset", local_dir="sds",
                  allow_patterns=["data/**", "README.md"], max_workers=16)
PY
fi
for s in train val; do
  echo "sds $s images: $(find sds/data/images/$s -type f | wc -l)  labels: $(find sds/data/labels/$s -type f -name '*.txt' | wc -l)"
done | tee "$OUT/sds_counts.txt"

echo "== UAV-OBB"
if [ ! -d uavobb ]; then
  URL=$(curl -s --max-time 30 "https://data.mendeley.com/public-api/datasets/6snrjwcpkh/files?folder_id=root&version=4" \
        | "$PY" -c "import json,sys; print(json.load(sys.stdin)[0]['content_details']['download_url'])")
  curl -sL --max-time 1800 -o uavobb.zip "$URL"
  if "$PY" -c "import zipfile,sys; zipfile.ZipFile('uavobb.zip')" 2>/dev/null; then
    mkdir uavobb && (cd uavobb && "$PY" -c "import zipfile; zipfile.ZipFile('../uavobb.zip').extractall('.')")
  else
    echo "UAV-OBB: Mendeley sent a browser check, not the zip ($(stat -c %s uavobb.zip) bytes)." | tee "$OUT/uavobb_blocked.txt"
    echo "Fallback: download it in a browser and scp it to \$WORK/data/uavobb.zip on this box, then re-run this job."
    rm -f uavobb.zip
  fi
fi
if [ -d uavobb ]; then
  {
    echo "files by extension:"; find uavobb -type f | sed 's/.*\.//' | sort | uniq -c | sort -rn | head
    echo; echo "directories:"; find uavobb -type d | head -30
    echo; echo "first label files:"
    for f in $(find uavobb -type f \( -name '*.txt' -o -name '*.xml' -o -name '*.json' \) | head -3); do
      echo "--- $f"; head -c 800 "$f"; echo
    done
    echo; echo "an image:"; f=$(find uavobb -type f -iname '*.jpg' -o -type f -iname '*.png' | head -1); echo "$f"
    "$PY" -c "from PIL import Image; import sys; print(Image.open(sys.argv[1]).size)" "$f"
  } > "$OUT/uavobb_layout.txt" 2>&1
  cat "$OUT/uavobb_layout.txt"
fi
du -sh "$WORK/data"/* 2>/dev/null
