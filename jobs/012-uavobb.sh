#!/usr/bin/env bash
# UAV-OBB v4 (CC BY 4.0, Mendeley Data 6snrjwcpkh): unpack the zip copied to
# the box ($WORK/data/uavobb.zip), else try Mendeley once more (a plain
# request; if Mendeley answers with its browser check, stop). Then report the
# layout and sample labels for the converter.
set -uo pipefail
PY="$WORK/venv/bin/python"; cd "$WORK/data"
if [ ! -d uavobb ]; then
  OURS=0
  if [ -s uavobb.zip ]; then
    # A copy may still be arriving (scp): wait until it stops growing.
    prev=-1; while [ "$(stat -c %s uavobb.zip)" != "$prev" ]; do prev=$(stat -c %s uavobb.zip); sleep 60; done
  else
    OURS=1
    URL=$(curl -s --max-time 30 "https://data.mendeley.com/public-api/datasets/6snrjwcpkh/files?folder_id=root&version=4" \
          | "$PY" -c "import json,sys; print(json.load(sys.stdin)[0]['content_details']['download_url'])")
    curl -sL --max-time 3600 -o uavobb.zip "$URL"
  fi
  if "$PY" -c "import zipfile; zipfile.ZipFile('uavobb.zip')" 2>/dev/null; then
    mkdir uavobb && (cd uavobb && "$PY" -c "import zipfile; zipfile.ZipFile('../uavobb.zip').extractall('.')") \
      && rm -f uavobb.zip
  else
    echo "Not a zip ($(stat -c %s uavobb.zip 2>/dev/null) bytes): Mendeley's browser check again, or the copy is incomplete." \
      | tee "$OUT/uavobb_blocked.txt"; [ "$OURS" = 1 ] && rm -f uavobb.zip; exit 1
  fi
fi
# nested zips (a download-all wraps the dataset)
while z=$(find uavobb -name '*.zip' | head -1) && [ -n "$z" ]; do
  d="${z%.zip}"; mkdir -p "$d" && "$PY" -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$z" "$d" && rm -f "$z"
done
{
  echo "files by extension:"; find uavobb -type f | sed 's/.*\.//' | sort | uniq -c | sort -rn | head
  echo; echo "directories (with file counts):"
  find uavobb -type d | while read -r d; do echo "$(find "$d" -maxdepth 1 -type f | wc -l) $d"; done | head -40
  echo; echo "sample label files:"
  for f in $(find uavobb -type f \( -name '*.txt' -o -name '*.xml' -o -name '*.json' \) | head -3); do
    echo "--- $f"; head -c 1200 "$f"; echo
  done
  f=$(find uavobb -type f \( -iname '*.jpg' -o -iname '*.png' \) | head -1); echo; echo "an image: $f"
  "$PY" -c "from PIL import Image; import sys; print(Image.open(sys.argv[1]).size)" "$f"
} > "$OUT/uavobb_layout.txt" 2>&1
cat "$OUT/uavobb_layout.txt"; du -sh uavobb; df -h "$WORK" | tail -1
