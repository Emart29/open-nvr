#!/usr/bin/env bash
# UAV-OBB v4 (CC BY 4.0, Mendeley Data 6snrjwcpkh): wait for the zip copied
# Retry of 013: job 012 deleted the first copy while scp was still writing it.
# to the box ($WORK/data/uavobb.zip), unpack it, and report the layout and
# sample labels for the converter.
set -uo pipefail
PY="$WORK/venv/bin/python"; cd "$WORK/data"
if [ ! -d uavobb ]; then
  # Wait (up to 8 hours) for the zip copied from a browser download (scp),
  # then until it stops growing: Mendeley refuses this box's own downloads.
  for i in $(seq 1 480); do [ -s uavobb.zip ] && break; sleep 60; done
  [ -s uavobb.zip ] || { echo "No uavobb.zip after 8 hours." | tee "$OUT/uavobb_blocked.txt"; exit 1; }
  prev=-1; while [ "$(stat -c %s uavobb.zip)" != "$prev" ]; do prev=$(stat -c %s uavobb.zip); sleep 60; done
  echo "uavobb.zip arrived: $(stat -c %s uavobb.zip) bytes"
  if "$PY" -c "import zipfile; zipfile.ZipFile('uavobb.zip')" 2>/dev/null; then
    mkdir uavobb && (cd uavobb && "$PY" -c "import zipfile; zipfile.ZipFile('../uavobb.zip').extractall('.')") \
      && rm -f uavobb.zip
  else
    echo "Not a zip ($(stat -c %s uavobb.zip 2>/dev/null) bytes): Mendeley's browser check again, or the copy is incomplete." \
      | tee "$OUT/uavobb_blocked.txt"; exit 1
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
