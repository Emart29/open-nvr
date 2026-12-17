#!/usr/bin/env bash
# 010-fetch, fixed: images only (the copy has metadata.jsonl among them), a\n# failed download fails the job, and a uavobb.zip copied to the box is used.\n# Fetch the approved datasets into $WORK/data and report what arrived.
# The box has ~14 GB free, so images are shrunk on arrival and nothing is
# kept twice.
#   SeaDronesSee ODv2 (CC0 1.0), the Hugging Face copy dronefreak/SeaDronesSee
#   (YOLO format; train 8,930 / val 1,547): each image is downloaded, shrunk
#   to at most 1280 px on its long side, and the original deleted. YOLO
#   labels are normalised, so they stay valid.
#   UAV-OBB v4 (CC BY 4.0): Mendeley Data 6snrjwcpkh; the zip is deleted
#   once unpacked.
set -uo pipefail
export PATH="$WORK/bin:$PATH"; PY="$WORK/venv/bin/python"
need_gb() { local free; free=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
            if [ "$free" -lt "$1" ]; then echo "STOP: only ${free} GB free, need $1 GB for $2"; exit 2; fi; }
mkdir -p "$WORK/data"; cd "$WORK/data"
echo "== disk at start"; df -h "$WORK" | tail -1

echo "== SeaDronesSee"
need_gb 4 "SeaDronesSee (shrunk)"
HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" - <<'PY' || { echo "SeaDronesSee download failed"; exit 1; }
import os, shutil, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

REPO, MAX = "dronefreak/SeaDronesSee", 1280
out = Path("sds"); tmp = Path(tempfile.mkdtemp(dir="."))
IMG = (".jpg", ".jpeg", ".png")
files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
         if "/test/" not in f and (
             (f.startswith("data/images/") and f.lower().endswith(IMG))
             or (f.startswith("data/labels/") and f.endswith(".txt")))]
def dest_of(f):
    d = out / f[len("data/"):]
    return d.with_suffix(".jpg") if f.startswith("data/images/") else d
todo = [f for f in files if not dest_of(f).exists()]
print(f"{len(files)} files, {len(todo)} to fetch", flush=True)

def one(f):
    dest = dest_of(f)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):          # unauthenticated: Hugging Face may rate-limit
        try:
            p = Path(hf_hub_download(REPO, f, repo_type="dataset", local_dir=tmp))
            break
        except Exception as exc:
            if attempt == 7:
                raise
            time.sleep(min(300, 15 * 2 ** attempt))
    if f.startswith("data/images/"):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if max(im.size) > MAX:
                im.thumbnail((MAX, MAX), Image.LANCZOS)
            im.save(dest, quality=90)
    else:
        shutil.move(str(p), dest)
    p.unlink(missing_ok=True)

done = 0
with ThreadPoolExecutor(16) as pool:
    for _ in pool.map(one, todo):
        done += 1
        if done % 1000 == 0:
            print(f"  {done}/{len(todo)}", flush=True)
shutil.rmtree(tmp, ignore_errors=True)
PY
for s in train val; do
  echo "sds $s images: $(find sds/images/$s -type f | wc -l)  labels: $(find sds/labels/$s -type f -name '*.txt' | wc -l)"
done | tee "$OUT/sds_counts.txt"
du -sh sds; df -h "$WORK" | tail -1

echo "== UAV-OBB"
if [ ! -d uavobb ]; then
  need_gb 2 "UAV-OBB (zip + unpacked)"
  if [ -f "$WORK/data/uavobb.zip" ]; then echo "using the uavobb.zip copied to the box"; else
  URL=$(curl -s --max-time 30 "https://data.mendeley.com/public-api/datasets/6snrjwcpkh/files?folder_id=root&version=4" \
        | "$PY" -c "import json,sys; print(json.load(sys.stdin)[0]['content_details']['download_url'])")
  curl -sL --max-time 1800 -o uavobb.zip "$URL"
  fi
  if "$PY" -c "import zipfile; zipfile.ZipFile('uavobb.zip')" 2>/dev/null; then
    mkdir uavobb && (cd uavobb && "$PY" -c "import zipfile; zipfile.ZipFile('../uavobb.zip').extractall('.')") && rm -f uavobb.zip
  else
    echo "UAV-OBB: Mendeley sent a browser check, not the zip ($(stat -c %s uavobb.zip) bytes)." | tee "$OUT/uavobb_blocked.txt"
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
    f=$(find uavobb -type f \( -iname '*.jpg' -o -iname '*.png' \) | head -1); echo; echo "an image: $f"
    "$PY" -c "from PIL import Image; import sys; print(Image.open(sys.argv[1]).size)" "$f"
  } > "$OUT/uavobb_layout.txt" 2>&1
  cat "$OUT/uavobb_layout.txt"
fi
echo "== disk at end"; du -sh "$WORK"/* 2>/dev/null; df -h "$WORK" | tail -1
