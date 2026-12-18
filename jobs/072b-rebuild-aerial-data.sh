#!/usr/bin/env bash
# Rebuild the merged aerial set (jobs 010, 014, 021) for the YOLOX runs: it
# was cleared off the box with the rest. Same sources, same converter, same
# split. SeaDronesSee (CC0) comes from Hugging Face; UAV-OBB (CC BY 4.0)
# must be copied in by hand as $WORK/data/uavobb.zip (Mendeley refuses the
# box). Then the old Ultralytics environment is deleted: the disk needs the
# room for YOLOX's, and no Ultralytics code may be in the YOLOX runs.
# 072b: the Hugging Face mirror was re-laid out on Dec 9 (shard_00N folders,
# a metadata.jsonl per shard), which broke 072's fetch. Same files, so the
# shards are flattened back and the jsonl files skipped.
set -uo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
export PATH="$WORK/bin:$PATH" UV_NO_CACHE=1
PY="$WORK/venv/bin/python"; TOOLS="$(cd "$(dirname "$0")/../tools" && pwd)"
mkdir -p "$WORK/data"; cd "$WORK/data"; rm -rf sds tmp*; df -h "$WORK" | tail -1
VIRTUAL_ENV="$WORK/venv" uv pip install -q pyyaml huggingface_hub pillow || exit 1

echo "== SeaDronesSee"
HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" - <<'PY'
import os, shutil, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

REPO, MAX = "dronefreak/SeaDronesSee", 1280
out = Path("sds"); tmp = Path(tempfile.mkdtemp(dir="."))
def flat(f):                          # data/images/train/shard_001/7.jpg -> images/train/7.jpg
    kind, split = f.split("/")[1:3]
    return Path(kind, split, f.rsplit("/", 1)[1])

files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
         if (f.startswith("data/images/") and f.lower().endswith((".jpg", ".jpeg", ".png")))
         or (f.startswith("data/labels/") and f.endswith(".txt"))]
files = [f for f in files if f.split("/")[2] in ("train", "val")]
dests = [flat(f) for f in files]
assert len(set(dests)) == len(dests), "file names repeat across shards"
todo = [f for f in files if not (out / flat(f)).exists()]
print(f"{len(files)} files, {len(todo)} to fetch", flush=True)

def one(f):
    dest = out / flat(f)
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
            im.save(dest.with_suffix(".jpg"), quality=90)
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
done
du -sh sds

echo "== UAV-OBB: waiting for uavobb.zip (copy it in with scp)"
if [ ! -d uavobb ]; then
  for i in $(seq 1 600); do [ -s uavobb.zip ] && break; sleep 60; done
  [ -s uavobb.zip ] || { echo "No uavobb.zip after 10 hours."; exit 1; }
  prev=-1; while [ "$(stat -c %s uavobb.zip)" != "$prev" ]; do prev=$(stat -c %s uavobb.zip); sleep 60; done
  echo "uavobb.zip arrived: $(stat -c %s uavobb.zip) bytes"
  "$PY" -c "import zipfile; zipfile.ZipFile('uavobb.zip')" || { echo "not a zip"; rm -f uavobb.zip; exit 1; }
  mkdir uavobb && (cd uavobb && "$PY" -c "import zipfile; zipfile.ZipFile('../uavobb.zip').extractall('.')") && rm -f uavobb.zip
fi
while z=$(find uavobb -name '*.zip' | head -1) && [ -n "$z" ]; do
  d="${z%.zip}"; mkdir -p "$d" && "$PY" -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$z" "$d" && rm -f "$z"
done
du -sh uavobb

echo "== merge (as job 021)"
rm -rf "$WORK/data/aerial"
"$PY" -I "$TOOLS/merge.py" "$WORK" "$OUT" > "$OUT/merge.log" 2>&1 || { tail -20 "$OUT/merge.log"; exit 1; }
"$PY" - "$OUT/merge_report.json" "$OUT/../021-merge/merge_report.json" <<'PY'
import json, sys
new, old = (json.load(open(p))["counts"] for p in sys.argv[1:3])
print("same counts as the YOLO26n run (021):", new == old)
if new != old:
    for k in sorted(set(new) | set(old)):
        if new.get(k) != old.get(k):
            print(" ", k, "now", new.get(k), "then", old.get(k))
PY
touch "$WORK/data/aerial/.ok"

echo "== removing the Ultralytics environment"
rm -rf "$WORK/venv" "$WORK/runs" "$WORK/yolo26n.pt"
du -sh "$WORK"/* 2>/dev/null; df -h "$WORK" | tail -1
