#!/usr/bin/env bash
# Third try: 061 and 062 extracted the dataset but stopped at "import yaml"
# (ultralytics no longer pulls in PyYAML here). Its own log goes to job.log.
# A second underwater detector for ROV cameras, on footage filmed BY ROVs:
# YOLO26n on the Seaclear Marine Debris dataset (TU Delft / University of
# Dubrovnik, CC BY 4.0, doi:10.4121/4f1dff25-e157-4399-a5d4-478055461689):
# 8,610 images at 1920x1080 from Croatia and Marseille, 40 classes of litter,
# animals, plants and robot parts, labelled in COCO.
# Same recipe as 060 (COU) and 031 (aerial), so the three compare.
set -euo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
export UV_NO_CACHE=1
export PATH="$WORK/bin:$PATH"
mkdir -p "$WORK/bin"

if [ ! -x "$WORK/bin/uv" ]; then
  curl -fsSL -o /tmp/uv.tgz https://github.com/astral-sh/uv/releases/download/0.5.31/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf /tmp/uv.tgz -C /tmp && cp /tmp/uv-x86_64-unknown-linux-gnu/uv "$WORK/bin/uv"
fi
if [ ! -x "$WORK/venv/bin/python" ]; then
  uv venv -q --python 3.11 "$WORK/venv"
  VIRTUAL_ENV="$WORK/venv" uv pip install -q --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
fi
VIRTUAL_ENV="$WORK/venv" uv pip install -q "ultralytics==8.4.200" "onnx>=1.16" "pyyaml>=6"
PY="$WORK/venv/bin/python"
"$PY" -c "import ultralytics; assert ultralytics.__version__ == '8.4.200', ultralytics.__version__"

# 7-Zip's own Linux build, for the .rar (no sudo, no unrar package).
if [ ! -x "$WORK/bin/7zz" ]; then
  curl -fsSL -o /tmp/7z.tar.xz https://github.com/ip7z/7zip/releases/download/24.09/7z2409-linux-x64.tar.xz
  tar -xJf /tmp/7z.tar.xz -C /tmp 7zz && cp /tmp/7zz "$WORK/bin/7zz"
fi

D="$WORK/data/seaclear"
if [ ! -f "$D/.ok" ]; then
  mkdir -p "$D"; df -h "$HOME" | tail -1
  RAR="$D/seaclear.rar"
  # 061 stopped after the download, so the file may already be here.
  if [ ! -f "$RAR" ] || [ "$(md5sum "$RAR" | cut -d' ' -f1)" != 1cfcf0c2fa3ef0dc219a66f063c2fe99 ]; then
    echo "downloading"
    curl -fSL --retry 3 -o "$RAR" https://data.4tu.nl/file/4f1dff25-e157-4399-a5d4-478055461689/e1240a2e-915e-4858-93ab-c004b26b5a5f
  else
    echo "reusing the download from 061"
  fi
  ls -l "$RAR"
  SUM=$(md5sum "$RAR" | cut -d' ' -f1)
  if [ "$SUM" != 1cfcf0c2fa3ef0dc219a66f063c2fe99 ]; then
    echo "MD5 $SUM does not match the record (1cfcf0c2…); the download is not the dataset:"; head -c 300 "$RAR"; echo
    echo "Download it in a browser from https://doi.org/10.4121/4f1dff25-e157-4399-a5d4-478055461689 and scp it to $RAR"
    exit 1
  fi
  echo "MD5 OK"
  rm -rf "$D/raw"; mkdir -p "$D/raw"
  "$WORK/bin/7zz" l "$RAR" | tail -5
  # 7-Zip reports its errors on stdout, so it goes to the log (061 sent it
  # to /dev/null and failed without a word). -bsp0: no progress lines.
  "$WORK/bin/7zz" x -y -bsp0 -o"$D/raw" "$RAR"
  rm "$RAR"
  touch "$D/.ok"
  df -h "$HOME" | tail -1
fi
find "$D/raw" -maxdepth 3 -type d | head -40
find "$D/raw" -name '*.json' | head

# COCO -> YOLO. No official split, and the images are video frames, so a
# random split would put near-copies of training frames into val/test. Each
# site-camera folder is cut in order instead: first 80% train, next 10% val,
# last 10% test. Every site is in every split; no frame has a twin across.
"$PY" - "$D" "$OUT" <<'PY'
import sys, json, pathlib, collections, yaml
d, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
raw, yolo = d / "raw", d / "yolo"
jsons = sorted(raw.rglob("*.json"), key=lambda p: -p.stat().st_size)
coco = json.loads(jsons[0].read_text())
print("annotations from", jsons[0].relative_to(raw))
cats = sorted(coco["categories"], key=lambda c: c["id"])
idx = {c["id"]: i for i, c in enumerate(cats)}
names = [c["name"] for c in cats]
jpgs = {p.relative_to(raw).as_posix(): p for p in raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
by_base = collections.defaultdict(list)
for rel, p in jpgs.items():
    by_base[p.name].append(p)
def find(fn):
    fn = fn.replace("\\", "/")
    for rel, p in jpgs.items():
        if rel.endswith(fn):
            return p
    hits = by_base.get(pathlib.PurePosixPath(fn).name, [])
    return hits[0] if len(hits) == 1 else None
anns = collections.defaultdict(list)
for a in coco["annotations"]:
    anns[a["image_id"]].append(a)
groups, missing = collections.defaultdict(list), 0
for im in coco["images"]:
    p = find(im["file_name"])
    if p is None:
        missing += 1; continue
    groups[p.parent].append((p, im))
print(f"{sum(map(len, groups.values()))} images found, {missing} missing, {len(groups)} folders")
counts = collections.Counter()
per_split = collections.Counter()
for folder, items in sorted(groups.items()):
    items.sort(key=lambda t: t[0].name)
    n = len(items)
    for k, (p, im) in enumerate(items):
        split = "train" if k < 0.8 * n else ("val" if k < 0.9 * n else "test")
        per_split[split] += 1
        stem = f"{folder.relative_to(raw).as_posix().replace('/', '__')}__{p.stem}"
        (yolo / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo / "labels" / split).mkdir(parents=True, exist_ok=True)
        link = yolo / "images" / split / f"{stem}{p.suffix.lower()}"
        if not link.exists():
            link.symlink_to(p)
        W, H = im["width"], im["height"]
        lines = []
        for a in anns.get(im["id"], []):
            x, y, w, h = a["bbox"]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            lines.append(f"{idx[a['category_id']]} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
            if split == "train":
                counts[names[idx[a['category_id']]]] += 1
        (yolo / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
cfg = {"path": str(yolo), "train": "images/train", "val": "images/val", "test": "images/test",
       "names": dict(enumerate(names))}
(yolo / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
(out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(dict(per_split))
print("training boxes per class:")
for n, c in counts.most_common():
    print(f"  {n:28s} {c}")
PY

NAME=rov-seaclear-26n-1280
"$PY" - "$D/yolo/data.yaml" "$NAME" "$OUT" <<'PY'
import sys, shutil, pathlib
from ultralytics import YOLO
data, name, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
m = YOLO("yolo26n.pt")
m.train(data=data, imgsz=1280, epochs=80, batch=32, workers=14, patience=25, seed=0,
        project=str(pathlib.Path.home() / "opennvr-work/runs"), name=name, exist_ok=True)
run = pathlib.Path.home() / "opennvr-work/runs" / name
best = YOLO(str(run / "weights/best.pt"))
for split in ("val", "test"):
    r = best.val(data=data, split=split, imgsz=1280, batch=16, plots=True,
                 project=str(out), name=f"eval-{split}", exist_ok=True)
    print(f"{split} mAP50 {r.box.map50:.4f} mAP50-95 {r.box.map:.4f}")
    for j, i in enumerate(r.box.ap_class_index):
        print(f"  {split} {r.names[int(i)]:28s} mAP50 {r.box.ap50[j]:.3f}")
shutil.copy(run / "weights/best.pt", out / "best.pt")
for f in ("results.csv", "results.png", "args.yaml"):
    if (run / f).exists(): shutil.copy(run / f, out / f)
best.export(format="onnx", opset=12, imgsz=1280, simplify=False, end2end=False)
shutil.copy(run / "weights/best.onnx", out / f"{name}.onnx")
PY
sha256sum "$OUT"/*.onnx | tee "$OUT/sha256.txt"
# Free the disk for the next job; the dataset can be downloaded again.
rm -rf "$D"
df -h "$HOME" | tail -1
