#!/usr/bin/env bash
# 060 again, with COU copied in by hand.
# A first underwater detector for ROV cameras: YOLO26n on COU (Common
# Objects Underwater, U of Minnesota IRVLab, CC BY-SA 4.0,
# doi:10.13020/1vwe-2707): ~10K images at 1920x1080 from pool, lake and
# ocean ROV trials, 24 classes of man-made objects (debris, dive tools, ROVs).
# Same recipe as the aerial baseline (031), so the two are comparable.
set -euo pipefail
export UV_NO_CACHE=1
export PATH="$WORK/bin:$PATH"

if [ ! -x "$WORK/bin/uv" ]; then
  mkdir -p "$WORK/bin"
  curl -fsSL -o /tmp/uv.tgz https://github.com/astral-sh/uv/releases/download/0.5.31/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf /tmp/uv.tgz -C /tmp && cp /tmp/uv-x86_64-unknown-linux-gnu/uv "$WORK/bin/uv"
fi
if [ ! -x "$WORK/venv/bin/python" ]; then
  uv venv -q --python 3.11 "$WORK/venv"
  VIRTUAL_ENV="$WORK/venv" uv pip install -q --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
fi
VIRTUAL_ENV="$WORK/venv" uv pip install -q "ultralytics==8.4.200" "onnx>=1.16"
PY="$WORK/venv/bin/python"
"$PY" -c "import ultralytics; assert ultralytics.__version__ == '8.4.200', ultralytics.__version__"

D="$WORK/data/cou"
if [ ! -f "$D/.ok" ]; then
  mkdir -p "$D"; df -h "$HOME" | tail -1
  # The site refuses scripts (060 got 403), so the zip comes from a browser,
  # copied in by scp as YOLO.zip.part and renamed when complete. Wait for it.
  for _ in $(seq 1 960); do [ -f "$D/YOLO.zip" ] && break; sleep 30; done
  [ -f "$D/YOLO.zip" ] || { echo "no $D/YOLO.zip after 8 hours"; exit 1; }
  ls -l "$D/YOLO.zip"
  if ! head -c 2 "$D/YOLO.zip" | grep -q PK; then
    echo "The download is not a zip (the site may block scripts):"; head -c 300 "$D/YOLO.zip"; echo
    exit 1
  fi
  # Python's zipfile, not unzip (not always installed). images.zip and
  # labels.zip sit inside YOLO.zip and are unpacked where they lie.
  "$PY" - "$D" <<'PY'
import sys, zipfile, pathlib
d = pathlib.Path(sys.argv[1])
while zips := sorted(d.rglob("*.zip")):
    for z in zips:
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent)
        z.unlink()
PY
  touch "$D/.ok"
fi
find "$D" -maxdepth 3 -type d | head -30
find "$D" -name 'obj.names' -exec cat {} \; | tee "$OUT/classes.txt"

# Our own data.yaml: the shipped one may carry the authors' absolute paths.
"$PY" - "$D" "$OUT" <<'PY'
import sys, pathlib, yaml
d, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
names = [l.strip() for l in next(d.rglob("obj.names")).read_text().splitlines() if l.strip()]
def split(*keys):
    # images/train or train/images, whichever the archive uses.
    for k in keys:
        for p in d.rglob(k):
            if p.is_dir() and p.parent.name == "images":
                return str(p)
            if p.is_dir() and (p / "images").is_dir():
                return str(p / "images")
    raise SystemExit(f"no images/{keys} under {d}")
cfg = {"train": split("train"), "val": split("val", "valid"), "test": split("test"), "names": dict(enumerate(names))}
(d / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
(out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
for k in ("train", "val", "test"):
    print(k, sum(1 for _ in pathlib.Path(cfg[k]).glob("*.jpg")), "images")
print(len(names), "classes")
PY

NAME=rov-cou-26n-1280
"$PY" - "$D/data.yaml" "$NAME" "$OUT" <<'PY'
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
        print(f"  {split} {r.names[int(i)]:16s} mAP50 {r.box.ap50[j]:.3f}")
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
