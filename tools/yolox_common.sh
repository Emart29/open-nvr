# Sourced by the 07x YOLOX jobs. Apache-2.0 path only: Megvii's YOLOX at a
# pinned commit, its COCO weights, our own conversion, export and scoring.
# No Ultralytics code is installed in this environment.
set -euo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
export UV_NO_CACHE=1 PATH="$WORK/bin:$PATH"
TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YX_COMMIT=6ddff4824372906469a7fae2dc3206c7aa4bbaee
YX="$WORK/YOLOX"; YV="$WORK/venv-yolox"; PYX="$YV/bin/python"
TASK="${YX_TASK:-aerial}"; export YX_TASK="$TASK"
SRC="$WORK/data/$TASK"; COCO="$WORK/data/$TASK-coco"
export AERIAL_COCO="$COCO"
df -h "$HOME" | tail -1

if [ ! -f "$SRC/.ok" ] || [ ! -d "$SRC/images/val" ]; then
  echo "The $TASK data set is not on the box ($SRC); it has to be built first."; exit 3
fi
if [ ! -x "$WORK/bin/uv" ]; then
  curl -fsSL -o /tmp/uv.tgz https://github.com/astral-sh/uv/releases/download/0.5.31/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf /tmp/uv.tgz -C /tmp && cp /tmp/uv-x86_64-unknown-linux-gnu/uv "$WORK/bin/uv"
fi
if [ ! -f "$YV/.ok" ]; then
  rm -rf "$YX" "$YV"
  git clone -q https://github.com/Megvii-BaseDetection/YOLOX.git "$YX"
  git -C "$YX" checkout -q "$YX_COMMIT"
  uv venv -q --python 3.11 "$YV"
  VIRTUAL_ENV="$YV" uv pip install -q --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
  VIRTUAL_ENV="$YV" uv pip install -q "numpy<2" opencv-python-headless==4.10.0.84 loguru tqdm thop ninja tabulate \
    psutil tensorboard pycocotools==2.0.8 "onnx==1.17.0" "onnxruntime-gpu==1.20.0" pillow
  VIRTUAL_ENV="$YV" uv pip install -q --no-deps --no-build-isolation -e "$YX"
  touch "$YV/.ok"
fi
"$PYX" -c "import torch, yolox; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'yolox', yolox.__version__)"
"$PYX" -c "import importlib.util as u; assert u.find_spec('ultralytics') is None, 'ultralytics must not be here'"
git -C "$YX" log -1 --format='YOLOX at %H %cs' | tee "$OUT/yolox_commit.txt"

if [ ! -f "$COCO/.ok" ]; then
  rm -rf "$COCO"; mkdir -p "$COCO"
  "$PYX" -I "$TOOLS/yolo2coco.py" "$SRC" "$COCO" "$OUT"
  touch "$COCO/.ok"
fi
mkdir -p "$WORK/yolox-weights"
for w in yolox_s yolox_m; do
  [ -s "$WORK/yolox-weights/$w.pth" ] || curl -fsSL -o "$WORK/yolox-weights/$w.pth" \
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/$w.pth"
done
sha256sum "$WORK"/yolox-weights/*.pth | tee "$OUT/coco_weights_sha256.txt"

# train_and_report SIZE BATCH: fine-tune, export, score on val and test.
train_and_report() {
  train_run "$1" "$2" -c "$WORK/yolox-weights/yolox_$1.pth"
  report_run "$1"
}

# resume_and_report SIZE BATCH: carry an interrupted run on from its last
# finished epoch (same exp, same output folder), then export and score.
resume_and_report() {
  local run="$WORK/yolox-runs/${TASK}_yolox_${1}_1280"
  rm -f "$run"/epoch_*_ckpt.pth
  "$PYX" -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print('resuming after epoch', c['start_epoch'], 'best AP50-95 so far', c['best_ap'])" \
    "$run/last_epoch_ckpt.pth"
  train_run "$1" "$2" --resume -c "$run/last_epoch_ckpt.pth"
  report_run "$1"
}

# train_run SIZE BATCH ARGS...: one YOLOX training call.
train_run() {
  local size=$1 batch=$2; shift 2
  export AERIAL_SIZE=$size AERIAL_OUTPUT="$WORK/yolox-runs"
  cd "$YX"
  "$PYX" tools/train.py -f "$TOOLS/yolox_aerial_exp.py" -d 1 -b "$batch" --fp16 \
    "$@" 2>&1 | grep -vE 'iter: ([0-9]*[1-9]0|[0-9]*[1-9])/' || true
  # (every 100th iteration and every evaluation stay in this log; all of them in train_log)
  rm -f "$WORK/yolox-runs/${TASK}_yolox_${size}_1280"/epoch_*_ckpt.pth
  df -h "$HOME" | tail -1
}

# report_run SIZE: export the best checkpoint, keep fp16 weights, score val/test.
report_run() {
  local size=$1 name="$TASK-yolox-$1-1280"
  local run="$WORK/yolox-runs/${TASK}_yolox_${size}_1280"
  cp "$run/train_log.txt" "$OUT/train_log_$size.txt" 2>/dev/null || true
  [ -f "$run/best_ckpt.pth" ] || { echo "training left no best_ckpt.pth"; ls -la "$run" || true; return 1; }
  "$PYX" "$TOOLS/yolox_export.py" "$TOOLS/yolox_aerial_exp.py" "$run/best_ckpt.pth" "$OUT/$name.onnx" 11
  sha256sum "$OUT/$name.onnx" | tee -a "$OUT/sha256.txt"
  # The weights too, in fp16 (half the size), for a later fine-tune.
  "$PYX" -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['model']; torch.save({'model': {k: v.half() if v.is_floating_point() else v for k, v in c.items()}}, sys.argv[2])" \
    "$run/best_ckpt.pth" "$OUT/$name.pth"
  for split in val test; do
    "$PYX" -I "$TOOLS/eval_onnx.py" --model "$OUT/$name.onnx" --kind yolox --coco "$COCO" \
      --split "$split" --out "$OUT/eval-$name-$split.json" 2>&1 | grep -vE "^ Average|index|annotations|Done|DONE|Loading|Running|Evaluate|Accumul"
  done
}

# The YOLO26n v1.0 model, scored by the same script on the same images.
score_yolo26n() {
  local m="${1:-$OUT/../040-export-onnx/aerial-26n-1280.onnx}"
  [ -f "$m" ] || { echo "no $m"; return 0; }
  for split in val test; do
    "$PYX" -I "$TOOLS/eval_onnx.py" --model "$m" --kind yolo26 --coco "$COCO" \
      --split "$split" --out "$OUT/eval-$(basename "$m" .onnx)-$split.json" 2>&1 | grep -vE "^ Average|index|annotations|Done|DONE|Loading|Running|Evaluate|Accumul"
  done
}
