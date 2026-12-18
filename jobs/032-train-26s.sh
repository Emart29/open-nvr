#!/usr/bin/env bash
# Larger aerial detector: YOLO26s from COCO weights, 1280 px (small objects
# seen from above), up to 100 epochs on the merged set. Copies the summary files back.
set -euo pipefail
[ -f "$WORK/data/aerial/.ok" ] || { echo "021-merge has not finished: no merged dataset"; exit 1; }
PY="$WORK/venv/bin/python"; RUN="$WORK/runs"; NAME=small-26s-1280
"$PY" -c "import ultralytics as u; assert u.__version__.startswith(\"8.4\"), u.__version__"
mkdir -p "$RUN"; cd "$RUN"; rm -rf "$RUN/$NAME"
"$PY" - <<PYEOF
from ultralytics import YOLO
m = YOLO("yolo26s.pt")
m.train(data="$WORK/data/aerial/data.yaml", imgsz=1280, epochs=100, batch=24, workers=14,
        patience=30, project="$RUN", name="$NAME", exist_ok=True, seed=0, plots=True)
best = YOLO("$RUN/$NAME/weights/best.pt")
for split in ("val", "test"):
    r = best.val(data="$WORK/data/aerial/data.yaml", imgsz=1280, split=split, batch=16,
                 project="$RUN/$NAME", name="eval-" + split, exist_ok=True, plots=True)
    print(split, "mAP50", round(r.box.map50, 4), "mAP50-95", round(r.box.map, 4))
    for i, n in r.names.items():
        if i in r.box.ap_class_index:
            k = list(r.box.ap_class_index).index(i)
            print(f"  {split} {n:12s} P {r.box.p[k]:.3f} R {r.box.r[k]:.3f} mAP50 {r.box.ap50[k]:.3f}")
PYEOF
cd "$RUN/$NAME"
cp results.csv results.png args.yaml "$OUT/" 2>/dev/null || true
cp confusion_matrix_normalized.png "$OUT/" 2>/dev/null || true
for s in val test; do mkdir -p "$OUT/eval-$s"; cp eval-$s/*.png "$OUT/eval-$s/" 2>/dev/null || true; done
ls val_batch*_pred.jpg 2>/dev/null | head -2 | xargs -r -I{} cp {} "$OUT/"
cp weights/best.pt "$OUT/best.pt"
df -h "$WORK" | tail -1
