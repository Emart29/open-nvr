#!/usr/bin/env bash
# Pick the confidence floor for the 26n aerial model: precision, recall and F1
# on the val split at each floor, for all classes and per class, so the
# OpenNVR catalogue entry carries a measured floor rather than a guess.
set -euo pipefail
PY="$WORK/venv/bin/python"; RUN="$WORK/runs"
"$PY" - <<PYEOF
import numpy as np
from ultralytics import YOLO
m = YOLO("$RUN/baseline-26n-1280/weights/best.pt")
r = m.val(data="$WORK/data/aerial/data.yaml", imgsz=1280, split="val", batch=16, plots=False,
          project="$RUN/baseline-26n-1280", name="eval-sweep", exist_ok=True, verbose=False)
x = np.linspace(0, 1, 1000)
p, rc, f1 = r.box.p_curve, r.box.r_curve, r.box.f1_curve   # (nc, 1000) over conf
names = [r.names[i] for i in r.box.ap_class_index]
print("floor   P     R     F1   (mean over classes)")
for c in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
    k = int(c * 999)
    print(f"{c:.2f}  {p[:, k].mean():.3f} {rc[:, k].mean():.3f} {f1[:, k].mean():.3f}")
best = int(f1.mean(0).argmax()); print("best mean F1 at floor", round(x[best], 3))
print("per class at 0.30 / 0.40:")
for i, n in enumerate(names):
    print(f"  {n:13s} R {rc[i, 299]:.3f}/{rc[i, 399]:.3f}  P {p[i, 299]:.3f}/{p[i, 399]:.3f}")
PYEOF
