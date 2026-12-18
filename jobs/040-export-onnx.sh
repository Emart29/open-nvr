#!/usr/bin/env bash
# Export both aerial models to ONNX with OpenNVR's pinned flags
# (opset 12, simplify off, end2end off: the (1, 4+nc, N) tensor the detect
# pipeline decodes), at 1280 and 640, and check each with onnxruntime.
set -euo pipefail
PY="$WORK/venv/bin/python"; RUN="$WORK/runs"
"$PY" - <<PYEOF
import hashlib, shutil, numpy as np, onnxruntime as ort
from ultralytics import YOLO
for name, tag in (("baseline-26n-1280", "aerial-26n"), ("small-26s-1280", "aerial-26s")):
    for sz in (1280, 640):
        m = YOLO("$RUN/" + name + "/weights/best.pt")
        p = m.export(format="onnx", opset=12, imgsz=sz, simplify=False, end2end=False, dynamic=False)
        dst = "$OUT/" + f"{tag}-{sz}.onnx"; shutil.copy(p, dst)
        s = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
        i = s.get_inputs()[0]; o = s.run(None, {i.name: np.zeros(i.shape, np.float32)})
        meta = s.get_modelmeta().custom_metadata_map
        print(tag, sz, "in", i.shape, "out", [x.shape for x in o], "end2end", meta.get("end2end"),
              "names", meta.get("names"), "sha256", hashlib.sha256(open(dst, "rb").read()).hexdigest()[:16])
PYEOF
ls -la "$OUT"
