"""Score an aerial ONNX model on a COCO split, the same way for every model.

    python eval_onnx.py --model m.onnx --kind yolox|yolo26 --coco <dir> --split val --out r.json

Each model gets its own preprocessing, as it was trained:
  yolox   BGR 0-255, resized to fit and padded at the bottom right with 114,
          raw head (no decode in the graph): decoded here on the 8/16/32 grids
  yolo26  RGB 0-1, resized to fit and centred with 114 padding, output
          (1, 4+classes, N) of centre boxes and class scores
Then the same NMS (per class, IoU 0.65, at most 300 per image) and the same
scoring: pycocotools AP (maxDets 300: a car park has more than 100 cars),
and recall and precision at IoU 0.5 for a sweep of confidence thresholds.
Ultralytics' own mAP is computed differently, so numbers from here are only
compared with numbers from here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


def prep_yolox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    r = min(size / img.shape[0], size / img.shape[1])
    out = np.full((size, size, 3), 114, np.uint8)
    rs = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)), interpolation=cv2.INTER_LINEAR)
    out[: rs.shape[0], : rs.shape[1]] = rs
    return out.transpose(2, 0, 1)[None].astype(np.float32), r, (0.0, 0.0)


def prep_yolo26(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    r = min(size / img.shape[0], size / img.shape[1])
    nw, nh = round(img.shape[1] * r), round(img.shape[0] * r)
    px, py = (size - nw) / 2, (size - nh) / 2
    out = np.full((size, size, 3), 114, np.uint8)
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round(py - 0.1), round(px - 0.1)
    out[top: top + nh, left: left + nw] = rs
    x = out[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), r, (left, top)


def decode_yolox(out: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(N, 5+C) raw -> xyxy boxes (N,4), scores (N,C) = objectness x class."""
    grids, strides = [], []
    for s in (8, 16, 32):
        n = size // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g, st = np.concatenate(grids), np.concatenate(strides)
    xy = (out[:, :2] + g) * st
    wh = np.exp(out[:, 2:4]) * st
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    return boxes, out[:, 4:5] * out[:, 5:]


def decode_yolo26(out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = out.T                                   # (N, 4+C)
    c, wh = out[:, :2], out[:, 2:4]
    return np.concatenate([c - wh / 2, c + wh / 2], 1), out[:, 4:]


def nms(boxes: np.ndarray, scores: np.ndarray, conf: float, iou: float, top: int):
    cls = scores.argmax(1)
    sc = scores[np.arange(len(scores)), cls]
    keep = sc >= conf
    boxes, sc, cls = boxes[keep], sc[keep], cls[keep]
    if not len(sc):
        return boxes, sc, cls
    # per class: shift boxes apart by class so one NMS call never mixes them
    off = cls[:, None].astype(np.float32) * 10000.0
    b = boxes + off
    xywh = np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], 1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), conf, iou, top_k=top)
    idx = np.array(idx).reshape(-1)[:top]
    return boxes[idx], sc[idx], cls[idx]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=("yolox", "yolo26"), required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--size", type=int, default=1280)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    coco_dir = Path(a.coco)
    gt = COCO(str(coco_dir / "annotations" / f"{a.split}.json"))
    img_dir = coco_dir / f"{a.split}2017"
    cats = sorted(gt.getCatIds())
    names = {c["id"]: c["name"] for c in gt.loadCats(cats)}
    sess = ort.InferenceSession(a.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    dets, per_img, times = [], {}, []
    for img_id in sorted(gt.getImgIds()):
        info = gt.loadImgs(img_id)[0]
        img = cv2.imread(str(img_dir / info["file_name"]))
        x, r, (px, py) = (prep_yolox if a.kind == "yolox" else prep_yolo26)(img, a.size)
        t = time.perf_counter()
        out = sess.run(None, {inp: x})[0][0]
        times.append(time.perf_counter() - t)
        boxes, scores = decode_yolox(out, a.size) if a.kind == "yolox" else decode_yolo26(out)
        boxes, sc, cls = nms(boxes, scores, 0.001, 0.65, 300)
        boxes = (boxes - np.array([px, py, px, py])) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, info["width"])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, info["height"])
        per_img[img_id] = (boxes, sc, cls)
        for b, s, c in zip(boxes, sc, cls):
            dets.append({"image_id": img_id, "category_id": cats[int(c)],
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                         "score": float(s)})
    res = {"model": Path(a.model).name, "kind": a.kind, "split": a.split, "images": len(per_img),
           "ms_per_image_onnxruntime": round(1000 * float(np.median(times)), 1),
           "providers": sess.get_providers()}
    ev = COCOeval(gt, gt.loadRes(dets) if dets else COCO(), "bbox")
    ev.params.maxDets = [1, 10, 300]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    prec = ev.eval["precision"]                   # [iou, recall, class, area, maxdet]
    # From the table: summarize()'s first line is fixed at 100 detections, not 300.
    pa, p5 = prec[:, :, :, 0, -1], prec[0, :, :, 0, -1]
    res["AP50_95"] = round(float(pa[pa > -1].mean()), 4) if (pa > -1).any() else -1
    res["AP50"] = round(float(p5[p5 > -1].mean()), 4) if (p5 > -1).any() else -1
    per = {}
    for k, cid in enumerate(cats):
        p50 = prec[0, :, k, 0, -1]; pall = prec[:, :, k, 0, -1]
        per[names[cid]] = {"AP50": round(float(p50[p50 > -1].mean()) if (p50 > -1).any() else -1, 4),
                           "AP50_95": round(float(pall[pall > -1].mean()) if (pall > -1).any() else -1, 4),
                           "boxes": len(gt.getAnnIds(catIds=[cid]))}
    # recall and precision at IoU 0.5, per class, for each threshold
    sweep = {}
    for th in THRESHOLDS:
        tp = {c: 0 for c in cats}; fp = {c: 0 for c in cats}
        for img_id, (boxes, sc, cls) in per_img.items():
            anns = gt.loadAnns(gt.getAnnIds(imgIds=[img_id], iscrowd=False))
            for k, cid in enumerate(cats):
                g = np.array([[a_["bbox"][0], a_["bbox"][1], a_["bbox"][0] + a_["bbox"][2],
                               a_["bbox"][1] + a_["bbox"][3]] for a_ in anns if a_["category_id"] == cid]).reshape(-1, 4)
                m = (cls == k) & (sc >= th)
                d = boxes[m][np.argsort(-sc[m])]
                used = np.zeros(len(g), bool)
                if len(g) and len(d):
                    ious = iou_matrix(d, g)
                    for i in range(len(d)):
                        j = int(np.argmax(np.where(used, -1, ious[i])))
                        if not used[j] and ious[i, j] >= 0.5:
                            used[j] = True; tp[cid] += 1
                        else:
                            fp[cid] += 1
                else:
                    fp[cid] += len(d)
        row = {}
        for cid in cats:
            n = per[names[cid]]["boxes"]
            row[names[cid]] = {"R": round(tp[cid] / n, 3) if n else None,
                               "P": round(tp[cid] / (tp[cid] + fp[cid]), 3) if tp[cid] + fp[cid] else None}
        ps = [v["P"] for v in row.values() if v["P"] is not None]
        rs = [v["R"] for v in row.values() if v["R"] is not None]
        mp, mr = (float(np.mean(ps)) if ps else 0.0), (float(np.mean(rs)) if rs else 0.0)
        sweep[str(th)] = {"mean_P": round(mp, 3), "mean_R": round(mr, 3),
                          "mean_F1": round(2 * mp * mr / (mp + mr + 1e-9), 3), "per_class": row}
    best = max(sweep, key=lambda t: sweep[t]["mean_F1"])
    res.update(per_class=per, sweep=sweep, best_F1_threshold=float(best))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{res['model']} on {a.split} ({res['images']} images): AP50 {res['AP50']:.3f} "
          f"AP50-95 {res['AP50_95']:.3f}, {res['ms_per_image_onnxruntime']} ms/image, best F1 at {best}")
    print(f"  {'class':14s} {'boxes':>6s} {'AP50':>6s} {'AP50-95':>8s}  R/P at {best}")
    for n, v in per.items():
        rp = sweep[best]["per_class"][n]
        print(f"  {n:14s} {v['boxes']:6d} {v['AP50']:6.3f} {v['AP50_95']:8.3f}  {rp['R']}/{rp['P']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
