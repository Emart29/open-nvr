"""The merged aerial set (YOLO format) as COCO, for YOLOX, on the same split.

    python yolo2coco.py <aerial dir with data.yaml> <coco dir> <out dir>

Writes <coco>/annotations/{train,val,test}.json and links <coco>/train2017,
val2017, test2017 to the image folders (the names YOLOX looks for), so the
images are not copied. Category ids are 1..10 in data.yaml order.
Prints the most boxes on one image: YOLOX's default label cap (50, and 120
after mosaic) silently drops the rest, so the training settings raise it.
Also picks 200 training images for 8-bit calibration, half from each source.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image


def read_names(yaml_path: Path) -> list[str]:
    names: dict[int, str] = {}
    inside = False
    for line in yaml_path.read_text().splitlines():
        if line.startswith("names:"):
            inside = True
            continue
        if inside:
            if not line.startswith(" "):
                break
            k, v = line.strip().split(":", 1)
            names[int(k)] = v.strip().strip("'\"")
    return [names[i] for i in sorted(names)]


def convert(src: Path, split: str, names: list[str]) -> tuple[dict, int]:
    images, anns, most = [], [], 0
    img_dir, lab_dir = src / "images" / split, src / "labels" / split
    for i, p in enumerate(sorted(img_dir.iterdir()), start=1):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        with Image.open(p) as im:
            w, h = im.size
        images.append({"id": i, "file_name": p.name, "width": w, "height": h})
        lab = lab_dir / f"{p.stem}.txt"
        n = 0
        for line in (lab.read_text().split("\n") if lab.exists() else []):
            v = line.split()
            if len(v) != 5:
                continue
            c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
            x0, y0 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
            x1, y1 = min(w, (cx + bw / 2) * w), min(h, (cy + bh / 2) * h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1,
                         "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                         "area": round((x1 - x0) * (y1 - y0), 2), "iscrowd": 0})
            n += 1
        most = max(most, n)
    cats = [{"id": k + 1, "name": n, "supercategory": "aerial"} for k, n in enumerate(names)]
    return {"images": images, "annotations": anns, "categories": cats}, most


def main() -> int:
    src, coco, out = (Path(a) for a in sys.argv[1:4])
    names = read_names(src / "data.yaml")
    (coco / "annotations").mkdir(parents=True, exist_ok=True)
    report = {"names": names}
    for split, link in (("train", "train2017"), ("val", "val2017"), ("test", "test2017")):
        d, most = convert(src, split, names)
        (coco / "annotations" / f"{split}.json").write_text(json.dumps(d))
        lk = coco / link
        if lk.is_symlink() or lk.exists():
            lk.unlink()
        lk.symlink_to((src / "images" / split).resolve())
        report[split] = {"images": len(d["images"]), "boxes": len(d["annotations"]),
                         "most_boxes_on_one_image": most}
        print(split, report[split])
    # Calibration: 200 training images, half from each source (the merge
    # names UAV-OBB files uo_..., SeaDronesSee sd_...), so the sea does not set every range.
    train = sorted(p.name for p in (src / "images" / "train").iterdir())
    uav = [n for n in train if n.startswith("uo_")]
    sea = [n for n in train if not n.startswith("uo_")]
    rng = random.Random(0)
    if uav:
        pick = rng.sample(sea, min(100, len(sea))) + rng.sample(uav, min(100, len(uav)))
    else:                                   # one source (not the aerial merge): 200 from it
        pick = rng.sample(sea, min(200, len(sea)))
    (out / "calibration.txt").write_text("\n".join(sorted(pick)) + "\n")
    report["calibration"] = ({"seadronessee": min(100, len(sea)), "uavobb": min(100, len(uav))}
                             if uav else {"images": len(pick)})
    (out / "coco_report.json").write_text(json.dumps(report, indent=1))
    print("calibration:", report["calibration"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
