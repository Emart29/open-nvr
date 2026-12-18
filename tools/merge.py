"""Merge SeaDronesSee (YOLO boxes) and UAV-OBB (oriented boxes) into one
YOLO detect dataset with shared class names.

Images are symlinked (the disk is small); label files are written fresh.
Oriented boxes become the axis-aligned box around their four corners,
clipped to the image. Usage: merge.py WORK OUT
"""
import collections
import json
import re
import sys
from pathlib import Path

import yaml

WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DATA = WORK / "data"
DST = (DATA / "aerial").resolve()
IMG = {".jpg", ".jpeg", ".png"}

# One name per kind of thing; anything not listed keeps its own name.
SYNONYMS = {
    "swimmer": "person", "people": "person", "pedestrian": "person", "human": "person",
    "motorbike": "two_wheeler", "motorcycle": "two_wheeler", "bike": "two_wheeler",
    "taxi": "car",  # UAV-OBB marks taxis apart; one "car" class serves OpenNVR better
    "life_saving_appliances": "life_saving", "lifesaving": "life_saving",
    "jet_ski": "jetski", "ship": "boat", "vessel": "boat",
    "lorry": "truck", "pickup": "truck", "minibus": "bus", "suv": "car", "sedan": "car",
}


def norm(name: str) -> str:
    n = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return SYNONYMS.get(n, n)


SDS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
yml = next((DATA / "uavobb").rglob("data.yaml"))
uo_cfg = yaml.safe_load(yml.read_text())
uo_names = uo_cfg["names"]
if isinstance(uo_names, dict):
    uo_names = [uo_names[k] for k in sorted(uo_names)]
uo_root = yml.parent

classes: list[str] = []
for n in ["person", "car", "truck", "bus"] + [norm(x) for x in uo_names + SDS_NAMES]:
    if n not in classes:
        classes.append(n)
idx = {n: i for i, n in enumerate(classes)}
uo_map = [idx[norm(x)] for x in uo_names]
sds_map = [idx[norm(x)] for x in SDS_NAMES]

stats = collections.defaultdict(collections.Counter)
dropped = collections.Counter()


def box_line(cls: int, vals: list[float]) -> str | None:
    if len(vals) == 4:                      # cx cy w h
        cx, cy, w, h = vals
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    elif len(vals) == 8:                    # four corners
        xs, ys = vals[0::2], vals[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    else:
        dropped["bad line"] += 1
        return None
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(1.0, x2), min(1.0, y2)
    w, h = x2 - x1, y2 - y1
    if w <= 1e-4 or h <= 1e-4:
        dropped["empty after clipping"] += 1
        return None
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}"


def add(src_img: Path, src_lbl: Path, split: str, prefix: str, cmap: list[int], source: str):
    name = f"{prefix}_{src_img.stem}"
    di, dl = DST / "images" / split, DST / "labels" / split
    di.mkdir(parents=True, exist_ok=True); dl.mkdir(parents=True, exist_ok=True)
    link = di / (name + src_img.suffix.lower())
    if not link.exists():
        link.symlink_to(src_img.resolve())
    lines = []
    if src_lbl.exists():
        for raw in src_lbl.read_text().split("\n"):
            parts = raw.split()
            if not parts:
                continue
            c = int(float(parts[0]))
            if not 0 <= c < len(cmap):
                dropped["unknown class"] += 1
                continue
            line = box_line(cmap[c], [float(v) for v in parts[1:]])
            if line:
                lines.append(line)
                stats[f"{split}/{source}"][classes[cmap[c]]] += 1
    (dl / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    stats[f"{split}/{source}"]["(images)"] += 1


# A broken SeaDronesSee fetch (no labels, or no val split) must stop the run
# here, before anything marks the data ready.
for split in ("train", "val"):
    sd_imgs = [p for p in (DATA / "sds" / "images" / split).rglob("*") if p.suffix.lower() in IMG]
    sd_missing = [p for p in sd_imgs if not (DATA / "sds" / "labels" / split
                  / p.relative_to(DATA / "sds" / "images" / split).with_suffix(".txt")).exists()]
    if not sd_imgs or sd_missing:
        sys.exit(f"SeaDronesSee {split}: {len(sd_imgs)} images, {len(sd_missing)} without labels")

for split_src, split in (("train", "train"), ("valid", "val"), ("test", "test")):
    for im in sorted((uo_root / split_src / "images").glob("*")):
        if im.suffix.lower() in IMG:
            add(im, uo_root / split_src / "labels" / (im.stem + ".txt"), split, "uo", uo_map, "uavobb")

for split in ("train", "val"):
    for im in sorted((DATA / "sds" / "images" / split).rglob("*")):
        if im.suffix.lower() in IMG:
            rel = im.relative_to(DATA / "sds" / "images" / split).with_suffix(".txt")
            add(im, DATA / "sds" / "labels" / split / rel, split, "sd", sds_map, "seadronessee")

(DST / "data.yaml").write_text(yaml.safe_dump({
    "path": str(DST), "train": "images/train", "val": "images/val", "test": "images/test",
    "names": dict(enumerate(classes)),
}, sort_keys=False))
report = {"uavobb_names": uo_names, "classes": classes,
          "counts": {k: dict(v) for k, v in sorted(stats.items())}, "dropped": dict(dropped)}
(OUT / "merge_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
