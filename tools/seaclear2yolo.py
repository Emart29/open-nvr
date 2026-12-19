"""Seaclear Marine Debris (COCO) -> YOLO folders for the YOLOX tools.

    python seaclear2yolo.py <raw dir with the extracted dataset> <yolo dir> <out dir>

Job 062a's converter matched a COCO file_name to the first image whose path
ended with it, and wrote one label file per image file. When two COCO
entries landed on the same file, the second label file replaced the first:
the split counted 6,892 training images where YOLO saw 5,444. Here:

- a file_name matches only if exactly one image path ends with it (at a
  folder boundary); an ambiguous or missing name is skipped and counted;
- entries that name the same file are one image: their boxes are merged
  (identical boxes once);
- the job stops if more than 2% of the entries could not be placed.

Split as before: each site-camera folder in frame order, first 80% train,
next 10% val, last 10% test, so no frame has a near-twin in another split.
"""
import collections
import json
import pathlib
import sys

raw, yolo, out = (pathlib.Path(a) for a in sys.argv[1:4])
jsons = sorted(raw.rglob("*.json"), key=lambda p: -p.stat().st_size)
coco = json.loads(jsons[0].read_text())
print("annotations from", jsons[0].relative_to(raw))
cats = sorted(coco["categories"], key=lambda c: c["id"])
idx = {c["id"]: i for i, c in enumerate(cats)}
names = [c["name"] for c in cats]

files = [p for p in raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
by_base = collections.defaultdict(list)
for p in files:
    by_base[p.name].append(p)


def resolve(fn: str):
    fn = fn.replace("\\", "/").lstrip("./")
    cands = by_base.get(fn.rsplit("/", 1)[-1], [])
    hits = [p for p in cands if p.relative_to(raw).as_posix() == fn
            or p.relative_to(raw).as_posix().endswith("/" + fn)]
    return hits[0] if len(hits) == 1 else (None if not hits else "ambiguous")


anns = collections.defaultdict(list)
for a in coco["annotations"]:
    anns[a["image_id"]].append(a)

stats = collections.Counter()
per_file = {}                     # path -> (width, height, set of boxes)
for im in coco["images"]:
    p = resolve(im["file_name"])
    if p is None or p == "ambiguous":
        stats["missing" if p is None else "ambiguous"] += 1
        continue
    stats["entries placed"] += 1
    W, H = im["width"], im["height"]
    if p in per_file:
        stats["entries naming a file already placed"] += 1
        if per_file[p][:2] != (W, H):
            stats["same file, different size (skipped)"] += 1
            continue
    boxes = per_file.setdefault(p, (W, H, set()))[2]
    for a in anns.get(im["id"], []):
        x, y, w, h = a["bbox"]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            stats["boxes too small after clipping"] += 1
            continue
        boxes.add((idx[a["category_id"]], round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)))

entries = len(coco["images"])
print(f"{entries} COCO image entries -> {len(per_file)} image files;", dict(stats))
lost = stats["missing"] + stats["ambiguous"]
if lost > 0.02 * entries:
    sys.exit(f"{lost} of {entries} entries could not be placed: the names do not match the archive")

groups = collections.defaultdict(list)
for p in per_file:
    groups[p.parent].append(p)
per_split, counts = collections.Counter(), collections.Counter()
for folder, ps in sorted(groups.items()):
    ps.sort(key=lambda q: q.name)
    n = len(ps)
    for k, p in enumerate(ps):
        split = "train" if k < 0.8 * n else ("val" if k < 0.9 * n else "test")
        per_split[split] += 1
        stem = f"{folder.relative_to(raw).as_posix().replace('/', '__')}__{p.stem}"
        (yolo / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo / "labels" / split).mkdir(parents=True, exist_ok=True)
        (yolo / "images" / split / f"{stem}{p.suffix.lower()}").symlink_to(p.resolve())
        W, H, boxes = per_file[p]
        lines = [f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
                 for c, x0, y0, x1, y1 in sorted(boxes)]
        (yolo / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if split == "train":
            counts.update(names[c] for c, *_ in boxes)

(yolo / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
report = {"entries": entries, "files": len(per_file), "stats": dict(stats),
          "split": dict(per_split), "train_boxes": dict(counts.most_common()), "names": names}
(out / "seaclear_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
