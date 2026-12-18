#!/usr/bin/env bash
# 062a split 8,610 COCO images into 6,892/860/858, but YOLO saw only 5,444
# distinct training pictures. Either dataset.json lists pictures twice, or
# the name matching sent some labels to the wrong picture. This reads only
# the annotation file and the list of files in the archive to tell which.
set -euo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
D="$WORK/data/seaclear-check"; mkdir -p "$D"; trap 'rm -rf "$D"' EXIT
curl -fsSL --retry 3 -o "$D/s.rar" https://data.4tu.nl/file/4f1dff25-e157-4399-a5d4-478055461689/e1240a2e-915e-4858-93ab-c004b26b5a5f
[ "$(md5sum "$D/s.rar" | cut -d' ' -f1)" = 1cfcf0c2fa3ef0dc219a66f063c2fe99 ] && echo "MD5 OK"
"$WORK/bin/7zz" l -slt "$D/s.rar" | sed -n 's/^Path = //p' > "$D/files.txt"
"$WORK/bin/7zz" x -y -bsp0 -o"$D" "$D/s.rar" dataset.json -r > /dev/null
python3 - "$D" <<'PY'
import sys, json, pathlib, collections
d = pathlib.Path(sys.argv[1])
files = [l.strip().replace("\\", "/") for l in (d / "files.txt").read_text().splitlines()]
imgs = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
j = next(d.rglob("dataset.json"))
coco = json.loads(j.read_text())
names = [im["file_name"].replace("\\", "/") for im in coco["images"]]
print("images in archive:", len(imgs), " COCO image entries:", len(names), " distinct file_name:", len(set(names)))
print("sample file_name:", names[:3]); print("sample archive path:", imgs[:3])
base = collections.Counter(pathlib.PurePosixPath(f).name for f in imgs)
print("archive basenames used in more than one folder:", sum(1 for c in base.values() if c > 1))
hits = collections.Counter()
for n in names:
    m = [f for f in imgs if f.endswith(n)]
    hits[min(len(m), 2)] += 1
print("file_name matching 0 / 1 / 2+ archive files:", hits[0], hits[1], hits[2])
dup = [n for n, c in collections.Counter(names).items() if c > 1]
print("file_names listed more than once:", len(dup), dup[:3])
ids = collections.Counter(a["image_id"] for a in coco["annotations"])
if dup:
    same = [n for n in dup[:200]]
    ent = collections.defaultdict(list)
    for im in coco["images"]:
        if im["file_name"].replace("\\", "/") in same:
            ent[im["file_name"]].append((im["id"], ids.get(im["id"], 0), im["width"], im["height"]))
    for k, v in list(ent.items())[:5]:
        print("  ", k, "-> (id, boxes, w, h):", v)
PY
