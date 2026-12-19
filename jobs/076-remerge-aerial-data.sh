#!/usr/bin/env bash
# Re-merge the aerial set for the YOLOX runs, from the complete SeaDronesSee
# Varun put in $WORK/data/sds (job 011 method) and the UAV-OBB v4 already
# unpacked in $WORK/data/uavobb. Stops, without marking the data ready, if
# any input or merged count differs from the YOLO26n run (job 021).
set -uo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
export PATH="$WORK/bin:$PATH" UV_NO_CACHE=1
TOOLS="$(cd "$(dirname "$0")/../tools" && pwd)"
cd "$WORK/data"; df -h "$WORK" | tail -1
rm -f aerial/.ok                       # nothing trains until this job says so

fail() { echo "STOP: $*"; exit 1; }
count() {  # images and labels per split, e.g. "8930 8930 1547 1547"
  for s in train val; do
    printf '%s %s ' "$(find sds/images/$s -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) 2>/dev/null | wc -l)" \
                    "$(find sds/labels/$s -type f -name '*.txt' 2>/dev/null | wc -l)"
  done
}
want="8930 8930 1547 1547 "
# Varun is putting the complete SeaDronesSee (job 011 method) in place: wait
# up to 12 hours for exactly the 021 counts, held for 2 minutes (copy done).
for i in $(seq 1 720); do
  if [ "$(count)" = "$want" ]; then sleep 120; [ "$(count)" = "$want" ] && break; fi
  [ $((i % 30)) = 1 ] && echo "$(date -u +%H:%M) waiting for sds: $(count)(want $want)"
  sleep 60
done
echo "sds now: $(count)"; [ "$(count)" = "$want" ] || fail "SeaDronesSee never reached the job 021 counts"
[ -d uavobb ] || fail "no unpacked UAV-OBB in $WORK/data/uavobb"
du -sh sds uavobb

rm -rf aerial aerial-coco "$WORK/yolox-runs"
uv run -q --no-project --python 3.11 --with pyyaml python -I "$TOOLS/merge.py" "$WORK" "$OUT" > "$OUT/merge.log" 2>&1 \
  || { tail -20 "$OUT/merge.log"; fail "merge failed"; }
uv run -q --no-project --python 3.11 python - "$OUT/merge_report.json" "$OUT/../021-merge/merge_report.json" <<'PY' || fail "merged counts differ from job 021"
import json, sys
new, old = (json.load(open(p))["counts"] for p in sys.argv[1:3])
print("same counts as the YOLO26n run (021):", new == old)
for k in sorted(set(new) | set(old)):
    if new.get(k) != old.get(k):
        print(" ", k, "now", new.get(k), "then", old.get(k))
sys.exit(0 if new == old else 1)
PY
touch aerial/.ok
rm -rf "$WORK/venv-yolox"            # 073's half-built environment (no .ok); 077 builds it again
df -h "$WORK" | tail -1
