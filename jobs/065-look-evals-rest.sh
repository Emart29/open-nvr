#!/usr/bin/env bash
# Second try of 063, whose picture fetch stopped on one bad frame.
# The rest of 052: only qwen3-vl:2b ran there; the other three models failed
# to download without a word (most likely a full disk, left by 061).
# This run logs each download and the free space. It also writes its own
# log to job.log: the runner in use replaces log.txt during a job.
set -euo pipefail
exec > >(tee -a "$OUT/job.log") 2>&1
export UV_NO_CACHE=1
mkdir -p "$WORK/bin"
export PATH="$WORK/bin:$PATH"

if [ ! -x "$WORK/bin/uv" ]; then
  curl -fsSL -o /tmp/uv.tgz https://github.com/astral-sh/uv/releases/download/0.5.31/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf /tmp/uv.tgz -C /tmp && cp /tmp/uv-x86_64-unknown-linux-gnu/uv "$WORK/bin/uv"
fi

OLL="$WORK/ollama"
if [ ! -x "$OLL/bin/ollama" ]; then
  mkdir -p "$OLL"
  curl -fsSL https://github.com/ollama/ollama/releases/download/v0.40.24/ollama-linux-amd64.tar.zst \
    | tar --zstd -x -C "$OLL"
fi
export OLLAMA_MODELS="$WORK/ollama-models" OLLAMA_HOST=127.0.0.1:11434
"$OLL/bin/ollama" serve > "$OUT/ollama-serve.log" 2>&1 &
SERVE=$!
trap 'kill $SERVE 2>/dev/null || true; sleep 2; rm -rf "$OLLAMA_MODELS" "$OLL" "$WORK/open-nvr" "$WORK/look-public" "$WORK/ffmpeg-venv"' EXIT
for _ in $(seq 1 60); do curl -fs http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done

SRC="$WORK/open-nvr"
rm -rf "$SRC"
git clone -q --depth 1 https://github.com/open-nvr/open-nvr.git "$SRC"
git -C "$SRC" log -1 --format='open-nvr main at %h %cs' | tee "$OUT/commit.txt"
cd "$SRC/examples/camera-agent"
uv sync --frozen -q
PY="$PWD/.venv/bin/python"

# ffmpeg, as a static binary from PyPI, on PATH as "ffmpeg".
uv venv -q --python 3.11 "$WORK/ffmpeg-venv"
VIRTUAL_ENV="$WORK/ffmpeg-venv" uv pip install -q "imageio-ffmpeg==0.6.0"
ln -sf "$("$WORK/ffmpeg-venv/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$WORK/bin/ffmpeg"
ffmpeg -version | head -1

# The fetch skips pictures it already has, so a second run only retries the
# ones that failed (063 lost one MEVA frame to a decode error and stopped).
# One picture short is still a fair test; the summary says how many ran.
"$PY" tools/fetch_look_public.py --out "$WORK/look-public" > "$OUT/look-fetch.log" 2>&1 \
  || "$PY" tools/fetch_look_public.py --out "$WORK/look-public" >> "$OUT/look-fetch.log" 2>&1 \
  || tail -3 "$OUT/look-fetch.log"
N=$(($(wc -l < "$WORK/look-public/cases.csv") - 1)); echo "$N pictures to test"
[ "$N" -ge 55 ] || { echo "too few pictures"; exit 1; }
tail -3 "$OUT/look-fetch.log"

df -h "$HOME" | tail -1
for m in qwen3-vl:4b-instruct qwen3-vl:8b-instruct gemma3:4b; do
  s=$(echo "$m" | tr ':/' '__')
  echo "== $m"
  df -h "$HOME" | tail -1
  if ! "$OLL/bin/ollama" pull "$m" > "$OUT/pull-$s.log" 2>&1; then
    echo "pull failed: $m"; tail -c 600 "$OUT/pull-$s.log"; echo; continue
  fi
  "$PY" tools/look_eval.py --cases "$WORK/look-public/cases.csv" --model "$m" --hardware gpu \
    --max-side 768 --out "$OUT/look-$s.json" > "$OUT/look-$s.log" 2>&1 || echo "eval failed ($?): $m"
  tail -15 "$OUT/look-$s.log"
  "$OLL/bin/ollama" rm "$m" > /dev/null 2>&1 || true
done
echo "done"
