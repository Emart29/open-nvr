#!/usr/bin/env bash
# The workflow AI steps on a GPU: the Investigate and Look evals of
# examples/camera-agent (MODELS_AND_LATENCY.md), run with --hardware gpu.
# Both use recorded cases (Investigate) or public pictures (Look), so no NVR
# is needed: only Ollama and the models. One model on disk at a time.
set -euo pipefail
export UV_NO_CACHE=1
mkdir -p "$WORK/bin"
export PATH="$WORK/bin:$PATH"

if [ ! -x "$WORK/bin/uv" ]; then
  curl -fsSL -o /tmp/uv.tgz https://github.com/astral-sh/uv/releases/download/0.5.31/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf /tmp/uv.tgz -C /tmp && cp /tmp/uv-x86_64-unknown-linux-gnu/uv "$WORK/bin/uv"
fi

# Ollama as a release tarball, unpacked as it downloads (no sudo, no service).
OLL="$WORK/ollama"
if [ ! -x "$OLL/bin/ollama" ]; then
  command -v zstd >/dev/null || { echo "zstd is missing: sudo apt-get install -y zstd"; exit 1; }
  mkdir -p "$OLL"
  curl -fsSL https://github.com/ollama/ollama/releases/download/v0.40.24/ollama-linux-amd64.tar.zst \
    | tar --zstd -x -C "$OLL"
fi
export OLLAMA_MODELS="$WORK/ollama-models" OLLAMA_HOST=127.0.0.1:11434
"$OLL/bin/ollama" serve > "$OUT/ollama-serve.log" 2>&1 &
SERVE=$!
# Leave the disk to the training jobs after this one: models, Ollama, the
# checkout and the pictures all go (the results are in $OUT).
trap 'kill $SERVE 2>/dev/null || true; sleep 2; rm -rf "$OLLAMA_MODELS" "$OLL" "$WORK/open-nvr" "$WORK/look-public"' EXIT
for _ in $(seq 1 60); do curl -fs http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
"$OLL/bin/ollama" --version
df -h "$HOME" | tail -1

# The evals as they are on upstream main.
SRC="$WORK/open-nvr"
rm -rf "$SRC"
git clone -q --depth 1 https://github.com/open-nvr/open-nvr.git "$SRC"
git -C "$SRC" log -1 --format='open-nvr main at %h %cs' | tee "$OUT/commit.txt"
cd "$SRC/examples/camera-agent"
uv sync --frozen -q
PY="$PWD/.venv/bin/python"

run() {  # run <model> <command...>: pull, run, remove; one failure does not stop the rest
  local model=$1; shift
  echo "== $model: $*"
  if ! "$OLL/bin/ollama" pull "$model" > /dev/null; then echo "pull failed: $model"; return 0; fi
  "$@" || echo "eval failed ($?): $model"
  "$OLL/bin/ollama" rm "$model" > /dev/null || true
}
slug() { echo "$1" | tr ':/' '__'; }

# Investigate: the seen cases (model decides) and the held-out cases with rules.
for m in granite4:micro qwen3:1.7b qwen3:4b qwen3:8b llama3.1:8b; do
  s=$(slug "$m")
  run "$m" sh -c "
    $PY tools/investigate_eval.py --model $m --hardware gpu --repeat 3 --out $OUT/investigate-$s.json > $OUT/investigate-$s.log 2>&1;
    tail -15 $OUT/investigate-$s.log;
    $PY tools/investigate_eval.py --model $m --hardware gpu --repeat 3 --cases tools/investigate_cases_heldout.yml --rules tools/investigate_rules.yml --out $OUT/investigate-heldout-rules-$s.json > $OUT/investigate-heldout-rules-$s.log 2>&1;
    tail -15 $OUT/investigate-heldout-rules-$s.log"
done

# Look: the public night-yard pictures.
"$PY" tools/fetch_look_public.py --out "$WORK/look-public" > "$OUT/look-fetch.log" 2>&1 || { tail -20 "$OUT/look-fetch.log"; exit 1; }
for m in qwen3-vl:2b-instruct qwen3-vl:4b-instruct qwen3-vl:8b-instruct gemma3:4b; do
  s=$(slug "$m")
  run "$m" sh -c "
    $PY tools/look_eval.py --cases $WORK/look-public/cases.csv --model $m --hardware gpu --max-side 768 --out $OUT/look-$s.json > $OUT/look-$s.log 2>&1;
    tail -15 $OUT/look-$s.log"
done

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
echo "done"
