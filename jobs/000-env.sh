#!/usr/bin/env bash
# Check the box, and set up Python + PyTorch (CUDA) + Ultralytics in $WORK/venv.
set -euo pipefail
export UV_NO_CACHE=1                       # the disk is small: never store packages twice
echo "== machine"; uname -a; nproc; free -g | sed -n 2p; df -h "$HOME" | tail -1
echo "== gpu"; nvidia-smi || { echo "nvidia-smi failed: no GPU driver?"; exit 1; }
echo "== python"; python3 --version
mkdir -p "$WORK/bin"
if [ ! -x "$WORK/bin/uv" ]; then
  # uv as a release binary (no install script run).
  curl -fsSL -o /tmp/uv.tgz https://github.com/astral-sh/uv/releases/download/0.5.31/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf /tmp/uv.tgz -C /tmp && cp /tmp/uv-x86_64-unknown-linux-gnu/uv "$WORK/bin/uv"
fi
export PATH="$WORK/bin:$PATH"
[ -d "$WORK/venv" ] || uv venv -q --python 3.11 "$WORK/venv"
VIRTUAL_ENV="$WORK/venv" uv pip install -q --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
VIRTUAL_ENV="$WORK/venv" uv pip install -q "ultralytics==8.3.40" "onnx>=1.16" "onnxruntime>=1.18" "huggingface_hub>=0.26"
echo "== disk after install"; df -h "$HOME" | tail -1; du -sh "$WORK/venv"
"$WORK/venv/bin/python" - <<'PY' | tee "$OUT/env.txt"
import torch, time, ultralytics
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
d = torch.cuda.get_device_name(0); print("device", d)
a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16); torch.cuda.synchronize()
t = time.time()
for _ in range(20): a @ a
torch.cuda.synchronize(); s = time.time() - t
print(f"fp16 matmul: {20 * 2 * 8192**3 / s / 1e12:.0f} TFLOPS")
print("ultralytics", ultralytics.__version__)
PY
