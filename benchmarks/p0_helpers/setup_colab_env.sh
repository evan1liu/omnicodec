#!/usr/bin/env bash
set -euo pipefail

python3 --version
echo "=== [1/4] Python dependencies ==="
pip install -q --upgrade pip
pip install -q \
  pillow pillow-avif-plugin pillow-heif opencv-python-headless scipy \
  zstandard msgpack pybind11 safetensors huggingface-hub soundfile scikit-image \
  constriction lpips pyiqa compressai timm einops audioread julius argbind \
  "git+https://github.com/gfxdisp/ColorVideoVDP.git"
pip install -q --no-deps descript-audio-codec descript-audiotools || pip install -q descript-audio-codec

echo "=== [2/4] Check cjxl/djxl ==="
cjxl --version | head -n 1 || true
djxl --version | head -n 1 || true

echo "=== [3/4] Clone Microsoft GenCodec PULSE & build MLCodec_extensions_cpp ==="
if [ ! -d /workspace/GenCodec/PULSE/codec ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/GenCodec.git /workspace/GenCodec
  git -C /workspace/GenCodec sparse-checkout set PULSE
fi
(cd /workspace/GenCodec/PULSE && python3 setup.py build_ext --inplace >/dev/null)

echo "=== [4/4] Verify imports ==="
python3 -c "import sys; sys.path.insert(0, '/workspace/GenCodec/PULSE'); import MLCodec_extensions_cpp, torch, constriction, compressai, pyiqa, pycvvdp, dac; print('ALL IMPORTS OK | CUDA=', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
