#!/usr/bin/env bash
# Hands-free Google Colab A100/H100 training runner using google-colab-cli
# Usage:
#   ./scripts/launch_colab_train.sh            # Uses A100 by default
#   GPU=H100 HF_TOKEN=hf_xxx ./scripts/launch_colab_train.sh
set -euo pipefail

SESSION="${SESSION:-omni-n1-train}"
GPU="${GPU:-A100}"
AUTH_FLAG="${COLAB_AUTH_FLAG:---auth=adc}"

echo ">>> Provisioning Google Colab ${GPU} session (${SESSION})..."
colab ${AUTH_FLAG} new -s "${SESSION}" --gpu "${GPU}"

cleanup() {
  echo ">>> Releasing Colab VM (${SESSION}) so no compute units are wasted..."
  colab ${AUTH_FLAG} stop -s "${SESSION}" || true
}
trap cleanup EXIT

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo ">>> Passing HF_TOKEN to Colab VM for automatic Hugging Face Hub upload..."
  echo "import os; os.environ['HF_TOKEN'] = '${HF_TOKEN}'; os.environ['HF_REPO_ID'] = '${HF_REPO_ID:-evan1liu/omnicodec-n1}'" | colab ${AUTH_FLAG} exec -s "${SESSION}"
fi

echo ">>> Running 3-stage OmniCodec-N1 training on Colab ${GPU}..."
colab ${AUTH_FLAG} exec -s "${SESSION}" -f training/colab_remote_train.py

echo ">>> Downloading trained weights into ./models/..."
mkdir -p models
colab ${AUTH_FLAG} download -s "${SESSION}" /content/omnicodec_release/omnicodec_n1.pt models/omnicodec_n1.pt
colab ${AUTH_FLAG} download -s "${SESSION}" /content/omnicodec_release/omnicodec_n1_diff.tar.gz models/omnicodec_n1_diff.tar.gz || true
colab ${AUTH_FLAG} download -s "${SESSION}" /content/omnicodec_release/omnicodec_n1_student.onnx models/omnicodec_n1_student.onnx || true

if [[ -f models/omnicodec_n1_diff.tar.gz ]]; then
  tar -xzf models/omnicodec_n1_diff.tar.gz -C models/
  rm -f models/omnicodec_n1_diff.tar.gz
fi

echo ">>> Done! Pure-neural OmniCodec-N1 weights installed in ./models/"
ls -lh models/
