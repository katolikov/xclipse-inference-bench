#!/bin/bash
# Create the three isolated Python environments (pinned) used to export and convert the models:
#   base    PyTorch, ONNX, pnnx (ncnn converter), MNN converter
#   et      ExecuTorch exporter and ETDump inspector
#   litert  litert-torch (PyTorch -> .tflite)
# The converters pin different torch versions, hence separate environments. Needs `uv`.
set -euo pipefail
. "$(dirname "$0")/env.sh"
command -v uv > /dev/null || { echo "error: uv not found (https://docs.astral.sh/uv/)" >&2; exit 2; }
mkdir -p "$WORK/venvs"
mk() { # name, packages...
  local name=$1; shift
  [ -x "$WORK/venvs/$name/bin/python" ] || uv venv -q --python 3.12 "$WORK/venvs/$name"
  VIRTUAL_ENV="$WORK/venvs/$name" uv pip install -q "$@"
}
mk base torch==2.15.0 torchvision==0.29.2 onnx==1.23.2 onnxruntime==1.32.0 onnxscript==0.7.2 onnxslim==0.1.99 numpy pnnx==20261020 MNN==3.6.2
mk et executorch==1.6.0 torchvision==0.29.2 numpy pandas
mk litert litert-torch==0.10.0 torchvision==0.29.2 numpy
echo "PYTHON_OK"
