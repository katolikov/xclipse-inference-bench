#!/bin/bash
# Export the five benchmark models from PyTorch once and convert them for every framework.
# Output: $WORK/models/<model>/ with the fixed input, the PyTorch reference output and
#   model.onnx  model.mnn  model.ncnn.param/.bin  et_vulkan_fp16.pte  et_vulkan_fp32.pte  et_xnnpack.pte  model.tflite
set -euo pipefail
. "$(dirname "$0")/env.sh"
V="$WORK/venvs"; OUT="$WORK/models"; mkdir -p "$OUT" "$WORK/logs"
cd "$ROOT/bench"
"$V/base/bin/python" export_base.py "$OUT" 2>&1 | grep -E "^[a-z0-9_]+: in=" || { echo "export_base failed" >&2; exit 1; }
for m in $MODELS; do
  ( cd "$OUT/$m"
    "$V/base/bin/mnnconvert" -f ONNX --modelFile model.onnx --MNNModel model.mnn --bizCode bench > mnnconvert.log 2>&1
    grep -q "Converted Success" mnnconvert.log || { echo "mnnconvert failed for $m" >&2; exit 1; }
    shape=$("$V/base/bin/python" -c "import numpy as np; print(','.join(map(str, np.load('input.npy').shape)))")
    "$V/base/bin/pnnx" model.pt "inputshape=[$shape]" > pnnx.log 2>&1
    [ -s model.ncnn.param ] && [ -s model.ncnn.bin ] || { echo "pnnx failed for $m" >&2; exit 1; } )
done
"$V/et/bin/python" export_executorch.py "$OUT" > "$WORK/logs/export_et.log" 2>&1
grep -E "\.pte:" "$WORK/logs/export_et.log" | cut -c1-140
! grep -q "EXPORT FAILED" "$WORK/logs/export_et.log" || { echo "ExecuTorch export failed" >&2; exit 1; }
"$V/litert/bin/python" export_litert.py "$OUT" > "$WORK/logs/export_litert.log" 2>&1
grep -E "model.tflite size" "$WORK/logs/export_litert.log"
! grep -q "EXPORT FAILED" "$WORK/logs/export_litert.log" || { echo "LiteRT export failed" >&2; exit 1; }
echo "MODELS_OK"
