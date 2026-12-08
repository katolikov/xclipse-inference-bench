#!/bin/bash
# Push the staged binaries, the converted models and the sampling wrapper to the phone.
# Uses the device named by ANDROID_SERIAL. Everything goes under $DEV (default /data/local/tmp/fwcmp).
set -euo pipefail
. "$(dirname "$0")/env.sh"
adb shell "mkdir -p $DEV/models $DEV/out"
for d in "$WORK"/stage/*/; do
  n=$(basename "$d"); adb shell "mkdir -p $DEV/$n"; adb push "$d." "$DEV/$n/" > /dev/null
done
for m in $MODELS; do
  adb shell "mkdir -p $DEV/models/$m $DEV/mnn1/$m"
  ( cd "$WORK/models/$m" && adb push model.mnn model.ncnn.param model.ncnn.bin input.bin input_nhwc.bin \
      et_vulkan_fp16.pte et_vulkan_fp32.pte et_xnnpack.pte model.tflite "$DEV/models/$m/" > /dev/null )
  # MNN's benchmark.out takes a folder of .mnn files: one folder per model
  adb shell "ln -sf $DEV/models/$m/model.mnn $DEV/mnn1/$m/$m.mnn"
done
adb push "$ROOT/bench/run_one.sh" "$DEV/" > /dev/null
adb shell "chmod 755 $DEV/run_one.sh $DEV/*/benchmark.out $DEV/*/MNNV2Basic.out $DEV/*/backendTest.out $DEV/ncnn/* $DEV/ncnn_prof/* $DEV/et/* $DEV/et_prof/* $DEV/tflite/* $DEV/litert_next/run_model"
adb shell "du -sh $DEV | cut -f1"
echo "DEPLOY_OK"
