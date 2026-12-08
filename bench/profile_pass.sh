#!/bin/bash
# Per-kernel GPU-time pass. Uses only the profiler each framework already ships:
#   MNN        build flag MNN_GPU_TIME_PROFILE   (Vulkan timestamp queries / OpenCL event profiling)
#   ncnn       build flag NCNN_BENCHMARK         (Vulkan timestamp queries per layer)
#   ExecuTorch build flag EXECUTORCH_ENABLE_EVENT_TRACER -> ETDump, read with the devtools Inspector
#   LiteRT     benchmark_model --enable_op_profiling (OpenCL event profiling inside the GPU delegate)
# Profiling builds add overhead, so these runs give the split between kernels, not latency.
# Raw tool output is saved under <out>/<config>__<model>.txt (ExecuTorch: .etdump).
#
# Usage: profile_pass.sh <out_dir> [model ...]
set -u
OUT=${1:?out dir}; shift
MODELS=${*:-"mobilenet_v2 resnet50 unet16_512 srx2_360p"}
D=${FWCMP_DEVICE_DIR:-/data/local/tmp/fwcmp}
mkdir -p "$OUT"

shape() { case $1 in unet16_512) echo "[512,512,3]";; srx2_360p) echo "[640,360,3]";; *) echo "[224,224,3]";; esac; }
# wait for the GPU sensor to drop below 37 C where the phone exposes it; otherwise just pause
cool() {
  local t
  while t=$(adb shell cat /sys/kernel/gpu/gpu_tmu 2>/dev/null | tr -d ' \r' | cut -d. -f1); [ -n "$t" ] && [ "$t" -gt 36 ]; do sleep 5; done
  [ -n "$t" ] || sleep 10
}

for m in $MODELS; do
  cool; adb shell "env LD_LIBRARY_PATH=$D/mnn_prof $D/mnn_prof/benchmark.out $D/mnn1/$m 3 2 7 4 2" > "$OUT/mnn_vulkan_image__$m.txt" 2>&1
  cool; adb shell "env LD_LIBRARY_PATH=$D/mnn_vkbuf_prof $D/mnn_vkbuf_prof/benchmark.out $D/mnn1/$m 3 2 7 4 2" > "$OUT/mnn_vulkan_buffer__$m.txt" 2>&1
  cool; adb shell "env LD_LIBRARY_PATH=$D/mnn_prof $D/mnn_prof/benchmark.out $D/mnn1/$m 3 2 3 68 2" > "$OUT/mnn_opencl_buffer__$m.txt" 2>&1
  cool; adb shell "env LD_LIBRARY_PATH=$D/mnn_prof $D/mnn_prof/benchmark.out $D/mnn1/$m 3 2 3 132 2" > "$OUT/mnn_opencl_image__$m.txt" 2>&1
  cool; adb shell "$D/ncnn_prof/benchncnn 2 4 0 0 0 param=$D/models/$m/model.ncnn.param shape=$(shape $m)" > "$OUT/ncnn_vulkan__$m.txt" 2>&1
  for v in fp16 fp32; do
    cool; adb shell "cd $D/out && rm -f prof.etdump && $D/et_prof/executor_runner --model_path $D/models/$m/et_vulkan_$v.pte --inputs $D/models/$m/input.bin --num_executions 3 --print_output none --etdump_path $D/out/prof.etdump" > "$OUT/et_vulkan_${v}__$m.txt" 2>&1
    adb pull "$D/out/prof.etdump" "$OUT/et_vulkan_${v}__$m.etdump" > /dev/null 2>&1
  done
  cool; adb shell "$D/tflite/benchmark_model --graph=$D/models/$m/model.tflite --use_gpu=true --gpu_precision_loss_allowed=true --num_threads=4 --num_runs=5 --warmup_runs=2 --min_secs=0 --warmup_min_secs=0 --enable_op_profiling=true" > "$OUT/litert_gpu_legacy__$m.txt" 2>&1
  echo "profiled $m"
done
