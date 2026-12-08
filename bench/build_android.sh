#!/bin/bash
# Cross-compile each framework's own benchmark / profiling tools for Android arm64 and stage them.
#
# Usage: build_android.sh <target> [...]
#   mnn  mnn_vkbuf  mnn_prof  mnn_vkbuf_prof    MNN: Vulkan image / buffer storage, with and without GPU time profiling
#   ncnn  ncnn_prof  ncnn_real                  ncnn: Vulkan; per-layer timing build; benchncnn with real weights
#   et  et_prof                                 ExecuTorch: Vulkan + XNNPACK runner; with the event tracer
#   tflite_gpu                                  LiteRT legacy path: TFLite + GPU delegate + benchmark_model
#   litert_next                                 LiteRT CompiledModel runtime + run_model
#   all                                         everything above
#   stage                                       strip the binaries into $WORK/stage for deploy.sh
# Every target uses the same NDK, ABI, API level, STL and build type.
set -euo pipefail
. "$(dirname "$0")/env.sh"
[ -d "$NDK" ] || { echo "error: Android NDK not found; set ANDROID_NDK_HOME" >&2; exit 2; }
JOBS=${JOBS:-8}
HERE="$ROOT/bench"
B="$WORK/build"
COMMON=(-G Ninja
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_static
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5)

mnn() {
  local dir=$1; shift
  cmake -S "$FW/MNN" -B "$B/$dir" "${COMMON[@]}" \
    -DMNN_VULKAN=ON -DMNN_OPENCL=ON -DMNN_ARM82=ON -DMNN_SEP_BUILD=OFF \
    -DMNN_BUILD_BENCHMARK=ON -DMNN_BUILD_TOOLS=ON -DMNN_BUILD_TEST=OFF \
    -DMNN_USE_LOGCAT=OFF -DMNN_BUILD_FOR_ANDROID_COMMAND=ON "$@"
  cmake --build "$B/$dir" -j "$JOBS"
}

ncnn() {
  local dir=$1; shift
  [ -f "$FW/ncnn/glslang/CMakeLists.txt" ] || git -C "$FW/ncnn" submodule update --init --depth 1 glslang
  cmake -S "$FW/ncnn" -B "$B/$dir" "${COMMON[@]}" \
    -DNCNN_VULKAN=ON -DNCNN_BUILD_BENCHMARK=ON -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_SHARED_LIB=OFF "$@"
  cmake --build "$B/$dir" -j "$JOBS"
}

ncnn_real() {
  # benchncnn with real weights / input / output: stock source + the patch in ncnn_real/
  [ -x "$B/ncnn/benchmark/benchncnn" ] || ncnn ncnn
  cmake --install "$B/ncnn" --prefix "$WORK/install/ncnn" > /dev/null
  mkdir -p "$B/ncnn_real"
  python3 "$HERE/ncnn_real/make_benchncnn_real.py" "$FW/ncnn/benchmark/benchncnn.cpp" "$B/ncnn_real/benchncnn_real.cpp"
  cmake -S "$HERE/ncnn_real" -B "$B/ncnn_real" "${COMMON[@]}" \
    -Dncnn_DIR="$WORK/install/ncnn/lib/cmake/ncnn" -DNCNN_SRC="$FW/ncnn" -DNCNN_BENCH_BUILD="$B/ncnn/benchmark"
  cmake --build "$B/ncnn_real" -j "$JOBS"
}

et() {
  local dir=$1 sm; shift
  for sm in backends/vulkan/third-party/Vulkan-Headers backends/vulkan/third-party/VulkanMemoryAllocator \
            backends/vulkan/third-party/volk backends/xnnpack/third-party/FP16 backends/xnnpack/third-party/FXdiv \
            backends/xnnpack/third-party/XNNPACK backends/xnnpack/third-party/cpuinfo \
            backends/xnnpack/third-party/pthreadpool third-party/flatbuffers third-party/flatcc \
            third-party/gflags third-party/json; do
    [ -n "$(ls -A "$FW/executorch/$sm" 2>/dev/null)" ] || git -C "$FW/executorch" submodule update --init --depth 1 "$sm"
  done
  cmake -S "$FW/executorch" -B "$B/$dir" "${COMMON[@]}" \
    -DPYTHON_EXECUTABLE="$WORK/venvs/et/bin/python" \
    -DEXECUTORCH_BUILD_VULKAN=ON -DEXECUTORCH_BUILD_XNNPACK=ON \
    -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON -DEXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL=ON \
    -DEXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL=ON -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
    -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
    -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
    -DEXECUTORCH_ENABLE_LOGGING=ON -DEXECUTORCH_LOG_LEVEL=Info "$@"
  cmake --build "$B/$dir" -j "$JOBS" --target executor_runner
}

tflite_gpu() {
  # The stock CMake source list omits files the Android GPU delegate needs; apply the build-only fix once.
  grep -q "benchmark build fix" "$FW/LiteRT/tflite/CMakeLists.txt" ||
    git -C "$FW/LiteRT" apply "$HERE/patches/litert_tflite_gpu_android_cmake.patch"
  # Cross-compiling needs a host flatc of the exact flatbuffers version the tree pins.
  if [ ! -x "$B/tflite_host/flatbuffers-flatc/bin/flatc" ]; then
    cmake -S "$FW/LiteRT/tflite" -B "$B/tflite_host" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DTFLITE_ENABLE_XNNPACK=OFF -DTFLITE_ENABLE_GPU=OFF
    cmake --build "$B/tflite_host" -j "$JOBS" --target flatbuffers-flatc
  fi
  cmake -S "$FW/LiteRT/tflite" -B "$B/tflite_gpu" "${COMMON[@]}" \
    -DTFLITE_HOST_TOOLS_DIR="$B/tflite_host" \
    -DTFLITE_ENABLE_GPU=ON -DTFLITE_ENABLE_BENCHMARK_MODEL=ON -DTFLITE_ENABLE_XNNPACK=ON \
    -DTFLITE_ENABLE_NNAPI=OFF -DCMAKE_CXX_FLAGS=-fpermissive
  cmake --build "$B/tflite_gpu" -j "$JOBS" --target benchmark_model
}

litert_next() {
  # The GPU accelerator itself is the prebuilt library shipped in the LiteRT tree (litert/prebuilt/android_arm64).
  cmake -S "$FW/LiteRT/litert" -B "$B/litert_next" "${COMMON[@]}" \
    -DLITERT_AUTO_BUILD_TFLITE=ON -DLITERT_ENABLE_GPU=ON -DLITERT_ENABLE_NPU=OFF -DCMAKE_CXX_FLAGS=-fpermissive
  cmake --build "$B/litert_next" -j "$JOBS" --target run_model
}

stage() {
  local st="$WORK/stage" v
  rm -rf "$st"; mkdir -p "$st"/{mnn,mnn_vkbuf,mnn_prof,mnn_vkbuf_prof,ncnn,ncnn_prof,et,et_prof,tflite,litert_next}
  for v in mnn mnn_vkbuf mnn_prof mnn_vkbuf_prof; do
    cp "$B/$v"/{libMNN.so,benchmark.out,MNNV2Basic.out,backendTest.out} "$st/$v/"
  done
  cp "$B/ncnn/benchmark/benchncnn" "$B/ncnn_real/benchncnn_real" "$st/ncnn/"
  cp "$B/ncnn_prof/benchmark/benchncnn" "$st/ncnn_prof/"
  cp "$B/et/executor_runner" "$st/et/"; cp "$B/et_prof/executor_runner" "$st/et_prof/"
  cp "$B/tflite_gpu/tools/benchmark/benchmark_model" "$st/tflite/"
  cp "$B/litert_next/tools/run_model" "$st/litert_next/"
  "$STRIP" "$st"/*/* 2>/dev/null || true
  cp "$FW/LiteRT/litert/prebuilt/android_arm64"/*.so "$st/litert_next/"
  du -sh "$st"
}

one() {
  case "$1" in
    mnn)            mnn mnn ;;
    mnn_vkbuf)      mnn mnn_vkbuf -DMNN_VULKAN_IMAGE=OFF ;;
    mnn_prof)       mnn mnn_prof -DMNN_GPU_TIME_PROFILE=ON ;;
    mnn_vkbuf_prof) mnn mnn_vkbuf_prof -DMNN_VULKAN_IMAGE=OFF -DMNN_GPU_TIME_PROFILE=ON ;;
    ncnn)           ncnn ncnn ;;
    ncnn_prof)      ncnn ncnn_prof -DNCNN_BENCHMARK=ON ;;
    ncnn_real)      ncnn_real ;;
    et)             et et ;;
    et_prof)        et et_prof -DEXECUTORCH_ENABLE_EVENT_TRACER=ON -DEXECUTORCH_BUILD_DEVTOOLS=ON ;;
    tflite_gpu)     tflite_gpu ;;
    litert_next)    litert_next ;;
    stage)          stage ;;
    all)            for t in mnn mnn_vkbuf mnn_prof mnn_vkbuf_prof ncnn ncnn_real ncnn_prof et et_prof tflite_gpu litert_next; do
                      echo "=== build $t ==="; one "$t" > "$WORK/logs/build_$t.log" 2>&1 || { tail -30 "$WORK/logs/build_$t.log"; echo "BUILD FAILED: $t (log: $WORK/logs/build_$t.log)"; exit 1; }
                    done; stage ;;
    *) echo "unknown target $1" >&2; exit 2 ;;
  esac
}

mkdir -p "$B" "$WORK/logs"
for target in "$@"; do one "$target"; done
echo "BUILD_OK $*"
