# TNN (Tencent) — Android OpenCL backend audit

Tree: `frameworks/TNN`, shallow clone, HEAD `f0cb081` (2025-03-25).
All paths below are relative to that tree. Nothing was built or run; no device was touched.

Tags: **VERIFIED** = read in this tree. **INFERRED** = conclusion drawn from the code or from general knowledge, not executed.
Scope: questions 1, 2, 4, 5, 6, 9, 11 in full (trimmed scope from the coordinator). Questions 3, 7, 8, 10 are answered briefly because the facts were already collected.

---

## 1. PyTorch -> runnable model

**Path**
- VERIFIED: the only documented route is PyTorch -> `torch.onnx.export` -> ONNX -> `onnx2tnn` -> `.tnnproto` + `.tnnmodel`. `doc/en/user/convert_en.md:9-17` (ONNX is the intermediate format; PyTorch row says "pytorch export directly"), `doc/en/user/convert_en.md:24` ("this tool no longer provides support for the Pytorch model").
- VERIFIED: no direct TorchScript converter in this tree. `tools/` contains only `caffe2onnx, clang-format, common, convert2tnn, converter, dynamic_range_quantization, evaluation, hooks, model_check, onnx2tnn, quantization, tnn2mem`; `tools/convert2tnn/` has `caffe_converter, onnx_converter, tf_converter, tflite_converter`; `source/tnn/network/` has only `coreml, openvino, tensorrt`; grep for `TorchScript|torch.jit` over `tools`, `source`, `doc/en` returns nothing.

**Where the tools live**
- VERIFIED: `tools/onnx2tnn/onnx-converter/onnx2tnn.py` (CLI) backed by a pybind11 C++ module built by `tools/onnx2tnn/onnx-converter/build.sh:48-55` (`-DTNN_ONNX2TNN_ENABLE=ON`). Converter sources: `tools/onnx2tnn/src/core/`.
- VERIFIED: wrapper `tools/convert2tnn/converter.py` (sub-commands `onnx2tnn, caffe2tnn, tf2tnn`, `doc/en/user/convert_en.md:91-97`); its ONNX path just shells out to `python3 onnx2tnn.py` (`tools/convert2tnn/onnx_converter/onnx2tnn.py:95-118`). Built by `tools/convert2tnn/build.sh:34-44` together with `model_check` and `TnnConverter`.
- VERIFIED: a second converter binary `TnnConverter` (`tools/converter/`, ONNX + TFLite front ends) exists but is not what `convert2tnn onnx2tnn` calls.
- VERIFIED: Docker: `Dockerfile:1` (`ubuntu:18.04`), `Dockerfile:22` (`onnx==1.6.0 onnxruntime numpy onnx-simplifier setuptools protobuf`), `Dockerfile:25` (`tensorflow==1.15.0 tf2onnx`), `Dockerfile:34` (runs `convert2tnn/build.sh`). Prebuilt image name `ccr.ccs.tencentyun.com/qcloud/tnn-convert` (`doc/en/user/convert_en.md:41`). Web converter `https://convertmodel.com/#outputFormat=tnn` is mentioned in `doc/en/user/onnx2tnn_en.md:7`. Neither the image nor the web site was checked for availability.

**ONNX opsets**
- VERIFIED: the tree states no supported opset range anywhere. What exists: docs export with `opset_version=11` (`doc/en/user/onnx2tnn_en.md:192`) and recommend `opset_version>=11` (`doc/en/model_align_en.md:43-46`); the converter reads the model opset (`tools/onnx2tnn/src/core/onnx2tnn.cc:147`) and branches on it at 10 (`layer/onnx_converter_slice.cc:32`, `layer/onnx_converter_topk.cc:44`), 11 (`layer/onnx_converter_resize.cc:34`), 12 (`layer/onnx_converter_arg_max_or_min.cc:31`), 13 (`layer/onnx_converter_split.cc:33`). The TF path hard-codes `--opset 11` (`tools/convert2tnn/tf_converter/tf2tnn.py:65`).
- INFERRED: opset 11 is the tested target; 13 is the highest opset the code knows about.

**Dependencies and buildability on a current macOS arm64 host**
- VERIFIED (stated requirements): protobuf >= 3.4.0, python >= 3.6, `onnx==1.6.0`, `onnxruntime>=1.1.0`, `numpy>=1.17.0`, `onnx-simplifier>=0.2.4`, `requests`, cmake (`doc/en/user/onnx2tnn_en.md:14,33,45-54`). `tools/convert2tnn/requirements.txt:1` lists only `onnx`.
- VERIFIED: bundled pybind11 is `2.4.dev4` (`tools/onnx2tnn/onnx-converter/pybind11/pybind11/_version.py:1`), CMake minimum `2.8.12` (`.../pybind11/CMakeLists.txt:8`), uses `find_package(PythonInterp)` (`.../pybind11/tools/FindPythonLibsNew.cmake:60`).
- VERIFIED: the converter CMake forces C++11 (`tools/onnx2tnn/onnx-converter/CMakeLists.txt:44-45,53`) and needs a system protobuf + protoc (`:4-8`).
- VERIFIED (host, measured today, read-only): Python 3.14.0, CMake 4.1.2, no `protoc` installed.
- INFERRED: the converter will not build as-is on this host. Reasons: pybind11 2.4 predates Python 3.9+ C-API changes; `onnx==1.6.0` (2019) has no wheels for arm64 macOS or modern Python; current protobuf releases need C++17 while the CMake forces `-std=c++11`; CMake 4 rejects `cmake_minimum_required` below 3.5 (top-level `CMakeLists.txt:1` is 3.1). Realistic routes are the Docker image (x86-64 Ubuntu 18.04, emulated on an arm64 Mac) or a Python 3.7/3.8 environment with old protobuf. Not attempted.

**Friction for CNNs**
- VERIFIED: 4-D tensors only, batch 1 recommended, asymmetric padding unsupported (`doc/en/user/onnx2tnn_en.md:163-165`); `-optimize` is only safe for fixed input shapes (`tools/onnx2tnn/onnx-converter/onnx2tnn.py:62`); `-version` is mandatory (`onnx2tnn.py:96-98`); if onnx-simplifier fails the tool silently converts the unsimplified model (`onnx2tnn.py:122-124`).
- VERIFIED: converter-side fusions exist for Conv+BN (`tools/onnx2tnn/src/core/onnx_fuse/onnx2tnn_fuse_conv.cc:76`), Swish, HardSwish, HardSigmoid, ReLU6, global average pool, PixelShuffle/DepthToSpace (files `onnx2tnn_fuse_swish.cc`, `_hard_swish.cc`, `_hard_sigmoid.cc`, `_relu6.cc`, `_global_average_pool.cc`, `_depth_to_space.cc` in the same directory).

---

## 2. GPU backends and vendor detection

**Backends**
- VERIFIED: `source/tnn/device/` = `arm, cpu, cuda, huawei_npu, metal, opencl, rknpu, x86`. Device enum in `include/tnn/core/common.h:103-115`. No Vulkan and no GL-compute backend (case-insensitive grep for "vulkan" over `.cc/.h/.txt/.md/.cmake` outside `third_party`: no hits). OpenCL is the only Android GPU backend.

**Classification** (`source/tnn/device/opencl/opencl_runtime.h:30`, `opencl_runtime.cc:384-426`) — VERIFIED:
```cpp
enum GpuType { OTHER = 0, ADRENO = 1, MALI = 2, MALI_T = 3, MALI_G = 4, INTEL_GPU = 5, NVIDIA_GPU = 6, AMD_GPU = 7 };
...
if (device_name == "QUALCOMM Adreno(TM)") { info.type = ADRENO; ...
} else if (device_name.find("Mali") != std::string::npos) { ...
} else if (device_name.find("Intel") != std::string::npos) { info.type = INTEL_GPU; ...
} else if (device_version.find("CUDA") != std::string::npos) { info.type = NVIDIA_GPU; ...
} else if (device_name.find("AMD") != std::string::npos || device_version.find("AMD") != std::string::npos) {
    info.type = AMD_GPU;
    sscanf(device_version.c_str(), "%*s%f%*s", &info.opencl_version);
} else {
    // get the opencl version for version checking
    sscanf(device_version.c_str(), "%*s%f%*s", &info.opencl_version);
}
```

**Paths that depend on the type** — VERIFIED
- 3-D NDRange kernels (`*_gws_3d`): Adreno only, OpenCL >= 2.0 and model > 509 (`acc/opencl_layer_acc.cc:162-169`).
- Buffer-weight "MIX" conv kernels: Mali-T/Mali-G only (`acc/convolution/opencl_conv_layer_1x1_acc.cc:50-54`, `opencl_conv_layer_common_acc.cc:40-44`).
- Heuristic local work size: Adreno only; every other GPU gets an empty LWS, i.e. `cl::NullRange` (`opencl_utils.cc:259-313`, `acc/convolution/opencl_conv_layer_acc_impl.cc:234-247`, `opencl_utils.cc:100-143`).
- Sub-group size: Adreno only (`opencl_runtime.cc:261-280`).
- AMD only: an extra build option (`opencl_runtime.cc:490-494`):
```cpp
// On some AMD GPUs, reading data with out-of-bounds coordinates gets (0, 0, 0, 1),
// but the excepted data is (0, 0, 0, 0). Use -DCHECK_INPUT_COOR to check input data on AMD GPU.
if (AMD_GPU == gpu_type) {
    extra_build_options_.emplace("-DCHECK_INPUT_COOR");
}
```

**What an Xclipse 950 gets**
- INFERRED: there is no tuned path. If `CL_DEVICE_NAME` or `CL_DEVICE_VERSION` contains "AMD" it is `AMD_GPU`, otherwise `OTHER`. In both cases it runs the generic defaults: 2-D NDRange `Conv2D` / `Conv2D_CB2` / `Conv2D1x1[_S1]` / `DepthwiseConv2D[S1]` kernels with image2d weights and driver-chosen local work size (unless `enable_tune_kernel` is set, see Q3).
- INFERRED, correctness risk: the conv/pool/deconv/winograd kernels implement horizontal zero padding by reading x = -1 through a `CLK_ADDRESS_CLAMP` sampler and expecting zeros (`cl/base.inc:8`, `cl/io.inc:15-19`, `cl/convolution.cl:54-57`). The bounds-checked variant is compiled only when the device is classified `AMD_GPU` (`cl/io.inc:5-13`). If the Xclipse strings do not contain "AMD" and the driver shares the AMD border-colour behaviour described in the comment above, padded layers would be silently wrong. The device strings were not read.

**Hard assumptions that could fail at Init** — VERIFIED in code, impact on this device INFERRED
- `-Werror` is in the default build options for every kernel: `default_build_opts_ = " -cl-mad-enable -cl-fast-relaxed-math -Werror";` (`opencl_runtime.cc:110`). Any warning from the vendor compiler becomes `TNNERR_OPENCL_KERNELBUILD_ERROR` (`opencl_runtime.cc:351-355`).
- The dlopen wrapper requires these symbols; a missing one makes library loading fail (`opencl_wrapper.cc:172-181`) and Init returns "load opencl library failed!" (`opencl_runtime.cc:126-129`): `clCreateImage2D`, `clCreateImage3D`, `clCreateCommandQueue` (`opencl_wrapper.cc:204-205,215`), `clCreateFromEGLImageKHR`, `clEnqueueAcquireEGLObjectsKHR`, `clEnqueueReleaseEGLObjectsKHR` (`:243-246`), `clRetainDevice`, `clReleaseDevice`, `clCreateImage` (`:254-256`). Library names tried: `libOpenCL.so`, `libGLES_mali.so`, `libmali.so`, `/system/vendor/lib64/libOpenCL.so`, `/system/lib64/libOpenCL.so`, Mali egl paths, `libOpenCL-pixel.so` (`opencl_wrapper.cc:34-46`).
- Version gate is OpenCL >= 1.1 parsed from the version string (`opencl_runtime.cc:750-757`); "OpenCL 3.0 ..." passes. Headers target OpenCL 1.2 (`opencl_wrapper.h:30-38`).
- FP16 is enabled from `CL_DEVICE_HALF_FP_CONFIG` (`opencl_runtime.cc:187-189`); kernels enable `cl_khr_fp16` (`cl/base.inc:1`).
- `gpu_type` is an uninitialised local on the NVIDIA/Intel branches (`opencl_runtime.cc:471,481-488,492`); on a single-GPU phone the `else` branch assigns it, so not a concern here.

---

## 3. Optimization inventory (brief)

| Item | Status | Evidence |
|---|---|---|
| FP16 | PRESENT (VERIFIED). Default `PRECISION_AUTO` -> half when supported; `PRECISION_HIGH` -> fp32; per-layer fp32 via `ExtraConfig ...:opencl_force_fp32` | `include/tnn/core/common.h:67-88,162,191-194`; `opencl_runtime.cc:286-289,309-321`; `acc/opencl_layer_acc.cc:66-68` |
| int8 on GPU | ABSENT (VERIFIED) | acc data types are FLOAT/HALF only `acc/opencl_layer_acc.cc:181-184`; int8 reformat pass is ARM/NAIVE/X86 only `source/tnn/optimizer/net_optimizer_insert_int8_reformat.cc:44` |
| Winograd 3x3 | PRESENT (VERIFIED): group 1, 3x3, stride 1, dilation 1, in >= 32, out > 32, `width/out_ch <= 4` | `acc/convolution/opencl_conv_layer_winograd_acc.cc:30-49` |
| 1x1 / depthwise / stride kernels | PRESENT (VERIFIED) | `opencl_conv_layer_1x1_acc.cc:31-32,68-78`; `opencl_conv_layer_depthwise_acc.cc:26-27,44-48`; channel-blocking `_CB2` `opencl_conv_layer_common_acc.cc:69-73`; deconv 4x4 s2 `deconvolution/opencl_deconv_layer_common_acc.cc:47-48` |
| Grouped (non-depthwise) conv | PARTIAL (VERIFIED): run as a dense conv with zero-padded weights | `opencl_conv_layer_acc_impl.cc:113-121`; `opencl_utils.h:60-97` |
| Conv + activation fusion | PRESENT for ReLU, ReLU6, Sigmoid*Mul/Swish (VERIFIED); HardSwish is not fused | `source/tnn/optimizer/net_optimizer_fuse_conv_post.cc:37-45`; `cl/activation.inc:8-19` |
| Build-option variants | PARTIAL (VERIFIED): precision macros plus a few flags; kernel size/stride/dilation/activation are runtime arguments | `opencl_runtime.cc:309-330`; `opencl_conv_layer_common_acc.cc:171-186` |
| Local work size tuning | PRESENT, opt-in (VERIFIED): `enable_tune_kernel` defaults to false; brute-force power-of-two search timed with event profiling; cached to a file when `cache_path` is set | `common.h:167-169`; `opencl_utils.cc:315-390`; `opencl_context.cc:176-205,216-236` |
| Program binary cache | PRESENT on Android when `cache_path` is set (VERIFIED) | `opencl_runtime.cc:197-201,532-633,635-744` |
| Blob memory reuse | PRESENT, use-count pool (VERIFIED) | `source/tnn/core/blob_manager.cc:177-227` |
| Tensor storage | image2d RGBA, layout NHC4W4, width = ceil(C/4)*W, height = N*H; buffer fallback only when the image exceeds the device limit (VERIFIED) | `source/tnn/utils/blob_memory_size_utils.cc:49-52`; `opencl_device.cc:37-41,93` |
| Flush / finish | flush every 10 kernels; `Forward()` ends with `finish()`; `ForwardAsync()` does not (VERIFIED) | `acc/opencl_layer_acc.cc:143-145,186-192`; `source/tnn/core/default_network.cc:632-633,674-688`; `opencl_context.cc:251-258` |
| Dynamic shape | Kernels are built in Init; Reshape only resets sizes and args; blob memory is sized for the max shape at Init (VERIFIED). Winograd scratch images are allocated in Init only (`opencl_conv_layer_winograd_acc.cc:78,252-297`), so growing shapes there is a risk (INFERRED) | `default_network.cc:118-136,456-500` |

---

## 4. Custom GPU op

All steps VERIFIED against `doc/en/development/add_op_en.md:11-109` and the cited sources unless marked.

1. **Converter** — new `tools/onnx2tnn/src/core/layer/onnx_converter_<op>.cc` using `DECLARE_OP_CONVERTER` / `REGISTER_OP_CONVERTER` (`tools/onnx2tnn/src/core/layer/onnx_op_converter.h:136-146,172-174`); implement `TNNOpType`, `TNNLayerParam`, `HasLayerResource`, `WriteTNNModel`. Rebuild the onnx2tnn Python module (see Q1 for build problems). The add-op guide does not cover this step.
2. **Layer type** — add `LAYER_XXX` to `source/tnn/core/layer_type.h:29` and the proto string to `global_layer_type_map` in `source/tnn/core/layer_type.cc:24`. An unknown string is a hard error when the model is parsed (`source/tnn/interpreter/tnn/model_interpreter.cc:328-332`).
3. **Param / resource** — structs in `source/tnn/interpreter/layer_param.h` and `source/tnn/interpreter/layer_resource.h`.
4. **Layer interpreter** — `source/tnn/interpreter/tnn/layer_interpreter/<op>_layer_interpreter.cc` with `DECLARE_LAYER_INTERPRETER` / `REGISTER_LAYER_INTERPRETER` (`.../layer_interpreter_macro.h:20-30`): `InterpretProto`, `InterpretResource`, `SaveProto`, `SaveResource`.
5. **Layer** — `source/tnn/layer/<op>_layer.cc` with `DECLARE_LAYER` / `REGISTER_LAYER` (`source/tnn/layer/base_layer.h:158-170`): `InferOutputDataType`, `InferOutputShape`.
6. **CPU acc** — `source/tnn/device/cpu/acc/` (`DECLARE_CPU_ACC` / `REGISTER_CPU_ACC`). Needed as the reference for `model_check`, which compares against `DEVICE_NAIVE` (`tools/model_check/model_checker.cc:75-80`).
7. **OpenCL acc** — `source/tnn/device/opencl/acc/opencl_<op>_layer_acc.cc` with `DECLARE_OPENCL_ACC`, `REGISTER_OPENCL_ACC`, `REGISTER_OPENCL_LAYOUT` (`acc/opencl_layer_acc.h:90-117`). `Init` calls `CreateExecuteUnit(execute_units_[0], "<program>", "<Kernel>", build_options_)` (`opencl_utils.cc:514-541`); `Reshape` sets global work size and `setArg`s; `Forward` is inherited (`acc/opencl_layer_acc.cc:79-148`).
8. **Kernel** — `source/tnn/device/opencl/cl/<program>.cl` (may `#include "base.inc"`, `"activation.inc"`, `"io.inc"`). Sources are embedded by `cl/opencl_codegen.py:36-50,58` into `g_opencl_program_map` keyed by file name, generated into `cl/opencl_program.cc` at CMake configure time (`source/tnn/device/opencl/CMakeLists.txt:1`), and looked up by name in `OpenCLRuntime::LoadProgram` (`opencl_runtime.cc:504-516`). Program name must stay under 30 chars and build options under 300 chars for the binary cache (`opencl_runtime.cc:56-58,662-670`).
9. **Unit test** — `test/unit_test/layer_test/` (`add_op_en.md:181-182`).

No CMake edits are needed: sources are globbed (`CMakeLists.txt:286-299`, `source/tnn/device/opencl/CMakeLists.txt:3`).

**Out-of-tree?** NOT possible; TNN must be patched and rebuilt. VERIFIED reasons: the layer type is a closed enum plus a string table compiled into the library (`layer_type.h:29`, `layer_type.cc:24`); kernel sources can only come from the compiled-in map (`opencl_runtime.cc:504-516`); the registration classes are in `source/`, not `include/` (`opencl_device.h:62-67`); symbols are hidden by default (`CMakeLists.txt:38,304-306`).

**Effort: medium-high** (INFERRED). About eight files across converter, core, CPU and OpenCL; hand-written text-proto (de)serialisation; NHC4W4 image indexing in the kernel; rebuild of both the library and a converter that is hard to build today. Mitigating: about 100 existing OpenCL accs to copy from, and unsupported-on-GPU layers can temporarily run through the CPU adapter (Q10).

---

## 5. Zero-copy / external memory

**Signatures** — VERIFIED
```cpp
// include/tnn/core/mat.h:57-58
Mat(DeviceType device_type, MatType mat_type, DimsVector shape_dims, void* data);   // wraps, no copy (source/tnn/core/mat.cc:97-105)
Mat(DeviceType device_type, MatType mat_type, DimsVector shape_dims);               // allocates on the device
// include/tnn/core/instance.h:65,71,75,95,98,123-131
Status SetForwardMemory(void* memory);
Status GetCommandQueue(void** command_queue);          // returns cl::CommandQueue* (opencl_context.cc:37-40)
Status ShareCommandQueue(Instance *instance);
Status GetAllInputBlobs(BlobMap& blobs);
Status GetAllOutputBlobs(BlobMap& blobs);
Status SetInputMat(std::shared_ptr<Mat> mat, MatConvertParam param, std::string input_name = "");
Status GetOutputMat(std::shared_ptr<Mat>& mat, MatConvertParam param = MatConvertParam(), std::string output_name = "",
                    DeviceType device = DEVICE_ARM, MatType mat_type = NCHW_FLOAT);
// include/tnn/core/blob.h:75,79
BlobHandle GetHandle();
void SetHandle(BlobHandle handle);
// include/tnn/utils/blob_converter.h:45-49
Status ConvertToMat(Mat& image, MatConvertParam param, void* command_queue);
Status ConvertFromMat(Mat& image, MatConvertParam param, void* command_queue);
Status ConvertToMatAsync(...); Status ConvertFromMatAsync(...);
```

**What works**
- VERIFIED: a `Mat(DEVICE_OPENCL, ...)` carrying a user-owned OpenCL object is accepted for two types only: `N8UC4` (data is a `cl::Image*`) and `NGRAY` (data is a `cl::Buffer*`) (`opencl_blob_converter.cc:381-388,400-407,517-543`). It still runs a conversion kernel (`ConvertFromN32FC4Image`, `cl/convert_from_mat.cl:314-341`) that copies into the network's own input image. So it is a GPU-to-GPU copy with no CPU round trip, not a bind. There is no `NCHW_FLOAT` GPU Mat.
- VERIFIED: the OpenCL context cannot be supplied by the user; the runtime singleton always creates it (`opencl_runtime.cc:158-168`). There is no public getter for the context; only the command queue is exposed.
- VERIFIED: GL texture sharing exists only behind the build flag `SHARING_MEM_WITH_OPENGL` (`CMakeLists.txt:360-363`), which creates the CL context from the current EGL context and falls back to a plain context on failure (`opencl_runtime.cc:146-165`). Wrapping the texture is example code, not library API: `examples/base/opengl_direct_mem_adapter.cc:328` (`clCreateFromGLTexture`), `:356-357` (`clCreateFromEGLImageKHR`), `:474` (wraps the result as an `N8UC4` `DEVICE_OPENCL` Mat). The device facts list `cl_arm_import_memory` but not `cl_khr_gl_sharing` / `cl_khr_egl_image`, so whether this path works there is unknown.
- VERIFIED: blob handles are reachable (`GetAllInputBlobs` + `Blob::GetHandle()`); for OpenCL the handle is a `cl::Image2D*` (`opencl_device.cc:93`, `acc/convolution/opencl_conv_layer_common_acc.cc:162`). INFERRED: reading an output blob with your own kernels is possible but you must handle NHC4W4 half/float yourself; rebinding an input with `SetHandle` is not a supported path, because kernel arguments are bound in `Reshape` (`opencl_conv_layer_common_acc.cc:162-170`), which reruns only when the input shape changes (`default_network.cc:456-467`).
- VERIFIED: `SetForwardMemory` / shared-memory modes are rejected for image-backed blobs (`source/tnn/core/blob_manager.cc:168-170`).

**AHardwareBuffer / dma_buf / cl_arm_import_memory:** NOT AVAILABLE (grep over the tree outside `third_party` headers: no hits for `AHardwareBuffer`, `import_memory`, `dma_buf`, `CL_MEM_USE_HOST_PTR`).

**Standard I/O always goes through BlobConverter** — VERIFIED: `SetInputMat` -> `ConvertFromMatAsync` (`source/tnn/core/instance.cc:241`), `GetOutputMat` -> `ConvertToMat` (`instance.cc:310`). CPU Mat input = blocking `enqueueWriteBuffer` into an internal buffer (`opencl_utils.cc:500`) + conversion kernel; output = conversion kernel + blocking `enqueueReadBuffer` (`opencl_utils.cc:475`) + `finish()` (`opencl_blob_converter.cc:204-212`).

---

## 6. Built-in profiling

**(a) Benchmark tools** — VERIFIED
- `TNNTest` (`test/test.cc`, built with `-DTNN_TEST_ENABLE=ON`, `test/CMakeLists.txt:12`). Flags (`test/flags.cc:19-59`, usage `test/test.cc:192-212`): `-mp` model path, `-mt` model type, `-dt` device (`OPENCL`), `-ic` iterations, `-wc` warm-up, `-pr` precision (`AUTO/HIGH/NORMAL/LOW`), `-it` input type, `-is name[n,c,h,w]`, `-ip` input file, `-op` output file, `-fc`, `-th` threads, `-dl` CPU affinity list, `-et` kernel tuning, `-sc`/`-bi` scale/bias, `-nt`, `-lp`. On Android it hard-codes `cache_path = "/data/local/tmp/"` (`test/test.cc:313-314`). Output line: `TNN Benchmark time cost: min = ... ms | max = ... ms | avg = ... ms` (`test/timer.cc:59`), wall clock (`timer.cc:31-37`).
- `benchmark/benchmark_android/benchmark_models.sh` (options at `:34-47`: `-32 -c -b -f -d -t CPU|GPU|HUAWEI_NPU -th -n -bs -it`), defaults `-wc 5 -ic 16 -et` (`:13,26-27`); `-f` builds with `TNN_PROFILER_ENABLE` (`:99,333-336`).
- `benchmark/benchmark_android/benchmark_layer.sh` runs the gtest `unit_test` binary with `-ub` (`:86,92`).
- Android benchmark app: source in `benchmark/benchmark_android/benchmark_app/` plus a checked-in `benchmark/benchmark_android/benchmark-release.apk`; `compileSdkVersion 26`, `targetSdkVersion 26` (`.../benchmark/build.gradle`); the manifest has no `uses-native-library` entry.
- `benchmark/benchmark-model/` ships `.tnnproto` files only; weights are random-generated when built with `TNN_BENCHMARK_MODE` (`CMakeLists.txt:79-81`, `default_network.cc:203-240`).

**(b) Per-layer GPU profiling** — VERIFIED: true OpenCL event profiling, not wall clock.
- Enable with `-DTNN_PROFILER_ENABLE=ON`, which defines `TNN_PROFILE` and turns off symbol hiding (`CMakeLists.txt:74-77`). The queue is then created with `CL_QUEUE_PROFILING_ENABLE` (`opencl_context.cc:281-283`).
- Each kernel enqueue keeps its `cl::Event` (`acc/opencl_layer_acc.cc:126-132`, `opencl_utils.cc:150-152`); times are read with `CL_PROFILING_COMMAND_QUEUED/SUBMIT/START/END`, kernel time = END - START (`opencl_utils.cc:63-81`).
- API: `Instance::StartProfile()` / `std::string Instance::FinishProfile(bool do_print = false)` (`include/tnn/core/instance.h:103-109`); TNNTest calls them when built with the flag (`test/test.cc:114-116,153-155`).
- Output: a table with columns `name, Op Type, Kernel(ms), Queued(ms), Submit(ms), Start(ms), End(ms), Input(NCHW), Output(NCHW), Filter(OIHW), Stride, Pad, Dilation, GFlops, BW(GB/s), GWS(0,1,2), LWS(0,1,2)`, then a per-op-type summary (`Op Type, Total Kernel Time(ms), Percent (%)`), then `kernel runtime total: X ms` (`opencl_context.cc:70-148`, `source/tnn/core/profile.cc:161-200`).
- INFERRED caveat 1: repeated iterations are merged by (layer name, op name) and only the first entry's event is kept (`profile.cc:78-92,31-37`; read back at `opencl_context.cc:81-89`), so the per-layer numbers are those of the first profiled iteration, not an average over `-ic`.
- INFERRED caveat 2: layers running through the CPU adapter record into a separate ARM context on which profiling is never started (`acc/opencl_cpu_adapter_acc.cc:59,115`; `source/tnn/core/context.cc:92-96`), so they do not appear in the table.
- VERIFIED: the docs state profiling adds overhead and only kernel time is meaningful (`doc/en/development/profiling_en.md:134`).

**(c) CPU-time accounting**
- Per-layer CPU-side cost of an OpenCL run (enqueue/driver time): NOT AVAILABLE as a separate figure. The only related data are the Queued/Submit/Start/End event timestamps above.
- Process or thread CPU time (`getrusage`, `CLOCK_*_CPUTIME`): NOT AVAILABLE (grep over `source`, `test`, `tools/model_check`: no uses outside bundled CUDA third-party tests).
- VERIFIED: on the ARM CPU device, per-layer time is wall clock via `gettimeofday` (`source/tnn/device/arm/arm_util.h:30-46`, `source/tnn/device/arm/acc/arm_layer_acc.cc:271-288`).

---

## 7. Timed region of TNNTest (brief) — VERIFIED

`test/test.cc:125-152`:
```cpp
for (int i = 0; i < FLAGS_ic; ++i) {
    timer.Start();
    for(auto element : input_converters_map) {
        ...
        ret = blob_converter->ConvertFromMatAsync(*input_mat_map[name], input_params_map[name], command_queue);
    }
#if (DUMP_INPUT_BLOB || DUMP_OUTPUT_BLOB)
    ret = instance->Forward();
#else
    ret = instance->ForwardAsync(nullptr);
#endif
    for(auto element : output_converters_map) {
        ...
        ret = blob_converter->ConvertToMat(*output_mat_map[name], output_params_map[name], command_queue);
    }
    timer.Stop();
}
```
Inside the timer: input upload (blocking `enqueueWriteBuffer`, `opencl_utils.cc:500`, plus a conversion kernel), all layer kernels (no finish, flush every 10), output conversion kernel, blocking `enqueueReadBuffer` (`opencl_utils.cc:475`) and `finish()` (`opencl_blob_converter.cc:204-212`). The number is end-to-end wall time including I/O conversion and the blocking sync. Input Mats are `DEVICE_NAIVE` CPU memory (`test/test.cc:376`).

## 8. Built-in validation (brief) — VERIFIED

- `model_check` (`tools/model_check/`, `-DTNN_MODEL_CHECK_ENABLE=ON`; Android driver `platforms/android/model_check_android.sh`). Flags (`tools/model_check/main.cc:149-167`): `-p` proto, `-m` model, `-d` device, `-i` input (`.txt/.npy/.jpg/.png/.bmp`), `-f` reference output file, `-e` compare final output only, `-b` multi-batch, `-n`/`-s` bias/scale, `-do` dump dir, `-du` dump only unaligned layers, `-sp` precision (default `HIGH`, `main.cc:70-83`).
- Default mode runs the device instance with a per-layer callback and compares every layer output with a `DEVICE_NAIVE` run (`tools/model_check/model_checker.cc:75-101,148-197,658-729`). Pass rule: relative diff <= 0.005 or absolute diff <= 1e-3 per element (`model_checker.cc:740-752`); final-output mode uses cosine >= 0.999 (`:802`).
- Layer unit tests compare device vs CPU (`test/unit_test/layer_test/`, `-DTNN_UNIT_TEST_ENABLE=ON`).
- Per-layer blob dumps exist only as source-level macros `DUMP_INPUT_BLOB` / `DUMP_OUTPUT_BLOB` set to 0 in `source/tnn/utils/blob_dump_utils.h:24-25` (edit and rebuild; `default_network.cc:577-627`). `TNNTest -op <file>` writes final outputs as text (`test/test.cc:505-551`).

---

## 9. Android arm64 build recipe

**Recipe** (INFERRED: derived from `scripts/build_android.sh:130-148`, `benchmark/benchmark_android/benchmark_models.sh:83-101`, `platforms/android/model_check_android.sh:83-96`; not executed):
```sh
export ANDROID_NDK=$HOME/Library/Android/sdk/ndk/27.0.12077973
cmake -S <TNN> -B build64 -G "Unix Makefiles" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DANDROID_ABI=arm64-v8a -DANDROID_STL=c++_static -DANDROID_PLATFORM=android-21 \
  -DBUILD_FOR_ANDROID_COMMAND=true \
  -DTNN_CPU_ENABLE=ON -DTNN_ARM_ENABLE=ON -DTNN_ARM82_ENABLE=ON \
  -DTNN_OPENCL_ENABLE=ON -DTNN_OPENMP_ENABLE=ON \
  -DTNN_TEST_ENABLE=ON -DTNN_MODEL_CHECK_ENABLE=ON \
  -DTNN_PROFILER_ENABLE=ON \
  -DTNN_BUILD_SHARED=ON
cmake --build build64 -j8
```
Expected outputs: `build64/libTNN.so`, `build64/test/TNNTest`, `build64/model_check` (`tools/model_check/CMakeLists.txt:25`). Build a second tree with `-DTNN_PROFILER_ENABLE=OFF` for end-to-end timing. Add `-DTNN_BENCHMARK_MODE=ON` only to run proto-only benchmark models with random weights. Add `-DTNN_UNIT_TEST_ENABLE=ON` for the gtest layer tests (`test/CMakeLists.txt:53-55`). Run on device as `LD_LIBRARY_PATH=. ./TNNTest -dt OPENCL -mp x.tnnproto -wc 5 -ic 16 [-pr HIGH] [-et]` (`benchmark_models.sh:162`).

**Option reference** — VERIFIED: `CMakeLists.txt:23-57` (all `TNN_*` options), `:74-77` (profiler), `:143-146` (model check enables `FORWARD_CALLBACK_ENABLE` and unhides symbols), `:349-366` (OpenCL needs Python; `SHARING_MEM_WITH_OPENGL`; `TNN_OPENCL_PREFER_GPU_TYPE`).

**Pitfalls**
- VERIFIED + INFERRED: `cmake_minimum_required(VERSION 3.1)` (`CMakeLists.txt:1`), gflags `2.8.12` (`third_party/gflags/CMakeLists.txt:73`), googletest `2.8.8` (`test/unit_test/third_party/googletest/CMakeLists.txt:4`). The host has CMake 4.1.2, which refuses minimums below 3.5, hence `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`.
- VERIFIED: `include(FindPythonInterp REQUIRED)` (`CMakeLists.txt:350`). On the host's CMake that module "is available only if policy CMP0148 is not set to NEW" (`cmake --help-module FindPythonInterp`), so do not raise the policy version to 3.27 or later.
- VERIFIED: the OpenCL kernel table is generated by Python at configure time into the source tree (`source/tnn/device/opencl/CMakeLists.txt:1`, `cl/opencl_codegen.py:16`, ignored via `.gitignore:495`). Consequences: the build writes into the repo; a changed or new `.cl` needs a CMake re-configure; the script's exit status is not checked.
- VERIFIED: `scripts/build_android.sh` is a poor fit: it builds armeabi-v7a first and aborts if that fails (`:75-113`), uses `ANDROID_NATIVE_API_LEVEL=android-14` (`:21`) while NDK r27 supports 21-35 (`<ndk>/meta/platforms.json`), calls an undefined `usage` (`:36`), does not enable the profiler or model_check, and writes `scripts/version/version.h` with a GNU-style `rm <file> -f` (`scripts/version/version.sh:56`). The benchmark and model_check scripts also call `adb` directly.
- VERIFIED: with NDK major > 20 the library links `-fopenmp -static-openmp` (`platforms/android/CMakeLists.txt:13-15`); executables are linked `-pie -fPIE -s` (`:4`); C++11 (`CMakeLists.txt:223`).
- INFERRED, not checked: NDK r27 does not align to 16 KB pages by default; if this Android 17 device uses 16 KB pages, `-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON` (or the linker flag) would be needed.
- INFERRED, not checked: the checked-in benchmark APK targets SDK 26 and declares no `uses-native-library`; installing and loading `libOpenCL.so` from it on Android 17 may fail. The shell route (`TNNTest` under `/data/local/tmp`) avoids this.

**Prebuilt binaries**
- VERIFIED in tree: only `benchmark/benchmark_android/benchmark-release.apk`.
- Web, not verified in source: the GitHub release `v0.3.0` (published 2021-04-26) has `tnn-v0.3.0-android.zip`. Nothing newer; it does not correspond to this HEAD.

---

## 10. Operator coverage on GPU (brief) — VERIFIED from `REGISTER_OPENCL_ACC` in `source/tnn/device/opencl/acc/`

| Op | OpenCL acc | Notes |
|---|---|---|
| Conv2d | yes (`convolution/opencl_conv_layer_acc.cc:79`) | dilation via the common kernel; grouped non-depthwise = dense with zero-padded weights |
| Depthwise conv | yes | `DepthwiseConv2D`, `DepthwiseConv2DS1` |
| ConvTranspose2d | yes (`LAYER_DECONVOLUTION`) | common, 4x4-s2 special case, depthwise |
| BatchNorm | yes (`LAYER_BATCH_NORM`, `LAYER_SCALE`) | normally fused into conv by the converter |
| ReLU / ReLU6 | yes | also fused into conv |
| HardSwish / HardSigmoid | yes | not fused |
| SiLU | yes (`LAYER_SWISH`) | fused into conv as Sigmoid*Mul |
| Sigmoid | yes | |
| Add / Mul broadcast | yes (`acc/opencl_binary_layer_acc.cc`) | |
| Concat | yes | |
| MaxPool / AvgPool / global | yes (`LAYER_POOLING`) | |
| InnerProduct | yes | axis 1 with 1x1 spatial output only (`acc/opencl_inner_product_layer_acc.cc:127-128`) |
| Upsample | yes | nearest, bilinear, cubic, align_corners variants (`acc/opencl_upsample_layer_acc.cc:62-83`) |
| PixelShuffle | yes | |
| Softmax | yes | axis 1, 2 or 3 only (`acc/opencl_softmax_layer_acc.cc:42-50`) |
| Flatten / Reshape | yes | implemented as image -> buffer -> image (`acc/opencl_reshape_layer_acc.cc:53-92`) |

**Unsupported ops** — VERIFIED: a layer type unknown to TNN fails when the model is parsed (`model_interpreter.cc:328-332`). A known type without an OpenCL acc gets `OpenCLCpuAdapterAcc` (`opencl_device.cc:213-219`), which runs the ARM (then x86) CPU implementation with a blob download and upload around it per call (`acc/opencl_cpu_adapter_acc.cc:50-63,165-182`). If no CPU acc exists either, Init fails with "cpu adapter acc is null" (`:68-70`). So: per-layer CPU fallback, silent, with a GPU<->CPU round trip.

---

## 11. Project health and license

- VERIFIED: the clone is shallow with one visible commit: `f0cb081`, 2025-03-25, a dependabot bump of a GitHub Actions dependency (`git log`). Version in the build is `0.3.0.0` (`CMakeLists.txt:17-21`). `RELEASE.md` is empty.
- VERIFIED: license is BSD 3-Clause (`LICENSE`, UTF-16 encoded, line 5). Listed third-party components: PyTorch lexer, GoogleTest and gflags (BSD 3-Clause), OpenCL-Headers and stb_image (MIT) (`LICENSE:22,37-43,59-65` after decoding). Source headers carry the same BSD 3-Clause notice (e.g. `source/tnn/device/opencl/opencl_runtime.cc:1-13`).
- Web, not verified in source (GitHub API, 2026-12-08): the most recent default-branch commits are 2025-03-25 (the dependabot bump), then 2023-09-27, 2023-06-13, 2023-04-18, 2023-03-27. So in the last two years there is exactly one commit on the default branch and it is CI-only; the last functional change is from September 2023. Latest release is `v0.3.0`, published 2021-04-26. Repository is not archived; `pushed_at` 2025-05-09; 320 open issues; about 4.7k stars.
- VERIFIED: the string "Xclipse" does not occur anywhere in the tree (case-insensitive grep); "Exynos" occurs only in CPU detection (`source/tnn/utils/cpu_info.cc`, `cpu_info.h`, `cpu_utils.cc`), not in the OpenCL backend. The Adreno sub-group table stops at Adreno 640 (`opencl_runtime.cc:51-54`).
- INFERRED: the project is effectively unmaintained.

---

## Not verified

- The `CL_DEVICE_NAME` / `CL_DEVICE_VERSION` strings of the Xclipse 950, so whether it is classified `AMD_GPU` or `OTHER`, and whether its sampler returns zeros for out-of-range reads.
- Whether the device's `libOpenCL.so` exports every symbol the wrapper requires (notably the three EGL-image functions, `clCreateImage2D/3D`).
- Whether all kernels compile under `-Werror` with the Xclipse OpenCL compiler.
- Whether the device supports `cl_khr_gl_sharing` / `cl_khr_egl_image` (needed for the GL texture example path).
- Any build: the Android recipe, the CMake 4 workaround, and the claim that the converter does not build on this host are all untested.
- Availability of the Docker image `ccr.ccs.tencentyun.com/qcloud/tnn-convert` and of convertmodel.com.
- The highest ONNX opset that actually converts correctly (the tree states none).
- Device page size (16 KB) and whether the 2021-era benchmark APK installs on Android 17.
- No performance numbers of any kind were measured.
