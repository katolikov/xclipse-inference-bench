# MNN 3.6.2 source audit (incumbent / baseline)

Tree: `frameworks/MNN`, commit `7e3c6fb5` ("Bump version to 3.6.2", 2026-10-29), shallow clone.
Target device: Samsung Exynos 2500 / Xclipse 950 (Vulkan 1.3.304, vendorID 0x144d, OpenCL 3.0, GLES 3.2, Android 17, arm64).

Method: read-only source reading. Nothing was built or run. No web lookups were made.

Tags: **VERIFIED** = I read the code at the cited location. **INFERRED** = conclusion drawn from verified code plus the device facts, or taken from in-tree docs without reading the implementing code.

Path abbreviations (all relative to the repo root):

- `VKI/` = `source/backend/vulkan/image/`
- `VKB/` = `source/backend/vulkan/buffer/`
- `VKC/` = `source/backend/vulkan/component/`
- `VKR/` = `source/backend/vulkan/runtime/`
- `CL/` = `source/backend/opencl/`

## Headline findings for this device

1. **No Xclipse / Samsung / AMD-mobile path exists in either GPU backend.** Vulkan classifies by device-name substring only ("Mali", "Adreno", else `OTHER`); vendorID is never read. "Samsung Xclipse 950" lands in `OTHER`. (VERIFIED, `VKR/VulkanRuntime.cpp:103-107`)
2. **Vulkan has two separate code trees chosen at compile time** (`MNN_VULKAN_IMAGE`, default ON = image). They differ materially on this device:
   - image variant: has Winograd 3x3, three 1x1 kernels, auto-tuned local size, but **FP16 shader arithmetic is gated to Adreno/Mali**, so Xclipse computes in FP32 on RGBA16F images.
   - buffer variant: FP16 storage and arithmetic are not vendor-gated, but float convolution is a single generic sliding-window kernel with a fixed local size of 64; no Winograd, no specialized 1x1, no tuning for conv.
3. **Cooperative matrix is double-locked out**: requires the extension (absent on device) and `gpuType == ADRENO`. (VERIFIED, `VKB/execution/VulkanConvolution.cpp:582-584`)
4. **No public API binds user-owned GPU memory to a Vulkan tensor.** The reverse (read MNN's own `VkBuffer` handle) exists in the buffer variant only. OpenCL AHardwareBuffer import is gated to Mali and Adreno and would be refused on Xclipse.
5. **True per-op GPU time exists** on both backends behind one CMake option (`MNN_GPU_TIME_PROFILE`): Vulkan timestamp queries, OpenCL event profiling. The callback-based tools (`MNNV2Basic`, `timeProfile`) measure CPU wall-clock and the docs say their per-op numbers are not accurate for GPU.

---

## 1. PyTorch -> runnable model

| Claim | Evidence | Tag |
|---|---|---|
| Converter binary is `MNNConvert`, source in `tools/converter/`, built with `-DMNN_BUILD_CONVERTER=ON` (default OFF). | `CMakeLists.txt:55`; `tools/converter/source/MNNConverter.cpp` | VERIFIED |
| Supported `-f` values: `TF, CAFFE, ONNX, TFLITE, MNN, TORCH, JSON`. `TORCH` is listed only when compiled with `MNN_BUILD_TORCH`. | `tools/converter/source/common/cli.cpp:152-157, 264-288` | VERIFIED |
| **Path A (ONNX intermediate):** `torch.onnx.export` -> `MNNConvert -f ONNX --modelFile X.onnx --MNNModel X.mnn --bizCode biz`. | `docs/tools/convert.md:113-115` | VERIFIED (doc) |
| **Path B (TorchScript, no ONNX):** `MNNConvert -f TORCH --modelFile X.pt ...`; needs a `torch.jit.trace` / `torch.jit.script` file, not a weights file. | `docs/tools/convert.md:117-131` | VERIFIED (doc) |
| Path B needs `-DMNN_BUILD_TORCH=ON` (default OFF) and libtorch: on Linux/GCC the CMake downloads libtorch 1.9.0 CPU with `wget`; elsewhere it locates the installed `torch` Python package and fails if absent. | `tools/converter/CMakeLists.txt:3, 34-36`; `tools/converter/source/torch/CMakeLists.txt:5-34` | VERIFIED |
| A pip package (`pip install MNN`) ships a prebuilt `mnnconvert`. | `docs/tools/convert.md:5, 332` | INFERRED (doc only, package not inspected) |
| `--testdir`, `--testconfig`, `--thredhold` convert then check the MNN result against reference data. | `tools/converter/source/common/cli.cpp:205-208` | VERIFIED |
| Reference scripts: `tools/script/testMNNFromOnnx.py` (compares with onnxruntime, has a `DEBUG` bisect mode), `testMNNFromTorch.py`. | `docs/tools/convert.md:150-153, 208-209, 276-278`; files present in `tools/script/` | VERIFIED (doc + file presence) |

Converter-side graph changes that matter for CNNs (all VERIFIED):

- BatchNorm is folded: `TransformBatchNormal`, `MergeBNToConvolution`, `MergeScaleToConvolution` (`tools/converter/source/optimizer/PostConverter.cpp:337-348`).
- ReLU and ReLU6 are fused into the preceding convolution (`PostConverter.cpp:351-354`); ReLU into BinaryOp (`:357`). No other activation is fused into conv.
- Grouped convolution: if `outputCount == group == inputCount` it becomes `ConvolutionDepthwise`; otherwise it is **split into Slice + N Convolutions + Concat** unless `--groupConvNative` is passed (`tools/converter/source/optimizer/postconvert/TransformGroupConvolution.cpp:140-203`; flag at `cli.cpp:233`).
- HardSwish maps to `UnaryOp HARDSWISH` (`tools/converter/source/onnx/UnaryOnnx.cpp:84`). `x * sigmoid(x)` is pattern-fused to `UnaryOp SILU` (`tools/converter/source/optimizer/merge/FuseTemplateOp.cpp:274-304`). HardSigmoid is **decomposed** into Mul, Add, ReLU6(0,1) (`tools/converter/source/optimizer/onnxextra/OnnxHardSigmoid.cpp:38-39`).
- Unsupported ops abort conversion with "These Op Not Support" unless `--allowCustomOp` (`tools/converter/source/common/writeFb.cpp:377-383`).

Known friction (INFERRED from the above and from docs):

- Using `--groupConvNative` keeps a native grouped conv, which every GPU creator rejects (section 10), so it runs on CPU.
- Dynamic-shape models may need the test script edited to supply concrete inputs (`docs/tools/convert.md:157-158`).
- Output layers that are Identity are removed by graph optimization (`docs/tools/convert.md:159, 170`).

## 2. GPU backends on Android and device classification

Backends present: Vulkan (`MNN_VULKAN`), OpenCL (`MNN_OPENCL`), OpenGL ES (`MNN_OPENGL`) (`CMakeLists.txt:269-271`). All three should load on this device (INFERRED from device facts).

### 2.1 Vulkan

- Two variants selected at **compile time**: `option(MNN_VULKAN_IMAGE "Use Image as basic type" ON)`; ON globs `image/*`, OFF globs `buffer/*`. Default is **image**. (VERIFIED, `source/backend/vulkan/CMakeLists.txt:1-6`). The header comment confirms no runtime switch: `include/MNN/MNNForwardType.h:76-77`.
- Driver loaded by `dlopen("libvulkan.so")` unless `MNN_USE_SYSTEM_LIB=ON` (VERIFIED, `VKR/vulkan_wrapper.cpp:38-48`; `source/backend/vulkan/CMakeLists.txt:17-22`).
- Physical device: always the first enumerated one (VERIFIED, `VKC/VulkanDevice.cpp:75`).
- Classification code, quoted (VERIFIED, `VKR/VulkanRuntime.cpp:95-107`):

```cpp
mFlops = 4.0f;//Default set as 4G, it will be larger than single-core cpu
std::string deviceName = dev.proty().deviceName;
if (gFlopsMap.find(deviceName)!=gFlopsMap.end()) {
    mFlops = gFlopsMap[deviceName];
}
if (deviceName.find("Mali") != std::string::npos) {
    mGpuType = MALI;
} else if (deviceName.find("Adreno") != std::string::npos) {
    mGpuType = ADRENO;
}
```

  with `enum GPUType { ADRENO = 0, MALI = 1, OTHER = 2 };` and `GPUType mGpuType = OTHER;` (`VKR/VulkanRuntime.hpp:59, 89`). The flops table lists only Mali and Adreno models (`VKR/VulkanRuntime.cpp:76-94`). `vendorID` is not referenced anywhere in the backend.
- Result for "Samsung Xclipse 950": **`OTHER`, generic defaults** (INFERRED from verified code + device name).
- What `OTHER` changes:
  - image variant: FP16 shader variants disabled. `bool useFP16 = (gpuType() == ADRENO || gpuType() == MALI) && permitFp16();` (VERIFIED, `VKI/execution/VulkanConvolution1x1.cpp:42`, `VKI/execution/VulkanConvolution.cpp:122`, `VKI/execution/VulkanMatrixMultier4x4.cpp:50-55`).
  - buffer variant: cooperative-matrix conv and attention paths disabled (VERIFIED, `VKB/execution/VulkanConvolution.cpp:582-584`, `VKB/execution/VulkanAttention.cpp:346`). Auto-tune is disabled only when the name contains "Apple" (`VKB/backend/VulkanBackend.cpp:120-123`).
- Feature probing that is not vendor-gated: FP16 (`shaderFloat16` + `storageBuffer16BitAccess`, core 1.2 path then KHR path), cooperative matrix, int8 (`shaderInt8` + `storageBuffer8BitAccess`), subgroup properties (VERIFIED, `VKC/VulkanDevice.cpp:40-56, 664-724, 726-815, 817-872`).

### 2.2 OpenCL

- Driver loaded by `dlopen`; the Android search list includes `libOpenCL.so` (VERIFIED, `CL/core/runtime/OpenCLWrapper.cpp:31-56`).
- Classification code, abridged quote (VERIFIED, `CL/core/runtime/OpenCLRuntime.cpp:129-182`):

```cpp
if (deviceName.find("QUALCOMM Adreno") != std::string::npos ||
    deviceName.find("Qualcomm") != std::string::npos) {
    mGpuType = ADRENO; ...
} else if (deviceName.find("Mali") != std::string::npos) {
    mGpuType = MALI; ...
} else if (deviceVendor.find("Advanced Micro Devices") != std::string::npos) {
    // Radeon series GPU is main product of Advanced Micro Devices (AMD)
    mGpuType = RADEON;
    isSetWorkGroupAttribute = true;
    mDeviceInfo = deviceVendor;
} else if (deviceVendor.find("Intel") != std::string::npos) {
    mGpuType = INTEL; ...
} else {
    mGpuType = OTHER;
    mDeviceInfo = deviceName;
}
```

- Result for Xclipse: depends on the `CL_DEVICE_VENDOR` string, which was not measured. If it contains "Advanced Micro Devices" the type is `RADEON`; otherwise `OTHER`. **Not verified.** Neither bucket has a mobile-tuned path: `RADEON` only sets a work-group attribute build flag and changes a ReLU kernel choice (`CL/core/runtime/OpenCLRuntime.cpp:164, 950-954`; `CL/execution/image/ReluExecution.cpp:82`, `CL/execution/buffer/ReluBufExecution.cpp:232`).
- Consequences of not being Mali or Adreno (all VERIFIED):
  - Memory mode `AUTO` resolves to **IMAGE** (only Mali and Intel default to BUFFER): `CL/core/OpenCLBackend.cpp:1741-1747`. User can force with `MNN_GPU_MEMORY_BUFFER` / `MNN_GPU_MEMORY_IMAGE`.
  - Queue is flushed every 2 kernels (Adreno: every 10): `CL/core/OpenCLRunningUtils.cpp:762-771, 795-804`.
  - Recordable queues need `cl_qcom_recordable_queues`: `CL/core/runtime/OpenCLRuntime.cpp:290-311`.
  - Image-mode 1x1 `conv_2d_1x1_mali` kernel and weights-in-buffer are Mali-only: `CL/execution/image/ConvExecution.cpp:155-192`.
  - Local-size heuristics are skipped for unknown devices: `CL/core/OpenCLTuneHeuristic.hpp:47`.
  - AHardwareBuffer import is refused (section 5).

### 2.3 OpenGL ES

Present but small: 16 registered op types, no `Raster` creator (VERIFIED by listing `GLCreatorRegister<...>` in `source/backend/opengl/`). INFERRED: legacy path, most geometry-lowered graphs would fall back to CPU. Not examined further.

## 3. Optimization inventory for CNN workloads

Columns: VK-image = default Vulkan build; VK-buffer = `-DMNN_VULKAN_IMAGE=OFF`; OpenCL = both memory modes unless noted. "On Xclipse" notes apply the `OTHER` classification.

| Item | VK-image | VK-buffer | OpenCL |
|---|---|---|---|
| FP16 storage | PRESENT. `R32G32B32A32_SFLOAT` is replaced by `R16G16B16A16_SFLOAT` when precision != High (`VKC/VulkanImage.cpp:29-32`, `VKR/VulkanRuntime.cpp:108`). | PRESENT. `mUseFP16 = precision != High && getFP16Support()`; tensors sized with `sizeof(uint16_t)` (`VKB/backend/VulkanBackend.cpp:109, 218-223`). | PRESENT when `cl_khr_fp16` + `CL_DEVICE_HALF_FP_CONFIG` (`CL/core/runtime/OpenCLRuntime.cpp:275-281`). |
| FP16 arithmetic | **PARTIAL: Adreno/Mali only.** FP16 shader variants use `GL_AMD_gpu_shader_half_float` (`VKI/execution/glsl/convolution1x1.comp:3-8`) but are selected only for Adreno/Mali (see 2.1). On Xclipse: FP32 arithmetic. Only conv1x1, depthwise and gemm have FP16 variants at all (`VKI/execution/glsl/macro.json`). | PRESENT, not vendor-gated. `_FP16` shader variants use `GL_EXT_shader_explicit_arithmetic_types_float16` + `GL_EXT_shader_16bit_storage`, `FLOAT = float16_t` (`VKB/compiler/makeshader.py:30-39`). | PRESENT. Precision_Low = FP16 memory + FP16 compute; Precision_Normal = FP16 memory + FP32 compute; Precision_High = FP32 (`CL/core/runtime/OpenCLRuntime.cpp:795-826`). |
| Cooperative matrix | ABSENT (no reference in `VKI/`). | PRESENT in code, **unreachable on Xclipse**: needs the extension and `gpuType == ADRENO`, 1x1 conv only (`VKB/execution/VulkanConvolution.cpp:569-611`; probe at `VKC/VulkanDevice.cpp:726-815`). | n/a |
| int8 / quantized execution on GPU | ABSENT. Quantized weights are expanded to float at load (`VKI/execution/VulkanConvolution.cpp:259-270`); IDST int8 returns nullptr (`:261-265`). | PARTIAL. int8/int4 **weights** with float activations: `VulkanConvolutionSlideWindowsInt8`, `VulkanConv1x1General` (`VKB/execution/VulkanConvolution.cpp:302-470, 585-617`). W8A8 path is coop-matrix + Adreno only (`:590-606`). | PARTIAL. Ops with int8 input tensors are rejected to CPU (`CL/core/OpenCLBackend.cpp:681-691`). Weight-quantized conv via `ConvBufLowMemoryExecution` / `ConvLowMemoryExecution` needs `MNN_LOW_MEMORY` and `Memory_Low` (`CL/execution/image/ConvExecution.cpp:595-613`). |
| Integer dot product | ABSENT. No reference to `integer_dot_product` in the backend; `STATUS_SUPPORT_DOT_PRODUCT` returns 0 (`VKR/VulkanRuntime.cpp:190-193`). | ABSENT (same). | ABSENT in use. `cl_arm_integer_dot_product_int8` is detected (`CL/core/runtime/OpenCLRuntime.cpp:283-288`) but no execution calls `isSupportedDotInt8`; status returns 0 (`CL/core/OpenCLBackend.cpp:138-141`). |
| Winograd 3x3 | PRESENT. stride 1, dilation 1, 3x3, output >= 4x4, batch 1 (`VKI/execution/VulkanConvolutionWinograd.cpp:27-39`; `VKI/execution/VulkanConvolutionImpl.cpp:215-219`). | ABSENT. `create()` always returns the sliding-window class (`VKB/execution/VulkanConvolutionImpl.cpp:213-218`). | PRESENT. Image: 3x3 and 5x5 (`CL/execution/image/ConvWinograd.cpp:26-38`). Buffer: 3x3 with channel thresholds (ic,oc >= 64, or >= 32 with width condition) (`CL/execution/buffer/ConvBufWinograd.cpp:48-67`). |
| Specialized 1x1 | PRESENT. Three candidates `convolution1x1`, `_w4`, `_c8w4`, fastest chosen by timing (`VKI/execution/VulkanConvolution1x1.cpp:46-48, 126-142`). Stride-1 only (`VulkanConvolutionImpl.cpp:224-228`). | ABSENT for float weights on non-Adreno (falls to sliding window, `VulkanConvolution.cpp:610-619`). `VulkanConv1x1General` exists for quantized weights only (`:585-608`). | PRESENT. Image: `conv_2d_1x1`, `conv_2d_1x1_c8h1w4` (`CL/execution/image/ConvExecution.cpp:392`). Buffer: `conv_2d_1x1_c4h1w4/w2/w1`, `c8h1w4/w2`, plus a GEMM/Strassen route (`CL/execution/buffer/ConvBufExecution.cpp:497-530, 621-638`). |
| Specialized depthwise / stride | PRESENT. `convolutionDepthwise_s1d1_w2` for stride 1 dilation 1, else generic (`VKI/execution/VulkanConvolution.cpp:125-130`). | PARTIAL. One depthwise shader, local size 16x16 (`VKB/execution/VulkanConvolution.cpp:164-172`). | PRESENT. Image: `depthwise_conv2d_s1` (`CL/execution/image/DepthwiseConvExecution.cpp:107-111`). Buffer: `_s1_c4h1w4`, `_s1_c8h1w4`, `_s1_c8h1w2`, `_k3s1p1_*` (`CL/execution/buffer/DepthwiseConvBufExecution.cpp:133-151, 236`). |
| Conv + activation fusion | PRESENT for ReLU / ReLU6 only, via shader macro (`VKI/execution/VulkanConvolution.cpp:15-22`) and converter passes (section 1). | PRESENT, same (`VKB/execution/VulkanConvolution.cpp:18-25`). | PRESENT for ReLU / ReLU6 (INFERRED from converter passes; the conv op carries the flags). |
| im2col + GEMM vs direct | im2col + 4x4-block GEMM (`gemm16x16`) + col2im is the general path; 1x1 and Winograd are direct/special (`VKI/execution/VulkanConvolutionImpl.cpp:29-86, 207-231`). | Direct sliding window only (`VKB/execution/VulkanConvolutionImpl.cpp:18-211`). | Direct kernels by default; GEMM route for some buffer-mode 1x1 (`ConvBufExecution.cpp:497-586`). |
| Compile-time shader variants | PRESENT. One precompiled SPIR-V per macro in `glsl/macro.json`, embedded as arrays by `makeshader.py` (`VKI/compiler/makeshader.py:409-415`). | PRESENT, plus specialization constants beyond local size via `getPipeline(key, types, localSize, specConstants)` (`VKC/VulkanPipeline.cpp:64-87`; `VKB/backend/VulkanBackend.hpp:74-77`). | PRESENT. Kernels compiled at runtime from embedded source with `-D` build options (`CL/core/runtime/OpenCLRuntime.cpp:792-960`). |
| Specialization constants for local size | PRESENT. `layout (local_size_x_id = 0, ...)` (`VKI/execution/glsl/convolution1x1.comp:26`); pipeline rebuilt per candidate (`VKC/VulkanPipeline.cpp:164-194`). | PARTIAL. Conv shader hardcodes `local_size_x = 64` (`VKB/execution/glsl/convolution.comp:29`). | n/a (local size is a runtime argument). |
| Local-size auto-tuning | PRESENT. GPU-timestamp-timed sweep over powers of two; used by conv1x1, depthwise, gemm (`VKI/backend/VulkanBackend.cpp:545-653`; call sites `VKI/execution/VulkanConvolution1x1.cpp:134`, `VulkanConvolution.cpp:234`, `VulkanMatrixMultier4x4.cpp:104`). | PARTIAL. An exhaustive tuner exists (`VKB/backend/VulkanBackend.cpp:597-635`) but its only callers are `VulkanFuse` and the render ops (`VKB/execution/VulkanFuse.cpp:184`); conv does not use it. | PRESENT. Per-kernel timing via profiling events (`CL/core/OpenCLRunningUtils.cpp:134-382`). |
| Tuning modes exposed | `MNN_GPU_TUNING_NONE` (1), `HEAVY` (2), `WIDE` (4, default); optionally OR `MNN_GPU_RECORD_BATCH` (0x200). Any other value is replaced by WIDE (`VKR/VulkanRuntime.cpp:116-124`; `include/MNN/MNNForwardType.h:67-85`). Passed through `ScheduleConfig::mode`, which is a union with `numThread` (`include/MNN/Interpreter.hpp:29-32`). | Same flags accepted; tuning flags have no effect on conv. | NONE, FAST, NORMAL, HEAVY, WIDE (default WIDE, `CL/core/OpenCLBackend.hpp:220`; parsed at `CL/core/OpenCLBackend.cpp:1752-1779`). |
| Cache file API | `Interpreter::setCacheFile(const char*, size_t keySize = 128)`, `updateCacheFile(Session*, int flag = 0)` (`include/MNN/Interpreter.hpp:189, 205`); Module API `RuntimeManager::setCache(std::string)`, `updateCache()` (`include/MNN/expr/Executor.hpp:121, 140`). | same | same |
| What the cache stores | **Tuned local sizes only** (`shaderName, gws, optimalLws, optimalCost`): `source/backend/vulkan/schema/VKCache.fbs`; `VKR/VulkanRuntime.cpp:213-275`. | Same runtime code, but the buffer tuner never writes `mTuneMap`, so the cache stays empty for CNNs (INFERRED from `VKB/backend/VulkanBackend.cpp:597-635`). | Program **binaries** (`CL_PROGRAM_BINARIES`) + tuned local sizes + GEMM params, keyed by device name and kernel-source MD5 (`CL/core/runtime/OpenCLRuntime.cpp:1183-1269, 1271-1345`; `CL/schema/CLCache.fbs`). |
| Pipeline / program binary cache | **ABSENT on disk.** `VkPipelineCache` is created empty (`initialDataSize = 0`, `VKC/VulkanDevice.cpp:513-523`); `vkGetPipelineCacheData` is loaded as a symbol but never called (`VKR/vulkan_wrapper.cpp:151` is the only reference). Note: `skills/vulkan-optimize/SKILL.md:34` claims a persisted `VkPipelineCache`; the source does not support that. | ABSENT (same). | PRESENT (row above). |
| Memory planning / buffer reuse | PRESENT. Dynamic tensors are images drawn from a pooled allocator per memory type (`EagerBufferAllocator`), returned on release (`VKC/VulkanMemoryPool.cpp:55-70, 88-113`; `VKI/backend/VulkanBackend.cpp:178-201`). | PRESENT. Tensors are sub-ranges (offset) of pooled `VkBuffer`s (`VKB/backend/VulkanBackend.cpp:225-252`; `VKR/VulkanRuntime.cpp:109-110`). | PRESENT. `ImagePool` / `BufferPool` (`CL/core/OpenCLBackend.cpp:62-63, 351-356`). |
| Tensor layout and storage | NC4HW4 packed into 2D RGBA images: width = `UP_DIV(C,4) * W`, height = `N * H` (`VKI/backend/VulkanBackend.cpp:108-110`). Limited by `maxImageDimension2D`; oversize tensors push the op to CPU (`:103-119, 224-246`). | NC4HW4 in storage buffers, element count padded to a multiple of 4 (`VKB/backend/VulkanBackend.cpp:218-223`). | IMAGE mode: image2d with the same NC4HW4 packing (`CL/core/OpenCLBackend.cpp:712-757`). BUFFER mode: NC4HW4 `cl::Buffer`. |
| Command batching (submits per inference) | Default ("direct"): one command buffer per op, recorded at resize; `onExecute` only queues the handle; **one `vkQueueSubmit` with all command buffers + one blocking fence wait** in `onExecuteEnd` (`VKI/execution/VulkanBasicExecution.cpp:21-25`; `VKI/backend/VulkanBackend.cpp:272-310`). With `MNN_GPU_RECORD_BATCH`: one shared command buffer (`:65, 73-75, 265-270`). Input upload and output readback each add their own submit + wait (section 7). | Same structure; RECORD_BATCH groups ops into segments of 10 (`VKB/backend/VulkanBackend.hpp:171`; `VKB/backend/VulkanBackend.cpp:148-157, 315-321`). | No submit at end of run. `enqueueNDRangeKernel` per kernel, `flush()` every 2 kernels on non-Adreno (`CL/core/OpenCLRunningUtils.cpp:762-771`). Execution is asynchronous until a blocking read or `finish()` (`CL/core/OpenCLBackend.cpp:815-825, 943-948`). |
| Subgroups | PARTIAL. Subgroup size only bounds the tuning sweep (`VKI/backend/VulkanBackend.cpp:590, 613-620`). | PARTIAL. Subgroup arithmetic is probed and used in coop/attention shaders; for conv it sits behind the Adreno gate (`VKB/execution/VulkanConvolution.cpp:570-584`). | Intel-only subgroup kernels (`CL/CMakeLists.txt:30-32`). |
| Push descriptors | ABSENT (no `vkCmdPushDescriptorSet` use; classic descriptor sets, 64 per pool, `VKC/VulkanPipeline.cpp:196`). | ABSENT. | n/a |
| Push constants | ABSENT in `VKI/`. | PRESENT in coop / quantized-1x1 / attention paths only (e.g. `VKB/execution/VulkanConv1x1General.cpp:131`). | n/a |
| Other Vulkan extensions on the device (external memory AHB / host / dma-buf, descriptor buffer, buffer device address, memory budget, calibrated timestamps) | ABSENT: none are referenced. Device extensions enabled are only portability subset, float16_int8, 16bit_storage, 8bit_storage, cooperative_matrix (`VKC/VulkanDevice.cpp:125-194`). | ABSENT (shared file). | `cl_arm_import_memory` used for AHB on Mali only (section 5). |
| Dynamic shape / resize cost | Every resize re-records each op's command buffer and re-runs tuning for any new (shader, global size) pair not in the tune map; each tuning candidate destroys and recreates the pipeline and does a submit + wait (`VKI/execution/VulkanBasicExecution.cpp:57-92`; `VKI/backend/VulkanBackend.cpp:561-653`; `VKC/VulkanPipeline.cpp:164-194`). INFERRED: first run of a new shape is expensive without a cache file. | Re-records command buffers; no conv tuning cost. | Kernels rebuilt / re-tuned for new global sizes unless cached (INFERRED from `CL/core/OpenCLRunningUtils.cpp:830-890`). |

Hazard found while reading (VERIFIED code, INFERRED effect): with `MNN_GPU_TUNING_NONE` on the image variant, `autoTunePipeline` returns early without writing `*minCostPtr` (the guarding `MNN_ASSERT` compiles to nothing outside DEBUG, `include/MNN/MNNDefine.h:42-52`), yet `VulkanConvolution1x1::onEncode` compares that value to pick among three kernels (`VKI/backend/VulkanBackend.cpp:564-569`; `VKI/execution/VulkanConvolution1x1.cpp:130-141`). The 1x1 kernel choice then depends on an uninitialized float.

## 4. Adding a custom GPU op

There is no out-of-tree GPU op mechanism. MNN must be patched and rebuilt.

- The plugin system (`MNN_WITH_PLUGIN`, `REGISTER_PLUGIN_COMPUTE_KERNEL`) offers a CPU kernel class only; `OpType_Plugin` has creators for CPU, CUDA and QNN, not Vulkan or OpenCL (VERIFIED, `include/MNN/plugin/PluginKernel.hpp:29-72`; `source/backend/cpu/CPUPlugin.cpp:98`; grep of `OpType_Plugin`).
- `--customOpLibs` is consumed only by the TorchScript front end (VERIFIED, `tools/converter/source/common/cli.cpp:648`).
- Creator registries are in-process static maps with no exported plugin loader (VERIFIED, `VKI/backend/VulkanBackend.cpp:35-43, 493-497`; `CL/core/OpenCLBackend.cpp:318-323`).

Steps (VERIFIED against `docs/contribute/op.md`, cross-checked with the code paths named):

1. **Schema**: add the op to `enum OpType` and, if it has parameters, to `union OpParameter` plus a table in `schema/default/MNN.fbs`; regenerate headers (`docs/contribute/op.md:29-65`).
2. **Converter**: add `tools/converter/source/onnx/MyOpOnnx.cpp` with `DECLARE_OP_CONVERTER` / `REGISTER_CONVERTER` (`docs/contribute/op.md:160-182`), or compose from existing ops under `tools/converter/source/optimizer/onnxextra/` (`:16`). Rebuild `MNNConvert`.
3. **Shape inference**: `source/shape/ShapeMyOp.cpp` with `REGISTER_SHAPE`, then run `python3 tools/script/register.py` and re-run cmake (`docs/contribute/op.md:184-215`). Skippable if output shape equals input 0.
4. **CPU kernel**: `source/backend/cpu/CPUMyOp.{hpp,cpp}` with `REGISTER_CPU_OP_CREATOR` (`docs/contribute/op.md:220-252`). INFERRED: needed in practice, because fallback and `backendTest` use the CPU backend as reference.
5. **Vulkan kernel** (do it in the variant you build; the trees are independent):
   - Run `source/backend/vulkan/image/compiler/VulkanCodeGen.py` for a template, implement constructor (pipeline, descriptor types) and `onEncode` (descriptor writes, barriers, bind, dispatch), register with `VulkanBackend::addCreator(OpType_MyOp, new Creator)` in a static initializer (`docs/contribute/op.md:326-356`).
   - Add `myOp.comp` under `.../execution/glsl/`, list macros in `glsl/macro.json`, run `.../compiler/makeshader.py`, which rewrites `AllShader.cpp`, `AllShader.h` and `VulkanShaderMap.cpp` (`docs/contribute/op.md:358-362`). The script shells out to `glslangValidator` and `xxd` (`VKI/compiler/makeshader.py:50, 409-415`).
6. **OpenCL kernel**: add `*.cl` under `CL/execution/cl/`, run `opencl_codegen.py`, add an Execution under `CL/execution/image/` and/or `buffer/`, register with `REGISTER_OPENCL_OP_CREATOR(Creator, OpType_MyOp, IMAGE|BUFFER)` (`docs/contribute/op.md:367-390` for the outline; current macro at `CL/core/OpenCLBackend.hpp:254-263`). With `MNN_SEP_BUILD=OFF` the creator must also be listed in `CL/core/OpenCLOPRegister.cpp` because registration is by explicit function call in that mode (`CL/core/OpenCLBackend.hpp:258-262`; `CL/core/OpenCLBackend.cpp:1809-1812`).
7. Rebuild MNN and the converter.

Alternative that avoids backend work: lower the op to existing ops in a geometry computer under `source/geometry/`; the docs state no per-backend kernel is then needed (`docs/contribute/op.md:20`).

Effort rating: **medium to high**.

- Medium for a single-variant elementwise op: the pattern is well established and a code generator plus docs exist.
- High when both Vulkan variants and both OpenCL memory modes are needed (four separate kernels), because the Vulkan trees share no execution code and shader binaries are checked-in generated arrays. The in-tree skill warns that running the full `makeshader.py` with a different glslang version rewrites every array (`skills/vulkan-optimize/SKILL.md:14, 243`); the docs pin glslang 12.2.0 (`docs/contribute/op.md:362`).
- The existing fork must be rebased onto each upstream release.

One undocumented exception, not a supported route: the buffer variant registers `OpType_Extra` and will run an embedded SPIR-V blob from a `spirv` attribute (`VKB/execution/VulkanFuse.cpp:27-35, 209-231`), driven by the standalone `tools/cpp/fuseTest.cpp`. The Module executor returns `NOT_SUPPORT` for `OpType_Extra` (`express/Executor.cpp:469-471`), and no SizeComputer is registered for it.

## 5. Zero-copy / external memory

### Public API surface (VERIFIED signatures)

```cpp
// include/MNN/Tensor.hpp:210, 282, 299-300, 306, 310
uint64_t deviceId() const;
bool getDeviceInfo(void* dst, int forwardType) const;
void* map(MapType mtype, DimensionType dtype);
void unmap(MapType mtype, DimensionType dtype, void* mapPtr);
int wait(MapType mtype, bool finish);
bool setDevicePtr(const void* devicePtr, int memoryType);

// include/MNN/expr/Expr.hpp:119-120
bool Variable::setDevicePtr(const void* devicePtr, int memoryType);
bool Variable::copyToDevicePtr(void* devicePtr, int memoryType);

// include/MNN/MNNSharedContext.h:19-34
struct MNNVulkanContext { VkInstance pInstance; VkPhysicalDevice pPhysicalDevice;
                          VkDevice pDevice; VkQueue pQueue; uint32_t iQueueFamilyIndex; };
struct MNNVulkanTensorContent { VkBuffer buffer; VkDeviceSize size; VkDeviceSize offset;
                                halide_type_t realType; int32_t mask; };

// include/MNN/MNNSharedContext.h:60-69 (needs MNN_USER_SET_DEVICE)
struct MNNDeviceContext { uint32_t deviceId; uint32_t platformId; uint32_t platformSize; void* contextPtr; };
```

`MNN_MEMORY_AHARDWAREBUFFER = 14` is the only shared-memory type constant (`include/MNN/MNNForwardType.h:55`). `Tensor::setDevicePtr` only stores the handle and type in the buffer struct (`source/core/Tensor.cpp:499-504`); what happens next is backend-specific.

### Vulkan

| Capability | Status | Evidence |
|---|---|---|
| Run MNN on the application's own `VkInstance` / `VkDevice` / `VkQueue` | AVAILABLE, both variants. Pass `MNNVulkanContext*` as `BackendConfig::sharedContext`. | VERIFIED, `VKR/VulkanRuntime.cpp:41-52` |
| Get the `VkBuffer`, offset and size backing an MNN tensor | AVAILABLE in the **buffer variant only**: `tensor->getDeviceInfo(&content, MNN_FORWARD_VULKAN)` fills `MNNVulkanTensorContent`. The image variant does not override `onGetTensorInfo`, so the call returns false. | VERIFIED, `VKB/backend/VulkanBackend.cpp:570-580`; `source/core/Backend.hpp:226-228`; `VKI/backend/VulkanBackend.hpp` has no override |
| Bind a user-owned `VkBuffer` / `VkImage` as tensor storage | NOT AVAILABLE | VERIFIED: `onAcquire` always allocates from MNN pools (`VKB/backend/VulkanBackend.cpp:225-252`, `VKI/backend/VulkanBackend.cpp:178-201`); `onCopyBuffer` never reads `buffer().flags` (`VKB/...:456-549`, `VKI/...:316-481`) |
| AHardwareBuffer import | NOT AVAILABLE | VERIFIED: no reference to `AHardwareBuffer`, `external_memory` or `dma_buf` under `source/backend/vulkan/` outside the vendored headers |
| dma-buf, host-pointer import | NOT AVAILABLE | same |
| GL texture sharing | NOT AVAILABLE | same |

Normal I/O path always stages:

- buffer variant: host data is memcpy'd (with float-to-half conversion when FP16) into a host-visible staging buffer, then `vkCmdCopyBuffer`, with a submit + wait before and after (VERIFIED, `VKB/backend/VulkanBackend.cpp:479-503`); readback mirrors it (`:504-531`).
- image variant: host data goes into a staging buffer, then a compute shader converts buffer to image (VERIFIED, `VKI/backend/VulkanBackend.cpp:332-376`); readback is image to buffer by compute shader, then memcpy (`:377-412`).
- Note that with `getDeviceInfo` in the buffer variant the tensor data is NC4HW4 and FP16 when FP16 is active (`VKB/backend/VulkanBackend.cpp:218-223`), so a caller writing the `VkBuffer` directly must produce that layout (INFERRED).

### OpenCL

| Capability | Status | Evidence |
|---|---|---|
| Use the application's `cl::Context` | AVAILABLE via `MNNDeviceContext::contextPtr` | VERIFIED, `CL/core/OpenCLBackend.cpp:37-44`; `CL/core/runtime/OpenCLRuntime.cpp:210-213` |
| AHardwareBuffer as input (`setDevicePtr(ahb, MNN_MEMORY_AHARDWAREBUFFER)`) or output (`copyToDevicePtr`) | PRESENT in code, **refused on Xclipse**. Support flag requires (Mali + `cl_arm_import_memory_android_hardware_buffer` + `clImportMemoryARM`) or (Adreno + `cl_qcom_android_ahardwarebuffer_host_ptr`); any other GPU logs "This device not support AHardWareBuffer". | VERIFIED, `CL/core/runtime/OpenCLRuntime.cpp:201-208`; `CL/core/OpenCLBackend.cpp:838-875` |
| Is the AHB path copy-free where supported? | No. The AHB is imported as a `cl::Buffer` without copy, then a **conversion kernel** (`gl_to_cl` / `yuv_to_cl`, reverse for output) writes into MNN's own tensor. Formats: `R8G8B8A8_UNORM` and `Y8Cb8Cr8_420` only. | VERIFIED, `CL/core/BufferConvertor.cpp:616-712` |
| User `cl_mem` as tensor storage | NOT AVAILABLE as a typed API. | VERIFIED: the only memory type handled is AHB (`CL/core/OpenCLBackend.cpp:832-838, 953, 1067`). `docs/faq.md:248` says OpenCL/OpenGL memory is supported as I/O; I found no code path for a GL texture or raw `cl_mem` type constant. |
| Host-pointer / dma-buf import | NOT AVAILABLE | no reference in `CL/` |

Normal OpenCL I/O: blocking `enqueueWriteBuffer` / `enqueueReadBuffer` into a staging `cl::Buffer`, then a format-conversion kernel; a direct single copy is taken only in BUFFER mode with non-NC4HW4 layout, equal types and FP32 precision (VERIFIED, `CL/core/OpenCLBackend.cpp:1011-1061, 1118-1181`).

Test tool for the AHB path: `GpuInterTest.out`, Android only (VERIFIED, `tools/cpp/CMakeLists.txt:16-20`; `tools/cpp/GpuInterTest.cpp:236, 390, 412`).

## 6. Built-in profiling

### (a) Tools and arguments (VERIFIED from each tool's usage string unless noted)

| Tool | Arguments | Source |
|---|---|---|
| `benchmark.out` | `models_folder [loop_count] [warmup] [forwardtype] [numberThread] [precision] [weightSparsity] [testQuantizedModel] [enableKleidiAI]`. Defaults: loop 10, warmup 10, CPU, 4, precision 2. Prints max / min / avg per model. | `benchmark/benchmark.cpp:386-398, 197` |
| `MNNV2Basic.out` | `model.MNN runLoops runMask forwardType numberThread precision inputSize cpuIds`. Defaults: 1 loop, mode 4, precision Low. runMask 1/2 dumps per-op tensors, 16 = auto backend, 32 = Winograd memory mode. Reads `input_0.txt`, writes `output.txt`. | `tools/cpp/MNNV2Basic.cpp:186-243, 347, 431`; `docs/tools/test.md:29-40` |
| `ModuleBasic.out` | `test.mnn Dir [runMask] [forwardType] [runLoops] [numberThread] [precision or memory] [cacheFile] [cpuIds] [enableKleidiAI]`. Default mode value 1. runMask 4 = per-op time trace. | `tools/cpp/ModuleBasic.cpp:109, 223-236, 519-521`; `docs/tools/test.md:87-98` |
| `timeProfile.out` | `model.MNN runLoops forwardType inputSize numberThread precision sparsity cpuIds`. Default 100 loops. | `tools/cpp/timeProfile.cpp:41-47` |
| `backendTest.out` | `model [forwardType tolerance precision modeNum stopOp]` | `docs/tools/test.md:246-252`; `tools/cpp/backendTest.cpp:206-319` |
| `GpuInterTest.out` | `test.mnn Dir [testMode] [forwardType] [numberThread] [precision or memory]` | `tools/cpp/GpuInterTest.cpp:236` |
| `SequenceModuleTest.out`, `getPerformance.out`, `mobilenetTest.out`, `benchmarkExprModels.out` | see docs | `docs/tools/test.md:118-129, 267-285, 310-319`; `benchmark/CMakeLists.txt` |

For GPU forward types, the "numberThread" argument is the GPU mode bitmask because `numThread` and `mode` share a union (VERIFIED, `include/MNN/Interpreter.hpp:28-32`; `tools/cpp/MNNV2Basic.cpp:290-291`). So `benchmark.out` and `MNNV2Basic.out` default to 4 = `MNN_GPU_TUNING_WIDE`, while `ModuleBasic.out` defaults to 1 = `MNN_GPU_TUNING_NONE`. Numbers from the two are not comparable unless the mode is set explicitly.

### (b) Per-operator profiling on GPU

**Vulkan: true GPU time, PRESENT.**

- Enable: CMake `-DMNN_GPU_TIME_PROFILE=ON` (defines `ENABLE_VULKAN_TIME_PROFILE`). Compile-time only, no runtime flag. `-DMNN_GPU_PROFILE_SILENT=ON` suppresses printing and keeps only the total. (VERIFIED, `CMakeLists.txt:298-299`; `source/backend/vulkan/CMakeLists.txt:8-13`)
- Mechanism: a `VK_QUERY_TYPE_TIMESTAMP` pool of up to 4096 queries; `vkCmdWriteTimestamp` before and after each op's encoded commands; results read with `VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT` and scaled by `timestampPeriod` (VERIFIED, `VKC/VulkanTimeProfiler.hpp:87-105, 120-155, 213-228`; scope placed at `VKI/execution/VulkanBasicExecution.cpp:62-69`). Scopes beyond capacity are dropped and counted (`:125-128, 230-232`).
- Granularity: per Execution, named by op type (`EnumNameOpType`), not by layer name (`VKI/backend/VulkanBackend.cpp:255-257`). A second "Shader" level exists but is instrumented only in attention and coop-A8 code (grep of `Kind::Shader`), so CNNs get the op-type level only.
- Output format (VERIFIED, `VKC/VulkanTimeProfiler.hpp:170-181, 234-249`; `VKB/backend/VulkanBackend.cpp:333-336`):

```
=============== Vulkan Time Profiling (Begin) ===============     (buffer variant only)
[Execution Profiling (start)]
Convolution                    time is 0.123 ms.                   (one line per op instance)
...
Summary:
Convolution                    time is 4.567 ms.                   (aggregated by op type, sorted)
Total time summed up is  9.876 ms
[Execution Profiling (end)]
Total time calculated by CPU is  10.12 ms.                         (wall clock around submit + fence wait)
```

- Programmatic total: `Executor::getLastGpuTimeMs()` (`include/MNN/expr/Executor.hpp:70`; `express/Executor.cpp:54-59`). Populated for Vulkan in the **buffer variant only** (`VKB/backend/VulkanBackend.cpp:330`); the image variant prints but never sets the value, so it returns -1 (VERIFIED, `VKI/backend/VulkanBackend.cpp:272-285`; `VKR/VulkanRuntime.hpp:88`).
- Caveat: timestamps are written inside one command stream, so the intervals are GPU-timeline differences between consecutive ops, not isolated per-op runs (INFERRED). The in-tree skill says profile builds change absolute timings and should be used for relative share only (`skills/vulkan-optimize/SKILL.md:274`).

**OpenCL: true GPU time, PRESENT.**

- Enable: same option, defines `ENABLE_OPENCL_TIME_PROFILER` (VERIFIED, `CL/CMakeLists.txt:13-18`). Queue created with `CL_QUEUE_PROFILING_ENABLE` (`CL/core/runtime/OpenCLRuntime.cpp:101-103`).
- Mechanism: an event per enqueued kernel; time = `CL_PROFILING_COMMAND_END - CL_PROFILING_COMMAND_START` after `event.wait()` (VERIFIED, `CL/execution/image/CommonExecution.cpp:57-65`; `CL/core/runtime/OpenCLRuntime.cpp:1443-1461`).
- Output (VERIFIED, `CL/core/runtime/OpenCLRuntime.cpp:1516-1526`):

```
kernel time = 123    us Convolution0
...
total kernel time = N  us, conv time = N us (gemm2:.., gemm1:.., 1x1:.., ori:.., wino: .., other: ..), while gemm time = ..., ori softmax: .., raster[k] time: .. us
```

- Programmatic total via `Executor::getLastGpuTimeMs()` (`CL/core/OpenCLBackend.cpp:820-824`).
- Side effect: the profile build disables the recordable-queue path (`CL/core/OpenCLBackend.cpp:1450, 1483`), irrelevant on non-Qualcomm.

**Callback-based per-op timing (no special build): CPU wall-clock, not GPU time.**

- `MNNV2Basic.out` wraps each op in `gettimeofday` callbacks. The source comment reads "for CPU, op time means calc duration; for others, op time means schedule duration" (VERIFIED, `tools/cpp/MNNV2Basic.cpp:451, 459-477`). The `sync` argument of `runSessionWithCallBackInfo` is ignored by `Session::runWithCallBack` (VERIFIED, `source/core/Session.cpp:291-304`). Docs: for non-CPU backends only the total is accurate (`docs/tools/test.md:27`).
- `timeProfile.out` calls `tensor->wait(MAP_TENSOR_READ, true)` on each op's outputs before stopping the clock (VERIFIED, `tools/cpp/timeProfile.cpp:163-169`). That is a real sync on OpenCL (`finish()`, `CL/core/OpenCLBackend.cpp:943-948`) and on the Vulkan buffer variant (submit + wait, `VKB/backend/VulkanBackend.cpp:550-553`), giving CPU wall-clock around a synchronized op. The Vulkan **image** variant does not override `onSync` (default returns 0, `source/core/Backend.hpp:264-266`), so there the numbers are meaningless. Docs say not to use this tool for non-CPU backends (`docs/tools/test.md:197`).

### (c) CPU-time accounting

- Per-thread or per-process CPU time (rusage, thread CPU clocks): **NOT AVAILABLE** (grep for `getrusage`, `CLOCK_THREAD_CPUTIME`, `CLOCK_PROCESS_CPUTIME` in `source`, `express`, `tools`, `benchmark`, `test` finds nothing).
- Wall-clock attribution of the CPU side is available in two forms:
  - `-DMNN_SESSION_CPU_TRACE` (a compiler define, no CMake option): cumulative resize / encode / malloc / run wall time printed at exit (VERIFIED, `source/core/Session.cpp:246-289`).
  - Under `MNN_GPU_TIME_PROFILE`, Vulkan prints "Total time calculated by CPU", the wall time of submit + fence wait only (VERIFIED, `VKI/backend/VulkanBackend.cpp:274-281`).

## 7. Timed region of the standard benchmark tools

**`benchmark.out`** (VERIFIED, `benchmark/benchmark.cpp:171-180`):

```cpp
for (int round = 0; round < loop; round++) {
    MNN::Timer _t;
    void* host = input->map(MNN::Tensor::MAP_TENSOR_WRITE,  input->getDimensionType());
    input->unmap(MNN::Tensor::MAP_TENSOR_WRITE,  input->getDimensionType(), host);
    net->runSession(session);
    host = outputTensor->map(MNN::Tensor::MAP_TENSOR_READ,  outputTensor->getDimensionType());
    outputTensor->unmap(MNN::Tensor::MAP_TENSOR_READ,  outputTensor->getDimensionType(), host);
    auto time = (float)_t.durationInUs() / 1000.0f;
    costs.push_back(time);
}
```

Inside the timer:

- **Input upload: yes.** `unmap(WRITE)` calls `onCopyBuffer(host -> device)` when the backend has no native map (`source/core/Tensor.cpp:464-489`). On Vulkan that is a `malloc`, a staging copy and at least one submit + wait. The uploaded data is uninitialized memory from `malloc` (`source/core/Tensor.cpp:450-451`).
- **Inference: yes.** On Vulkan `runSession` ends with one submit and a blocking fence wait (section 3).
- **Blocking sync: yes.** Vulkan inside `runSession`; OpenCL via the blocking read.
- **Output readback: yes.** `map(READ)` copies device to host (`source/core/Tensor.cpp:435-460`).
- Only the first input and first output are touched (`benchmark/benchmark.cpp:145, 158`). Warm-up runs the same sequence untimed (`:161-169`).

**`MNNV2Basic.out`** (VERIFIED, `tools/cpp/MNNV2Basic.cpp:495-516`): same shape, input map/unmap, `runSessionWithCallBackInfo(session, beforeCallBack, afterCallBack, false)`, output map/unmap, timed with `gettimeofday`. Includes per-op callback overhead. Three untimed warm-up runs (`:481-491`).

**`ModuleBasic.out`** (VERIFIED, `tools/cpp/ModuleBasic.cpp:526-535`):

```cpp
Timer _l;
auto out = net->onForward(inputs);
Variable::compute(out);
for (auto o : out) {
    ((MNN::Tensor*)o->getTensor())->wait(MNN::Tensor::MAP_TENSOR_READ, true);
}
auto time = _l.durationInUs() / 1000.0f;
```

Inference plus a blocking sync; **no output readback**. Input copy host to device happens inside `onForward` through `Pipeline::_copyInputs` (INFERRED from `source/core/Pipeline.cpp:1160-1174` and `express/module/StaticModule.cpp:580`). On the Vulkan image variant `wait` is a no-op, but the run itself already blocked.

## 8. Built-in validation

| Tool | What it does | Formats | Evidence |
|---|---|---|---|
| `backendTest.out` | Runs the model on CPU and on the chosen backend and compares **per op output**, stopping at the first mismatch; then runs the GPU session a second time and compares again. Tolerance default 0.05. | Random inputs in [-0.05, 0.05) by default; optional `input.json` next to the binary names the inputs. | VERIFIED, `tools/cpp/backendTest.cpp:103-195, 231-262, 295-299`; `docs/tools/test.md:242-265` |
| `MNNV2Basic.out` runMask 1 or 2 | Dumps every op's output (and input with 2) as text under `output/`. | `input_0.txt` in, `output.txt` and `output/<op>_<i>` out, whitespace-separated floats. | VERIFIED, `tools/cpp/MNNV2Basic.cpp:357-421, 431` |
| `ModuleBasic.out` | Compares outputs with reference files in a test directory; fails when max abs diff exceeds 1 % of the max abs reference value. | Directory with `input.json`, `<name>.txt` text tensors; runMask 128 uses `input.mnn` / `output.mnn`. Outputs written to `output/0.txt ...`. | VERIFIED, `tools/cpp/ModuleBasic.cpp:27-86`; `docs/tools/test.md:79-95` |
| `testModel.out` | `model input output`; text files. | text floats | `docs/tools/test.md:338-352` (doc) |
| `testModel_expr.out` | `model input output [forwardType tolerance precision]`; Module API. | `.mnn` tensor files | `docs/tools/test.md:354-370` (doc) |
| `testModelWithDescribe.out` | Multi-input / multi-output via a config file with names and dims. | config + `<name>.txt` | `docs/tools/test.md:372-396` (doc) |
| `checkFile.out`, `checkDir.out`, `checkInvalidValue.out` | Compare two text files / directories with tolerance; scan for NaN or out-of-range. | text | `docs/tools/test.md:131-193` (doc) |
| `tools/script/testMNNFromOnnx.py`, `testMNNFromTorch.py` | Convert, run MNN, compare with onnxruntime / torch; also generate the test directory used by `ModuleBasic`. | generates dir | `docs/tools/convert.md:150-170` (doc) |
| `tools/script/make_test_for_mnn.py` | Builds a test directory from an `.mnn` alone. | generates dir | `docs/tools/test.md:84` (doc) |
| `MNNConvert --testdir` | Convert then verify in one step. | test dir | VERIFIED flag, `tools/converter/source/common/cli.cpp:205-208` |

## 9. Android arm64 build recipe (NDK r27, macOS host)

Derived from `project/android/build_64.sh:2-20` and `benchmark/android/bench_android.sh:42-57` (VERIFIED), with GPU options added. Not executed.

```bash
export ANDROID_NDK=/path/to/android-ndk-r27
cd MNN && mkdir -p build_android && cd build_android
cmake .. \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_STL=c++_static \
  -DANDROID_NATIVE_API_LEVEL=android-21 \
  -DMNN_USE_LOGCAT=OFF \
  -DMNN_USE_SSE=OFF \
  -DMNN_ARM82=ON \
  -DMNN_VULKAN=ON \
  -DMNN_VULKAN_IMAGE=ON \
  -DMNN_OPENCL=ON \
  -DMNN_SEP_BUILD=OFF \
  -DMNN_BUILD_TOOLS=ON \
  -DMNN_BUILD_BENCHMARK=ON \
  -DMNN_BUILD_TEST=ON \
  -DMNN_BUILD_FOR_ANDROID_COMMAND=ON \
  -DNATIVE_LIBRARY_OUTPUT=. -DNATIVE_INCLUDE_OUTPUT=.
make -j8
# second build directory for profiling:
#   add -DMNN_GPU_TIME_PROFILE=ON   (optionally -DMNN_GPU_PROFILE_SILENT=ON)
# second build directory for the buffer variant:
#   -DMNN_VULKAN_IMAGE=OFF
```

Options (VERIFIED):

| Option | Default | Meaning | Evidence |
|---|---|---|---|
| `MNN_VULKAN` | OFF | Vulkan backend | `CMakeLists.txt:271` |
| `MNN_VULKAN_IMAGE` | ON | image variant; OFF = buffer variant | `source/backend/vulkan/CMakeLists.txt:1` |
| `MNN_OPENCL` | OFF | OpenCL backend | `CMakeLists.txt:269` |
| `MNN_OPENGL` | OFF | GLES backend | `CMakeLists.txt:270` |
| `MNN_GPU_TIME_PROFILE` | OFF | per-op GPU timing, OpenCL and Vulkan | `CMakeLists.txt:298` |
| `MNN_GPU_PROFILE_SILENT` | OFF | accumulate only | `CMakeLists.txt:299` |
| `MNN_SEP_BUILD` | ON | backends as separate `.so` | `CMakeLists.txt:66` |
| `MNN_BUILD_TOOLS` | ON | `tools/cpp` | `CMakeLists.txt:52, 1021-1023` |
| `MNN_BUILD_BENCHMARK` | OFF | `benchmark.out` | `CMakeLists.txt:326, 1027-1029` |
| `MNN_BUILD_TEST` | OFF | unit tests | `CMakeLists.txt:327, 1024-1026` |
| `MNN_USE_SYSTEM_LIB` | OFF | link drivers directly instead of `dlopen` | `CMakeLists.txt:43` |
| `MNN_USE_LOGCAT` | ON | output to logcat instead of stdout | `CMakeLists.txt:329, 444-447` |
| `MNN_LOW_MEMORY` | OFF | weight-quantized execution paths | `CMakeLists.txt:84` |
| `MNN_BUILD_CONVERTER` | OFF | host-side `MNNConvert` | `CMakeLists.txt:55` |

Pitfalls:

- With `MNN_SEP_BUILD=ON` the backends become `libMNN_Vulkan.so` / `libMNN_CL.so` and register through static initializers; if nothing loads them the backend is "not found". The FAQ's fixes are `MNN_SEP_BUILD=OFF` or an explicit `dlopen` (VERIFIED doc, `docs/faq.md:208-212`; registration at `VKR/VulkanRuntime.cpp:290-293`, `CL/core/OpenCLBackend.cpp:1802-1807`). The repo's own Android script uses `MNN_SEP_BUILD=OFF` (`project/android/build_64.sh:18`).
- `MNN_USE_LOGCAT` defaults ON; command-line tools then print to logcat. Set OFF for adb shell runs (`project/android/build_64.sh:7`).
- Profiling is compile-time, so timing runs and profiling runs need separate binaries (`source/backend/vulkan/CMakeLists.txt:8-13`).
- The Vulkan variant is compile-time; comparing image and buffer needs two builds (`source/backend/vulkan/CMakeLists.txt:2-6`).
- `MNN_BUILD_FOR_ANDROID_COMMAND=ON` strips binaries (`-s`) and places libraries in the build root (`CMakeLists.txt:428-433, 448-450`).
- Shaders are prebuilt arrays; glslang is needed only when editing `.comp` files (section 4).
- OpenCL on Android may need `<uses-native-library>` entries in an app manifest; adb-shell binaries are not affected (`docs/faq.md:214-218`, INFERRED for the shell case).
- `MNN_BUILD_TEST=ON` adds `run_test.out`; `project/android/build_64.sh` also enables OpenCV, diffusion and transformer-fuse options that a CNN benchmark build does not need (`:13-19`).
- C++ standard is forced to 11 unless 17 is requested (`CMakeLists.txt:23-29`). Whether NDK r27 builds this tree cleanly was not tested.

## 10. Operator coverage on GPU

Coverage below is from creator registration (VERIFIED by listing `addCreator(OpType_...)` in `VKI/execution`, `VKB/execution` and `REGISTER_OPENCL_OP_CREATOR(..., IMAGE|BUFFER)` in `CL/execution`) plus the specific creator checks cited. Per-op parameter restrictions inside each Execution were not all read.

Registered op types:

- **VK-image**: ArgMax, ArgMin, BinaryOp, Convolution, ConvolutionDepthwise, Deconvolution, DeconvolutionDepthwise, Eltwise, GridSample, Interp, MatMul, PReLU, Pooling, ROIPooling, Range, Raster, ReLU, ReLU6, Reduction, Scale, Sigmoid, Softmax, TanH, TopKV2, UnaryOp, While.
- **VK-buffer**: the above plus Attention, Cast, Extra, FusedLinear, IndexedLinear, LayerNorm, LinearAttention, OneHot, RoPE, Select, RasterAndInterpolate, RasterDiff, Texture.
- **OpenCL IMAGE**: BinaryOp, Cast, Convolution, ConvolutionDepthwise, Deconvolution, DeconvolutionDepthwise, Eltwise, Extra, GridSample, Interp, Interp3D, LayerNorm, MatMul, PReLU, Pooling, ROIPooling, Range, Raster, ReLU, ReLU6, Reduction, Scale, Select, Sigmoid, Softmax, TanH, TopKV2, TrainableParam, UnaryOp, While.
- **OpenCL BUFFER**: ArgMax, ArgMin, Attention, BinaryOp, Cast, Convolution, ConvolutionDepthwise, Deconvolution, Eltwise, Extra, FmhaV2, FusedLinear, GatedRMSNorm, GridSample, GroupNorm, IndexedLinear, Interp, Interp3D, LayerNorm, LinearAttention, MatMul, PReLU, Pooling, Range, Raster, ReLU, ReLU6, Reduction, RoPE, Scale, Select, Sigmoid, Softmax, SplitGeLU, TanH, TopKV2, UnaryOp, While. (No DeconvolutionDepthwise, no ROIPooling.)

| Requested op | Status | Notes and evidence |
|---|---|---|
| Conv2d (group 1, incl. dilation) | GPU on all four | Dilation fields are passed to shaders (`VKI/execution/VulkanConvolution.cpp:61-62`). |
| Conv2d grouped (1 < group < channels) | **Native grouped conv is rejected by every GPU creator** (`VKI/execution/VulkanConvolution.cpp:289-295`, `VKB/execution/VulkanConvolution.cpp:568, 621-623`, `CL/execution/image/ConvExecution.cpp:614-617`, `CL/execution/buffer/ConvBufExecution.cpp:1014-1016`). By default the converter rewrites it to Slice + N convs + Concat, which do run on GPU (section 1). | VERIFIED |
| Depthwise conv | GPU on all four | `OpType_ConvolutionDepthwise` |
| ConvTranspose2d | GPU: Deconvolution on all four; DeconvolutionDepthwise on VK-image, VK-buffer, CL-image; not CL-buffer | registration lists. Grouped/dilated restrictions not read. |
| BatchNorm | Folded into conv at convert time, otherwise becomes Scale (GPU on all four) | `PostConverter.cpp:337-348` |
| ReLU / ReLU6 | GPU; fused into conv when adjacent | section 3 |
| HardSwish | GPU as UnaryOp HARDSWISH on both Vulkan variants (`VKI/execution/VulkanUnary.cpp:75`; `VKB/execution/glsl/macro.json` unary list). OpenCL: UnaryOp registered; the HARDSWISH case itself was not read. | VERIFIED Vulkan, INFERRED OpenCL |
| HardSigmoid | Decomposed to Mul, Add, ReLU6(0,1): three GPU ops, not one | `OnnxHardSigmoid.cpp:38-39` |
| SiLU | GPU as UnaryOp SILU on both Vulkan variants (`VKI/execution/VulkanUnary.cpp:79`); requires the converter pattern match | VERIFIED Vulkan, INFERRED OpenCL |
| Sigmoid | GPU on all four | registration lists |
| Add / Mul with broadcast | BinaryOp and Eltwise on all four. VK-image binary shader macros: ADD, SUB, MUL, DIV, POW, VMAX, SQUDIFF, VMIN (`VKI/execution/glsl/macro.json`). How broadcast is realized (geometry Raster vs in-kernel) was not read. | VERIFIED registration, broadcast INFERRED |
| Concat | No Concat creator; lowered to `Raster` by geometry (`source/geometry/GeometryConcat.cpp:84`), Raster is on GPU on all four | VERIFIED |
| MaxPool / AvgPool / global pool | GPU on all four; `isGlobal` handled (`VKI/execution/VulkanPool.cpp:27-31, 76`; `VKB/execution/VulkanPool.cpp:27-31, 80`) | VERIFIED Vulkan |
| Linear / Gemm | No InnerProduct GPU creator; converter and geometry lower it (`tools/converter/source/optimizer/postconvert/TransformInnerProduct.cpp`, `tools/converter/source/optimizer/onnxextra/OnnxGemm.cpp`, `source/geometry/GeometryInnerProduct.cpp` exist). Resulting MatMul / Convolution are on GPU. Exact lowering not read. | INFERRED |
| Resize bilinear / nearest | GPU: Interp. Vulkan handles type 1 nearest, 2 bilinear, otherwise nearest-round (`VKI/execution/VulkanResize.cpp:27-35`). Bicubic has no Vulkan shader. | VERIFIED Vulkan |
| PixelShuffle / DepthToSpace | Lowered to Raster (`source/geometry/GeometryDepthToSpace.cpp:111`) | VERIFIED |
| Softmax | GPU on all four | registration lists |
| Flatten / Reshape | Lowered by geometry to Raster or a no-copy alias (`source/geometry/GeometryReshape.cpp:101-103`) | VERIFIED |

Unsupported ops: **per-op CPU fallback**, not a hard error. If the GPU backend's `onCreate` returns null, the pipeline creates the Execution on the backup (CPU) backend; only if that also fails does it return `NOT_SUPPORT` (VERIFIED, `source/core/Pipeline.cpp:588-602`). Copies across the backend boundary are inserted automatically (`source/core/Pipeline.cpp:746-825`). Each boundary on Vulkan costs a staging copy plus submit + wait (section 5). Additional fallback triggers:

- VK-image: any tensor whose packed image exceeds `maxImageDimension2D` (`VKI/backend/VulkanBackend.cpp:103-119, 224-246`).
- OpenCL IMAGE: same for `CL_DEVICE_IMAGE2D_MAX_*` (`CL/core/OpenCLBackend.cpp:712-757`); any op with int8 input (`:681-691`).
- Fallback logging: VK-buffer always prints "Vulkan don't support ..." (`MNN_OP_SUPPORT_LOG` is defined in `VKB/backend/VulkanBackend.hpp:12`); VK-image prints nothing unless that macro is enabled in source (`VKI/backend/VulkanBackend.cpp:25`); OpenCL needs `OPENCL_FALLBACK_LOG`.

## 11. Project health and license

- License: Apache-2.0 (VERIFIED, `LICENSE.txt:1-3`).
- Version in tree: 3.6.2, commit dated 2026-10-29 (VERIFIED, git log). The Vulkan time profiler file is dated 2026/01/13 (`VKC/VulkanTimeProfiler.hpp:5`), the image-variant 1x1 conv 2025/01/10 (`VKI/execution/VulkanConvolution1x1.cpp:5`), the OpenCL tune heuristics 2025/06/04 (`CL/core/OpenCLTuneHeuristic.hpp:5`): both GPU backends have recent work.
- Direction of that work (INFERRED from file names and the in-tree skills): recent Vulkan-buffer and OpenCL-buffer additions are LLM-oriented (Attention, FusedLinear, RoPE, coop matrix, low-bit 1x1) and tuned on Adreno / Mali; the skill text names Adreno, Mali and Apple as the validated vendors (`skills/vulkan-optimize/SKILL.md:26`). No Xclipse mention anywhere in the tree (grep for "Xclipse", "Samsung" in both backends returned nothing).
- Commit cadence, contributor count, issue responsiveness: cannot be assessed from a shallow single-commit clone.
- Third-party code in or near the GPU paths (VERIFIED headers):
  - Khronos Vulkan headers, vendored under `source/backend/vulkan/vulkan/`: Apache-2.0 (`vulkan_core.h:5-7`).
  - Khronos OpenCL headers, `3rd_party/OpenCLHeaders/CL/`: Khronos MIT-style permission notice (`cl.h:2-8`, `cl2.hpp:2-8`).
  - `half.hpp` (Christian Rau), `3rd_party/half/`: MIT (`half.hpp:3-7`); used by the Vulkan buffer variant and OpenCL when ARMv8.2 FP16 is off (`VKB/backend/VulkanBackend.hpp:36-39`).
  - flatbuffers (`3rd_party/flatbuffers`, notice in `3rd_party/lic/flatbuffer_license`), rapidjson, protobuf (converter only).
  - `3rd_party/lic/` contains only flatbuffer, skia and tensorflow notices. The OpenCL GEMM tuner uses "Xgemm" parameter naming; I found no CLBlast attribution in `CL/` or `3rd_party/lic` and did not establish its provenance.

---

## Not verified

1. Whether prebuilt Android binaries or an AAR are published (no web lookup made).
2. The `CL_DEVICE_NAME` / `CL_DEVICE_VENDOR` strings of the Xclipse 950, hence whether OpenCL classifies it as `RADEON` or `OTHER`.
3. Whether the device actually reports the feature bits `shaderFloat16`, `storageBuffer16BitAccess`, `shaderInt8`, `storageBuffer8BitAccess` as true (only extension presence is known), so "FP16 active in the Vulkan buffer variant on this device" is inferred.
4. Anything about runtime behaviour or speed: nothing was built or run.
5. OpenCL op internals for HardSwish / SiLU unary cases, Interp modes, and binary broadcast; Vulkan Deconvolution restrictions; exact Gemm / InnerProduct lowering. Coverage there rests on creator registration.
6. `ModuleBasic.out` input-upload placement inside `onForward` (inferred from `_copyInputs`).
7. The `docs/faq.md:248` statement that OpenCL accepts OpenCL / OpenGL memory as I/O: I found only the AHardwareBuffer path in code.
8. The `skills/vulkan-optimize/SKILL.md:34` statement about a persisted `VkPipelineCache`: contradicted by the source I read (tuning data only), but I did not trace every cache-file writer outside the Vulkan backend.
9. Contents of the pip `mnnconvert` package, and whether `MNN_BUILD_TORCH` works with a current PyTorch (the Linux path pins libtorch 1.9.0).
10. Clean compilation with NDK r27 on macOS.
11. Project health metrics (cadence, maintainers), and provenance / licensing of the OpenCL GEMM tuning code.
12. The OpenGL ES backend beyond its registered-op list.
