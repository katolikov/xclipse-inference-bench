# LiteRT source audit (tag v2.4.1, commit 28e1e80)

Scope: `frameworks/LiteRT`, read-only. Nothing was built or run, no device was touched.

All `path:line` references are relative to the repo root. Tags:

- **VERIFIED** = I read the code/doc at that location in this tree.
- **INFERRED** = a conclusion drawn from verified code plus the device facts, not directly observed.
- **WEB** = taken from the web, not verified in this tree. Most WEB items come from the ML Drift core repo at the commit this tree pins, read through a summarising fetch tool, so they are not line-verified.

Two subjects are kept separate throughout:

- **(A)** legacy TFLite GPU delegate, `TfLiteGpuDelegateV2`, source under `tflite/delegates/gpu/`.
- **(B)** LiteRT Next: `CompiledModel` API + GPU accelerator ("ML Drift").

## Key structural finding (read first)

(B) is not a closed binary in this tree, but it is split across two repositories:

| Part | Where | Evidence |
| :-- | :-- | :-- |
| Accelerator glue: op parsing, delegate kernel, buffer handlers, CL/GL/WebGPU/Vulkan/Metal delegates | In this tree: `ml_drift_delegate/` (609 files) and `litert/runtime/accelerators/gpu/` | VERIFIED: `litert/runtime/accelerators/gpu/BUILD:332-358` |
| GPU core: `ml_drift::` kernels, selectors, `gpu_info`, CL runtime | NOT in this tree. Fetched at build time from `github.com/google-ai-edge/ml-drift`, pinned to commit `1b18771f44c0be3d972847b31a80f6dc3d6964b5` | VERIFIED: `WORKSPACE:498-521`, `litert/CMakeLists.txt:316-318` |
| Prebuilt binaries | In this tree as Git LFS objects: `litert/prebuilt/android_arm64/libLiteRt.so`, `libLiteRtClGlAccelerator.so`, `libLiteRtWebGpuAccelerator.so` | VERIFIED: `.gitattributes:16-18`; `file` reports stripped aarch64 ELF |

Consequence: every statement below about (B) kernels, conv selectors and vendor tuning is WEB unless it cites `ml_drift_delegate/` or `litert/`.

---

## 1. PyTorch -> runnable model

Same answer for (A) and (B): both consume `.tflite`.

- **Converter location.** Not in this tree. The README points to a separate repo, `github.com/google-ai-edge/litert-torch`. VERIFIED: `README.md:88`, `README.md:185`.
- **API.** `pip install litert-torch`; `litert_torch.convert(model.eval(), sample_inputs)` then `edge_model.export("x.tflite")`. Built on `torch.export()`. WEB (litert-torch README).
- **ONNX.** Not mentioned in the litert-torch README. WEB. No ONNX step is referenced in this tree either.
- **NCHW -> NHWC.** NOT VERIFIED. The litert-torch README says nothing about layout handling, and the converter source is not in this tree.
- **Relevant runtime fact.** Both GPU paths are NHWC/BHWC internally: (A) uses `DataLayout::BHWC` for I/O (VERIFIED: `tflite/delegates/gpu/delegate.cc:376`), (B) uses PHWC4 with 16-byte strides (VERIFIED: `ml_drift_delegate/delegate/gpu_backend_opencl_litert.cc:426-427`). Any NCHW `Transpose` left in the converted graph would be executed as a real op.
- **Quantizer.** `litert_quantizer/` is in this tree (AI-Edge Quantizer). VERIFIED: top-level directory listing.

## 2. GPU backends on Android, selection, vendor detection

### (A) Legacy delegate

- **Backends in tree:** OpenCL (`tflite/delegates/gpu/cl/`), OpenGL ES (`gl/`), Metal (`metal/`). No Vulkan backend directory. VERIFIED: directory listing of `tflite/delegates/gpu/`.
- **Selection:** OpenCL first, OpenGL fallback. VERIFIED: `tflite/delegates/gpu/delegate.cc:462-481`:
  ```cpp
  // By default, we try CL first & fall back to GL if that fails.
  ```
  Forcing a backend: `TFLITE_GPU_EXPERIMENTAL_FLAGS_CL_ONLY` / `GL_ONLY` (`delegate_options.h:62-63`).
- **On this device:** OpenCL. INFERRED from the device having a public `libOpenCL.so`.
- **Vendor classification.** Substring match on the lower-cased string `CL_DEVICE_NAME + " " + CL_DEVICE_VENDOR + " " + CL_DEVICE_OPENCL_C_VERSION`. VERIFIED: `tflite/delegates/gpu/cl/cl_device.cc:210-213`, `tflite/delegates/gpu/common/gpu_info.cc:757-762`. The table (`gpu_info.cc:33-46`):
  ```cpp
  {"amd", GpuVendor::kAMD},
  {"radeon", GpuVendor::kAMD},
  {"xclipse", GpuVendor::kAMD},
  ```
  Vendors: Apple, Qualcomm, Mali, PowerVR, Nvidia, AMD, Intel, Unknown (`gpu_info.h:32-41`). There is no separate Xclipse vendor and no per-model Xclipse table.
- **Xclipse result: tuned path, but tuned for AMD in general, not for Xclipse.** If the OpenCL device name contains "xclipse" the GPU becomes `kAMD` and takes every `IsAMD()` branch. INFERRED: the device's actual `CL_DEVICE_NAME` was not given to me; only the Vulkan name "Samsung Xclipse 950" was.
- **`IsAMD()`-dependent code paths (all VERIFIED):**

  | Effect | Location |
  | :-- | :-- |
  | Tensor storage: TEXTURE_2D, TEXTURE_ARRAY, TEXTURE_3D disabled; IMAGE_BUFFER (else BUFFER) is "fastest" | `cl/environment.cc:60-69`, `:207-209` |
  | FP16 rounding config taken from FP32 config ("AMD supports cl_khr_fp16 but CL_DEVICE_HALF_FP_CONFIG is empty") | `cl/cl_device.cc:252-253` |
  | Conv: `ConvGeneric` only (no `ConvConstants`) | `common/selectors/default/convolution_selector.cc:86-89` |
  | ConvGeneric params: work group (8,4,1), weights in `CONSTANT_MEM`, block sizes scaled by compute units with a 64-wide wave assumption | `common/tasks/conv_generic.cc:1608-1671` |
  | `fma()` in conv inner loop on OpenCL | `common/tasks/conv_generic.cc:835`, `convolution_transposed.cc:179` |
  | Winograd: lower channel threshold (`min_dst_depth = 8`), non-tiled Winograd transforms | `common/selectors/operation_selector.cc:70-72`, `simple_selectors.cc:231`, `:243` |
  | ConvTranspose: generic kernel only | `common/selectors/default/convolution_transposed_selector.cc:89-92` |
  | Depthwise: buffer weights; weight/spatial caching for kernels >= 10 taps, stride 1 | `common/tasks/depthwise_conv.cc:109`, `:391-396` |
  | FullyConnected / linear tensors: buffers | `common/tasks/fully_connected.cc:39`, `common/task/tensor_desc.cc:1615-1617` |
  | Compute-unit fallback of 16 when not on OpenCL | `common/gpu_info.cc:1078-1084` |
  | No periodic `clFlush` (only Mali / PowerVR / old Adreno get it) | `cl/inference_context.cc:272-290` |

- **Compatibility list.** `tflite/experimental/acceleration/compatibility/gpu_compatibility.bin` contains `angle_(samsung_xclipse_950)_on_vulkan`, manufacturer `samsung`, `android_sdk_version >= 36` -> `SUPPORTED`. VERIFIED by decoding the flatbuffer with a throwaway parser against `database.fbs`.

### (B) LiteRT Next

- **Accelerator libraries the runtime tries on Android, in order.** VERIFIED: `litert/runtime/accelerators/gpu_registry.cc:47-87`:
  `libLiteRtGpuAccelerator.so`, `libLiteRtClGlAccelerator.so`, `libLiteRtOpenClAccelerator.so`, `libLiteRtWebGpuAccelerator.so`, `libLiteRtVulkanAccelerator.so`. A statically linked accelerator or one passed by handle takes precedence (`:90-126`).
- **Shipped for android_arm64:** only `libLiteRtClGlAccelerator.so` and `libLiteRtWebGpuAccelerator.so`. VERIFIED: `litert/prebuilt/android_arm64/`. A Vulkan accelerator target exists in source (`litert/runtime/accelerators/gpu/BUILD:360-383`) but the public backend enum has no Vulkan value: `Automatic`, `OpenCl`, `WebGpu`, `OpenGl // Experimental, do not use.` (`litert/c/litert_common.h:400-405`). README lists Android GPU APIs as OpenCL and OpenGL (`README.md:102`).
- **Selection inside the CL+GL accelerator.** OpenCL unless `IsOpenClSupported()` fails, then OpenGL. VERIFIED: `litert/runtime/accelerators/gpu/ml_drift_cl_gl_accelerator.cc:113-128`.
- **On this device:** OpenCL. INFERRED.
- **Open vs closed.** Source-buildable: `bazel build ... //litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator_so` (VERIFIED: `docs/instructions/GPU_BUILD_INSTRUCTIONS.md:38-45`). Prebuilts are also downloaded by Bazel from `https://storage.googleapis.com/litert/binaries/latest/litert_prebuilts.zip` (`third_party/litert_prebuilts/workspace.bzl:24`) and an AAR from `https://dl.google.com/android/maven2/com/google/ai/edge/litert/litert/2.1.1/litert-2.1.1.aar` (`third_party/litert_gpu/workspace.bzl:24`). Both BUILD overlays declare `licenses(["notice"])`; no separate terms file accompanies the binaries in the tree. ML Drift repo licence: Apache-2.0 (WEB).
- **Vendor classification.** Lives in the external ML Drift core. WEB: its `gpu_info.cc` at the pinned commit has the same `{"xclipse", GpuVendor::kAMD}` entry. Supporting in-tree evidence: `strings` on the prebuilt `libLiteRtClGlAccelerator.so` finds "xclipse" (VERIFIED).
- **Xclipse result: classified as AMD, lands in a shared non-specialised conv branch.** WEB (ML Drift `ml_drift/common/selectors/convolution_selector.cc`, summarised): on OpenCL, Adreno and Mali have their own selectors; AMD shares a branch with Nvidia and PowerVR that returns `ConvConstants` when supported, otherwise `ConvGeneric`. The newer `ConvWaveMatrix` / `ConvWaveMemory` kernels are not reachable for AMD on OpenCL. Storage type for AMD is IMAGE_BUFFER else BUFFER, same as (A) (WEB: ML Drift `cl/environment.cc`).
- **AMD-specific code that is in this tree (VERIFIED):** only one place. `ml_drift_delegate/delegate/delegate_opencl.cc:529-531` waits for completion after each invoke when `hint_waiting_for_completion` is set and the GPU is Mali or AMD. The option's doc comment says this is "to fix a known quality issue on AMD and Mali GPUs" at about 10% cost (`ml_drift_delegate/delegate/delegate_options.h:158-165`). It is off by default.
- **Compatibility list.** `mldrift_compatibility.bin` lists `angle_(samsung_xclipse_950)_on_vulkan`, `samsung`, sdk >= 36 -> `SUPPORTED` (VERIFIED by decoding). The check is compiled only with `--define=litert_enable_mldrift_compatibility_check=true`, default off (`litert/build_common/BUILD:138-144`, `ml_drift_delegate_create.cc:341-350`). The prebuilt accelerator does not contain the check's log string (INFERRED: check not compiled in).

## 3. Optimization inventory (CNN workloads)

### (A) Legacy delegate — all VERIFIED unless noted

| Item | Status | Evidence |
| :-- | :-- | :-- |
| FP16 | PRESENT. Modes F32, F32_F16, F16. Library default is F32 (`priority1 = MAX_PRECISION`); `benchmark_model` default is F16 because `gpu_precision_loss_allowed` defaults true | `common/precision.h:26-32`, `cl/api.cc:644-669`, `delegate_options.cc:26`, `tflite/tools/delegates/gpu_delegate_provider.cc:40-41`, `:127-133` |
| Cooperative matrix | ABSENT (no Vulkan backend) | directory listing |
| int8 on GPU | PARTIAL. Quantized models accepted (`ENABLE_QUANT` default) but run as float with dequantize-in / quantize-out and `QuantizeAndDequantize` nodes | `common/transformations/add_quant_adjustments.h:26-39`, `delegate.cc:725-735` |
| Winograd 3x3 | PRESENT (4x4->6x6), gated by channel/tile thresholds, disabled by `kNoWinogradOptimizations` | `common/selectors/operation_selector.cc:57-85`, `:506-510` |
| Specialised conv kernels | PRESENT: `ConvGeneric`, `ConvConstants`, `ConvolutionMetalSimd`, `DepthwiseConv`, `DepthwiseConv3x3`, `DepthWiseConv3x3StrideH2`, `ConvolutionTransposed` + `Thin`, `3x3`, `3x3Thin`, `4x4`, special `conv_pointwise`, `thin_pointwise_fuser`. For AMD only `ConvGeneric`, `DepthwiseConv3x3`/`DepthwiseConv`, generic `ConvolutionTransposed` are selected | `common/selectors/default/*.cc`, `common/tasks/`, `common/tasks/special/` |
| Conv + activation fusion | PRESENT. Activation becomes a linkable elementwise node merged into the preceding op's shader | `common/model_builder.cc:652`, `common/gpu_model.cc:821-824` |
| Shader codegen, per-vendor variants | PRESENT. Kernels are generated as strings with per-vendor branches | e.g. `common/tasks/conv_generic.cc:835`, `:1503-1672` |
| Work-group tuning | PRESENT. `kExhaustive` (times candidates on a profiling queue) and `kFast` (heuristic). `FAST_SINGLE_ANSWER` (the default) uses fast tuning; `SUSTAINED_SPEED` uses exhaustive and enables special kernels | `common/task/tuning_type.h:22`, `cl/cl_operation.cc:195-223`, `cl/cl_command_queue.cc:273-334`, `cl/api.cc:699-706`, `cl/inference_context.cc:351-364` |
| Program / model caching | PRESENT, OpenCL only. Serialized model + program binaries via `ENABLE_SERIALIZATION` + `serialization_dir` + `model_token`; separate binary-cache API | `delegate_options.h:64-73`, `delegate.cc:554-573`, `cl/gpu_api_delegate.h:100-101` |
| Memory planning | PRESENT. `GREEDY_BEST` object assignment, `GREEDY_BY_SIZE` offsets into one parent buffer when sub-buffers are usable, `EQUALITY` for textures | `cl/inference_context.cc:204-217`, `:715-716`, `common/memory_management.h:41-73` |
| Tensor storage types | BUFFER, IMAGE_BUFFER, TEXTURE_2D, TEXTURE_3D, TEXTURE_ARRAY, SINGLE_TEXTURE_2D; chosen per vendor, by latency-vs-memory priority | `common/task/tensor_desc.h:36-44`, `cl/environment.cc:192-253`, `cl/api.cc:671-692` |
| Flush behaviour | One `clFlush` per run; periodic flush only for Mali / PowerVR / Adreno <= 630; recordable queue / command buffer when supported; `clFinish` when outputs are CPU memory | `cl/inference_context.cc:272-297`, `:862-896`, `cl/api.cc:573-575` |
| Dynamic shapes | ABSENT. `SetInputShape` returns Unimplemented; a graph with dynamic tensors is rejected for the delegate | `cl/api.cc:781-786`, `tflite/core/subgraph.cc:2626-2641` |

### (B) LiteRT Next

| Item | Status | Evidence |
| :-- | :-- | :-- |
| FP16 | PRESENT. Default: F16 if the device supports it, else F32 (old PowerVR forced to F32). Options `kFp16`, `kFp32`, FP16 with FP32 accumulation | VERIFIED: `ml_drift_delegate/delegate/delegate_opencl.cc:761-793`, `litert/c/litert_common.h:365-372` |
| Cooperative matrix | NOT VERIFIED (would be in the external core; not found in in-tree glue) | — |
| int8 on GPU | PARTIAL. Same float emulation for quantized models (`allow_quant_ops=true`). Additionally an opt-in 8-bit source path for large FC/conv, off by default (`kDisallow8bitConvs` hint added unless enabled). Core has `SelectConvolutionInt8` / `Int4` | VERIFIED: `delegate_opencl.cc:593`, `delegate_kernel.cc:324-326`, `delegate_options.h:148-156`. Int8 selectors: WEB |
| Winograd 3x3 | NOT VERIFIED (not referenced in the core's convolution selector; rest of core not read) | WEB |
| Specialised conv kernels | Core selectors: `ConvConstants`, `ConvGeneric`, `ConvWaveMemory`, `ConvWaveMatrix`, Apple MPP int8, plus external-weights variants. AMD on OpenCL: `ConvConstants` or `ConvGeneric` only | WEB |
| Special kernels hint | PRESENT: `kAllowSpecialKernels` always on for non-OpenGL backends | VERIFIED: `delegate_kernel.cc:315-317` |
| Shader codegen | Single shader language ("UCL") compiled for OpenCL, WebGPU, Metal, Vulkan | VERIFIED (doc): `ml_drift_delegate/ADDING_BUILTIN_GPU_OP.md` step 4 |
| Work-group tuning | PARTIAL. OpenCL delegate default is `enable_fast_tuning = true` (`kFastTuning`); can be turned off via `LrtSetGpuOptionsEnableFastTuning`. Tuner itself is in the core | VERIFIED: `delegate_opencl.cc:678`, `delegate_kernel.cc:321-323`, `litert/c/options/litert_gpu_options.h:262-265` |
| Program / weight caching | PRESENT. Serialization dir + model cache key, program-cache fd, weight-cache fd, compiled-programs-only mode | VERIFIED: `litert_gpu_options.h:132-181`, `delegate_kernel.cc:864-949` |
| Memory planning | Delegated to core `InferenceContext`; a shared memory manager exists for constants across subgraphs | VERIFIED (glue only): `ml_drift_delegate/delegate/gpu_backend_opencl.cc:140-176` |
| Tensor storage types | Fastest type from the core, or forced BUFFER via option; per-tensor-name BUFFER patterns | VERIFIED: `delegate_kernel.h:115-122`, `delegate_options.h:187-198` |
| Flush / batching | Default: whole graph enqueued in one call. Optional fixed `kernel_batch_size` with `clFlush` per batch. Automatic FLOPs-bounded batching exists for Adreno 8xx only (this is the HEAD commit) | VERIFIED: `gpu_backend_opencl_litert.cc:593-627` |
| Dynamic shapes | PARTIAL at API level (`ResizeInputTensor`), documented for CPU. The GPU delegate does not set the allow-dynamic-tensors flag | VERIFIED: `docs/apis/litert_resize_api.md:3-5`, `delegate_opencl.cc:805` |

## 4. Custom GPU op

### (A) Legacy — effort: HIGH

- No runtime registration hook. The custom-op parser factory is a stub returning `UnimplementedOperationParser` (VERIFIED: `tflite/delegates/gpu/common/default/custom_parsers.cc:27-30`) and the default selector returns "No selector for ..." (`common/selectors/default/default_selector.cc:29-35`).
- Steps, all requiring a patch and a rebuild of the delegate:
  1. Parser: add a `TFLiteOperationParser` in `common/model_builder.cc` and return it from `NewOperationParser` (`:3090-3297`), or replace `NewCustomOperationParser`.
  2. Operation type / attributes: `common/operations.{h,cc}`.
  3. Selector: add a case in `common/selectors/operation_selector.cc` (`GPUOperationFromNodePart0`, `:337-857`) or implement `SelectDefault`.
  4. Kernel: a `GPUOperation` in `common/tasks/` with generated shader source. A GL-backend kernel is separate (`gl/kernels/`).
- Reasons for HIGH: fork maintenance of a tree the README declares in maintenance mode (`README.md:198`), two backends, no documentation in tree.

### (B) LiteRT Next — effort: MEDIUM

- A documented path exists: `ml_drift_delegate/ADDING_BUILTIN_GPU_OP.md` (VERIFIED, read in full). It states all changes stay inside `ml_drift_delegate/`, neither the LiteRT runtime nor the ML Drift repo needs changing.
- Files: `tflite/model_builder.cc` (GraphFloat32 parser, current default), `tflite/support/support_<op>.{h,cc}` + `tflite/convert/convert_<op>.{h,cc}` (IrModel pipeline, "upcoming default"), `delegate/composite/litert_op_selector.cc` + `delegate/composite/ir/litert_op_selector.cc`, kernel in `delegate/extension/<op>_kernel.{h,cc}`.
- It still requires rebuilding `libLiteRtClGlAccelerator.so` from source; there is no plug-in mechanism for GPU kernels. `delegate/extension/` currently contains no kernels (VERIFIED: `ml_drift_delegate/delegate/extension/README.md`).
- The guide targets TFLite builtin ops missing on GPU. Custom/composite ops are handled the same way through `delegate/composite/custom_parsers.cc` (existing examples: `odml.rms_norm`, `custom_call.PixelShuffle`).
- The kernel is written once in UCL for all backends; the shader-writing guide is in the external ML Drift repo (not read).
- A "Custom Op Dispatcher" API exists for CPU-side custom ops; the in-tree doc is only a link (`docs/apis/Custom_Op_Dispatcher.md`).
- Reasons for MEDIUM rather than LOW: both pipelines must be implemented, the pipeline selector option "is not public", and a from-source accelerator build is mandatory.

## 5. Zero-copy / external memory

### (A) Legacy

- **`TfLiteGpuDelegateV2Create` (the standard path): no zero-copy.** Inputs and outputs are bound as CPU memory every invoke. VERIFIED: `tflite/delegates/gpu/delegate.cc:377-378` (`ObjectType::CPU_MEMORY` unless async), `:752-755`.
- **Async variant, Android only:** `TfLiteDelegate* TfLiteGpuDelegateV2CreateAsync(const TfLiteGpuDelegateOptionsV2* options);` (`delegate.h:44`). Accepts only `AHardwareBuffer` of format BLOB (`delegate.cc:912-913`, `:1255-1258`), maps it to a GL SSBO with `glBufferStorageExternalEXT` (`async_buffers.cc:49-66`). Execution is synchronous despite the name (`delegate.cc:1313-1318`).
- **Deprecated GL delegate:** `TfLiteStatus TfLiteGpuDelegateBindBufferToTensor(TfLiteDelegate* delegate, GLuint buffer, int tensor_index);` (`gl_delegate.h:120-121`); header marks the delegate OBSOLETE (`:31-34`).
- **CL "new API" delegate:** `TfLiteGpuDelegateCreate_New`, `TfLiteStatus TfLiteGpuDelegateBindGlBufferToTensor(TfLiteDelegate* delegate, GLuint buffer_id, int tensor_index, TfLiteType data_type, TfLiteGpuDataLayout data_layout);` (`cl/gpu_api_delegate.h:72-73`, `:91-93`).
- **Internal C++ API (not the delegate):** `InferenceBuilder::SetInputObjectDef(int index, ObjectDef def)`, `InferenceRunner::SetInputObject(int index, TensorObject object)` with `ObjectType` in {`OPENGL_SSBO`, `OPENGL_TEXTURE`, `CPU_MEMORY`, `OPENCL_TEXTURE`, `OPENCL_BUFFER`, `VULKAN_BUFFER`, `VULKAN_TEXTURE`} (`api.h:77-86`, `:276-277`, `:317-318`). Identical internal/external defs give a no-copy tie (`cl/api.cc:63-91`); GL SSBOs are captured into CL via GL sharing (`cl/api.cc:303-377`). `cl::InferenceEnvironmentOptions` accepts a caller `cl_context`, `cl_command_queue`, EGL display/context (`cl/api.h:110-135`).
- **cl_mem from AHardwareBuffer / dma-buf:** NOT AVAILABLE in (A). `clImportMemoryARM` appears only in the OpenCL wrapper, with no caller under `tflite/delegates/gpu`.

### (B) LiteRT Next

- **Buffer types** (VERIFIED: `litert/c/litert_tensor_buffer_types.h:52-104`): HostMemory, Ahwb, Ion, DmaBuf, FastRpc, GlBuffer, GlTexture, OpenCl{Buffer, BufferFp16, Texture, TextureFp16, BufferPacked, ImageBuffer, ImageBufferFp16}, WebGpu*, Metal*, Vulkan* ("experimental"), user custom 100-199.
- **C++ factories** (VERIFIED: `litert/cc/litert_tensor_buffer.h`):
  ```cpp
  static Expected<TensorBuffer> CreateFromHostMemory(const Environment& env, const RankedTensorType& tensor_type, void* host_mem_addr, size_t buffer_size);            // :160
  static Expected<TensorBuffer> CreateFromAhwb(const Environment& env, const RankedTensorType& tensor_type, AHardwareBuffer* ahwb, size_t ahwb_offset);                 // :193
  static Expected<TensorBuffer> CreateFromDmaBufBuffer(const Environment& env, const RankedTensorType& tensor_type, void* dmabuf_buffer_addr, int dmabuf_buffer_fd, size_t dmabuf_buffer_size, size_t dmabuf_buffer_offset); // :243
  static Expected<TensorBuffer> CreateFromClBuffer(const Environment& env, const RankedTensorType& tensor_type, TensorBufferType buffer_type, LiteRtClMem cl_memory, size_t size_bytes); // :312
  static Expected<TensorBuffer> CreateFromGlBuffer(const Environment& env, const RankedTensorType& tensor_type, LiteRtGLenum target, LiteRtGLuint id, size_t size_bytes, size_t offset); // :331
  static Expected<TensorBuffer> CreateFromGlTexture(const Environment& env, const RankedTensorType& tensor_type, LiteRtGLenum target, LiteRtGLuint id, LiteRtGLenum format, size_t size_bytes, LiteRtGLint layer); // :343
  static Expected<TensorBuffer> CreateManaged(const Environment& env, TensorBufferType buffer_type, const RankedTensorType& tensor_type, size_t buffer_size); // :93
  ```
  C equivalents: `litert/c/litert_tensor_buffer.h:49`, `:71`, `:121`, `:174`, `:213`, `:229`.
- **What the OpenCL accelerator accepts as I/O** (VERIFIED: `gpu_backend_opencl_litert.cc:398-466`): OpenCL buffer/texture/image-buffer (FP32 or FP16, PHWC4), packed OpenCL buffer, GL buffer when GL-CL interop is available, and AHWB only if the driver advertises `cl_arm_import_memory_android_hardware_buffer`:
  ```cpp
  // `cl_arm_import_memory` alone only guarantees the base import API (e.g.
  // host / dma_buf import types). Importing with
  // CL_IMPORT_TYPE_ANDROID_HARDWARE_BUFFER_ARM additionally requires
  // `cl_arm_import_memory_android_hardware_buffer`; ...
  ```
- **On this device.** The measured extension list has `cl_arm_import_memory` with dma_buf and host only. INFERRED: AHWB will not be advertised as a zero-copy CL input here; AHWB -> CL import (`litert/runtime/open_cl_memory.cc:194-224`) is likely to fail. Whether `cl_arm_import_memory_android_hardware_buffer` is really absent, and whether GL-CL sharing works on this driver, was not checked.
- **dma-buf / ION / FastRPC buffers** are in the API but no path from them to OpenCL memory exists in `litert/runtime/tensor_buffer.cc:987-1059` (only GL buffer -> CL and AHWB -> CL). INFERRED: they are for NPU dispatch, not the GPU accelerator.
- **Interop conversions that do exist** (VERIFIED): AHWB -> GL buffer (`tensor_buffer.cc:943-959`), GL buffer -> CL via `clCreateFromGLBuffer` (`open_cl_memory.cc:226-251`), AHWB -> CL via `clImportMemoryARM` (`:194-224`). Caller can supply its own CL context/queue and EGL context through environment options (`delegate_opencl.cc:217-232`, `:199-215`).
- **Layout caveat.** By default user buffers are converted to PHWC4 on the GPU each invoke (a GPU-to-GPU copy). `external_tensors_mode` or per-name patterns bind user PHWC4 tensors directly, described as "slightly lower performance" but fewer copies (VERIFIED: `delegate_options.h:171-185`, `litert_gpu_options.h:68-83`).
- **Host-pointer zero copy** (`CL_MEM_USE_HOST_PTR`) is enabled only for specific PowerVR generations (VERIFIED: `gpu_backend_opencl.cc:279-297`).

## 6. Built-in profiling

### (A) Legacy

- **(a) Tool:** `tflite/tools/benchmark:benchmark_model`. GPU flags (VERIFIED: `tflite/tools/delegates/gpu_delegate_provider.cc:38-48`, `:68-96`, `:149-171`): `--use_gpu`, `--gpu_precision_loss_allowed` (default true), `--gpu_experimental_enable_quant` (default true), `--gpu_inference_for_sustained_speed` (default false), `--gpu_backend=cl|gl`, `--max_delegated_partitions`, `--delegate_serialize_dir`, `--delegate_serialize_token`; `--gpu_invoke_loop_times` only when built with `TFLITE_GPU_ENABLE_INVOKE_LOOP`.
- **(b) Per-op GPU time: AVAILABLE on OpenCL.** With `--enable_op_profiling=true` (`benchmark_tflite_model.cc:804`) the delegate runs the graph on a `CL_QUEUE_PROFILING_ENABLE` queue and reports each GPU kernel's event duration (VERIFIED: `cl/api.cc:580-584`, `cl/inference_context.cc:942-950`, `cl/cl_command_queue.cc:367-381`, `tflite_profile.cc:32-44`). They appear in the operator-wise table as `Delegate/<kernel name>:<index>` (`tflite/profiling/profile_summarizer.cc:158-171`). Output modes via `--op_profiling_output_mode`, CSV supported.
  - Caveat: profiling adds a second full execution per invoke ("This code introduces duplicate runs", `cl/api.cc:586-590`), so the wall-clock number in a profiling run is inflated.
  - The standalone `performance_profiling` tool: NOT AVAILABLE in this tree (grep finds no such file).
- **(c) CPU time:** per-op times for CPU-executed ops come from the same TFLite profiler. A CPU-time vs GPU-time split of one inference: NOT AVAILABLE.

### (B) LiteRT Next

- **(a) Tools:** `//litert/tools:benchmark_model` (`litert/tools/BUILD:997`), `//litert/tools:run_model` (`:727`). `benchmark_model` flags (VERIFIED: `litert/tools/benchmark_litert_model.h` flag list): `--graph`, `--signature_to_run_for`, `--use_cpu`, `--use_gpu`, `--use_npu`, `--require_full_delegation`, `--use_profiler`, `--print_partition_report`, `--enable_perfetto`, `--gpu_backend` (cl / gl / webgpu), `--gpu-precision` (auto|fp16|fp32), `--gpu_low_priority`, `--result_file_path`, `--model_runtime_info_output_file`, `--input_layer_value_range`, `--enable_weight_sharing`, `--convert_weights_on_gpu`, `--gpu_serialization_dir`, `--gpu_model_cache_key`, `--gpu_serialize_external_tensors`, `--gpu_prefer_texture_weights`, `--gpu_wait_for_weights_conversion_complete`, `--gpu_cache_compiled_programs_only`, `--gpu_madvise_original_shared_tensors`, `--gpu_use_ir_model`, plus the generic `num_runs` / `warmup_runs` flags inherited from the TFLite benchmark base.
- **(b) Per-op GPU time: AVAILABLE on OpenCL.** `--use_profiler` enables runtime profiling (`benchmark_litert_model.cc:274-278`); when a profiler is attached the delegate calls `ctx_->Profile()` on the CL profiling queue and emits one event per GPU kernel (VERIFIED: `ml_drift_delegate/delegate/delegate_kernel.cc:123-127`, `gpu_backend_opencl.cc:552-554`, `tflite_profile.cc:33-46`). It also emits two phase events, `UploadOrBindTensorBuffer` and `DownloadGpuMemoryToTensorBufferGpuMemory`, each bracketed by `clFinish` (`delegate_opencl.cc:484-503`, `:546-551`).
  - Caveats: same duplicate execution as (A) (`delegate_kernel.cc:123-129`); `--use_profiler` also forces GPU priority to low (`benchmark_litert_model.cc:242-245`).
  - A detailed text report (`enable_op_profiling_detailed_report`, `delegate_kernel.cc:369-375`) is an option, not exposed as a benchmark flag. The `enable_op_profiling` option is consumed only by the Metal and OpenGL delegates (`delegate_opengl.cc:415`, `delegate_metal.mm:317`), not the OpenCL one.
  - Programmatic API: `CompiledModel::GetProfiler()`, `RuntimeOptions::SetEnableProfiling` (`docs/apis/litert_profiler_api.md`).
- **(c) CPU time:** same profiler for CPU-side ops. Dedicated CPU-vs-GPU split: NOT AVAILABLE. GPU memory metrics exist (`gpu_intermediate_memory_bytes`, `gpu_constant_memory_bytes`, `ml_drift_delegate_create.cc:387-412`).

## 7. Timed region of the benchmark tools

The two tools do not time the same thing; their numbers are not directly comparable.

### (A) `tflite/tools/benchmark`

VERIFIED: `tflite/tools/benchmark/benchmark_model.cc:242-246`:
```cpp
ResetInputsAndOutputs();
listeners_.OnSingleRunStart(run_type);
int64_t start_us = profiling::time::NowMicros();
TfLiteStatus status = RunImpl();
int64_t end_us = profiling::time::NowMicros();
```
- Outside the timer: `memcpy` of input data into the TFLite CPU tensors (`benchmark_tflite_model.cc:1125-1151`).
- Inside the timer: `interpreter_runner_->Invoke()` (`:1473-1475`), which for the GPU kernel is (`delegate.cc:714-737`, `cl/api.cc:544-576`):
  1. dequantize inputs if the model is quantized;
  2. CPU -> GPU input upload (`CopyFromExternalObject`);
  3. enqueue all kernels + `clFlush`;
  4. GPU -> CPU output download (`CopyToExternalObject`);
  5. blocking `clFinish` because outputs are CPU memory (`cl/api.cc:573-575`).
- So: upload, GPU execution, download and a blocking sync are all timed.

### (B) `litert/tools:benchmark_model`

Same outer loop (it subclasses the same `BenchmarkModel`). VERIFIED: `litert/tools/benchmark_litert_model.h:342-355`:
```cpp
if (auto res = compiled_model_->Run(signature, *input_buffers_, *output_buffers_)) {
```
- Outside the timer: input data is written once, in `PrepareInputData` (`benchmark_litert_model.cc:459-495`); `ResetInputsAndOutputs` only rotates the profiler (`benchmark_litert_model.h:406-414`). Buffers come from `CreateInputBuffers` / `CreateOutputBuffers` (`.cc:443-454`), i.e. the accelerator's preferred type.
- Inside the timer (`delegate_opencl.cc:489-544`): bind buffers, convert non-external inputs to GPU layout, dispatch, convert outputs, then a blocking `clFinish` because the tool enables benchmark mode:
  ```cpp
  // Enable benchmark mode to run clFinish() after each inference.
  gpu_options.EnableBenchmarkMode(/*enabled=*/true);
  ```
  (`benchmark_litert_model.cc:181-182`, `delegate_opencl.cc:533-541`).
- Output tensors are never locked or read in the loop.
- So: GPU execution + GPU-side layout conversion + blocking sync are timed; host upload and host download are NOT. INFERRED for the "no host transfer" part: it depends on `CreateInputBuffers` returning OpenCL-backed buffers, which follows from the buffer requirements at `gpu_backend_opencl_litert.cc:398-436` but was not observed at run time.
- Outside benchmark mode the OpenCL delegate default is `wait_type = DoNotWait` (`delegate_opencl.cc:684-686`): `Run()` returns before the GPU finishes unless AHWB buffers are involved (`delegate_kernel_litert.cc:537-553`).

## 8. Built-in validation

### (A) Legacy
- GPU-vs-CPU comparison tool (`inference_diff`): NOT AVAILABLE in this tree. `tflite/tools/evaluation/` has no `tasks/` directory; the only hit for the name is a string in `ci/run_bazel_build.sh`.
- Output dump: `benchmark_model --output_filepath=<file>` writes raw output tensor bytes after the run, `--output_proto_filepath` writes a `tf.Example`; `--input_layer_value_files` feeds fixed inputs (VERIFIED: `benchmark_tflite_model.cc:221-234`, `:236-254`, `:791`).

### (B) LiteRT Next
- `//litert/tools:gpu_numerics_check` (VERIFIED: `litert/tools/gpu_numerics_check.cc`): compiles the model once for GPU+CPU and once for CPU only (`:265`, `:295`), runs both on the same inputs, compares every output (`:442-443`, `:641-663`). Flags: `--graph`, `--model_dir`, `--epsilon`, `--gpu_backend` (default opencl), `--use_fp16`, `--external_tensor_mode`, `--print_outputs`, `--print_diff_stats`, `--deterministic_inputs`, `--random_seed`, `--fail_on_threshold`, `--max_abs_diff_threshold` (1e-4), `--mean_abs_diff_threshold` (1e-5), `--diff_ratio_threshold` (1e-5), `--gpu_use_ir_model` (`:55-89`).
- `//litert/tools:run_model`: `--accelerator`, `--gpu_precision`, `--input_dir` / `--input_list`, `--output_dir` (dumps outputs), `--print_tensors`, `--compare_numerical`, `--iterations`, `--kernel_batch_size` (`litert/tools/run_model.cc:67-129`, `:603-624`).
- Also present, not read: `litert/tools/accuracy_debugger/`, `litert/tools/culprit_finder/`.

## 9. Android arm64 build recipe (macOS host, NDK r27)

Nothing below was executed.

### Common
- Bazel 7.7.0 (`.bazelversion`); Bazelisk recommended (`docs/instructions/BUILD_INSTRUCTIONS.md:7-20`).
- The `third_party/tensorflow` submodule is NOT needed for runtime builds: `@org_tensorflow` is a shim that provides only Starlark macros unless `--config=with_tensorflow` is used (VERIFIED: `WORKSPACE:14-21`, `.bazelrc:133-136`).
- Android config: `--config=android_arm64` (`.bazelrc:161-166`), `ANDROID_NDK_HOME` exported and passed as `--action_env`.
- **NDK version pitfall.** The tree is inconsistent: GPU build doc says "r26b ... or r21+" (`GPU_BUILD_INSTRUCTIONS.md:16-17`), CMake doc says r27 (`CMAKE_BUILD_INSTRUCTIONS.md:39`), the Docker image uses r28b (`docker_build/hermetic_build.Dockerfile:97-99`), and `configure.py` warns for anything outside `[19, 20, 21, 25]` (`configure.py:30`, `:787-794`). r27 with Bazel is unverified.

### (A) Legacy delegate + benchmark
- Bazel: `bazel build -c opt --config=android_arm64 //tflite/tools/benchmark:benchmark_model` (target at `tflite/tools/benchmark/BUILD:50-64`; the GPU provider links `//tflite/delegates/gpu:delegate` when the platform supports it, `tflite/tools/delegates/BUILD:108-110`).
- Standalone delegate: `//tflite/delegates/gpu:libtensorflowlite_gpu_delegate.so`; the BUILD file gives the command line `-c opt --config android_arm64 --copt -Os --copt -DTFLITE_GPU_BINARY_RELEASE --linkopt -s --strip always` (`tflite/delegates/gpu/BUILD:262-280`).
- CMake: `tflite/CMakeLists.txt` options `-DTFLITE_ENABLE_GPU=ON` (default OFF, `:62`) and `-DTFLITE_ENABLE_BENCHMARK_MODEL=ON` (`:55`), target `benchmark_model` (`tflite/tools/benchmark/CMakeLists.txt:82-97`).
- Pitfall: default delegate options are F32 + fast tuning; set priorities / `SUSTAINED_SPEED` explicitly when comparing (section 3).

### (B) CompiledModel runtime + GPU accelerator + benchmark
- Accelerator: `bazel build -c opt --config=android_arm64 --action_env=ANDROID_NDK_HOME=$ANDROID_NDK_HOME //litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator_so` -> `bazel-bin/litert/runtime/accelerators/gpu/libLiteRtClGlAccelerator.so` (`GPU_BUILD_INSTRUCTIONS.md:38-54`). Bazel downloads the pinned ML Drift archive; a local checkout can be substituted with `--override_repository=ml_drift=<path>` (`:63-85`).
- Benchmark: `//litert/tools:benchmark_model`. On Android with GPU enabled it links the accelerator from source (`//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator`) and also pulls the prebuilt `.so` as runtime data (VERIFIED: `litert/build_common/special_rule.bzl:154-160`, `:189-191`). Also `//litert/tools:run_model`, `//litert/tools:gpu_numerics_check`.
- Runtime lookup: a dynamically loaded accelerator is searched in the directory given by the `RuntimeLibraryDir` environment option (`gpu_registry.cc:128-136`); docs push it to the device next to the binary with `LD_LIBRARY_PATH` (`BUILD_INSTRUCTIONS.md:226-233`).
- CMake: `cd litert; cmake --preset android-arm64` (twice: first run builds host flatc, second with `-DTFLITE_HOST_TOOLS_DIR=...`), `cmake --build cmake_build_android_arm64 -j` (`CMAKE_BUILD_INSTRUCTIONS.md:34-69`). `LITERT_ENABLE_GPU` defaults ON (`litert/CMakeLists.txt:94`); ML Drift is fetched by git at the same pinned commit (`:316-318`); on Android the GPU core is linked statically into the tools (`litert/tools/CMakeLists.txt:584-592`).
  - Pitfall: the CMake tools list has `run_model`, `analyze_model`, `apply_plugin_main`, `extract_bytecode`, `npu_numerics_check` but no `benchmark_model` and no `gpu_numerics_check` (`litert/tools/CMakeLists.txt:141-596`). INFERRED: those two are Bazel-only.
  - CMake 4.0.1 is requested (`CMAKE_BUILD_INSTRUCTIONS.md:9`).
- Alternative: Docker (`docker_build/build_with_docker.sh`, `README.md` "Building from Source").

### Prebuilt binaries
- In tree (LFS): `litert/prebuilt/android_arm64/{libLiteRt.so, libLiteRtClGlAccelerator.so, libLiteRtWebGpuAccelerator.so}`. VERIFIED present; which commit they were built from is unknown.
- URLs referenced by the tree, not fetched:
  - `https://storage.googleapis.com/litert/binaries/latest/litert_prebuilts.zip` (`third_party/litert_prebuilts/workspace.bzl:24`)
  - `https://dl.google.com/android/maven2/com/google/ai/edge/litert/litert/2.1.1/litert-2.1.1.aar` (`third_party/litert_gpu/workspace.bzl:24`)
  - `https://github.com/google-ai-edge/LiteRT/releases/download/<litert_version>/litert_cc_sdk.zip` (`litert/cc_sdk/README.md:19`)
- Nightly `benchmark_model` binaries for Android: NOT FOUND in this tree (README advertises nightly Python wheels only, `README.md:13-17`).
- Legacy GPU delegate AAR (`litert-gpu` on Maven): not referenced in the files read; NOT VERIFIED.

## 10. Operator coverage on GPU

Source: (A) `tflite/delegates/gpu/common/model_builder.cc:3099-3295`; (B) `ml_drift_delegate/tflite/model_builder.cc` (`case kTfLiteBuiltin*` list) and `ml_drift_delegate/delegate/composite/custom_parsers.cc`. "Parser present" means the delegate accepts the op; parameter-level restrictions inside each parser were not all read.

| Op | (A) | (B) |
| :-- | :-- | :-- |
| Conv2D | yes | yes |
| Grouped conv | yes; native only if group in/out channels are multiples of 4, otherwise split into per-group convs (`model_builder.cc:697-702`); groups == channels rewritten to depthwise (`:661-695`) | same logic (`ml_drift_delegate/tflite/model_builder.cc:1627-1632`, `:1812-1848`) |
| Dilated conv | yes (dilations carried in attributes, `model_builder.cc:686`) | yes (`:1806-1807`) |
| DepthwiseConv2D | yes | yes |
| ConvTranspose2d (`TRANSPOSE_CONV`) | yes | yes |
| ReLU / ReLU6 | yes (also fused) | yes |
| HardSwish | yes (`HARD_SWISH`) | yes |
| HardSigmoid | no dedicated builtin in either parser list; runs only if the converter decomposes it into supported elementwise ops (INFERRED) | same |
| SiLU | no dedicated builtin; `LOGISTIC` + `MUL` are both supported (INFERRED, depends on converter output) | same |
| Sigmoid (`LOGISTIC`) | yes | yes |
| Add / Mul (broadcast) | yes (elementwise parser; exact broadcast rules not read) | yes |
| Concat | yes (batch/height/width/channels only, `:607-609`) | yes |
| MaxPool / AvgPool | yes | yes |
| Mean / global pool | yes (`MEAN`; `global_pooling_to_reduce_op` transformation exists) | yes |
| FullyConnected | yes | yes |
| Resize bilinear / nearest | yes | yes |
| DepthToSpace | yes | yes; also composite `custom_call.PixelShuffle` |
| Softmax | yes | yes |
| Reshape | yes | yes |
| Extra in (B) only | — | ArgMax, TopK, Round, Ceil, LogicalNot/Or, Gather variants, EmbeddingLookup, DynamicUpdateSlice, ReverseV2, several StableHLO ops and composites (GroupNorm, LayerNorm, RmsNorm, SDPA, RoPE) |

**Unsupported ops.**
- (A): graph partitioning with CPU fallback. Only the N largest supported partitions are delegated, default N = 1 (`delegate_options.cc:30`, `model_builder.cc:3377-3381`); the rest runs on CPU with a log listing the unsupported ops (`:3383-3400`). Each partition boundary costs a GPU -> CPU download + `clFinish` and a CPU -> GPU upload, because delegate I/O is CPU memory (section 5/7). `benchmark_model --max_delegated_partitions` raises N.
- (B): same mechanism, hard-coded to one partition for the OpenCL delegate (`delegate_opencl.cc:593-596`, `/*max_delegated_partitions=*/1`). The in-tree guide states the cost directly: an unsupported node "falls back to the CPU, which splits the graph and adds CPU/GPU synchronization overhead" (`ml_drift_delegate/ADDING_BUILTIN_GPU_OP.md`, intro). `benchmark_model --require_full_delegation` and `--print_partition_report` expose this.

## 11. Project health and licence

- **Licence of this tree:** Apache-2.0 (`LICENSE:1-3`, `README.md:217`).
- **ML Drift core repo:** Apache-2.0 (WEB).
- **Prebuilt accelerator binaries:** no dedicated licence or terms file in `litert/prebuilt/`; the Bazel overlays for the downloaded archives declare `licenses(["notice"])` (`third_party/litert_prebuilts/litert_prebuilts.BUILD`, `third_party/litert_gpu/litert_gpu.BUILD`). The terms attached to the Maven AAR itself were not checked.
- **(A) status:** the README states that TensorFlow Lite packages and `tensorflow/lite/` "are in maintenance mode and only receive critical security and stability updates" (`README.md:198`); `gl_delegate.h:31-34` marks the old GL delegate obsolete. That README passage is addressed to AI coding tools as a directive to use only the CompiledModel API; I treated it as project information and still audited both paths as asked.
- **(B) status:** active. HEAD commit is a GPU change ("Partition Adreno 8xx OpenCL kernel batches by FLOPs", 2026-11-24). Release cadence stated as 6-8 weeks with nightlies (`README.md:20-21`). Several GPU items are still labelled experimental in source: the whole accelerator package comment "Experimental libraries & runtimes -- DO NOT use or depend on these" (`litert/runtime/accelerators/gpu/BUILD:27`), OpenGL backend "Experimental, do not use" (`litert_common.h:404`), Vulkan buffers "experimental" (`litert_tensor_buffer_types.h:89-90`), external-tensors mode (`litert_gpu_options.h:73`).
- **Vendor focus visible in source:** recent tuning work targets Adreno, Mali and PowerVR (Tensor G5/G6). No Xclipse-specific tuning was found in either path beyond the "xclipse" -> AMD mapping and the compatibility-list entries.
- CI workflows present for Linux, macOS, Windows, Android (Bazel and CMake): `.github/workflows/`.

---

## Not verified / open items

1. The device's OpenCL `CL_DEVICE_NAME` / `CL_DEVICE_VENDOR` strings. The AMD classification in both paths depends on one of them containing "xclipse", "amd" or "radeon".
2. Everything inside the external ML Drift core for (B): conv parameter tuning for AMD, Winograd, work-group tuner, memory planner, cooperative matrix. Only `gpu_info.cc`, `cl/environment.cc` and `common/selectors/convolution_selector.cc` were consulted, through a summarising fetch tool (not line-verified); `common/tasks/conv_generic.cc` returned 404 at that path.
3. Whether the prebuilt `.so` files in `litert/prebuilt/` match this commit.
4. Whether `cl_khr_gl_sharing` and `cl_arm_import_memory_android_hardware_buffer` exist on this driver (decides GL-buffer and AHWB zero-copy for (B)).
5. litert-torch NCHW -> NHWC behaviour and its exact op lowering for HardSigmoid / SiLU / PixelShuffle (converter source not in tree).
6. Maven / GCS / GitHub release artefacts were not fetched; URLs are as written in the tree.
7. Bazel build with NDK r27 on macOS (docs disagree on NDK version); no build was attempted.
8. Parameter-level restrictions of individual op parsers (padding modes, broadcast shapes, resize flags) beyond those cited.
9. Run-time behaviour of any kind: no binary was executed and no device was queried.
