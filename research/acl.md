# Arm Compute Library (ACL) v53.3.3 — OpenCL backend audit

Source: `frameworks/ComputeLibrary`, tag `v53.3.3`, commit `fdd4fee` (2026-12-01, "Update release version and SONAME for v53.3.3").
All paths below are relative to that tree. Read-only audit: nothing was built or run.

Tags: **VERIFIED** = I read the cited code. **INFERRED** = conclusion drawn from the cited code but not exercised (no build, no device run).

Scope note: the coordinator trimmed this audit to the headline check and questions 1, 2, 4, 5, 6, 9, 11. Questions 3, 7, 8, 10 carry only the facts collected before the trim and are marked PARTIAL.

---

## Headline: do the OpenCL backend and the graph API still exist?

- **OpenCL backend: PRESENT, not deprecated.** VERIFIED. Kernels in `src/gpu/cl/kernels/`, `src/core/CL/kernels/`, OpenCL C sources in `src/core/CL/cl_kernels/{common,nhwc,nchw}/`, runtime functions in `arm_compute/runtime/CL/functions/` (89 headers). `opencl` is a default-on scons option (`SConstruct:113`). No deprecation marker in the CL headers: `ARM_COMPUTE_DEPRECATED` appears only in `CLBatchToSpaceLayer.h` / `NEBatchToSpaceLayer.h` / `Macros.h`.
- **Graph API: PRESENT, not deprecated.** VERIFIED. `arm_compute/graph.h:27-29` is tagged `@publicapi`; sources in `src/graph/`; CL graph backend in `src/graph/backends/CL/`; 24 `examples/graph_*.cpp` programs.
- **Removed: Dynamic Fusion.** VERIFIED. No `dynamic_fusion` directory or symbol anywhere in the tree; the string survives only in `docs/user_guide/release_version_and_change_log.dox`.
- **Removed: the standalone `cl_*` operator examples.** VERIFIED. `examples/` holds only `cl_cache.cpp` and `cl_sgemm.cpp` on the CL side.
- **Positioning is Mali-only.** VERIFIED. `README.md:18` "optimized for Arm Cortex-A, Arm Neoverse and Arm Mali GPUs"; supported GPUs listed are Mali-G and Mali-T only (`README.md:59-61`). No Adreno/Xclipse/AMD/Samsung string exists in `src/` or `arm_compute/`.
- **NCHW is being phased out.** VERIFIED. `docs/user_guide/introduction.dox:42-44`: "Depecation Notice from 24.01: NCHW data format specific optimizations will gradually be removed"; users are expected to convert to NHWC.
- **In-tree changelog stops at v24.08.** VERIFIED. `docs/user_guide/release_version_and_change_log.dox:44` points to GitHub releases for anything later, so the tree cannot say what changed between 24.08 and 53.3.3.

---

## 1. PyTorch -> runnable model

- **Model-file importer (ONNX / TFLite / PyTorch): NOT AVAILABLE.** VERIFIED. A tree-wide search for `onnx|tflite|torch` finds no loader. The only hits are a provenance comment (`examples/graph_shufflenet.cpp:250`), a quantization comment (`examples/graph_ssd_mobilenet.cpp:561`), and `python/scripts/report-model-ops/`, which reads a `.tflite` file only to list its operators and emit a build-config JSON for a trimmed library (`python/scripts/report-model-ops/README.md:5-12`). It does not run models.
- **Intended way to run a network: hand-written C++ graph code.** VERIFIED. `examples/graph_mobilenet_v2.cpp:144-200` builds the network layer by layer with the stream frontend (`graph << InputLayer(...) << ConvolutionLayer(...) << BatchNormalizationLayer(...) << ActivationLayer(...)`), then `graph.finalize(common_params.target, config)` (`:96`) and `graph.run()` (`:104`).
- **Weights: one `.npy` file per tensor.** VERIFIED. `get_weights_accessor(data_path, "Conv_weights.npy", DataLayout::NCHW)` (`examples/graph_mobilenet_v2.cpp:145`); `utils/GraphUtils.h:483-494` returns a `NumPyBinLoader` when a path is given and a `DummyAccessor` (weights left uninitialised) when the path is empty.
- **Weight-extraction scripts are TensorFlow/Caffe only.** VERIFIED. `scripts/tf_frozen_model_extractor.py:25-31` (frozen `.pb` -> `.npy`, "pretty manual step thus it's not thoroughly tested"), `scripts/caffe_mnist_image_extractor.py`. No PyTorch script.
- **External runtimes (Arm NN, ExecuTorch, TFLite delegate, ONNX Runtime): not referenced as a model path in this tree.** VERIFIED. The only mention of Arm NN in docs is a profiler-conflict warning (`docs/user_guide/profiling.dox:83`). `Android.bp` and `scripts/arm_compute_library_nn_driver.go` exist for an AOSP build.

Consequence (INFERRED): a PyTorch model reaches ACL only by re-implementing its topology in C++ and exporting each weight tensor to `.npy`, or through a third-party runtime that is outside this repository.

---

## 2. GPU backends and GPU target detection

### Backends
- **OpenCL only.** VERIFIED. Graph targets are `NEON`, `CL`, `CLVK` (`arm_compute/graph/Types.h:108-114`).
- **Vulkan: NOT AVAILABLE as a native backend.** VERIFIED. `CLVK` is the same OpenCL backend pointed at a clvk platform: `src/graph/GraphManager.cpp:62-71` forces `Target::CL` and sets `CLBackendType::Clvk`; `src/runtime/CL/CLHelpers.cpp:98-108` just picks the platform whose name contains "clvk". Documented as experimental (`docs/user_guide/library.dox:457-459`).
- **OpenCL is loaded with `dlopen`, no link-time dependency.** VERIFIED. `src/core/CL/OpenCL.cpp:51` tries `libOpenCL.so`, `libGLES_mali.so`, `libmali.so`; Android fallback `libOpenCL-pixel.so`, `libOpenCL-car.so` (`:70`).

### Detection
VERIFIED. `CLDevice` reads `CL_DEVICE_NAME` and calls `get_target_from_name` (`arm_compute/core/CL/CLDevice.h:64-65`). That function matches only two regexes (`src/core/GPUTarget.cpp:134-137`):

```
std::regex mali_regex(R"(Mali-(([A-Za-z]+\d*)[\w-]*))");
std::regex immortalis_regex(R"(Immortalis-(([A-Za-z]+\d*)[\w-]*))");
```

and for anything else (`src/core/GPUTarget.cpp:145-151`):

```
if (!found_mali && !found_immortalis)
{
    ARM_COMPUTE_LOG_INFO_MSG_WITH_FORMAT_CORE("Can't find valid Arm® Mali™ GPU device name: %s. "
                                              "Target is set to default: %s", ...);
    return GPUTarget::FIFTHGEN;
}
```

So **an Xclipse 950 is classified as `GPUTarget::FIFTHGEN`, i.e. "latest Mali"**, not as a generic/unknown device. INFERRED for the device (its `CL_DEVICE_NAME` string is not in the tree); VERIFIED for the code path. The enum comment says this is deliberate: "The default/unrecognized Gpu will be the latest one and heuristics are using LATEST in their logic" (`arm_compute/core/GPUTarget.h:74-79`).

### What depends on the target (all VERIFIED)
| Heuristic | Where | Result for `FIFTHGEN` |
|---|---|---|
| GEMM kernel type | `src/runtime/CL/gemm/CLGEMMKernelSelection.h:55-57`, `CLGEMMDefaultTypeValhall.cpp:126-133` | Uses the **Mali-G1** table (`gemm_g1_configs`, `:96-102`) |
| GEMM block sizes (reshaped-only-RHS) | `src/gpu/cl/kernels/gemm/reshaped_only_rhs/ClGemmDefaultConfigReshapedRhsOnlyValhall.cpp:101-104` | **Mali-G1** configs (`configs_G1`, `:79-82`) |
| Direct conv block sizes / cl_image export | `src/runtime/heuristics/direct_conv/ClDirectConvKernelConfig.h:55-57`, `ClDirectConvDefaultConfigValhall.cpp:61-70` | Falls to `default:` -> **Mali-G78** config |
| Depthwise conv | `src/runtime/heuristics/dwc_native/ClDWCNativeKernelConfig.h:56-58`, `ClDWCNativeDefaultConfigValhall.cpp:61-70` | `default:` -> **Mali-G78** config |
| Conv method (NHWC, float) | `src/gpu/cl/operators/ClConv2d.cpp:49-65, 296-413` | Winograd if valid and IFM >= 8 and OFM > 8; direct conv in three cases (first layer, large-kernel or M==1 with large workload, OFM <= 8; kernel threshold 5); indirect conv never chosen (G77/G78 only, `:377`); otherwise GEMM |
| Default local work size | `src/core/CL/DefaultLWSHeuristics.cpp:30-92` | Small fixed tables keyed on kernel type and global work size (GEMM, direct, Winograd, depthwise); not target-dependent |
| `-cl-fast-relaxed-math` | `src/gpu/cl/kernels/ClDirectConv2dKernel.cpp:285-297` | Always added for NHWC direct conv on non-Bifrost targets |
| `-DUNROLL_WITH_PRAGMA` | `src/core/CL/CLCompileContext.cpp:287-290`, `:404-416` | Needs a Mali DDK version string matching `r([0-9]*)p[0-9]` >= 11 |
| Tuner key | `src/runtime/CL/CLTuner.cpp:108-109` | Config IDs are suffixed with the target string, here `"5th Gen"` |

All of these numbers were tuned on Mali hardware; none is measured for an AMD-derived GPU. They are defaults, not errors: every factory has a `FIFTHGEN` case, so no "Not supported GPU target" abort is reachable.

### Assumptions that could misbehave on a non-Mali driver
1. **Hard requirement on non-uniform work-group support.** VERIFIED. `CLCompileContext::generate_build_options` (`src/core/CL/CLCompileContext.cpp:276-285`):
   ```
   std::tie(ext_supported, ext_buildopts) = _device.is_non_uniform_workgroup_supported();
   if (ext_supported) { concat_str += ext_buildopts; }
   else { ARM_COMPUTE_ERROR("Non uniform workgroup size is not supported!!"); }
   ```
   On an OpenCL 3.0 device it is supported only if `CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT` is true (`arm_compute/core/CL/CLDevice.h:156-161`, `src/core/CL/CLHelpers.cpp:432-440`), and then every program is built with `-cl-std=CL3.0`. If the Xclipse driver reports false, **every kernel creation aborts**. Whether it reports true is not knowable from the tree.
2. **`cl_arm_matrix_multiply` path is gated, so safe.** VERIFIED. The G1 tables can return `RESHAPED_ONLY_RHS_MMUL` (`CLGEMMDefaultTypeValhall.cpp:279-337`) but only when `arm_matrix_multiply_supported()` is true (`src/gpu/cl/kernels/gemm/ClGemmHelpers.cpp:159, 186`); otherwise it falls back to the generic `RESHAPED_ONLY_RHS` kernel.
3. **Weights exported as `cl_image`** when `cl_khr_image2d_from_buffer` is present and `CL_DEVICE_IMAGE_PITCH_ALIGNMENT` is non-zero (`src/core/CL/CLHelpers.cpp:483-519`). Falls back to buffers otherwise. VERIFIED.
4. **Arm-only device queries** (`CL_DEVICE_SCHEDULING_CONTROLS_CAPABILITIES_ARM`, `src/core/CL/CLHelpers.cpp:463-473`) are tolerated: a failed query disables the feature. VERIFIED.
5. **First platform, first device, no vendor check.** VERIFIED. `src/runtime/CL/CLHelpers.cpp:96, 127-129`.

An override exists: `CLScheduler::set_target(GPUTarget)` (`src/runtime/CL/CLScheduler.cpp:62-65`) and an optional `heuristics.mlgo` file for GEMM heuristics (`arm_compute/graph/Types.h:103`, `src/graph/backends/CL/CLDeviceBackend.cpp:130-132`). VERIFIED.

---

## 3. Optimization inventory — PARTIAL (trimmed scope; only items already verified)

| Item | Status | Evidence |
|---|---|---|
| FP16 | PRESENT; requires `cl_khr_fp16` | `src/core/CL/CLCompileContext.cpp:261-264`, `src/core/CL/CLValidate.h:32-38` (62 call sites) |
| QASYMM8 / QASYMM8_SIGNED on GPU | PRESENT | `src/gpu/cl/kernels/ClDirectConv2dKernel.cpp:67-68`, `src/gpu/cl/operators/ClGemmConv2d.cpp:389-390`; quantized NHWC conv always uses GEMM (`ClConv2d.cpp:411-412`) |
| Winograd | PRESENT (3x3, 5x5, 7x7 and 1-D variants in NHWC) | `src/core/CL/CLHelpers.cpp:345-356` |
| Direct / GEMM / indirect conv | PRESENT | `src/gpu/cl/operators/ClConv2d.cpp:93-130` |
| 1x1 specialisation | PRESENT (GEMM skips im2col for 1x1 NHWC) | `src/gpu/cl/operators/ClGemmConv2d.cpp:216-219` |
| Depthwise kernel | PRESENT (NHWC native) | `src/core/CL/cl_kernels/nhwc/dwc_native_fp_nhwc.cl`, `dwc_native_quantized_nhwc.cl` |
| Conv + activation fusion | PARTIAL: direct conv fuses only for NHWC float, otherwise a separate activation kernel runs (`ClDirectConv2d.cpp:84-86, 102-108`); quantized GEMM conv fuses RELU / BOUNDED_RELU / LU_BOUNDED_RELU only (`ClGemmConv2d.cpp:300-337`), float GEMM conv keeps fusion on (`:222`); graph-level fusion list excludes SWISH and GELU (`src/graph/mutators/NodeFusionMutator.cpp:382-387`) | |
| Conv + BatchNorm folding | PRESENT in graph; skipped for grouped conv | `NodeFusionMutator.cpp:88-92, 422-425` |
| Build-option kernel variants | PRESENT (`-D` options per configuration; built programs cached by name + options) | `src/core/CL/CLCompileContext.cpp:173-192` |
| LWS tuning | PRESENT: `CLTunerMode` EXHAUSTIVE / NORMAL / RAPID, CSV file | `arm_compute/runtime/CL/CLTunerTypes.h:39-44`, `src/runtime/CL/CLTuner.cpp:298, 350`; times with `CL_PROFILING_COMMAND_START/END` (`:227-229`) |
| Program binary cache | PRESENT as API (`save_program_cache_to_file` / `restore_program_cache_from_file`, `src/runtime/CL/Utils.cpp:35-99`); among graph examples only `graph_alexnet.cpp:158-172` and `graph_inception_v4.cpp:184-198` call it, although every example accepts `--enable-cl-cache` | |
| Memory management | PRESENT (blob lifetime manager + pool) | `src/graph/backends/CL/CLDeviceBackend.cpp:209-222` |
| Layouts | NHWC and NCHW; buffers, with weights optionally exported to `cl_image` | `utils/CommonGraphOptions.cpp:152-155`, `ClDirectConv2dKernel.cpp:80-83, 125-131` |
| Flush / finish | Flush per enqueue, switching to chained flushes (1,2,4,8,16) after 100 enqueues; `sync()` = `clFinish` | `src/runtime/CL/CLScheduler.cpp:72-77, 214-248` |
| Non-uniform work-group | REQUIRED; hard error if absent | see section 2 |
| Dynamic shapes | not audited | |

---

## 4. Custom GPU op

### In-tree steps (VERIFIED against an existing operator, `Floor`)
1. OpenCL C source: `src/core/CL/cl_kernels/common/<op>.cl`.
2. Register it in three places:
   - kernel-name -> program map, `src/gpu/cl/ClKernelLibrary.cpp:169` (e.g. `{"floor_layer", "common/floor.cl"}` at `:258`);
   - embedded-source map, `ClKernelLibrary.cpp:483` (e.g. `:590-591`, `#include "./cl_kernels/common/floor.clembed"`);
   - scons embed list, `SConscript:450`.
3. Kernel class deriving `IClKernel`/`ICLKernel`: `src/gpu/cl/kernels/Cl<Op>Kernel.{h,cpp}` with `validate`, `configure` (build options, `create_kernel`, `configure_internal(win)`, `_config_id` for the tuner; pattern at `src/gpu/cl/kernels/ClActivationKernel.cpp:150-248`) and `run_op`.
4. Operator: `src/gpu/cl/operators/Cl<Op>.{h,cpp}`.
5. Runtime function: `arm_compute/runtime/CL/functions/CL<Op>.h`, `src/runtime/CL/functions/CL<Op>.cpp`, plus an include in `arm_compute/runtime/CL/CLFunctions.h` (`:66` for Floor).
6. Build list: add an entry under `gpu.operators` in `filelist.json` (`:442` for Floor: kernel, operator, function `.cpp`), consumed by `SConscript:634-636`. `Android.bp` is a generated second list (`scripts/generate_android_bp.py`).
7. If the graph API is used, one node touches all of: `NodeType` enum (`arm_compute/graph/Types.h:158`), node class (`arm_compute/graph/nodes/`, `src/graph/nodes/`), `Nodes.h` / `NodesFwd.h`, `INodeVisitor.h`, `TypePrinter.h`, `GraphBuilder` (`arm_compute/graph/GraphBuilder.h`), frontend layer (`arm_compute/graph/frontend/Layers.h`), `FunctionHelpers.h` / `ValidateHelpers.h`, and the closed `switch` statements in `src/graph/backends/CL/CLFunctionsFactory.cpp:232-350` and `CLNodeValidator.cpp`.
8. Tests (if upstreaming): reference implementation, fixture, test file (`docs/contributor_guide/adding_operator.dox:263-316`).

The contributor guide for this (`docs/contributor_guide/adding_operator.dox:84-109`) still names pre-refactor paths (`src/core/CL/kernels/CLReshapeLayerKernel.*`, `src/core/CL/CLKernelLibrary.cpp`).

### Out-of-tree
- **Kernel compilation from user source: possible through public API.** VERIFIED. `CLCompileContext::create_kernel(kernel_name, program_name, program_source, kernel_path, build_options_set, is_binary)` is public (`arm_compute/core/CL/CLCompileContext.h:257-262`), and `CLScheduler::queue()` / `ICLTensor::cl_buffer()` expose the queue and buffers (`src/runtime/CL/CLScheduler.cpp:41-45`, `arm_compute/core/CL/ICLTensor.h:70`).
- **Kernel base class is not an installed header.** VERIFIED. `ICLKernel` lives in `src/core/CL/ICLKernel.h`; the install step copies only `arm_compute/`, `support/`, `utils/`, `include/*` (`SConstruct:654-658`). `CLScheduler::enqueue` takes an `ICLKernel&` (`arm_compute/runtime/CL/CLScheduler.h:101`), so a scheduler-integrated (tunable, profiled) kernel needs the source tree on the include path.
- **The name-based helper is closed.** VERIFIED. `create_kernel(ctx, kernel_name, build_opts)` resolves the name through the static const map (`src/core/CL/CLHelpers.cpp:442-453`, `ClKernelLibrary.cpp:983-996`).
- **Graph custom node out-of-tree: NOT AVAILABLE.** VERIFIED. `CLFunctionFactory::create` is a closed `switch` returning `nullptr` by default (`CLFunctionsFactory.cpp:348-349`); there is no node/function registration hook.

### Effort rating: **HIGH** (in-tree, with graph), **MEDIUM** (function-level only, no graph)
Reasons: 6-7 files plus three registration lists for a function-level op; roughly ten more touchpoints for a graph node; OpenCL C must be written against ACL's macro layer (`helpers.h`, `tile_helpers.h`); the result is a fork of the library that must be rebased; the how-to document is out of date.

---

## 5. Zero-copy / external memory

- **Import a user `cl::Buffer` as tensor storage: PRESENT.** VERIFIED. `arm_compute/runtime/CL/CLTensorAllocator.h:116-130`:
  ```
  /** Import an existing memory as a tensor's backing memory
   * @warning memory should have been created under the same context that Compute Library uses.
   * @warning memory is expected to be aligned with the device requirements.
   * @warning tensor shouldn't be memory managed.
   * @warning ownership of memory is not transferred.
   * @warning memory must be writable in case of in-place operations
   * @warning padding should be accounted by the client code.
   */
  Status import_memory(cl::Buffer buffer);
  ```
  Implementation checks non-null, `CL_MEM_SIZE >= total_size`, same context, and no memory group (`src/runtime/CL/CLTensorAllocator.cpp:176-187`).
- **Sharing a context with the application: PRESENT.** VERIFIED. `CLScheduler::init(cl::Context, cl::CommandQueue, const cl::Device&, ICLTuner*, CLGEMMHeuristicsHandle*, CLBackendType)` (`arm_compute/runtime/CL/CLScheduler.h:119-124`) and `default_init_with_context(cl::Device&, cl::Context&, ...)` (`:80-83`).
- **`cl_arm_import_memory`: symbol loaded, no library wrapper.** VERIFIED. `clImportMemoryARM` is resolved via `clGetExtensionFunctionAddressForPlatform` (`src/core/CL/OpenCL.cpp:223`, wrapper at `:1238-1246`). The library never calls it. The only use is in a unit test that imports host `malloc` memory with `CL_IMPORT_TYPE_HOST_ARM` and then hands the resulting `cl::Buffer` to `import_memory` (`tests/validation/CL/UNIT/TensorAllocator.cpp:53-63, 208-241`; a second test does the same for an mmapped file, `:270`).
- **dma-buf / AHardwareBuffer import helper: NOT AVAILABLE.** VERIFIED. `CL_IMPORT_TYPE_DMA_BUF_ARM` and `CL_IMPORT_TYPE_ANDROID_HARDWARE_BUFFER_ARM` are defined only in the bundled Khronos header (`include/CL/cl_ext.h:1843, 1845`); no ACL source or test references them.
- **Graph API import: NOT AVAILABLE.** VERIFIED. Graph tensors are created and allocated by the backend (`src/graph/backends/CL/CLTensorHandle.cpp:34-42`); graph I/O goes through `ITensorAccessor`, which maps the tensor, calls the accessor, and unmaps (`src/graph/Tensor.cpp:83-104`). No import entry point in `arm_compute/graph/ITensorHandle.h`.
- **Mapping: PRESENT.** VERIFIED. `CLTensor::map(bool blocking = true)` / `unmap()` (`arm_compute/runtime/CL/CLTensor.h:79, 86`), implemented with `enqueueMapBuffer(..., CL_MAP_READ | CL_MAP_WRITE, ...)` (`src/runtime/CL/CLMemoryRegion.cpp:92-97`). Default allocation tries fine-grain SVM, then coarse SVM, then `CL_MEM_ALLOC_HOST_PTR` buffers (`src/runtime/CL/CLTensorAllocator.cpp:46-63`).
- **C API (`Acl*`): import is a stub on OpenCL.** VERIFIED. `AclTensorImport(AclTensor, void *handle, AclImportMemoryType)` (`arm_compute/AclEntrypoints.h:165`) supports only `AclHostPtr` (`arm_compute/AclTypes.h:189-192`), and the CL implementation discards its arguments and returns success (`src/gpu/cl/ClTensor.cpp:77-83`). `AclGetClMem`, `AclSetClContext`, `AclSetClQueue` exist (`arm_compute/AclOpenClExt.h:78, 102, 111`).

Caveat (VERIFIED): the caller owns padding. ACL kernels may require tensor padding (e.g. `update_padding_for_cl_image`, `src/gpu/cl/kernels/gemm/ClGemmHelpers.cpp:100-119`), and `import_memory` only checks total size.

---

## 6. Built-in profiling

### (a) Benchmark tooling
- **Test/benchmark framework: PRESENT.** VERIFIED. `tests/framework/`; options `--instruments`, `--iterations`, `--log-format`, `--log-file`, `--log-level`, `--json-file`, `--pretty-file`, `--pretty-console` (`tests/framework/command_line/CommonOptions.cpp:41-98`); JSON and pretty printers (`tests/framework/printers/`).
- **Benchmark wrappers for every example: PRESENT.** VERIFIED. scons option `benchmark_examples=1` (`tests/SConscript:34`) builds `benchmark_<example>` for each `examples/graph_*.cpp` (`tests/SConscript:319-328`) around `tests/benchmark_examples/RunExample.cpp`. Example arguments pass through `--example_args=arg0,arg1,...` (`RunExample.cpp:99-100`).
- **`arm_compute_benchmark` operator suite: nearly empty.** VERIFIED. `tests/benchmark/` contains only `CL/Scale.cpp`, `NEON/Scale.cpp` and two fixtures.
- **Graph example flags.** VERIFIED. `--target`, `--type` (F16/F32/QASYMM8/QASYMM8_SIGNED), `--layout`, `--threads`, `--batches`, `--enable-tuner`, `--tuner-mode`, `--tuner-file`, `--enable-cl-cache`, `--fast-math`, `--mlgo-file`, `--data`, `--image`, `--labels` (`utils/CommonGraphOptions.cpp:119-185`). Plain examples (non-`benchmark_`) do not time anything (`utils/Utils.cpp:89-101`).

### (b) Per-kernel GPU time
- **OpenCL event timer: PRESENT.** VERIFIED. `tests/framework/instruments/OpenCLTimer.cpp`:
  - recreates the scheduler queue with `CL_QUEUE_PROFILING_ENABLE` (`:65-70`);
  - intercepts `clEnqueueNDRangeKernel` and stores each event (`:100-140`);
  - reports `end - start` from `CL_PROFILING_COMMAND_START` / `CL_PROFILING_COMMAND_END` per kernel (`:198-214`);
  - entry name is `<graph node name>/<CL kernel function> GWS[x,y,z] LWS[x,y,z] #<n>` (`:110-119, 150, 202`).
  - Enable with `--instruments=OPENCL_TIMER` / `OPENCL_TIMER_US` / `OPENCL_TIMER_MS` / `OPENCL_TIMER_S`; `OPENCL_TIMESTAMPS*` gives raw queued/submit/start/end; `OPENCL_MEMORY_USAGE*` reports allocations (`tests/framework/instruments/Instruments.cpp:74-91`).
  - Output: console pretty-print or JSON file via the framework printers.
- **Perfetto tracer built into the library: PRESENT (new), GPU part experimental.** VERIFIED.
  - Build flags `profile=1 profile_level={0,1,2} profile_mode={kInProcessBackend,kSystemBackend} profile_size=...` (`SConstruct:95-99, 258-264`; forces C++17).
  - Level 1 creates an `OpenCLClock` at scheduler init and, at each `CLScheduler::sync()`, converts the collected event timestamps into `GPU::Queue`, `GPU::Flush`, `GPU::Run` spans (`src/runtime/CL/CLScheduler.cpp:72-77, 188`; `src/common/utils/profile/acl_profile.cpp:71-195`).
  - Output: `acl.pftrace` written to the current directory at process exit (`acl_profile.cpp:57-68`), viewable in the Perfetto UI.
  - Documented limits (`docs/user_guide/profiling.dox:80-84`): GPU tracing is "Experimental", incompatible with system mode, and GPU spans are projected onto the CPU timeline assuming the CPU is blocked in `sync()`.
- **Mali hardware counters (`MALI` instrument): Mali-only.** VERIFIED. Needs `mali=1` at build time and a Mali driver (`tests/framework/SConscript:34`, `docs/user_guide/tests.dox:356`).

### (c) CPU time
- **`WALL_CLOCK_TIMER[_MS|_S]`: PRESENT.** VERIFIED. Wall time of the whole timed region (`tests/framework/instruments/Instruments.cpp:41-47`).
- **`SCHEDULER_TIMER[_MS|_S]`: PRESENT.** VERIFIED. Replaces the CPU scheduler with an interceptor and wall-clocks each scheduled CPU kernel, prefixed with the graph node name (`tests/framework/instruments/SchedulerTimer.cpp:87-111, 161-211, 257-287`). It measures CPU (`ICPPKernel`) kernels only.
- **`PMU`: PRESENT** behind `pmu=1`; reads kernel PMU events (`tests/framework/SConscript:33`, `docs/user_guide/tests.dox:354`).
- **Perfetto level 0: PRESENT.** VERIFIED. About 870 `ARM_COMPUTE_TRACE_EVENT` call sites, all in CPU code (`src/cpu/`, `src/runtime/NEON/`); on the CL side only `CLScheduler.cpp` is instrumented.
- **A single "CPU time spent driving the GPU" figure: NOT AVAILABLE.**

---

## 7. Timed region of the benchmark tooling — PARTIAL (facts already collected)

VERIFIED. The framework times `do_run()` + `do_sync()` and skips iteration 0 when `--iterations > 1` (`tests/framework/Framework.cpp:405-427`):

```
if (_num_iterations == 1 || i != 0) { profiler.start(); }
...
test_case->do_run();
test_case->do_sync();
if (_num_iterations == 1 || i != 0) { profiler.stop(_print_iterations ? i : -1); }
```

For benchmark examples `do_run()` is `g_example->do_run()` = `graph.run()` and `do_sync()` is the empty default (`tests/benchmark_examples/RunExample.cpp:75-81`, `tests/framework/TestCase.h:48`). `graph.run()` runs `GraphManager::execute_graph` (`src/graph/GraphManager.cpp:132-148`), which per iteration:
1. calls input accessors — map, fill, unmap (`src/graph/Tensor.cpp:83-104`);
2. runs all tasks;
3. calls output accessors — blocking map, read, unmap — then `sync_backends()` -> `CLScheduler::sync()` -> `_queue.finish()` (`src/graph/detail/ExecutionHelpers.cpp:261-274`, `src/runtime/CL/CLScheduler.cpp:72-77`).

So the wall-clock region **includes input upload, output readback and a blocking `clFinish`**. With no `--data`/`--image`, the input/output accessors are `DummyAccessor`s whose `access_tensor_data()` returns false, so no map happens (`utils/GraphUtils.cpp:168-171`, `utils/GraphUtils.h:531, 563`) and the region is tasks + `clFinish`. Graph setup, kernel compilation and weight loading are in `do_setup()`, outside the timed region (`Framework.cpp:403`).

---

## 8. Built-in validation — PARTIAL

VERIFIED. scons `validation_tests=1` builds `arm_compute_validation` from `tests/validation/CL/**` against C++ reference implementations in `tests/validation/reference/` (`tests/SConscript:137-142, 220-231`). Documented invocation: `LD_LIBRARY_PATH=. ./arm_compute_validation --mode=precommit --filter="^CL.*"` (`docs/user_guide/tests.dox:372`). `validate_examples=1` adds `validate_graph_convolution` etc. (`tests/SConscript:247-282`). On-device procedure not audited further.

---

## 9. Android arm64 build recipe

### Build systems
- **scons: the only one that builds OpenCL.** VERIFIED.
- **CMake and Bazel: CPU only.** VERIFIED. `README.md:90` "Bazel and CMake builds are experimental CPU only builds"; `docs/user_guide/how_to_build_and_run_examples.dox:428` "The build is CPU only, not including OpenCL support. Only Linux environment is targeted for now"; zero occurrences of "opencl" in `CMakeLists.txt`, `src/CMakeLists.txt`, `BUILD.bazel`, `src/BUILD.bazel`.
- **`Android.bp`** (Soong, AOSP tree builds) includes the CL sources. VERIFIED, not relevant for an NDK build.

### Commands (INFERRED: assembled from the documented recipe and SConstruct; not executed)
Documented baseline (`docs/user_guide/how_to_build_and_run_examples.dox:224-234, 254`): add the NDK's `toolchains/llvm/prebuilt/<host>/bin` to `PATH`, then

```
export PATH=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin:$PATH
CC=clang CXX=clang++ scons -j8 \
    os=android arch=arm64-v8.2-a build=cross_compile \
    toolchain_prefix=llvm- compiler_prefix=aarch64-linux-android21- \
    opencl=1 neon=1 embed_kernels=1 \
    examples=1 benchmark_examples=1 validation_tests=1 \
    debug=0 asserts=0 Werror=0 \
    build_dir=android-arm64-cl
```

Outputs under `build/android-arm64-cl/`: `libarm_compute-static.a`, `libarm_compute.so`, `libarm_compute_graph-static.a` (`SConscript:776, 790, 800`), `graph_*` examples (`examples/SConscript:74-87`), `benchmark_graph_*` (`tests/SConscript:319-328`), `arm_compute_validation`. For the Perfetto tracer add `profile=1 profile_level=1` (`docs/user_guide/profiling.dox:52-59`).

Why these arguments:
- `toolchain_prefix` / `compiler_prefix`: scons defaults to `aarch64-linux-android-` for everything (`SConstruct:428-429`) and derives `AR`/`RANLIB` from `toolchain_prefix` (`:451-452`), while the compilers take `compiler_prefix` (`:447-448`). The docs' own workaround sets only `toolchain_prefix=aarch64-linux-android21-` (`how_to_build...dox:230`), which makes `AR` = `aarch64-linux-android21-ar`. The split shown above (archiver `llvm-ar`, compiler `aarch64-linux-android21-clang++`) is my reading of `SConstruct:410-452`; it is the part most likely to need adjustment.
- `arch=arm64-v8.2-a` adds `-march=armv8.2-a+fp16` and `ARM_COMPUTE_ENABLE_FP16` for the CPU side (`SConstruct:392-398`). `arch=arm64-v8.2-a-sve2` is also accepted (`:103, 386-387`).
- `neon=1` is needed for the graph validate examples and CPU fallback kernels (`tests/SConscript:266`); default is `neon=0` (`SConstruct:114`).
- Android links with `-pie -static-libstdc++ -ldl` (`SConstruct:538-540`); examples link the static libraries on Android (`examples/SConscript:38-44`).

### Pitfalls
- Tested toolchains in the docs are **NDK r20b, r23b, r26d** (`how_to_build...dox:210-213`, `introduction.dox:68, 73`). NDK r27 is not mentioned. VERIFIED.
- macOS as a cross-compile host is not documented (macOS appears only as a native CPU target, `how_to_build...dox:321-325`). VERIFIED.
- `Werror=1` is the default (`SConstruct:110`); a newer clang than the tested ones may need `Werror=0`. INFERRED.
- OpenCL requires C++ exceptions (`SConstruct:241-244`) and cannot be built `standalone=1` (`SConstruct:568-572`). VERIFIED.
- `embed_kernels=0` makes the library read `.cl` files from `./cl_kernels/` at run time (`src/runtime/CL/CLScheduler.cpp:134, 152`). VERIFIED.
- Docs recommend static linking on Android and `--whole-archive` for the graph library (`how_to_build...dox:285-286`). VERIFIED.
- Static library rename in progress: `README.md:1-6` says `libarm_compute-static.a` becomes `libarm_compute.a` in prebuilt binaries from Jan 2026, while `SConscript:776` still builds `arm_compute-static`. VERIFIED.
- Build time / binary size: not stated in the tree.

### Prebuilt binaries
- The tree says prebuilt binaries are on the GitHub releases page (`README.md:43-44`) and lists Android armv8a / armv8.2-a / armv8.2-a-sve builds made with NDK r20b / r23b (`docs/user_guide/introduction.dox:91-101`). VERIFIED as a statement in the tree.
- Whether Android + OpenCL assets actually exist for v53.3.3: **not checked** (no web lookup performed).

---

## 10. Operator coverage on GPU — PARTIAL (facts already collected)

VERIFIED from `arm_compute/runtime/CL/functions/` and `src/graph/backends/CL/CLFunctionsFactory.cpp:232-350`:

| Op | CL function | Graph node |
|---|---|---|
| Conv2d | `CLConvolutionLayer` | yes |
| Dilated conv | yes, forced to GEMM (`ClConv2d.cpp:266-269`) | yes |
| Grouped conv | **NCHW only** ("Grouping (num_groups != 1) with NHWC data layout is not supported", `ClConv2d.cpp:142-143`); not with QASYMM8 (`ClGemmConv2d.cpp:400-401`) | yes (`GroupedConvolutionMutator`) |
| Depthwise | `CLDepthwiseConvolutionLayer` | yes |
| ConvTranspose2d | `CLDeconvolutionLayer` | yes |
| BatchNorm | `CLBatchNormalizationLayer` | yes |
| ReLU / ReLU6 / Sigmoid / HardSwish | `CLActivationLayer` (`RELU`, `BOUNDED_RELU`, `LOGISTIC`, `HARD_SWISH`) | yes |
| **SiLU (SWISH)** | **NOT AVAILABLE on CL**: enum value exists (`arm_compute/function_info/ActivationLayerInfo.h:64`) but the kernel builds with `-DACT=swish` (`ClActivationKernel.cpp:154`) and no `swish_op` macro exists in `src/core/CL/cl_kernels/activation_float_helpers.h` (only `hard_swish_op`, `:34`); not in the CL test dataset (`tests/datasets/ActivationFunctionsDataset.h:46-61`). Absence of the macro is VERIFIED; the resulting kernel build failure is INFERRED. | |
| Add / Mul | `CLArithmeticAddition`, `CLPixelWiseMultiplication` | yes (Eltwise: Add, Sub, Mul, Max, Div) |
| Concat | `CLConcatenateLayer` | yes |
| Max/Avg pool | `CLPoolingLayer` | yes |
| FullyConnected | `CLFullyConnectedLayer` | yes |
| Scale (resize) | `CLScale` | yes (`ResizeLayer`) |
| DepthToSpace | `CLDepthToSpaceLayer` | yes |
| Softmax | `CLSoftmaxLayer` | yes |
| Flatten / Reshape | `CLFlattenLayer`, `CLReshapeLayer` | yes |

Broadcast semantics, global pooling and interpolation modes were not audited.

**Automatic CPU fallback in the graph API: NOT AVAILABLE.** VERIFIED. The whole graph is forced to one target (`src/graph/GraphManager.cpp:59-78`); a node that fails validation aborts (`src/graph/detail/ExecutionHelpers.cpp:50-51`). The only CPU code under the CL target is two hard-wired nodes, `DetectionOutputLayer` and `DetectionPostProcessLayer`, wrapped with map/unmap (`CLFunctionsFactory.cpp:87-123, 267-272`).

---

## 11. Project health and license

- **License: MIT.** VERIFIED. `LICENSES/MIT.txt`; `README.md:121` "The software is provided under MIT license"; REUSE metadata in `REUSE.toml`.
- **Third-party** (VERIFIED, `README.md:123-138`, `LICENSES/`, `third_party/REUSE.toml`):
  - Khronos OpenCL headers (`include/CL/`): Apache-2.0
  - `half` (`include/half/`): MIT
  - `libnpy` (`include/libnpy/`): MIT
  - `stb` image (`include/stb/`): MIT / public domain, used under MIT
  - KleidiAI (`third_party/kleidiai/`): Apache-2.0; pulls GoogleTest (BSD-3-Clause) and Google Benchmark (Apache-2.0) for its own tests
  - Perfetto SDK (`third_party/perfetto/`): Apache-2.0, compiled in only with `profile=1`
- **Activity.** VERIFIED. Tag commit dated 2026-12-01; copyright ranges run to 2026 (`REUSE.toml`). Contributions require DCO sign-off (`README.md:103-110`); support via GitHub issues and the `acl-dev` mailing list (`README.md:112-115`).
- **Direction of investment.** INFERRED. New material in this version is CPU-side (KleidiAI, SME2, about 870 CPU trace points) while the GPU side lost Dynamic Fusion and the operator examples, and `tests/benchmark/` has shrunk to a single operator.
- Release cadence after v24.08: not in the tree (`release_version_and_change_log.dox:44`); not looked up.

---

## Not verified

1. Nothing was built or run: the scons command line for NDK r27 on macOS, in particular the `toolchain_prefix`/`compiler_prefix` split, is untested.
2. The Xclipse 950's `CL_DEVICE_NAME` string, and whether its driver reports `CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT = CL_TRUE` (ACL aborts if not), supports `cl_khr_image2d_from_buffer`, or accepts `-cl-std=CL3.0` / `-cl-fast-relaxed-math` with ACL's kernels.
3. Performance of the Mali-tuned defaults on Xclipse.
4. That using `SWISH` on CL fails at kernel build (deduced from the missing macro).
5. Existence of prebuilt Android/OpenCL binaries for v53.3.3 and the release cadence (no web lookup).
6. Questions 3, 7, 8, 10 are partial; dynamic-shape handling, broadcast rules, global pooling, resize modes and the on-device validation procedure were not audited.
