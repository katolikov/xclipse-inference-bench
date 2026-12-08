# ExecuTorch v1.6.0 — Vulkan backend source audit

- Tree: `frameworks/executorch`, commit `4776f71` (2026-11-03), tags `v1.6.0`, `v1.6.0-rc4`; `version.txt` = `1.6.0`.
- Method: source reading only. Nothing was built, exported or run; no device was touched.
- Paths are relative to the repo root. `VK/` abbreviates `backends/vulkan/`.
- Tags: **VERIFIED** = I read the cited code/doc in this tree. **INFERRED** = deduction from that code, or a statement that depends on something outside the tree (torch decompositions, driver behaviour, an un-run build).
- Submodules are not initialised, so `VK/third-party/{Vulkan-Headers,volk,VulkanMemoryAllocator}` are empty directories; nothing inside them could be read.

---

## 1. PyTorch -> runnable model

**Flow**

- VERIFIED. Documented minimal script (`docs/source/backends/vulkan/vulkan-overview.md:63-87`):

```python
import torch, torchvision.models as models
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import to_edge_transform_and_lower

model = models.mobilenet_v2(weights="DEFAULT").eval()
sample_inputs = (torch.randn(1, 3, 224, 224),)
ep = torch.export.export(model, sample_inputs)
prog = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner()]).to_executorch()
with open("mv2_vulkan.pte", "wb") as f:
    prog.write_to_file(f)
```

- VERIFIED. Ready-made CLI: `python -m examples.vulkan.export -m mv2 -o . [-fp16] [-d] [-b] [-t] [--small_texture_limits] [--skip_memory_planning] [-r etrecord] [--save_inputs]` (`examples/vulkan/export.py:150-233`). `-b` writes a `.bpte`, `-t` runs the lowered program through pybindings and compares to eager PyTorch.
- VERIFIED. CPU fallback pairing recommended by the in-tree wiki: `partitioner=[VulkanPartitioner(), XnnpackPartitioner()]` (`.wiki/rules/vulkan-backend.md:11`).

**`VulkanPartitioner` constructor** (`VK/partitioner/vulkan_partitioner.py:403-411`): `compile_options`, `operator_blocklist`, `operator_allowlist`, `nn_module_blocklist`, `nn_module_allowlist`, `op_features_overrides`. VERIFIED.

**`compile_options` keys that exist in this tree** (all VERIFIED)

| Key | Type | Effect | Evidence |
|---|---|---|---|
| `force_fp16` | bool | All fp32 tensors serialised as FLOAT16; I/O staging stays fp32 | `VK/vulkan_preprocess.py:125-126,178`; `VK/serialization/vulkan_graph_builder.py:258-279` |
| `require_dynamic_shapes` | bool | Partitioner rejects ops without `supports_resize`; runtime sets `expect_dynamic_shapes` | `vulkan_partitioner.py:341-343,479`; `VK/runtime/VulkanBackend.cpp:187-194` |
| `storage_type_override` | `VkStorageType` enum | Default storage (default `TEXTURE_3D`) | `vulkan_preprocess.py:108-111,171-173` |
| `memory_layout_override` | `VkMemoryLayout` enum | Default layout (default `TENSOR_WIDTH_PACKED`) | `vulkan_preprocess.py:112-115,174-176` |
| `texture_limits` | 3-tuple | Max texture extents used by partitioner/tagging. Default `(16384, 16384, 2048)` | `vulkan_partitioner.py:379-394,467-472`; `VK/utils.py:664` |
| `small_texture_limits` | bool | Uses `(2048, 2048, 2048)` | `VK/utils.py:668`; `vulkan_preprocess.py:161-164` |
| `buffer_limit` | int | Read (default 128M elements) and stored, but no check uses it | `vulkan_partitioner.py:83,473`; `VK/utils.py:669,780` (helper `within_buffer_limit` has no caller in non-test code) |
| `skip_bool_tensors` | bool | Keep ops touching bool tensors off GPU | `vulkan_partitioner.py:155-156,480` |
| `downcast_64_bit` | bool (default True) | int64/float64 -> 32-bit inside the delegate | `vulkan_partitioner.py:285-294,486`; `vulkan_graph_builder.py:258-262` |
| `skip_tag_memory_metadata` | bool | Skip storage/layout tagging pass (debug) | `vulkan_preprocess.py:232-243` |
| `skip_memory_planning` | bool | Skip memory aliasing (debug) | `vulkan_preprocess.py:250-264` |
| `alias_buffer_mutations` | bool | Passed to graph builder | `vulkan_preprocess.py:134-135,179,273` |
| `external_constants_max_data_bytes` | positive int | Externalise constants into named data | `vulkan_partitioner.py:356-369`; `vulkan_preprocess.py:276-285` |
| `warmup_execute_after_compile` | bool | Runtime runs the graph once at load | `VulkanBackend.cpp:195-200`; `VK/runtime/graph/ComputeGraph.cpp:1230-1234` |

- VERIFIED. Option values that are not `bool`, `VkStorageType`/`VkMemoryLayout` enum instances, `texture_limits`, or `external_constants_max_data_bytes` are silently dropped (`vulkan_partitioner.py:371-396`, "Unhandled options are ignored"). The wiki example `"memory_layout_override": "channels_packed"` (`.wiki/backends/vulkan/overview.md:56`) passes a string and is therefore a no-op.

**Preprocess passes applied to the delegated subgraph** (`vulkan_preprocess.py:186-209`, VERIFIED): `AddmmToLinearTransform`, `FuseBatchNormPass`, `InsertDtypePromotionPass`, `FusePatternsPass`, `Conv1dAsConv2dPass`, `FuseClampPass`, `RemoveRedundantOpsTransform`, `FuseQuantizedOpsTransform`, `FoldQDQPass`, `SqueezeUnsqueezeInputs`, `FuseViewCopyTransform`, `ViewCopyToSqueezeUnsqueezePass`; then `insert_prepack_nodes`, `TagMemoryMetaPass`, `ConstraintBasedSymShapeEvalPass`, `MemoryPlanningPass` (`:215-266`).

**Version requirements stated in the tree** (VERIFIED)

- Python `>=3.11,<3.16` (`pyproject.toml:60`).
- `torch==2.15.0` (`torch_pin.py:1`, `setup.py:1145`); `torchao>=0.18.0` (`pyproject.toml:66`).
- Vulkan SDK 1.4.341.1 or newer for `glslc` (`docs/source/backends/vulkan/vulkan-overview.md:28-29`). INFERRED: needed only to build the runtime (shaders are compiled by CMake), not to export.
- Whether the PyPI wheel contains everything needed for Vulkan export: the tree is inconsistent. `examples/vulkan/README.md:60-61` says only that the Vulkan *runtime* is not in the pip package; `.wiki/rules/vulkan-backend.md:23` says to export from a source install because pip may lack `et_vk.*` custom ops. Not verified by running.

**Friction for CNNs**

- VERIFIED. 2D convolution is delegated only when batch == 1 (`VK/op_registry.py:914-918`); runtime also throws for batch > 1 (`VK/runtime/graph/ops/impl/convolution/conv2d/Conv2dDirect.cpp:351-354`).
- VERIFIED. No runtime CPU fallback inside a delegate: an op that was partitioned but fails at load aborts the method (`VulkanBackend.cpp:480` `ET_CHECK_MSG(VK_HAS_OP...)`; `.wiki/rules/vulkan-backend.md:11,15`).
- VERIFIED. Default texture limit X/Y = 16384 exceeds this device's `maxImageDimension3D` = 8192, and release builds do not check extents at runtime (check is under `#ifdef VULKAN_DEBUG`, `VK/runtime/api/containers/Tensor.cpp:632-650`). The wiki tells users to set `texture_limits` to the device limit (`.wiki/rules/vulkan-backend.md:19`).
- VERIFIED. Transposed conv with dilation > 1 is not rejected by the partitioner (`op_registry.py:910-926`) but throws at graph build (`Conv2dDirect.cpp:150-157`).
- INFERRED (code reading, not run). Grouped 1x1 convolutions that are not depthwise are routed to the pointwise path, which ignores `groups`: `get_conv2d_method` returns `Pointwise` for any 1x1 kernel without testing groups (`.../conv2d/Conv2d.cpp:55-71`), `conv2d_pw_impl` takes no groups argument (`.../conv2d/Conv2dPW.cpp:215-256`), and the shader loops over all input channels (`VK/runtime/graph/ops/glsl/convolution/conv2d/conv2d_pw_tiled.glsl:148-174`). Grouped 3x3 goes through the direct shader, which does handle groups. Worth a numeric check if the team's models use grouped pointwise convs.
- VERIFIED. Upsample ops have no `supports_resize`, so they leave the GPU when `require_dynamic_shapes` is set (`op_registry.py:1668-1678`).

---

## 2. GPU backends on Android; device detection

- VERIFIED. Backends dir contains `vulkan`, `webgpu`, `native` (a separate "native Vulkan engine", `EXECUTORCH_BUILD_NATIVE_VULKAN`, `tools/cmake/preset/default.cmake:181-188`), plus vendor delegates (out of scope). There is no OpenCL or OpenGL ES backend directory (`ls backends`). `backends/native` was not audited.
- VERIFIED. Target requirement: Vulkan 1.1 (`vulkan-overview.md:24`; instance `apiVersion = VK_API_VERSION_1_1`, `VK/runtime/vk_api/Runtime.cpp:91`).
- VERIFIED. Adapter choice: highest-priority compute-capable physical device (discrete > integrated > virtual > other > CPU), overridable by env `ETVK_DEVICE_INDEX` (`Runtime.cpp:247-302`).

**Classification is by lower-cased device name only; vendorID is never read** (VERIFIED, `VK/runtime/vk_api/Device.cpp:26-39,158-165`):

```cpp
DeviceType determine_device_type(const std::string& device_name) {
  if (device_name.find("adreno") != std::string::npos) {
    return DeviceType::ADRENO;
  } else if (device_name.find("swiftshader") != std::string::npos) {
    return DeviceType::SWIFTSHADER;
  } else if (device_name.find("nvidia") != std::string::npos) {
    return DeviceType::NVIDIA;
  } else if (
      device_name.find("mali") != std::string::npos ||
      device_name.find("immortalis") != std::string::npos) {
    return DeviceType::MALI;
  }
  return DeviceType::UNKNOWN;
}
```

"Samsung Xclipse 950" -> `"samsung xclipse 950"` -> `DeviceType::UNKNOWN`. A grep of `VK/runtime` for `vendorID` / `0x144d` returns nothing.

**The only AMD/Xclipse hook** (VERIFIED, `VK/runtime/graph/ComputeGraph.h:697-703`):

```cpp
// AMD-RDNA GPUs (Samsung Xclipse, AMD Radeon). There is no DeviceType for
// AMD, so this matches on the driver-reported device name; ...
inline bool device_is_amd() {
  return device_name_contains("Xclipse") || device_name_contains("xclipse") ||
      device_name_contains("Radeon") || device_name_contains("radeon");
}
```

Its single call site gates cooperative-matrix shaders for 4-bit quantized linear layers (`.../gemm/linear/qw/QuantizedLinear.cpp:160-173`), after first requiring `supports_cooperative_matrix()` and `subgroup_size() == 64`. This device lacks `VK_KHR_cooperative_matrix`, so the branch is never taken.

**Device-dependent branches and which side Xclipse takes** (all VERIFIED as code; Xclipse always takes the "else" side)

| Branch | Tuned for | Evidence |
|---|---|---|
| im2col for small-gather convs | Mali | `conv2d/Conv2d.cpp:120-121` |
| im2col matrix stored as buffer | Mali | `conv2d/im2col/Conv2dGemm.cpp:425-426` |
| Depthwise 1x1 output tile instead of 4x2 | Mali | `conv2d/Conv2dDW.cpp:91-95` |
| Quantized conv im2col rule | Mali | `conv2d/q8ta/Q8taConv2d.cpp:177-179`; `VK/runtime/ResolveLayouts.cpp:143-148` |
| MatMul variant; narrow int4 linear tile | Mali | `gemm/matmul/MatMul.cpp:47`; `QuantizedLinear.cpp:256` |
| SDPA path; QCSNW linear on Adreno 702 | Adreno | `impl/SDPA.cpp:233`; `gemm/linear/qw/legacy/QuantizedLinearQCSNW.cpp:284` |

- VERIFIED. The float im2col heuristic was measured only on "Mali-G715 (buffer path) and Adreno SM8650 (texture path)" (`conv2d/Conv2d.cpp:73-78`). `recommended_lwg_nthreads()` returns 64 for every device (`VK/runtime/vk_api/Adapter.h:494-496`).
- VERIFIED. Xclipse is mentioned in shader comments only for LLM linear kernels, as driver-bug workarounds (`.../glsl/gemm/linear/qw/q4gsw/linear_qw_coopmat.glsl:26,102`; `.../dq8ca_q4gsw/linear_dq8ca_qw_coopmat.glsl:36,54,113,118,375`; `.../gemm/linear/q8ta/q8ta_linear_gemv.glsl:72`).
- **Conclusion (INFERRED from the above): for CNN workloads on Xclipse 950 the backend runs generic defaults; no convolution path is tuned or validated for this GPU.** The in-tree wiki's platform table lists Adreno, Mali, PowerVR and Tensor devices but not Xclipse (`.wiki/backends/vulkan/overview.md:19-29`).
- VERIFIED. Device extensions requested when present (`Adapter.cpp:103-135`): `VK_ANDROID_external_memory_android_hardware_buffer`, `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`, `VK_KHR_shader_float16_int8`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`, `VK_EXT_subgroup_size_control`, and `VK_KHR_pipeline_executable_properties` only with `ETVK_INSPECT_PIPELINES`.
- VERIFIED. If the device supports linear tiling for 3D `R32G32B32A32_SFLOAT` sampled+storage images, all tensor images use `VK_IMAGE_TILING_LINEAR` (`Adapter.cpp:248-276`; `VK/runtime/api/Context.cpp:48-51`; `Tensor.cpp:659`). Whether Xclipse 950 reports that support was not measured.

---

## 3. Optimization inventory (CNN workloads)

| Item | Status | Evidence / notes |
|---|---|---|
| FP16 storage | PRESENT, opt-in | VERIFIED. Default is the model dtype (fp32). `force_fp16` -> tensors `kHalf` -> `rgba16f` textures and `_half` shader variants (`vulkan_graph_builder.py:263-264`; `VK/runtime/gen_vulkan_spv.py:136`; `VK/runtime/vk_api/Types.h:31-47`). Falls back to fp32 if the device lacks 16-bit storage + shaderFloat16 (`Tensor.cpp:150-164`); the two extensions are present on this device; the feature bits themselves were not in the supplied device facts. |
| FP16 arithmetic | PARTIAL | VERIFIED. Texture shaders declare texels as `vec4` (`gen_vulkan_spv.py:209-217`) with `PRECISION highp` (`:44`). `mediump` is applied to layout declarations only when CMake variable `EXECUTORCH_VULKAN_USE_MEDIUMP_FOR_FP16` is set (`VK/cmake/ShaderLibrary.cmake:74-76`; `gen_vulkan_spv.py:946-956`); the variable is not a declared option and is undocumented. Buffer-storage shaders use `float16_t`/`f16vec4` (`gen_vulkan_spv.py:163-165,186`). |
| Cooperative matrix | PARTIAL (not for conv) | VERIFIED. Three shaders: `glsl/gemm/coopmat_mm.glsl` (fp linear/matmul) and two quantized-linear ones. Gates: fp path needs coopmat + subgroup 64 + non-integrated GPU + buffer storage + M%64, N%64, K%32 (`impl/gemm/GemmCommon.h:66-80`). No convolution file references coopmat. Unavailable on this device (extension absent). |
| int8 execution on GPU | PRESENT | VERIFIED. Statically quantized conv (`et_vk.q8ta_conv2d`, `_pw`, `_dw`, `_transposed`), linear, add, relu, pixel_shuffle (`op_registry.py:634-671,996-1142`), created by pattern fusion from Q/DQ graphs (`VK/patterns/quantized_convolution.py:186-340`). Shaders use `GL_EXT_integer_dot_product` / `dotPacked4x8AccSatEXT` (`glsl/convolution/conv2d/q8ta/q8ta_conv2d.glsl:17,190-192`; `q8ta_conv2d_pw.glsl:21,219-230`). Quantized conv ops have `supports_resize=False` (`op_registry.py:1023,1056,1089`). The user docs still describe quantized conv as upcoming (`docs/source/backends/vulkan/vulkan-quantization.md:3-9`). |
| Winograd 3x3 | ABSENT | VERIFIED. Only grep hit in `VK/` is a codegen unit test (`VK/test/spv_codegen/test_gen_vulkan_spv.py`). |
| Specialised 1x1 | PRESENT | VERIFIED. All pointwise convs use `conv2d_pw_tiled` (GEMM-style tiles, TILE_M=2), stride-1/pad-0 fast path via spec constant (`conv2d/Conv2dPW.cpp:57-85,177-204`). |
| Specialised depthwise | PRESENT | VERIFIED. 3x3 and 5x5 output-tile shaders, separate `_sned` variants when stride != dilation, generic fallback for other kernels (`conv2d/Conv2dDW.cpp:68-104`). |
| Specialised stride kernels | PARTIAL | VERIFIED. Only the depthwise `_sned` split and the pointwise s1p0 flag; no stride-2 3x3 kernel for regular conv. |
| Conv + activation fusion | PARTIAL | VERIFIED. Only conv+ReLU and conv+hardtanh (ReLU6) -> `et_vk.conv_with_clamp` (`backends/transforms/fuse_conv_with_clamp.py:22-28`). HardSwish/Sigmoid/SiLU after conv are separate dispatches. |
| BatchNorm folding | PRESENT | VERIFIED. XNNPACK's `FuseBatchNormPass` for conv->BN and linear->BN (`vulkan_preprocess.py:39,190`; `backends/xnnpack/_passes/fuse_batch_norm.py:28-67`). |
| im2col + GEMM vs direct | BOTH | VERIFIED. im2col+GEMM when groups==1, dilation==1 and `c_out >= 128` (or the Mali rule); otherwise direct sliding-window shader, one output texel per invocation (`conv2d/Conv2d.cpp:90-122,195-231`; `glsl/convolution/conv2d/conv2d.glsl:35-137`). |
| Shader codegen | PRESENT | VERIFIED. GLSL templates + YAML (`generate_variant_forall`, `shader_variants`) expanded by `VK/runtime/gen_vulkan_spv.py` and compiled by `glslc -O` at build time (`VK/cmake/ShaderLibrary.cmake:62-112`; e.g. `glsl/unary_op.yaml`). 403 files under `VK/runtime/graph/ops/glsl`. |
| Specialization constants | PRESENT | VERIFIED. IDs 0-2 are the local work-group size; ops add more from ID 3 (`gen_vulkan_spv.py:49-52`; `ComputeGraph.cpp:876-878`; `conv2d.glsl:33`; `conv2d_pw_tiled.glsl:47-48`). |
| Work-group selection | HEURISTIC, no tuning | VERIFIED. Target 64 threads, shape from which grid axes exceed 1, clamped to the grid (`ComputeGraph.cpp:924-941`); per-op overrides (depthwise fixed `(64,1,1)`, `Conv2dDW.cpp:153-165`). No on-device auto-tuning or measurement code. |
| Pipeline cache | PARTIAL | VERIFIED. `VkPipelineCache` always used in-process; all pipelines created in one batch at load (`ComputeGraph.cpp:1124-1136`). Disk persistence only if a path is set via `set_and_get_pipeline_cache_data_path()` or compile-time `ETVK_DEFAULT_CACHE_PATH` (defined only in Buck, `VK/targets.bzl:73`); default path is empty (`Runtime.cpp:427-441`). Saved on delegate destroy and never rewritten once the file exists (`VK/runtime/vk_api/Pipeline.cpp:613-633`; `VulkanBackend.cpp:943-949`). |
| Memory planning / aliasing | PRESENT | VERIFIED. Greedy planner with `allow_overlapping_allocations=False` at export (`vulkan_preprocess.py:250-264`); `mem_obj_id` serialised (`vulkan_graph_builder.py:283-285`); runtime `SharedObject` allocates the max requirement and binds all users (`VK/runtime/graph/containers/SharedObject.cpp:21-54`; `ComputeGraph.cpp:1217-1227`). Allocation via VMA. |
| Tensor storage / layout | Texture3D default | VERIFIED. Storage types: buffer, texture3D (texture2D for some weights). Layouts: width/height/channels packed plus five packed-int8 layouts (`VK/serialization/schema.fbs:27-50`). Conv, pool, batchnorm, upsample require channels-packed textures (`op_registry.py:882,936-937,1676,1869`). Mismatches are fixed by inserted clone ("transition") nodes, each an extra dispatch (`VK/_passes/tag_memory_meta_pass.py:28-52`). |
| Limits forcing CPU | — | VERIFIED. No valid representation under `texture_limits` (`vulkan_partitioner.py:158-169`); rank > 4 unless op `supports_highdim` (`:337-339`); unsupported dtypes (`:261-263`); conv batch != 1. |
| Command batching | PRESENT | VERIFIED. Command buffers are encoded on the first `execute()` and replayed afterwards (`ComputeGraph.cpp:1236-1275`). One command buffer for < 64 execute nodes, then a new one every 128 nodes (`:172-179,1252-1265`); each is one `vkQueueSubmit`, the last carries a fence that is waited on. Weights are prepacked once at load (`:1182-1215`; `VulkanBackend.cpp:695-700`). |
| Push descriptors | ABSENT | VERIFIED. Descriptor pool + `vkCmdBindDescriptorSets` (`VK/runtime/vk_api/Command.cpp:109`); no `vkCmdPushDescriptorSet` in `VK/runtime`. Push *constants* are used, max 128 bytes (`VK/runtime/graph/containers/PushConstantData.h:19`). |
| Subgroups | Only coopmat shaders | VERIFIED. `GL_KHR_shader_subgroup_basic` appears in the three coopmat shaders only; required-subgroup-size plumbing exists (`Pipeline.cpp:291-300`; `Adapter.cpp:669-686`). |
| Dynamic shapes | PRESENT | VERIFIED. Inputs resized, per-node resize functions propagate, command buffers re-encoded only when dispatch grid/shader/push-constant metadata change (`VulkanBackend.cpp:529-565,824-837`; `ComputeGraph.cpp:1314-1325`; `VK/runtime/graph/ops/DynamicDispatchNode.cpp:87-151`). |

---

## 4. Custom GPU op

**In-tree steps** (all VERIFIED as existing mechanisms)

1. **Python op definition** (only for a new custom op, not for an existing ATen op): define `et_vk.<name>` with schema and a reference implementation in `VK/custom_ops_lib.py` (1333 lines; imported by `op_registry.py:13`).
2. **Partitioner features**: add a function decorated with `@update_features(<op>)` returning `OpFeatures(...)` (dtypes, storage/layout sets, `supports_resize`, `supports_prepacking`, optional `are_node_inputs_supported_fn`, `pick_io_storage_fn`) in `VK/op_registry.py` (`:28-148`).
3. **Fusion** (if the op replaces a subgraph): register a pattern in `VK/patterns/` (run by `FusePatternsPass`, `vulkan_preprocess.py:193`).
4. **Serialization**: nothing to change. Ops are stored as `OperatorCall{name, args}` (`VK/serialization/schema.fbs:8-12`) and resolved by name at load (`VulkanBackend.cpp:478-497`).
5. **Shader**: `<name>.glsl` template + `<name>.yaml` variants in `VK/runtime/graph/ops/glsl/`; picked up by the build glob (`VK/cmake/ShaderLibrary.cmake:86-112`).
6. **C++ node**: a function `void f(ComputeGraph&, const std::vector<ValueRef>&)` that adds a `DispatchNode`/`DynamicDispatchNode` (shader pick, global/local work-group functions, args, UBOs, push constants, spec constants, resize function) and optional `PrepackNode`s, registered with `REGISTER_OPERATORS { VK_REGISTER_OP(et_vk.<name>.default, f); }` (`VK/runtime/graph/ops/OperatorRegistry.h:21-29`). Smallest complete example: `VK/test/ops/benchmark/test_ops/impl/AddPrototype.cpp:16-106`.
7. Rebuild the runtime (shaders compile to SPIR-V and are embedded in `spv.cpp`).

**Out-of-tree path**

- VERIFIED. No documentation for adding a custom op exists under `docs/source/backends/vulkan/` (files: overview, partitioner, quantization, op-support, troubleshooting, two tutorials); the only advice there is to file a feature request (`vulkan-op-support.rst:11-13`). The wiki says to edit `op_registry.py` in place (`.wiki/rules/vulkan-backend.md:33`).
- VERIFIED. The mechanism for a separate library exists but is undocumented: CMake helpers `gen_vulkan_shader_lib_cpp()` + `vulkan_shader_lib()` build an extra SPIR-V library against an installed ExecuTorch (`VK/cmake/ShaderLibrary.cmake:62-131`), and operator/shader registries are global static-init registries. The in-tree benchmark project does exactly this as a standalone CMake project (`VK/test/ops/benchmark/CMakeLists.txt:15,64-88`).
- VERIFIED. On the Python side `vulkan_supported_ops` is a module-level dict and `VulkanPartitioner(op_features_overrides=...)` exists (`op_registry.py:130`; `vulkan_partitioner.py:410`), but preprocessing passes, storage tagging and prepack insertion look ops up in the same registry, so an out-of-tree op must register there by import side effect.
- VERIFIED. The flatbuffer has a `shaders:[VkBytes]` field for "custom shaders" (`schema.fbs:140-142`), but the builder always writes `shaders=[]` (`vulkan_graph_builder.py:607`) and the runtime never reads it. Shipping a shader inside the `.pte`: NOT AVAILABLE.

**Effort: MEDIUM-HIGH** (INFERRED). Reasons: two languages and four to six touch points; the author must understand texel packing, memory layouts, axis maps, UBO vs push-constant metadata and resize functions; each dtype x storage combination is a separate shader variant, and a missing variant is a load-time crash (`.wiki/rules/vulkan-backend.md:15`); full runtime rebuild with Vulkan-SDK `glslc`; no written guide. Mitigations: a small prototype example and an op-level benchmark harness exist in the tree.

---

## 5. Zero-copy / external memory

**Through the delegate, I/O always goes CPU tensor -> staging buffer -> GPU tensor and back.** VERIFIED.

Input (`VulkanBackend.cpp:781-788`):

```cpp
bool was_resized =
    maybe_resize_input(compute_graph, i, args[i]->toTensor());
should_propagate_resize = should_propagate_resize || was_resized;
compute_graph->maybe_cast_and_copy_into_staging(
    compute_graph->inputs()[i].staging,
    args[i]->toTensor().const_data_ptr(),
    args[i]->toTensor().numel(),
    equivalent_scalar_type(args[i]->toTensor().scalar_type()));
```

Output (`VulkanBackend.cpp:886-891`):

```cpp
maybe_resize_output(compute_graph, i, args[o]->toTensor());
compute_graph->maybe_cast_and_copy_from_staging(
    compute_graph->outputs()[i].staging,
    args[o]->toTensor().mutable_data_ptr(),
    args[o]->toTensor().numel(),
    equivalent_scalar_type(args[o]->toTensor().scalar_type()));
```

Staging copy (`VK/runtime/api/containers/StagingBuffer.h:74-82`):

```cpp
inline void copy_from(const void* src, const size_t nbytes) {
  VK_CHECK_COND(nbytes <= this->nbytes());
  memcpy(data(), src, nbytes);
  vmaFlushAllocation(
      vulkan_buffer_.vma_allocator(), vulkan_buffer_.allocation(), 0u, VK_WHOLE_SIZE);
}
```

- VERIFIED. Every graph input/output gets a staging buffer plus a conversion dispatch (`nchw_to_image` / `image_to_nchw` families) when the delegate builds the graph (`VulkanBackend.cpp:467-475,501-512`; `ComputeGraph.cpp:698-713,727-747`). So per inference: one `memcpy` + one GPU pack shader per input, one GPU unpack shader + one `memcpy` per output.
- Binding an `AHardwareBuffer` as model input/output: **NOT AVAILABLE**. VERIFIED: the extension name is requested at device creation (`Adapter.cpp:107-109`) and the header is included (`VK/runtime/vk_api/vk_api.h:13-17`), but there is no import code; the allocator passes `nullptr` for external handle types (`VK/runtime/vk_api/memory/Allocator.cpp:55`), and a grep of `VK/` for `AHardwareBuffer`, `VkImportMemory`, `dma_buf`, `external_memory_host`, `ycbcr` finds nothing else.
- Binding a user `VkImage`/`VkBuffer` through the delegate: **NOT AVAILABLE**. VERIFIED: `ComputeGraph` has C++ overloads that wrap an externally owned `VulkanImage`/`VulkanBuffer` and `set_input_tensor(idx, use_staging=false)` (`ComputeGraph.h:786-810,904-910`), but they are called only from unit tests (`VK/test/vulkan_compute_api_test.cpp:1760-1888`); `VulkanBackend.cpp` never uses them and `BackendInterface::execute` receives only `EValue` tensors.
- VERIFIED. Sharing the Vulkan instance/device with the application is possible: `vkapi::set_and_get_external_adapter(instance, physical_device, device)` ("Used to share instance + devices between client code and ETVK", `VK/runtime/vk_api/Runtime.h:111-115`; consumed at `VulkanBackend.cpp:618,716`). It shares the device only; I/O still uses staging.

---

## 6. Built-in profiling

**(a) Runner / benchmark tools**

| Tool | What it is | Flags | Evidence |
|---|---|---|---|
| `executor_runner` | Generic CLI runner | `--model_path`, `--data_path`, `--inputs`, `--input_shapes`, `--output_file`, `--server_mode`, `--print_output {none,summary,all}`, `--num_executions`, `--method_name`, `--cpu_threads`; `--etdump_path` if built with event tracer; `--bundleio_rtol/--bundleio_atol` if built with bundle IO | VERIFIED `examples/portable/executor_runner/executor_runner.cpp:64-126` |
| `example_runner` (devtools) | Bundled-program runner | `--bundled_program_path`, `--testset_idx`, `--etdump_path`, `--output_verification`, `--print_output`, `--dump_outputs`, `--dump_intermediate_outputs`, `--debug_output_path`, `--debug_buffer_size` | VERIFIED `examples/devtools/example_runner/example_runner.cpp:36-78`; links `vulkan_backend` when enabled (`examples/devtools/CMakeLists.txt:72-74`) |
| Minibench (Android app) | APK benchmark via Java `Module` | intent extras `model_dir`, `num_iter` (50), `num_warm_up_iter` (10); reports avg and trimmed-mean latency, load time, PSS to `benchmark_results.json` | VERIFIED `extension/benchmark/android/benchmark/README.md:44-59`; `.../BenchmarkActivity.kt:48-52`; `.../ModelRunner.kt:50-85` |
| `etvk_bench` | Per-operator Vulkan benchmark (conv2d, depthwise, pointwise, q8ta, linear ...) | `--list`, `--op`, `--set`, `--filter`, `--chain`, `--gpu_timestamps` (default true), `--print_output`, `--print_latencies`, `--debug`, `--device_info` | VERIFIED `VK/test/ops/benchmark/etvk_bench.cpp:24-55`; build/run script with `--android` mode `VK/test/ops/benchmark/build_and_run.sh:14-35,90-129` |

**(b) Per-operator GPU time on Vulkan: PRESENT**

- VERIFIED. Mechanism: a `VK_QUERY_TYPE_TIMESTAMP` pool (`VK/runtime/vk_api/QueryPool.cpp:66-75`); `vkCmdWriteTimestamp(..., VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ...)` before and after every shader dispatch (`VK/runtime/vk_api/Command.cpp:254-263`; `VK/runtime/graph/ops/DispatchNode.cpp:93-101,121`); results read with `vkGetQueryPoolResults` and scaled by the device tick period (`QueryPool.cpp:141-165`).
- VERIFIED. Enablement is compile-time only: `-DEXECUTORCH_ENABLE_EVENT_TRACER=ON` -> `-DET_EVENT_TRACER_ENABLED` (`CMakeLists.txt:282-284`) -> `config.enable_querypool = true` (`VulkanBackend.cpp:202-204`). It requires `-DEXECUTORCH_BUILD_DEVTOOLS=ON` (`tools/cmake/preset/default.cmake:398-400`). There is no runtime switch; the default is off (`VK/runtime/graph/GraphConfig.cpp:60-62`).
- VERIFIED. Reporting: after each `execute()` every dispatch is logged to the event tracer as a delegate profiling event with GPU start/end times; the event name carries the source operator, shader (kernel) name, operator id, specialization constants, dispatch id, global and local work-group sizes (`VulkanBackend.cpp:852-871`; `DispatchNode.cpp:62-90`). `executor_runner --etdump_path` writes the ETDump (`executor_runner.cpp:252-283,962-967`).
- VERIFIED. Reading: `python devtools/inspector/inspector_cli.py --etdump_path X.etdp [--etrecord_path] [--tsv_path] [--source_time_scale] [--target_time_scale] [--compare_results]` (`devtools/inspector/inspector_cli.py:15-52`). Documented end to end with sample output of per-shader rows such as `conv2d_clamp_half_163` (`docs/source/backends/vulkan/tutorials/etvk-profiling-tutorial.md:93-143`).
- VERIFIED caveats:
  - Tick period is rounded to an integer: `ns_per_tick_ = std::lround(timestamp_period())` (`QueryPool.cpp:61-62`). On this device 39.06 -> 39, i.e. reported GPU times are about 0.15% low.
  - Pool holds 4096 queries = 2048 dispatches per graph; exceeding it throws (`VK/runtime/vk_api/QueryPool.h:22-24,43`; `QueryPool.cpp:79-84`).
  - Query readback and event logging run inside `execute()`, so end-to-end latency measured in a profiling build is inflated.
  - No aggregated "total GPU time" event; it must be summed from the shader rows.
- VERIFIED. `etvk_bench --gpu_timestamps` gives the same GPU timing for isolated operators without ETDump.
- VERIFIED. Driver-level shader statistics / IR dump (`VK_KHR_pipeline_executable_properties`) exist behind compile define `ETVK_INSPECT_PIPELINES` (`Context.cpp:311-527`); no CMake option sets it.

**(c) CPU-time accounting**

- VERIFIED. Wall-clock spans recorded on the CPU side per delegate call: `ETVK_COPY_INPUTS`, `ETVK_RESIZE`, `ETVK_COMPUTE_GRAPH_EXECUTE` (encode + submit + fence wait), `ETVK_COPY_OUTPUTS`, `ETVK_EXECUTE` (`VulkanBackend.cpp:762-937`), plus the runtime's `DELEGATE_CALL` and `Method::execute` rows (tutorial `:140-142`). Operators left on CPU get per-op rows from the core event tracer.
- Per-thread or per-process CPU time (user/system) and CPU utilisation: **NOT AVAILABLE**. VERIFIED: no `getrusage`/`CLOCK_THREAD_CPUTIME_ID`/`CLOCK_PROCESS_CPUTIME_ID` in `runtime/`, `devtools/`, `backends/vulkan/` or the runner; clocks are `steady_clock` (`runtime/platform/default/posix.cpp:67,111-112`).

---

## 7. Timed region of the standard runner

`executor_runner` loop (VERIFIED, `executor_runner.cpp:816-881`, abridged):

```cpp
for (uint32_t i = 0; i < FLAGS_num_executions; i++) {
  std::optional<executorch::extension::BufferCleanup> inputs;
  ...
    auto res = executorch::extension::prepare_input_tensors(*method, {}, input_buffers);
  ...
  const et_timestamp_t before_execute = executorch::runtime::pal_current_ticks();
  Error status = method->execute();
  ...
  const et_timestamp_t after_execute = executorch::runtime::pal_current_ticks();
  const et_timestamp_t iter_elapsed = after_execute - before_execute;
  time_spent_executing += iter_elapsed;
  ...
  ET_LOG(Info, "Iteration %" PRIu32 " of %" PRIu32 ": %f ms", ...);
}
```

- VERIFIED. Outside the timer: allocating/filling input tensors (`prepare_input_tensors`, every iteration), output printing/writing.
- VERIFIED. Inside the timer (`method->execute()` -> `VulkanBackend::execute`): input `memcpy` into staging; resize propagation if shapes changed; `ComputeGraph::execute()` = (first call only) command-buffer encoding, then `vkQueueSubmit` of all command buffers and a blocking fence wait (`ComputeGraph.cpp:1236-1275`), which covers the GPU upload shader, all operators and the GPU readback shader; output `memcpy` from staging; any CPU-side (non-delegated) operators.
- VERIFIED. So the number is synchronous end-to-end latency including upload and readback. Iteration 1 also includes command encoding unless `warmup_execute_after_compile` was set. In a profiling build it additionally includes query readback and event logging (`VulkanBackend.cpp:852-871`).
- VERIFIED. The runner has no warm-up flag and prints only per-iteration and total time; it prints nothing if logging is compiled out (`EXECUTORCH_ENABLE_LOGGING` defaults to OFF outside Debug, `tools/cmake/preset/default.cmake:19-22`; the Android preset turns it on, `tools/cmake/preset/android.cmake:12`). Inputs default to all-ones unless `--inputs` is given (`executor_runner.cpp:17-18,69`).
- VERIFIED. Minibench times `module.forward()` from Kotlin with `System.nanoTime()` after `numWarmupIter` warm-ups (`ModelRunner.kt:51-57`), so it also includes JNI and I/O copies.

---

## 8. Built-in validation

- VERIFIED. **Bundled program (.bpte)**: export with `examples/vulkan/export.py -b` (inputs + eager PyTorch outputs, `:323-359`). Runtime check in `executor_runner` when built with `-DEXECUTORCH_ENABLE_BUNDLE_IO=ON`: loads bundled inputs, prints mean/max absolute and relative error, then `verify_method_outputs(..., rtol, atol)` with PASS/FAIL and non-zero exit on failure; defaults rtol = atol = 0.01 (`executor_runner.cpp:124-125,439-466,828-837,969-1019`). `example_runner --output_verification` does the same (`VK/test/scripts/test_model.sh:130-132`).
- VERIFIED. **Host-side comparison against eager PyTorch**: `examples/vulkan/export.py -t` -> `run_and_check_output` (atol/rtol 1e-4, relaxed to 2e-2/1e-1 with fp16; `export.py:302-308,361-379`; `VK/test/utils.py:592`). Requires pybindings built with Vulkan and a host Vulkan driver (`examples/vulkan/README.md:55-65`).
- VERIFIED. **Operator bisection**: `op_ablation_test()` binary-searches which delegated operators break output parity (`VK/test/utils.py:913-935`).
- VERIFIED. **Output dumping**: `executor_runner --output_file <base>` writes `<base>-<i>.bin`; `--print_output all` prints every element (`executor_runner.cpp:83-97,897-952`). `example_runner --dump_outputs` writes outputs into the ETDump debug buffer.
- VERIFIED. **Inspector comparison**: `inspector_cli.py --compare_results` compares run outputs with reference outputs from an ETRecord (`:52,65-80`).
- Intermediate tensor dumps from inside the Vulkan delegate: **NOT AVAILABLE**. VERIFIED: no `event_tracer_log_output_delegate` or debug-buffer use anywhere in `VK/runtime`.
- VERIFIED. Vulkan validation layers: enabled only when compiled with `VULKAN_DEBUG` (`Runtime.cpp:100-105,321-326`); no CMake option, must be passed as a compiler define (commented example in `VK/test/ops/benchmark/build_and_run.sh:34`).

---

## 9. Android arm64 build recipe

**Documented in-tree command** (VERIFIED as text, `docs/source/backends/vulkan/tutorials/etvk-profiling-tutorial.md:56-75`; run from repo root; not executed by me):

```shell
export ANDROID_NDK=<path_to_ndk>
cmake . \
    -DCMAKE_INSTALL_PREFIX=cmake-out-android-so \
    -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
    --preset "android-arm64-v8a" \
    -DANDROID_PLATFORM=android-28 \
    -DPYTHON_EXECUTABLE=python \
    -DCMAKE_BUILD_TYPE=Release \
    -DEXECUTORCH_PAL_DEFAULT=posix \
    -DEXECUTORCH_BUILD_LLAMA_JNI=ON \
    -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
    -DEXECUTORCH_BUILD_VULKAN=ON \
    -DEXECUTORCH_BUILD_TESTS=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL=ON \
    -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON \
    -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
    -Bcmake-out-android-so && \
cmake --build cmake-out-android-so -j$(( $(sysctl -n hw.ncpu) + 1 )) --target install --config Release
adb push cmake-out-android-so/executor_runner /data/local/tmp/etvk/executor_runner
```

- VERIFIED. For bundled-program verification add `-DEXECUTORCH_ENABLE_BUNDLE_IO=ON` (option at `default.cmake:52-54`; links `bundled_program` into the runner, `CMakeLists.txt:1787-1789`). The tutorial does not include it.
- VERIFIED. What the `android-arm64-v8a` preset adds (`CMakePresets.json`; `tools/cmake/preset/android.cmake:7-34`): `ANDROID_ABI=arm64-v8a`, Android JNI library, logging ON at Info, devtools ON (required by event tracer and bundle IO, `default.cmake:398-409`), XNNPACK ON, data-loader/flat-tensor/module/tensor/runner-util/LLM/training extensions, optimized + quantized kernels. It sets event tracer OFF and does not build `executor_runner` (`default.cmake:307-316`), hence the explicit flags above.
- VERIFIED. `executor_runner` links `executorch_backends`, which includes `vulkan_backend` and XNNPACK when enabled (`CMakeLists.txt:1617-1620,1756-1760`).

**Submodules**

- VERIFIED. Vulkan needs `backends/vulkan/third-party/Vulkan-Headers`, `.../volk`, `.../VulkanMemoryAllocator`; they are not in the default set fetched by `install_executorch.py`, and CMake fails with an explicit message if missing (`VK/CMakeLists.txt:44-60`; `install_executorch.py:94-108`).
- VERIFIED. Simplest documented approach: `git submodule sync && git submodule update --init --recursive` (`docs/source/using-executorch-building-from-source.md:150-151`).
- INFERRED (not built). Minimum set for the command above: the three Vulkan ones, `third-party/flatbuffers`, `third-party/flatcc`, `third-party/gflags`, XNNPACK group (`XNNPACK`, `cpuinfo`, `pthreadpool`, `FP16`, `FXdiv`), `kernels/optimized/third-party/eigen`, `extension/llm/tokenizers`, and whatever the JNI/LLM targets pull in.

**Host tools**

- VERIFIED. `glslc` from the LunarG Vulkan SDK >= 1.4.341.1 on `PATH` or under `$VULKAN_SDK/bin`; configure fails otherwise. The NDK's `glslc` is explicitly unsupported because it lacks `GL_EXT_integer_dot_product` (`VK/cmake/ShaderLibrary.cmake:27-57`).
- VERIFIED. `flatc` is built automatically for the host as an ExternalProject, or supplied with `-DFLATC_EXECUTABLE=<path>` (`third-party/CMakeLists.txt:73-116`). The Vulkan schema header is generated with it (`VK/CMakeLists.txt:178-190`).
- VERIFIED. Host Python with `pyyaml` for shader codegen (`gen_vulkan_spv.py:22`; `pyproject.toml:9`). CMake `>=3.26,<4.0.0` per wheel build requirements (`pyproject.toml:3`).

**Pitfalls**

- VERIFIED. NDK: the tree documents and CI-tests r28c only (`docs/source/using-executorch-building-from-source.md:371`; `vulkan-overview.md:50-52`). NDK r27 is not mentioned anywhere; compatibility is unverified.
- VERIFIED. `docs` tell users to run `python install_vulkan.py` (`vulkan-overview.md:46-48`); no such file exists in the tree.
- VERIFIED. Link `vulkan_backend` with whole-archive or the backend is not registered (`docs/source/backends/vulkan/vulkan-troubleshooting.md:6-26`).
- VERIFIED. Exceptions must be enabled for the Vulkan targets (`VK/CMakeLists.txt:79-84`).
- VERIFIED. A profiling build (`EVENT_TRACER=ON`) always creates the query pool and logs events, so use a separate non-profiling build for latency numbers.
- INFERRED. The tutorial overrides the preset's `EXECUTORCH_PAL_DEFAULT=android` with `posix` so the runner logs to stdout rather than logcat.
- VERIFIED. `ANDROID_PLATFORM=android-28` in the tutorial vs `android-26` in `scripts/build_android_library.sh:43`.

**Prebuilt binaries**

- VERIFIED (tree docs). AARs are published per backend flavor `xnnpack`, `qnn`, `vulkan` at `https://ossci-android.s3.amazonaws.com/executorch/release/<VERSION>-<FLAVOR>/executorch.aar` and on Maven Central (`docs/source/using-executorch-android.md:48-82`); Maven artifact `org.pytorch:executorch-android-vulkan` (`vulkan-overview.md:106-108`).
- Web, not verified in source (checked 2026-12-08): the S3 URL for `1.6.0-vulkan/executorch.aar` answers HTTP 200; Maven Central `executorch-android-vulkan` lists 1.5.1 as latest (no 1.6.0); PyPI has `executorch` 1.6.0.
- INFERRED. The AAR is a Java/JNI library, not `executor_runner`, and is built with the event tracer off unless `EXECUTORCH_ANDROID_PROFILING` is set (`scripts/build_android_library.sh:44-45`), so per-shader GPU profiling requires a source build. No prebuilt `executor_runner` is referenced in the tree.

---

## 10. Operator coverage on GPU

Source of truth: `VK/op_registry.py` (partitioner) and `VK_REGISTER_OP` in `VK/runtime/graph/ops/impl/` (runtime). The published table `docs/source/backends/vulkan/vulkan-op-support-table.csv` is stale (e.g. it omits `pixel_shuffle` and `hardswish`).

| Layer | GPU? | Notes and evidence |
|---|---|---|
| Conv2d | Yes, batch 1 only | VERIFIED `op_registry.py:903-988` |
| Grouped conv | Yes (direct shader, `ngroups` spec constant) | VERIFIED `Conv2dDirect.cpp:306-307`; `conv2d.glsl:33,80-88`. Grouped 1x1 non-depthwise: see correctness risk in section 1 (INFERRED) |
| Dilated conv | Yes (direct and depthwise shaders); excludes im2col path | VERIFIED `conv2d.glsl:48-66`; `Conv2d.cpp:109-111` |
| Depthwise conv | Yes, specialised 3x3/5x5 | VERIFIED `Conv2dDW.cpp:68-104` |
| ConvTranspose2d | Yes; dilation > 1 throws at load | VERIFIED `Conv2dDirect.cpp:47-49,150-157` |
| BatchNorm | Folded into conv/linear; standalone only for 4D input | VERIFIED `vulkan_preprocess.py:190`; `op_registry.py:1850-1874` |
| ReLU / ReLU6 / hardtanh / clamp | Yes; fused into a preceding conv | VERIFIED `op_registry.py:220-222,241-247`; `fuse_conv_with_clamp.py:22-28` |
| HardSwish | Yes, native shader; kept from decomposition | VERIFIED `op_registry.py:219`; `vulkan_partitioner.py:50-54` |
| HardSigmoid | Native shader exists but is unreachable; runs as decomposed primitives | VERIFIED: registered in C++ (`impl/UnaryOp.cpp:229`; `glsl/unary_op.yaml:53-54`) but absent from `op_registry.py` and from `ops_not_to_decompose`. INFERRED: decomposes into add/clamp/div which are each supported (stated in `.wiki/backends/vulkan/known-issues.md:17`) |
| SiLU | As sigmoid + mul (2 dispatches) | VERIFIED: no `silu` entry in `op_registry.py`; in-tree test shows `F.silu` reaching the backend as `x * sigmoid(x)` (`VK/test/test_vulkan_passes.py:150-164`) |
| Sigmoid | Yes | VERIFIED `op_registry.py:223` |
| Add / Mul with broadcast | Yes | VERIFIED `op_registry.py:255-272`; broadcast size logic `impl/binary/BinaryOp.cpp:33-35,85-87` |
| Concat (cat) | Yes, fp and int | VERIFIED `op_registry.py:1397-1403` |
| MaxPool2d / AvgPool2d | Yes, channels-packed textures | VERIFIED `op_registry.py:874-895` |
| AdaptiveAvgPool2d | Only when it becomes `mean.dim` (global pooling); `_adaptive_avg_pool2d` itself is not registered | VERIFIED: no registry entry; `mean.dim` supports 2D reductions with keepdim (`op_registry.py:727-757,805-821`). INFERRED: global case arrives as `mean` (tutorial output shows `mean2d_half`, `etvk-profiling-tutorial.md:130`) |
| Linear | Yes | VERIFIED `op_registry.py:444-456` |
| Upsample nearest / bilinear | Yes; no dynamic-shape support | VERIFIED `op_registry.py:1668-1678`; `impl/Upsample.cpp:167-168` |
| PixelShuffle | Yes; kept from decomposition | VERIFIED `op_registry.py:1686-1692`; `vulkan_partitioner.py:53` |
| Softmax / LogSoftmax | Yes | VERIFIED `op_registry.py:405-416` |
| Flatten / view / reshape / squeeze / unsqueeze / permute | Yes | VERIFIED `op_registry.py:1243-1305`; view-chain cleanup passes `vulkan_preprocess.py:199-207` |

**Unsupported ops**

- VERIFIED. The partitioner leaves them untagged with a logged reason (`vulkan_partitioner.py:218-222,313-323`); they stay in the outer graph and run on CPU kernels, or on XNNPACK if `XnnpackPartitioner` follows in the partitioner list.
- VERIFIED. Each Vulkan partition is a separate delegate instance with its own `ComputeGraph` (`VulkanBackend.cpp:705-733`). Every tensor crossing a partition boundary is read back GPU -> staging -> CPU and re-uploaded CPU -> staging -> GPU, with a blocking submit per partition (`VulkanBackend.cpp:777-788,846,881-891`). Slow performance from "too many graph breaks" is called out in the docs (`vulkan-troubleshooting.md:30-37`).
- VERIFIED. There is no fallback after partitioning: a missing shader variant or failed check at load is fatal (`.wiki/rules/vulkan-backend.md:11,15`).

---

## 11. Project health and license

- VERIFIED. License: BSD (3-clause), `LICENSE:1-17`, `pyproject.toml:31`. Copyright holders listed: Meta, Arm, Qualcomm Innovation Center, Apple, MediaTek, NXP, Samsung Electronics, Intel (`LICENSE:5-12`).
- VERIFIED. Third-party code on the Vulkan path is pulled as git submodules: `KhronosGroup/Vulkan-Headers`, `GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator`, `zeux/volk` (`.gitmodules:1-9`); their headers are installed alongside ExecuTorch (`VK/CMakeLists.txt:155-163`). Build also uses `google/flatbuffers`, `dvidelabs/flatcc` (ETDump), `gflags` (runner).
- Not verified in source (submodules empty; from general knowledge): Vulkan-Headers is Apache-2.0 OR MIT, VMA is MIT, volk is MIT, flatbuffers and flatcc are Apache-2.0, gflags is BSD-3-Clause. All permissive; confirm from the submodule `LICENSE` files after `git submodule update`.
- VERIFIED. Maturity signals: package classifier "Production/Stable" (`pyproject.toml:40`); the Vulkan docs describe the backend as "under active development" with desktop support "experimental" (`vulkan-overview.md:6-7,17-20`); the benchmarking infrastructure is labelled experimental (`extension/benchmark/README.md:1,17`).
- VERIFIED. Maintenance signals: single code owner for `/backends/vulkan` (`CODEOWNERS:14`); dedicated CI workflows `.github/workflows/vulkan.yml` and `test-backend-vulkan.yml`; 11 Python files under `VK/test/` (119 tests in `test_vulkan_delegate.py`) plus C++ API tests and the op benchmark suite; head commit dated 2026-11-03.
- VERIFIED. Documentation lags the code: quantized conv exists but docs say it is upcoming; op-support CSV is stale; `install_vulkan.py` is referenced but missing; a wiki example uses an option value the parser ignores.

---

## Not verified / open items

1. Nothing was built, exported or executed; all performance statements are structural.
2. Actual latency on Xclipse 950, and whether the generic (non-Mali, non-Adreno) conv paths perform well there.
3. Whether Xclipse 950 reports linear-tiling support for 3D storage images (changes image tiling for all tensors).
4. Grouped 1x1 (non-depthwise) conv correctness — code reading suggests `groups` is ignored; needs a numeric test.
5. Core ATen decomposition behaviour (hardsigmoid, SiLU, adaptive_avg_pool2d, whether `upsample_bilinear2d.vec` is preserved) lives in torch, not in this tree.
6. Whether the PyPI wheel alone is sufficient for Vulkan export.
7. NDK r27 compatibility (tree only documents r28c); exact minimal submodule set for the Android build.
8. Third-party license texts (submodules not checked out).
9. `backends/native` (separate "native Vulkan engine") and `backends/webgpu` were not audited.
10. Accuracy of per-shader GPU timestamps on this driver (depends on how the driver orders `BOTTOM_OF_PIPE` timestamps between dispatches).
11. Web facts (S3 AAR, Maven, PyPI) were checked by HTTP status/metadata only; artifacts were not downloaded or inspected.
