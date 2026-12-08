# ncnn (Vulkan backend) source audit

- Tree: `frameworks/ncnn`, tag `20261020`, commit `7e36d25` (2026-10-20, "Update download links to latest version 20261020 (#7145)").
- All paths below are relative to that tree. `path:line` refers to this commit.
- Tags: **VERIFIED** = I read the code/doc at the cited lines. **INFERRED** = deduced from verified code plus the device facts, not directly observed. Nothing was built or run; no device was touched.
- Target device assumptions used for inference: vendorID 0x144d, "Samsung Xclipse 950", no VK_KHR/NV_cooperative_matrix, VK_KHR_push_descriptor present.

---

## 1. PyTorch -> runnable model

| Claim | Evidence | Tag |
|---|---|---|
| The official path is **pnnx**. `tools/pytorch/README.md` calls it "the recommended and most robust method". | `tools/pytorch/README.md:5-9` | VERIFIED |
| Simplest route: `pip3 install pnnx`, then `pnnx.export(model, "my_model.pt", (input_tensor,))`, which writes `my_model.ncnn.param` / `my_model.ncnn.bin`. | `tools/pytorch/README.md:15-66` | VERIFIED |
| `pnnx.export` = `model.eval()` + `torch.jit.trace(model, inputs, check_trace=...)` + save `.pt` + run the pnnx converter. So the intermediate is **TorchScript (trace)**, not ONNX. | `tools/pnnx/python/pnnx/utils/export.py:17-22`; converter invoked as a subprocess `tools/pnnx/python/pnnx/utils/convert.py:101,144` | VERIFIED |
| CLI alternative: `torch.jit.trace(...).save("x.pt")` then `pnnx x.pt inputshape=[1,3,224,224]`; outputs 7 files incl. `x.ncnn.param`, `x.ncnn.bin`, `x_ncnn.py`, `x.pnnx.onnx`. | `tools/pnnx/README.md:41-79` | VERIFIED |
| pnnx options: `fp16=1` (default; weights saved as fp16), `optlevel=2`, `inputshape`, `inputshape2` (dynamic shapes), `customop=`, `moduleop=`. | `tools/pnnx/README.md:87-141`; `tools/pnnx/src/main.cpp:319-320,364-367,408-410` | VERIFIED |
| ONNX is **not** an intermediate of the PyTorch path. ONNX is an alternative *input* (`pnnx my_model.onnx`): a file that is not TorchScript is loaded with `load_onnx` when built with `BUILD_ONNX2PNNX`. A `.pnnx.onnx` is also written as a by-product. | `tools/pnnx/src/main.cpp:463-471` (load_onnx), `:478-486` (load_torchscript), `:529-530` (save_onnx), `:537-541` (pass_ncnn + save_ncnn); `tools/onnx/README.md:15-29` | VERIFIED |
| Legacy `onnx2ncnn` (`tools/onnx/onnx2ncnn.cpp`) is still in the tree but declared legacy, and `tools/CMakeLists.txt` does not `add_subdirectory(onnx)`, so it is not built by the default tools build. | `tools/onnx/README.md:7`; `tools/CMakeLists.txt:16-25` | VERIFIED |
| pnnx lives in `tools/pnnx` (own CMake project; needs PyTorch/TorchVision C++ libs to build from source) and is distributed as the `pnnx` pip package. Other tools: `tools/ncnnoptimize.cpp`, `tools/ncnn2mem.cpp`, `tools/quantize/{ncnn2table,ncnn2int8}.cpp`. | `tools/pnnx/README.md:34-37`; `tools/CMakeLists.txt:27-47`; `ls tools/quantize` | VERIFIED |
| Graph optimisation at conversion: Conv2d+BatchNorm2d fold (pass_level5), then ncnn-level fusion of activation into Convolution / ConvolutionDepthWise / Deconvolution / InnerProduct. | `tools/pnnx/src/pass_level5.cpp:111`; `tools/pnnx/src/pass_ncnn.cpp:141-147` | VERIFIED |

Known friction for CNNs (all from the tree):

- Tracing-based: control flow / data-dependent shapes follow `torch.jit.trace` semantics; `check_trace=False` is offered as the escape hatch. `tools/pnnx/README.md:52-54` — VERIFIED.
- pnnx fuses only **ReLU (incl. leaky), Clip, Sigmoid, Mish** into convolution (four pattern classes). **HardSwish** fusion exists only in `ncnnoptimize`; **SiLU/Swish has no fused activation type at all** (types are 1..6). `tools/pnnx/src/pass_ncnn/fuse_convolution_activation.cpp:14,81,146,199`; `tools/ncnnoptimize.cpp:1303,1354-1358`; `src/layer/convolution.cpp:50`; `src/layer/vulkan/shader/vulkan_activation.comp:7-41` — VERIFIED. Consequence: SiLU-based CNNs run one extra GPU dispatch per activation — INFERRED.
- `nn.AvgPool2d` export is marked with an asterisk, `nn.Flatten` has no "export to ncnn" tick, `nn.Unflatten` is unsupported in the operator table. `tools/pnnx/README.md:468,492,571` — VERIFIED (the footnote text for `*` was not read).
- Input shape is given in pnnx as NCHW (`inputshape=[1,3,224,224]`) but ncnn tensors are batch-less `w,h,c` (benchncnn `shape=[227,227,3]`). `tools/pnnx/README.md:99`; `benchmark/README.md:71` — VERIFIED.
- pnnx saves weights as fp16 by default (`fp16=1`). `tools/pnnx/README.md:123`; `tools/pnnx/src/save_ncnn.cpp:240-271` — VERIFIED.

---

## 2. GPU backends on Android, device classification, Xclipse handling

**Vulkan is the only GPU backend.** VERIFIED: the only GPU build option is `NCNN_VULKAN` (`CMakeLists.txt:83`); `src/layer/` contains only `arm loongarch mips riscv vulkan x86` backend dirs; grep for OpenCL/GLES/Metal in `src` hits only driver-path strings in the Vulkan loader (`src/simplevk.cpp:550-564`). The FAQ states why Vulkan was chosen over OpenCL (`docs/how-to-use-and-FAQ/FAQ-ncnn-vulkan.md:38-42`).

**How the GPU is classified** (VERIFIED):

- Device type from `deviceType`: 0 discrete, 1 integrated, 2 virtual, 3 cpu — `src/gpu.cpp:496-507`.
- Default device: first discrete, else first integrated, else index 0 — `src/gpu.cpp:2951-2973`.
- "rough score": +50 discrete / +5 integrated / +4 virtual, `+ subgroupSize/32`, +10 if `VK_KHR_cooperative_matrix`, +2 each for `VK_KHR_shader_bfloat16`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_shader_float16_int8`, `VK_EXT_shader_float8`, + VRAM GB for discrete — `src/gpu.cpp:1322-1369`.
- Capability flags derived from features, not vendor: fp16 storage = `storageBuffer16BitAccess`, fp16 arithmetic = `shaderFloat16`, int8 storage = `storageBuffer8BitAccess`, int8 arithmetic = `shaderInt8`; "packed" variants always true — `src/gpu.cpp:2092-2145`.
- At startup ncnn logs name, queues, `prefer-slm`, `r-score`, fp16/int8/bf16 flags and subgroup size — `src/gpu.cpp:3312-3333`.

**Vendor-specific code** (complete list found by grep for `vendorID` / `vendor_id()` / `ncnn_vendorID`):

```cpp
// src/gpu.cpp:532-585  (bug flags: only Qualcomm 0x5143 and ARM 0x13b5)
bug_storage_buffer_no_l1 = false;
bug_corrupted_online_pipeline_cache = false;
bug_implicit_fp16_arithmetic = false;
bug_buffer_image_load_zero = false;
if (physicalDeviceProperties.vendorID == 0x5143 && physicalDeviceProperties.apiVersion < VK_MAKE_VERSION(1, 0, 66)) ...
if (physicalDeviceProperties.vendorID == 0x13b5 && (physicalDeviceProperties.deviceID == 0x7500001 || ...
```

```cpp
// src/gpu.cpp:1283-1319  (the only AMD 0x1002 workaround: desktop RDNA2 device IDs)
if (physicalDeviceProperties.vendorID == 0x1002)
{
    // emulated cooperative matrix on amd rdna2 is slow
    switch (physicalDeviceProperties.deviceID)
    {
    case 0x73a1: // V620
    ...
        queryCooperativeMatrixFeatures.cooperativeMatrix = VK_FALSE;
```

```cpp
// src/gpu.cpp:1371-1390
void GpuInfoPrivate::resolve_prefer_shader_local_memory()
{
    prefer_shader_local_memory = false;
    ...
    if (physicalDeviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { prefer_shader_local_memory = true; return; }
    if (physicalDeviceProperties.vendorID == 0x106b) { /* apple */ prefer_shader_local_memory = true; return; }
}
```

```cpp
// src/gpu.cpp:1392-1408  (fallback subgroup size table, used only when the driver gives no/invalid value)
int default_size = 64;  // default to 64
if (vendorID == 0x5143) default_size = 128; // qcom adreno
else if (vendorID == 0x13b5) default_size = 16; // arm mali
...
else if (vendorID == 0x1002) default_size = 64; // amd
```

Other vendor checks: 16-bit storage blacklist for old Mali / Vivante (`src/gpu.cpp:1259-1269`), fp16 arithmetic off on old Adreno (`:1277-1281`); `ncnn_vendorID == 0x1002` in GLSL only for bf16 rounding and one cooperative-matrix SDPA shader (`src/ncnn_glsl_ext.comp:4-11`, `src/layer/vulkan/shader/sdpa_fa_cm.comp:482,888`); many `0x5143` (Adreno) branches in cooperative-matrix shaders and layers (e.g. `src/layer/vulkan/convolution_vulkan.cpp:227,946,2319,2614`, `src/layer/vulkan/gemm_vulkan.cpp:105,138`); one `0x10de` check (`src/layer/vulkan/multiheadattention_vulkan.cpp:709`). All VERIFIED.

**vendorID 0x144d / "Samsung Xclipse": no code at all.** VERIFIED by grep: `0x144d` and `xclipse` have zero hits in `src`; `samsung` hits only a CPU note (`src/cpu.cpp:495`) and an unused enum `VK_DRIVER_ID_SAMSUNG_PROPRIETARY = 21` (`src/vulkan_header_fix.h:1299`). The AMD branch is keyed on vendorID 0x1002 and desktop device IDs, so it does not apply to a device reporting 0x144d. The supported-platform tables list intel/amd/nvidia/qcom/apple/arm only, and "amd / android" is marked "/" (not applied) — `docs/how-to-use-and-FAQ/vulkan-notes.md:7-14`, `docs/how-to-use-and-FAQ/FAQ-ncnn-vulkan.md:23-30` (VERIFIED).

**Result for the Xclipse 950: generic defaults, no tuned path, no workaround.** What that means concretely (INFERRED from the verified code plus device facts):

- No bug flags set.
- `use_cooperative_matrix` forced off at load: `if (!d->vkdev->info.support_cooperative_matrix()) opt.use_cooperative_matrix = false;` (`src/net.cpp:1595`).
- `use_shader_local_memory` forced off for an integrated non-Apple GPU: `src/net.cpp:1599` with `src/gpu.cpp:1371-1390`. The shared-memory convolution variants (local size 8x8x1) are therefore not used; the non-SLM local sizes apply (`src/layer/vulkan/convolution_vulkan.cpp:1492-1499,1566-1573`).
- fp16 packed/storage/arithmetic stay on if the driver reports the feature bits (extensions are present; feature bits themselves are not in the device facts).
- Blob memory: integrated GPUs prefer `DEVICE_LOCAL|HOST_VISIBLE` unified memory, with a heap-size heuristic commented "on amd integrated gpu, there is a faster and larger device-only heap" that is keyed on heap layout, not vendor ID (`src/allocator.cpp:760-774`, VERIFIED). Which branch Xclipse takes is unknown.
- rough score = 5 + subgroupSize/32 + 2 + 2 (+2 each if bfloat16 / float8 extensions exist). With subgroupSize 64 that is 11; with 32 it is 10. This selects the forced-flush threshold in section 3 (256K vs 32K pending workgroups). The device's subgroup size is not in the facts.

---

## 3. Optimization inventory (Vulkan, CNN workloads)

| Item | Status | Evidence | Tag |
|---|---|---|---|
| **FP16 packed / storage / arithmetic** | PRESENT. `Option::use_fp16_packed`, `use_fp16_storage`, `use_fp16_arithmetic`, `use_fp16_uniform` all default **true**; `use_bf16_storage`/`use_bf16_packed` default false; `use_vulkan_compute` defaults **false**. Sanitised against device features at load. Storage/arithmetic types are selected by GLSL macros `sfp*/afp*`. | `src/option.cpp:36-50,73`; `src/net.cpp:1584-1608`; `src/gpu.cpp:5598-5623`; `src/ncnn_glsl_ext.comp:13-64` | VERIFIED |
| **Cooperative matrix** | PRESENT in code, **not usable on this device**. Used by Convolution (Winograd GEMM, GEMM, 1x1), Convolution1D, Deconvolution, Gemm, SDPA. Gate: `vkdev->info.support_cooperative_matrix() && opt.use_cooperative_matrix && (fp16 storage or packed)`; KHR or NV variant counts. When absent, Net sets the option false and layers use `convolution_packed_gemm`, `convolution_packed_1x1s1d1`, and the non-cm Winograd GEMM shaders. | grep `use_cooperative_matrix` in `src/layer/vulkan/*.cpp` (5 files); `src/layer/vulkan/convolution_vulkan.cpp:200,926,1163,1455-1501,1534-1575,557-560`; `src/gpu.cpp:2177-2180`; `src/net.cpp:1595` | VERIFIED |
| **Int8 on GPU** | PRESENT for Convolution, ConvolutionDepthWise, InnerProduct, Gemm (+ Quantize/Dequantize/Requantize, Padding, Flatten, Packing int8 shaders). `dotPacked4x8EXT` is used when `ncnn_VK_KHR_shader_integer_dot_product && ncnn_shaderIntegerDotProduct && ncnn_integerDotProduct4x8BitPackedSignedAccelerated`. Float input is quantized on GPU first. Int8 cooperative-matrix variants need `support_int8_cooperative_matrix()`. Int8 conv with non-zero pad value falls back to CPU. | `src/layer/vulkan/convolution_vulkan.cpp:74-77,3809-3820,2511,2646,61-65`; `src/layer/vulkan/shader/convolution_packed_gemm_int8.comp:6-7,199-203`; 11 shaders contain `dotPacked4x8EXT` (grep); `src/option.cpp:43-45,74` | VERIFIED |
| Int8 chaining | Requantized int8 outputs are produced only for conv→conv and conv→Split→conv patterns by `ncnn2int8`. | `tools/quantize/ncnn2int8.cpp:933-966,976-995` | VERIFIED (pattern list only) |
| **Winograd 3x3** | PRESENT. F(4,3) and F(2,3) for 3x3 s1 d1 with `num_input >= 16 && num_output >= 16`; three dispatches (transform input, GEMM, transform output). Runtime choice: on non-discrete GPUs F(2,3) when `w <= 12 && h <= 12`, else F(4,3). | `src/layer/vulkan/convolution_vulkan.cpp:198,509-513,557-569,589-593,1883-1895` | VERIFIED |
| **Specialised kernels** | PRESENT: 1x1 s1 d1 (`convolution_packed_1x1s1d1`), implicit-GEMM for other kernels when `num_input*maxk >= 8 && num_output >= 8` (`convolution_packed_gemm`), generic direct conv (`convolution_packed`, 2x2x2 outputs per invocation), depthwise (`convolutiondepthwise`, `_pack4`), group conv (`convolutiondepthwise_group*`). Stride-specific kernels: ABSENT (stride/dilation are specialization constants). | `src/layer/vulkan/convolution_vulkan.cpp:924,1161,1500,1574,1618`; `src/layer/vulkan/shader/convolution_packed.comp:9-14,66-75`; `src/layer/vulkan/convolutiondepthwise_vulkan.cpp:99,161,190,198,273-297` | VERIFIED |
| **Packing** | pack4 and pack1 only on GPU. No pack8 shaders exist; `// vkdev->convert_packing only handles elempack=1/4`. Layout conversion between pack1/pack4 is a separate compute pass inserted by Net. | `src/command.cpp:390-396`; `src/net.cpp:629-669`; `src/layer/vulkan/convolution_vulkan.cpp:117-118`; `ls src/layer/vulkan/shader` | VERIFIED |
| **Padding** | Explicit padding is a separate `Padding` layer dispatch into a workspace blob before the convolution (not folded into the conv shader). | `src/layer/vulkan/convolution_vulkan.cpp:176-196,1805-1812` | VERIFIED |
| **Conv + activation fusion** | PRESENT in shaders via `activation_type` specialization constant (1 ReLU, 2 LeakyReLU, 3 Clip, 4 Sigmoid, 5 Mish, 6 HardSwish). Not available for Swish/SiLU. See section 1 for which converter fuses what. | `src/layer/vulkan/shader/vulkan_activation.comp:7-41`; `src/layer/vulkan/shader/convolution_packed.comp:7,16`; `src/layer/convolution.cpp:50` | VERIFIED |
| **im2col+GEMM vs direct** | PARTIAL. The "gemm" path is a single shader that reads the padded input directly (no materialised im2col buffer), 4 positions x 4 output channels per invocation; direct conv is the fallback for small layers. Selection is static by layer parameters. | `src/layer/vulkan/convolution_vulkan.cpp:2120-2187,2257-2292` | VERIFIED |
| **Shader variants / specialization constants** | PRESENT. Layer params and (when shape hints exist) tensor shapes are specialization constants; unknown shapes are 0 and resolved from push constants via `#define psc(x) (x==0?p.x:x)`. Option and device features/properties are injected as GLSL `#define`s (including `ncnn_vendorID`). | `src/layer/vulkan/convolution_vulkan.cpp:1460-1482`; `src/ncnn_glsl_ext.comp:393`; `src/layer/vulkan/shader/convolution_packed.comp:22-35,47-62,70`; `src/gpu.cpp:5662-5672,5901-5910,6150-6239` | VERIFIED |
| **Local-size selection / tuning** | PARTIAL. Static per-layer heuristics, clamped to device limits and rounded up to a multiple of the subgroup size. No on-device auto-tuning (grep for tune/autotune in `src`: none). | `src/layer/vulkan/convolution_vulkan.cpp:1484-1499,1608-1617`; `src/pipeline.cpp:65-103,136-217` | VERIFIED |
| **Pipeline cache / SPIR-V cache** | PRESENT. In-process cache keyed by shader index + option bits + local size + subgroup size + specializations; SPIR-V cache; driver `VkPipelineCache`; single-file `save_cache`/`load_cache` with strict header validation (vendor, device, api/driver version, UUID). Persistence is opt-in: the app must create a `PipelineCache`, call `load_cache`, set `net.opt.pipeline_cache`, and call `save_cache`. Otherwise each Net creates a private in-memory cache. | `src/pipelinecache.cpp:1035-1070,1113-1198,1229-1231,305-338`; `src/pipelinecache.h:33-41`; `src/net.cpp:2351-2356`; `docs/developer-guide/vulkan-pipeline-cache.md:151-174` | VERIFIED |
| **Shader compilation** | GLSL is embedded as text and compiled to SPIR-V **at runtime on the device** by the bundled glslang; there is no offline SPIR-V. | `cmake/ncnn_add_shader.cmake:1-18` (`*.comp.hex.h`, registry of `*_comp_data`); `src/gpu.cpp:6282-6436` (`glslang::TShader`, `GlslangToSpv`); `src/gpu.cpp:6444-6456`; `src/CMakeLists.txt:353-355` | VERIFIED |
| **Memory planning / allocator reuse** | PARTIAL. No ahead-of-time memory plan. `VkBlobAllocator` sub-allocates from 16 MB blocks (first fit, free-range merge on free); `lightmode` (default true) releases input blobs after each layer so ranges get reused; workspace allocator defaults to the blob allocator; staging buffers are reused by size ratio; per-device allocator pools via `acquire_blob_allocator()`. | `src/allocator.h:308`; `src/allocator.cpp:696-742,832-881,2094-2112`; `src/net.cpp:1031-1034,3274-3288`; `src/option.cpp:12`; `src/gpu.cpp:5043-5060` | VERIFIED |
| **Tensor layout / storage** | **Buffers only** (storage buffers; `VkMat` = sub-range of a `VkBuffer`; channel-major with pack4 elements). Image storage is gone: `Layer` has only `VkMat` forward overloads, no shader in `src/layer/vulkan/shader` uses image load/store, there is no `use_image_storage` option (only a reserved `use_tensor_storage = false`). `VkImageMat` survives for AHardwareBuffer import and `record_clone`. | `src/mat.h:507-530`; `src/layer.h:103-117`; `src/option.h:119`; `src/option.cpp:52`; grep `imageLoad\|imageStore\|image3D` in shader dir: none; `src/command.h:35-55` | VERIFIED |
| **Command batching** | One `VkCompute` (one command buffer) per `Extractor::extract(Mat)`, one `vkQueueSubmit` + blocking `vkWaitForFences` at the end. Extra blocking submits happen (a) before every layer that has no Vulkan implementation (download), and (b) when accumulated workgroup count exceeds a score-dependent threshold "for avoiding driver timeout": 32K default, 256K if score > 10, 1M if > 15, 4M if > 50, 8M if > 75. | `src/net.cpp:3290-3302,256-273,277-305`; `src/command.cpp:1620,2005-2024` | VERIFIED |
| Lazy record | With `VK_KHR_push_descriptor`, commands are written into the command buffer immediately at `forward()` time (push descriptors with update template). Without it, commands are queued in `delayed_records` and replayed at submit with one descriptor pool per dispatch. | `src/command.cpp:308-316,1365-1367,1430-1432,1878-1976,1436-1511` | VERIFIED |
| **Subgroups / other extensions** | `use_subgroup_ops` default true; subgroup shaders exist for norm-layer reductions, `reduction`, `gemm_sg`, SDPA and all `_cm` shaders — not for the non-cm convolution path. `VK_EXT_subgroup_size_control` used via `Pipeline::set_subgroup_size`. `VK_EXT_external_memory_host` used only for weights. `VK_ANDROID_external_memory_android_hardware_buffer` + YCbCr sampler for camera import. `VK_EXT_memory_budget` via `get_heap_budget()`. | `src/option.cpp:14`; grep `subgroup` in shader dir; `src/pipeline.cpp:105-112`; `src/allocator.cpp:1492-1524`; `src/allocator.cpp:2330-2459`; `src/gpu.h:503` | VERIFIED |
| **Dynamic shapes** | PRESENT. Pipelines are created once at load; shapes are passed by push constants when no shape hint was baked; output blobs are allocated per forward; `Interp` evaluates size expressions at run time. pnnx `inputshape2` marks dynamic dims. | `src/layer/vulkan/convolution_vulkan.cpp:80-85,2123,2166-2176`; `src/net.cpp:1756-1762`; `src/layer/vulkan/interp_vulkan.cpp:235-242`; `tools/pnnx/README.md:137` | VERIFIED |

Consequence for a float CNN on Xclipse (INFERRED): 3x3 s1 convs with >=16 channels run as padding + 3 Winograd dispatches with the non-cooperative-matrix, non-shared-memory GEMM shader; 1x1 convs use `convolution_packed_1x1s1d1`; strided/other convs use `convolution_packed_gemm`; depthwise uses its own shader; every non-fused activation is one more dispatch.

---

## 4. Custom GPU op

**Out-of-tree is possible without patching ncnn.** VERIFIED API surface:

- `int register_custom_layer(const char* type, layer_creator_func creator, layer_destroyer_func destroyer = 0, void* userdata = 0);` and the `int index` overload — `src/net.h:53,60`.
- Layer creation order at load: overwritten builtin → `create_layer_vulkan` → `create_layer_cpu` → `create_custom_layer`; every layer gets `layer->vkdev = d->vkdev` when Vulkan is on — `src/net.cpp:1640-1672`.
- A custom layer can set `support_vulkan = true` and implement the `VkMat` forward; the test suite does exactly this and registers it from outside the library — `tests/test_net.cpp:1089-1129`.
- Runtime GLSL compile is exported: `NCNN_EXPORT int compile_spirv_module(const char* comp_data, int comp_data_size, const Option& opt, std::vector<uint32_t>& spirv);` — `src/gpu.h:580-582`; documented with a raw-GLSL example in `docs/developer-guide/glsl-extension.md:73-108`.
- `int Pipeline::create(const uint32_t* spv_data, size_t spv_data_size, const std::vector<vk_specialization_type>& specializations);`, `set_local_size_xyz`, `set_optimal_local_size_xyz` — `src/pipeline.h:25-32`.
- `void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher);` — `src/command.h:49`.
- Weight upload hook `virtual int upload_model(VkTransfer& cmd, const Option& opt);` with `VkTransfer::record_upload(const Mat& src, VkMat& dst, const Option& opt, bool flatten = true)` — `src/layer.h:106`, `src/command.h:98`.

End-to-end steps (out-of-tree):

1. **Converter.** Either (a) `pnnx ... customop=<torch extension .so>`: ops typed `pnnx.custom_op.X` are emitted as ncnn layer type `X` with `arg_N` params renamed to `N` (`tools/pnnx/src/pass_ncnn/convert_custom_op.cpp:14-29`; `tools/pnnx/README.md:139,400-452`); or (b) `moduleop=pkg.Module` to keep a whole `nn.Module` as one operator, with attribute shapes written as params 10+ and weights written to `.bin` (`tools/pnnx/src/pass_ncnn/convert_module_op.cpp:12-26`; `tools/pnnx/src/save_ncnn.cpp:233-301`; `tools/pnnx/README.md:141`). VERIFIED.
2. **Layer class.** Derive from `ncnn::Layer`; set `support_vulkan = true` (and `support_vulkan_packing` if the shader handles pack4; otherwise Net hands the layer pack1 blobs — `src/net.cpp:638-656`); implement `load_param`, `load_model`, `create_pipeline`, `destroy_pipeline`, `upload_model`, `forward(const VkMat&, VkMat&, VkCompute&, const Option&)` plus a CPU `forward` for fallback (`src/layer.h:28-42,95-117`). VERIFIED.
3. **Shader.** Write GLSL 450 compute source using the ncnn GLSL extension types (`sfpvec4`, `afpvec4`, `buffer_ld4/st4`, `psc`) so one source covers fp32/fp16-packed/fp16-storage; compile in `create_pipeline` with `compile_spirv_module`, create a `Pipeline`. `docs/developer-guide/glsl-extension.md:41-56,73-108`. VERIFIED.
4. **Record.** In `forward`, allocate the output with `opt.blob_vkallocator`, fill bindings/constants, call `cmd.record_pipeline`. VERIFIED (same pattern as `src/layer/vulkan/convolution_vulkan.cpp:2257-2292`).
5. **Register** before `load_param`: `net.register_custom_layer("X", X_layer_creator);` (`DEFINE_LAYER_CREATOR` macro, `src/layer.h:199-203`). VERIFIED.

In-tree alternative (requires rebuild): add `src/layer/x.{h,cpp}`, `src/layer/vulkan/x_vulkan.{h,cpp}`, shaders `src/layer/vulkan/shader/x*.comp` (globbed automatically), and `ncnn_add_layer(X)` in `src/CMakeLists.txt` — `cmake/ncnn_add_layer.cmake:107-144,162-165`; `src/CMakeLists.txt:72`; `docs/how-to-use-and-FAQ/vulkan-notes.md:148-164`. VERIFIED.

A builtin layer can also be replaced out-of-tree by registering a creator under a builtin type name (overwrite registry) — `src/net.cpp:1641,3007-3024`; `tests/test_net.cpp:183`. VERIFIED.

**Effort: MEDIUM.** Reasons: registration API, runtime GLSL compiler and pipeline/record API are all public and exported, and no shader toolchain is needed (VERIFIED). Against that: the step-by-step custom-layer guide contains no Vulkan content (grep of `docs/developer-guide/how-to-implement-custom-layer-step-by-step.md` for "vulkan": none — VERIFIED), there is no complete worked example of an out-of-tree Vulkan layer with its own shader in the tree (the test layer only calls `record_clone`), and the author must handle pack1/pack4 and fp16 storage variants and barriers conventions themselves (INFERRED). Whether `pipeline.h`/`command.h` are in the installed header set was not checked.

---

## 5. Zero-copy / external memory

Public signatures (VERIFIED):

```cpp
// src/net.h:237-250
int input(const char* blob_name, const VkMat& in);
int extract(const char* blob_name, VkMat& feat, VkCompute& cmd);
int input(int blob_index, const VkMat& in);
int extract(int blob_index, VkMat& feat, VkCompute& cmd);

// src/mat.h:490-491, 508-510
Mat mapped() const;            void* mapped_ptr() const;
VkBuffer buffer() const;       size_t buffer_offset() const;   size_t buffer_capacity() const;

// src/mat.h:425, 433  (external-data constructors)
VkMat(int w, int h, int c, VkBufferMemory* data, size_t elemsize, VkAllocator* allocator);
VkMat(int w, int h, int c, VkBufferMemory* data, size_t elemsize, int elempack, VkAllocator* allocator);

// src/allocator.h:408-411, src/mat.h:650, src/pipeline.h:70-77, src/command.h:63
class NCNN_EXPORT VkAndroidHardwareBufferImageAllocator : public VkAllocator
    VkAndroidHardwareBufferImageAllocator(const VulkanDevice* _vkdev, AHardwareBuffer* _hb);
static VkImageMat VkImageMat::from_android_hardware_buffer(VkAndroidHardwareBufferImageAllocator* allocator);
int ImportAndroidHardwareBufferPipeline::create(VkAndroidHardwareBufferImageAllocator* ahb_im_allocator, int type_to, int rotate_from, int target_width, int target_height, const Option& opt);
void VkCompute::record_import_android_hardware_buffer(const ImportAndroidHardwareBufferPipeline* pipeline, const VkImageMat& src, const VkMat& dst);

// src/gpu.h:506-508
void convert_packing(const VkMat& src, VkMat& dst, int dst_elempack, int cast_type_to, VkCompute& cmd, const Option& opt) const;
```

| Capability | Status | Evidence | Tag |
|---|---|---|---|
| `Extractor::input(Mat)` | **Always a staging copy**: `memcpy` into a staging `VkMat`, then a GPU `convert_packing` pass (cast to fp16 on non-discrete GPUs) into the blob. | `src/command.cpp:364-443` (memcpy at `:414`, cast at `:431-442`) | VERIFIED |
| `Extractor::extract(Mat)` | **Always a copy out**: GPU `convert_packing` into a host-cached staging buffer (when the blob allocator is not mappable+cached), blocking wait, then `memcpy`; CPU unpack to pack1 afterwards. | `src/command.cpp:445-602,2033-2047`; `src/net.cpp:3298-3302,3340-3347` | VERIFIED |
| `VkMat` in / `VkMat` out | PRESENT: `input(VkMat)` stores the handle verbatim, `extract(VkMat, cmd)` returns the GPU blob and leaves submit to the caller; chaining two nets on one `VkCompute` is documented. | `src/net.cpp:3465-3473,3475-3536`; `docs/how-to-use-and-FAQ/vulkan-notes.md:94-112` | VERIFIED |
| Format caveat for `input(VkMat)` | No automatic cast: Net only converts elempack for `VkMat` bottoms (`convert_layout`), not fp32↔fp16. The doc says a mismatched blob must be pre-cast with `vkdev->convert_packing(...)` and reports a stack overflow otherwise. | `src/net.cpp:629-669`; `docs/how-to-use-and-FAQ/use-ncnn-with-android-hardware-buffer.md:111` | code VERIFIED; the stack-overflow claim is the doc's, not re-derived |
| Mapped access on unified memory | PRESENT: `VkMat::mapped()` when the allocator's memory type is host-visible; integrated GPUs prefer host-visible device-local blob memory. | `src/mat.h:490-491`; `src/allocator.cpp:760-783`; `docs/how-to-use-and-FAQ/vulkan-notes.md:57-63` | VERIFIED |
| **AHardwareBuffer input** | PRESENT (requires `__ANDROID_API__ >= 26` and `NCNN_PLATFORM_API`, default ON). The AHB is imported as a sampled `VkImage` with a YCbCr conversion sampler — no CPU copy — and then a compute pass (`convert_ycbcr.comp`: colour convert, optional rotate/resize, values scaled to 0..255) writes a `VkMat` that is fed to `input(VkMat)`. So: zero CPU copies, one GPU conversion pass. | `src/allocator.h:406-439`; `src/allocator.cpp:2330-2459,2470-2516`; `src/pipeline.cpp:346-427`; `src/convert_ycbcr.comp:14-16`; `docs/how-to-use-and-FAQ/use-ncnn-with-android-hardware-buffer.md:1-75,109`; `CMakeLists.txt:75` | VERIFIED |
| AHB caveats | Official prebuilts are built with `android-21`, so the AHB symbols are absent; per-frame `pipe.create` is expensive (doc: ~24 ms on Adreno 830), cache per AHB pointer; allocator does not take a ref on the AHB. | `docs/how-to-use-and-FAQ/use-ncnn-with-android-hardware-buffer.md:10,81-105`; `.github/workflows/release.yml:1854` | VERIFIED (doc statements) |
| AHardwareBuffer **output** | NOT AVAILABLE. (The import image is created with `VK_IMAGE_USAGE_SAMPLED_BIT` only — `src/allocator.cpp:2357`; doc `:107`.) | | VERIFIED |
| External user `VkBuffer` | PARTIAL. No dedicated import API; the public `VkMat(..., VkBufferMemory* data, ...)` constructors and the public `VkBufferMemory` struct (`buffer, offset, capacity, memory, mapped_ptr, access_flags, stage_flags`) allow wrapping a buffer. No example or helper in the tree. | `src/mat.h:420-443`; `src/allocator.h:212-232` | signatures VERIFIED; usability INFERRED |
| Host pointer import for I/O | NOT AVAILABLE. (`allocate_import_host_memory` is `protected` and used only by `VkWeightAllocator` when `opt.use_weights_in_host_memory` — `src/allocator.h:294-298`, `src/allocator.cpp:1492-1524`, `src/net.cpp:2363`.) | | VERIFIED |
| dma-buf / opaque FD import | NOT AVAILABLE. (grep `dma_buf` in `src` excluding Vulkan headers: 0 hits.) | | VERIFIED |

---

## 6. Built-in profiling

**(a) Benchmark tools** (VERIFIED)

- `benchmark/benchncnn.cpp` — usage `benchncnn [loop count] [num threads] [powersave] [gpu device] [cooling down] [(key=value)...]` with `param=model.param` and `shape=[227,227,3],...` (`benchmark/benchncnn.cpp:171-173`). Defaults: loop 4, threads = big cores, powersave 2, gpu -1 (CPU), cooling 1 (`:240-244`); `gpu device >= 0` enables Vulkan (`:319`). Output per model: `min / max / avg` in ms (`:159`). README table: `benchmark/README.md:61-71` (it lists powersave default 0, the code uses 2).
- `benchmark/benchncnn_llm.cpp` — LLM prefill/decode benchmark (`benchmark/README.md:31-36`). Not relevant to CNNs.
- `tests/perf/perf_<layer>` (convolution, convolutiondepthwise, deconvolution, pooling, innerproduct, relu, binaryop, concat, batchnorm, softmax, ...) — per-layer micro-benchmarks built with `NCNN_BUILD_TESTS=ON` (`CMakeLists.txt:951-955`; `tests/perf/CMakeLists.txt:28-46`). GPU mode pre-uploads inputs, records N forwards in one command buffer and times only `cmd.submit_and_wait()` wall-clock: "this measures pure GPU kernel time, excluding per-launch overhead" (`tests/perf/perfutil.cpp:482-513,547-572`); prints min/max/avg/median (`:603-609`).
- `python/tests/benchmark.py` exists (not inspected).

**(b) Per-layer profiling on the Vulkan path** (VERIFIED)

- Enabled at compile time: `option(NCNN_BENCHMARK "print benchmark information for every layer" OFF)` — `CMakeLists.txt:73`. No runtime switch.
- It is **true GPU time from Vulkan timestamp queries**: a `VK_QUERY_TYPE_TIMESTAMP` pool of `layers*2` queries is created per extract (`src/net.cpp:3291-3293`; `src/command.cpp:2166-2192`); `vkCmdWriteTimestamp(..., VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ...)` is recorded before and after each Vulkan layer (`src/net.cpp:329-342`; `src/command.cpp:1625-1640`); results are read with `vkGetQueryPoolResults` after the blocking submit and scaled by `timestamp_period()` (`src/net.cpp:3304-3317`; `src/command.cpp:2194-2211`).
- Output (stderr / logcat via `NCNN_LOGE`), one line per layer per inference, microseconds:
  `NCNN_LOGE("%-24s %-30s %8.2lfus    |", layer->type, layer->name, duration_us);` — `src/net.cpp:3314-3315` (and `:317-318` for a mid-inference flush).
- Layers that run on CPU inside a Vulkan net are timed with wall-clock and printed in ms with shapes: `src/net.cpp:346-374`; `src/benchmark.cpp:89-98,137`.
- Limits read from the code: per-layer lines only, **no total / no aggregation**; printed for every extract including warm-up runs; active only on the `Extractor::extract(Mat)` path (the query pool is created there; with a user-supplied `VkCompute` no pool exists and `record_write_timestamp` is a no-op — `src/net.cpp:3475-3536`, `src/command.cpp:1629`); input upload and final download passes sit outside the per-layer timestamp pairs (`src/net.cpp:247` precedes `:330`; `:3300` follows the last layer), while per-layer packing conversion is inside (`src/net.cpp:954`). The flag changes the public `VkCompute` class declaration (`src/command.h:57-59,73-77`), so library and app must be built with the same setting — last point INFERRED.

**(c) CPU-time accounting**: NOT AVAILABLE. (`get_current_time()` is wall-clock `gettimeofday` / `chrono` — `src/benchmark.cpp:44-65`.)

Whole-inference "pure GPU time" total: NOT AVAILABLE as a built-in number.

---

## 7. Timed region of benchncnn

```cpp
// benchmark/benchncnn.cpp:130-155
for (int i = 0; i < g_loop_count; i++)
{
    double start = ncnn::get_current_time();
    {
        ncnn::Extractor ex = net.create_extractor();
        for (size_t j = 0; j < input_names.size(); ++j)
        {
            ncnn::Mat in = _in[j];
            ex.input(input_names[j], in);
        }

        for (size_t j = 0; j < output_names.size(); ++j)
        {
            ncnn::Mat out;
            ex.extract(output_names[j], out);
        }
    }

    double end = ncnn::get_current_time();

    double time = end - start;
    ...
}
```

Inside the timer (VERIFIED by following `Extractor::extract(Mat)`, `src/net.cpp:3221-3424`):

- Extractor construction/destruction and allocator acquire.
- **Input upload**: host `memcpy` to staging + GPU cast/pack pass (`src/command.cpp:364-443`).
- CPU-side command recording for every layer.
- **Output download**: GPU convert pass + `memcpy` + CPU unpack (`src/command.cpp:445-602,2033-2047`; `src/net.cpp:3340-3347`).
- **Blocking sync**: `vkQueueSubmit` + `vkWaitForFences(..., (uint64_t)-1)` (`src/command.cpp:2005-2024`), once per `extract` call (so once per output blob for multi-output models) plus any forced mid-inference flushes (section 3).

So the reported number is end-to-end wall-clock latency including upload, download and sync; it is not GPU-only time.

Outside the timer: model load and pipeline creation; a 10 s cooling sleep (`benchmark/benchncnn.cpp:90-94`); warm-up runs — 8 on CPU, 10 on GPU (`:38,331`).

Model creation (VERIFIED):

- Built-in models are embedded `.param` texts (`benchmark/CMakeLists.txt:10-56`); a user model is given with `param=` (`benchmark/benchncnn.cpp:301-304,373-377`).
- Weights are **not loaded**: `net.load_model(dr)` with `DataReaderFromEmpty`, whose `read` does `memset(buf, 0, size)` — i.e. **all-zero weights** (`benchmark/benchncnn.cpp:24-36,84-85`). `benchmark/README.md:5` says they are "generated randomly"; the code zero-fills.
- Inputs are filled with 0.01 (`:106`).
- **It cannot load a user `.bin`**: only `param` and `shape` keys are parsed (`:301-304`). Timing a real `.param/.bin` pair or checking outputs needs custom code.
- Options used: vkallocators shared across models, fp16 packed/storage/arithmetic and int8 on, packing layout on (`:346-365`).

---

## 8. Built-in validation

| Tool | What it does | Evidence | Tag |
|---|---|---|---|
| `tests/testutil` (`test_layer`) | Layer-level unit test harness: runs the naive reference, the optimised CPU layer and the Vulkan layer on the same input and compares with `CompareMat(..., epsilon = 0.001)`. Built with `NCNN_BUILD_TESTS=ON`. | `tests/testutil.h:66-98`; `tests/testutil.cpp:1226-1291,880`; `CMakeLists.txt:88,951-955` | VERIFIED |
| pnnx generated scripts | `*_pnnx.py` (PyTorch re-implementation) and `*_ncnn.py` with a `test_inference()` that runs pyncnn on a seeded random input; pnnx's own tests compare torch vs ncnn with `torch.allclose(a, b, 1e-3, 1e-3)`. The generated script contains no Vulkan switch (CPU). | `tools/pnnx/README.md:71,79`; `tools/pnnx/src/save_ncnn.cpp:363-451` (no "vulkan" string in the file); `tools/pnnx/tests/ncnn/test_nn_Conv2d.py:69-73` | VERIFIED |
| Hybrid CPU/GPU pattern | Documented code pattern of two `Net`s (one CPU, one Vulkan) on the same model; comparison is left to the user. | `docs/how-to-use-and-FAQ/vulkan-notes.md:65-92` | VERIFIED |
| Vulkan validation layer / shader coverage | Compile-time `ENABLE_VALIDATION_LAYER` in `gpu.cpp`; `NCNN_COVERAGE` shader coverage instrumentation. | `docs/how-to-use-and-FAQ/vulkan-notes.md:143-146`; `CMakeLists.txt:89`; `docs/developer-guide/vulkan-shader-coverage.md` (not read) | VERIFIED (existence) |
| Whole-model GPU-vs-CPU / reference-file comparison CLI | NOT AVAILABLE. | | VERIFIED (no such tool under `tools/`, `benchmark/`, `examples/`) |
| Tool that runs a given `.param/.bin` on a given input and dumps outputs | NOT AVAILABLE as a C++ tool (the pnnx-generated `*_ncnn.py` is the closest; benchncnn neither loads weights nor writes outputs). | | VERIFIED |

---

## 9. Android arm64 build recipe (Vulkan + benchncnn)

Not executed in this audit (read-only). Flags are assembled from the tree; the combination is **untested**.

```sh
git submodule update --init            # glslang is mandatory for NCNN_VULKAN
export ANDROID_NDK=<path-to-android-ndk-r27>

cmake -S . -B build-android-arm64-vulkan \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 \
  -DANDROID_USE_LEGACY_TOOLCHAIN_FILE=False \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=ON \
  -DNCNN_BUILD_BENCHMARK=ON
cmake --build build-android-arm64-vulkan -j
# -> build-android-arm64-vulkan/benchmark/benchncnn

# profiling build (separate dir): add  -DNCNN_BENCHMARK=ON
# per-layer perf_* tools:           add  -DNCNN_BUILD_TESTS=ON
```

Evidence (VERIFIED): aarch64 recipe `docs/how-to-build/how-to-build.md:490-506`; release job flags `.github/workflows/release.yml:1852-1862`; options `CMakeLists.txt:73` (NCNN_BENCHMARK, OFF), `:83` (NCNN_VULKAN, OFF), `:84` (NCNN_SIMPLEVK, ON, "minimal in-house vulkan loader"), `:88` (NCNN_BUILD_TESTS, OFF), `:91` (NCNN_BUILD_BENCHMARK, ON), `:106-108` (tools/examples default OFF when cross-compiling); benchmark subdir `CMakeLists.txt:942-944`; run instructions `benchmark/README.md:38-59`.

Pitfalls (VERIFIED unless noted):

- Missing glslang submodule is a fatal configure error: `CMakeLists.txt:905-907`; `.gitmodules` (fork `https://github.com/nihui/glslang`). It is present in this checkout (`glslang/CMakeLists.txt` exists, submodule at `780b6a2`).
- `ANDROID_PLATFORM` below 26 compiles out all AHardwareBuffer classes (`#if __ANDROID_API__ >= 26`, `src/allocator.h:406-439`); the docs and release builds use `android-21` (`docs/how-to-build/how-to-build.md:499`; `.github/workflows/release.yml:1854`).
- With CMake >= 3.21 and NDK >= r23 the docs require `-DANDROID_USE_LEGACY_TOOLCHAIN_FILE=False` "for working optimization flags" (`docs/how-to-build/how-to-build.md:480-481`); they also suggest deleting the hard-coded `-g` in the NDK toolchain file (`:459-467`; CI does it at `.github/workflows/release.yml:1868-1869`).
- `benchmark/README.md:13-15` still tells you to uncomment `add_subdirectory(benchmark)`; in this tree it is controlled by `NCNN_BUILD_BENCHMARK`.
- `NCNN_BENCHMARK=ON` prints a line per layer for every inference, including benchncnn warm-up loops (section 6) — keep it in a separate build.
- Shaders compile on device at model load (section 3): first-load latency; use `PipelineCache` save/load to amortise.
- NDK r27 specifically: the tree only mentions r27 as an example path (`build-android.cmd:4`); CI uses `$ANDROID_NDK_LATEST_HOME`. No r27-specific issue is documented in the tree. macOS-host specifics: none documented.

Prebuilt binaries:

- The tree's README links `ncnn-20261020-android-vulkan.zip` and `ncnn-20261020-android-vulkan-shared.zip` under `releases/latest/download/` (`README.md:189,203`), and the release workflow builds `android-vulkan` / `android-vulkan-shared` packages (`.github/workflows/release.yml:1847-1848`) — VERIFIED in source.
- Those packages are built with `-DNCNN_BUILD_BENCHMARK=OFF` and `android-21` (`.github/workflows/release.yml:1854,1860`), so they would contain the library only: no `benchncnn`, no `NCNN_BENCHMARK` instrumentation, no AHB symbols — INFERRED from the flags.
- Actual presence of the assets on GitHub: web, **not checked** in this audit.

---

## 10. Operator coverage on GPU

All requested operators have a Vulkan implementation in this tree (VERIFIED: `support_vulkan = true` in the constructor at the cited line; the only places that set it false are listed in the last column).

| PyTorch op | ncnn layer | Vulkan file:line | Notes |
|---|---|---|---|
| Conv2d (incl. dilation) | Convolution | `src/layer/vulkan/convolution_vulkan.cpp:14` | dilation/stride are specialization constants (`shader/convolution_packed.comp:11-14`). CPU fallback if `dynamic_weight` (`:55-58`) or int8 with non-zero pad value (`:61-65`). |
| Conv2d groups>1 / depthwise | ConvolutionDepthWise | `src/layer/vulkan/convolutiondepthwise_vulkan.cpp:99,161,190-297` | depthwise and general group variants, pack1/pack4/mixed. Fallback if `dynamic_weight` (`:38-41`). The pnnx mapping of grouped Conv2d to this layer was not read (INFERRED). |
| ConvTranspose2d | Deconvolution, DeconvolutionDepthWise | `src/layer/vulkan/deconvolution_vulkan.cpp:42` (only disabling condition: dynamic_weight), `deconvolutiondepthwise_vulkan.cpp:34` | shaders `deconvolution_packed`, `deconvolution_gemm_packed`, `deconvolution_col2im`. |
| BatchNorm | BatchNorm | `src/layer/vulkan/batchnorm_vulkan.cpp:12` | normally folded into conv by pnnx (`tools/pnnx/src/pass_level5.cpp:111`). |
| ReLU | ReLU | `src/layer/vulkan/relu_vulkan.cpp:12` | fusable. |
| ReLU6 | Clip | `src/layer/vulkan/clip_vulkan.cpp:12` | fusable. |
| HardSwish | HardSwish | `src/layer/vulkan/hardswish_vulkan.cpp:12` | fusable only via ncnnoptimize. |
| HardSigmoid | HardSigmoid | `src/layer/vulkan/hardsigmoid_vulkan.cpp:12` | not fusable. |
| SiLU | Swish | `src/layer/vulkan/swish_vulkan.cpp:12` | not fusable. |
| Sigmoid | Sigmoid | `src/layer/vulkan/sigmoid_vulkan.cpp:12` | fusable. |
| Add / Mul (broadcast) | BinaryOp | `src/layer/vulkan/binaryop_vulkan.cpp:12,63,223-246` | scalar and broadcast shaders (`binaryop_broadcast*`). |
| Concat | Concat | `src/layer/vulkan/concat_vulkan.cpp:12` | |
| MaxPool / AvgPool | Pooling | `src/layer/vulkan/pooling_vulkan.cpp:15,285-293,498-564` | all four pad modes handled in code; `FAQ-ncnn-vulkan.md:76` still says "pad SAME not supported" (doc looks stale). |
| Global / adaptive pool | Pooling | `src/layer/vulkan/pooling_vulkan.cpp:110-199,207-243` | multi-pass reduce shaders for global pooling. |
| Linear | InnerProduct, Gemm | `src/layer/vulkan/innerproduct_vulkan.cpp:16`; `src/layer/vulkan/gemm_vulkan.cpp:24` | |
| Resize nearest / bilinear | Interp | `src/layer/vulkan/interp_vulkan.cpp:12,29-72` | bicubic also present (`:76-154`); `align_corner` supported (`:33`). |
| PixelShuffle | PixelShuffle | `src/layer/vulkan/pixelshuffle_vulkan.cpp:12` | |
| Softmax | Softmax | `src/layer/vulkan/softmax_vulkan.cpp:12` | 4-pass (max, exp, sum, div) shaders. |
| Flatten / Reshape | Flatten, Reshape | `src/layer/vulkan/flatten_vulkan.cpp:12`; `src/layer/vulkan/reshape_vulkan.cpp:14` | |

Full Vulkan layer list (65 files): absval batchnorm binaryop cast celu clip concat convolution1d convolution convolutiondepthwise crop deconvolution deconvolutiondepthwise deepcopy dequantize dropout eltwise elu erf flatten gelu gemm groupnorm hardsigmoid hardswish innerproduct instancenorm interp layernorm lrn memorydata mish multiheadattention noop normalize packing padding permute pixelshuffle pooling prelu priorbox quantize reduction relu reorg requantize reshape rmsnorm rotaryembed scale sdpa selu shrink shufflechannel sigmoid slice softmax softplus split swish tanh tile unaryop unfold (`ls src/layer/vulkan/*.cpp`) — VERIFIED. The layer list in `FAQ-ncnn-vulkan.md:74-76` is shorter than the tree.

**Layers without a Vulkan implementation: automatic per-layer CPU fallback** (VERIFIED):

- At load: layer is created with `create_layer_cpu` when no Vulkan creator exists (`src/net.cpp:1649-1657`); if a Vulkan layer clears `support_vulkan` in `load_param`, it is destroyed and re-created as a CPU layer (`src/net.cpp:1786-1831`).
- At run time: before a CPU layer, each GPU bottom blob is downloaded (`record_download`) and the command buffer is **submitted and waited** (`src/net.cpp:256-273,303-305`); when a later Vulkan layer consumes a CPU blob it is uploaded again (`src/net.cpp:242-254`). Each fallback therefore costs a blocking GPU sync plus staging copies in both directions.

---

## 11. Project health and license

| Claim | Evidence | Tag |
|---|---|---|
| ncnn is **BSD 3-Clause** (source and binary). | `LICENSE.txt:3-5` | VERIFIED |
| Third-party listed in `LICENSE.txt`: zlib license (`neon_mathfun.h`, `sse_mathfun.h`, `avx_mathfun.h`), BSD 2-Clause (squeezenet 1.1, caffe.proto), BSD 3-Clause (android.toolchain.cmake). | `LICENSE.txt:9-18,40-47,68-71` | VERIFIED |
| Vulkan path bundles **glslang** as a git submodule (fork `nihui/glslang`), linked into the library (`target_link_libraries(ncnn PRIVATE glslang SPIRV)`) and used at run time for shader compilation. | `.gitmodules`; `CMakeLists.txt:905-926`; `src/CMakeLists.txt:353-355` | VERIFIED |
| glslang licensing is multi-licence: 3-Clause BSD for the core, plus 2-Clause BSD, MIT / Khronos MIT, Apache-2.0, an NVIDIA licence for the preprocessor, and "GPL 3 with special bison exception" text (the file states bison was removed and is not needed to build). Licence texts are in `glslang/LICENSES/`. | `glslang/LICENSE.txt:1-23,68-98,300,943-956`; `ls glslang/LICENSES` | VERIFIED (file headings; full texts not reviewed) |
| `NCNN_SYSTEM_GLSLANG` allows using an external glslang instead. | `CMakeLists.txt:85,868-903` | VERIFIED |
| Vulkan headers/loader are in-house (`src/simplevk.h`, `src/vulkan_header_fix.h`, `NCNN_SIMPLEVK` default ON). Their licence headers were not reviewed. | `CMakeLists.txt:84` | VERIFIED (existence) |
| Health signals visible in the tree: release tag 20261020 with prebuilt links; 2026-dated new sources (`src/ncnn_glsl_ext.comp:1`, `src/layer/vulkan/shader/convolution_packed.comp:1`, `tests/perf/perfutil.h:1`); CI workflows for Android and releases (`.github/workflows/android.yml`, `release.yml`); recent Vulkan work on cooperative matrix, int8 GPU, pipeline cache persistence, batch and kv-cache support (files cited in section 3). | as cited; `git log -1` | VERIFIED |
| Commit cadence, contributor count, issue backlog, stars. | Shallow clone (single commit) — cannot be derived from the tree. | NOT VERIFIED |
| Citation metadata names Ni Hui and "The ncnn contributors". | `CITATION.cff:7-10` | VERIFIED |

---

## Not verified / open items

1. Nothing was built or run; all performance implications for the Xclipse 950 are inferences from code paths.
2. Xclipse subgroup size, `deviceType`, feature bits (`shaderFloat16`, `storageBuffer16BitAccess`, `integerDotProduct4x8BitPackedSignedAccelerated`) and memory-heap layout are not in the device facts; they decide the rough score / flush threshold (32K vs 256K), fp16 mode, `dotPacked4x8EXT` use and blob memory type.
3. Whether the AMD-derived Samsung driver has bugs that ncnn's shaders trip over: no evidence either way in the tree (no 0x144d code, device family absent from support tables).
4. The doc claim that a format-mismatched `ex.input(VkMat)` recurses to a stack overflow was not re-derived from code.
5. How int8 blobs pass through Vulkan layers that have no int8 shader (Pooling, Concat, BinaryOp) was not traced beyond the ncnn2int8 fusion patterns.
6. pnnx mapping details (grouped Conv2d → ConvolutionDepthWise, the `*` footnote on AvgPool2d, Flatten export) were not read in pnnx source.
7. Installed header set (whether `pipeline.h`, `command.h` ship in the SDK) not checked.
8. The build recipe is untested; no NDK r27 or macOS-host specific notes exist in the tree.
9. Existence of the prebuilt Android Vulkan zips on GitHub was not checked on the web (only the README links and the release workflow were read).
10. Project activity metrics cannot be derived from a shallow clone.
11. `python/tests/benchmark.py`, `docs/how-to-use-and-FAQ/FAQ-ncnn-produce-wrong-result.md`, `docs/developer-guide/vulkan-shader-coverage.md`, `benchmark/benchncnn_llm.cpp` were not read.
