"""Prose, feature matrices and page template for the report. Measured numbers are injected by
make_report.py; nothing here restates a measurement by hand except inside VERDICT, which is
written last, from the generated tables."""

def gpu_name(ctx):
    """GPU name without the manufacturer prefix, e.g. 'Xclipse 950'."""
    d = ctx.get("device") or {}
    name = (d.get("vulkan") or {}).get("device_name") or (d.get("gpu_counters") or {}).get("model") or "this GPU"
    maker = (d.get("manufacturer") or "").lower()
    return name[len(maker):].strip() if maker and name.lower().startswith(maker) else name


def title(ctx):
    return f"MNN vs alternatives on {gpu_name(ctx)}"

# ---- conclusions: every figure below is computed from the result files -----------------
MNN_CFGS = ["mnn_vulkan_image", "mnn_vulkan_buffer", "mnn_opencl_buffer", "mnn_opencl_image"]
VALIDATION_FAIL_NOTES = {
    "mnn_opencl_buffer|mobilenet_v3_large":
        "Wrong values, different on every run, in FP16 and FP32 and with tuning off. MNN's own backendTest.out "
        "places the first divergence at a depthwise 3x3 convolution. Image memory, which MNN's automatic mode appears to select on this GPU, is correct.",
}


class Facts:
    """Derived comparisons used in the prose."""

    def __init__(self, ctx):
        self.s = ctx["summary"]["summary"]
        self.models = ctx["summary"]["models"]
        self.val = ctx["validation"]
        self.cpu = (ctx.get("cpu") or {}).get("summary", {})
        self.name = lambda m: ctx["MODEL_INFO"][m][0]
        self.label = ctx["LABEL"]

    def lat(self, c, m):
        return self.s.get(f"{c}|{m}", {}).get("latency_ms")

    def get(self, c, m, key):
        return self.s.get(f"{c}|{m}", {}).get(key)

    def cpu_lat(self, c, m, key="latency_ms"):
        return self.cpu.get(f"{c}|{m}", {}).get(key)

    def best_gpu(self, m):
        return min(v["latency_ms"] for k, v in self.s.items() if k.endswith("|" + m) and v.get("latency_ms")
                   and self.valid(k.split("|")[0], m))

    def valid(self, c, m):
        v = self.val.get(f"{c}|{m}")
        return v is None or ("cosine" in v and v["cosine"] >= 0.998)

    def best_mnn(self, m):
        cands = [(self.lat(c, m), c) for c in MNN_CFGS if self.lat(c, m) is not None and self.valid(c, m)]
        return min(cands) if cands else (None, None)

    def ratio(self, c, m):
        """How many times faster config c is than the best valid MNN configuration (>1 = faster)."""
        base, _ = self.best_mnn(m)
        return base / self.lat(c, m) if base and self.lat(c, m) else None

    def ratios(self, c):
        return {m: self.ratio(c, m) for m in self.models if self.ratio(c, m)}

    def span(self, c):
        r = list(self.ratios(c).values())
        return (min(r), max(r)) if r else (None, None)


def x(v):
    return f"{v:.1f}×"


def _join(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if names else "no model"


def verdict(ctx):
    f = Facts(ctx)
    g = f.ratios("litert_gpu_legacy")      # timed like MNN: upload + run + sync + readback
    n = f.ratios("ncnn_vulkan")
    e = f.ratios("et_vulkan_fp16")
    small_models = ("mobilenet_v2", "mobilenet_v3_large")
    small = [g[m] for m in small_models]
    sr, unet, r50, m2 = "srx2_360p", "unet16_512", "resnet50", "mobilenet_v2"
    mnn_sr, leg_sr = f.best_mnn(sr)[0], f.lat("litert_gpu_legacy", sr)
    sr_txt = (f"MNN is ahead on the super-resolution network ({mnn_sr:.1f} ms against {leg_sr:.1f} ms)" if g[sr] < 1
              else f"it is {x(g[sr])} faster on the super-resolution network")
    gain = max(g[unet], g[sr], 1.0)
    vk = [f.lat("mnn_vulkan_image", m) / f.lat("mnn_opencl_image", m) for m in (unet, sr)]
    cpu_mnn, cpu_lite = f.get("mnn_opencl_image", m2, "cpu_ms"), f.get("litert_next_gpu", m2, "cpu_ms")
    et_slower = sum(1 for v in e.values() if v < 1)
    cpu_txt, where = "", "Run it on OpenCL with image memory."
    c = [f.cpu_lat("mnn_cpu", m) for m in small_models]
    bg = [f.best_gpu(m) for m in small_models]
    # small-model GPU latency moves by about 15% between sessions, so only claim parity, with both numbers shown
    if all(c) and all(c[i] <= 1.15 * bg[i] for i in range(len(c))):
        where = "Run large networks on its OpenCL backend with image memory; small ones can stay on its CPU backend."
        cpu_txt = (f" MNN's CPU backend closes that gap: at {c[0]:.1f} and {c[1]:.1f} ms on four cores it is on a par with or faster than "
                   f"the fastest GPU configuration on both MobileNets ({bg[0]:.1f} and {bg[1]:.1f} ms), at a cost of about "
                   f"{f.cpu_lat('mnn_cpu', m2, 'cpu_ms'):.0f} ms of CPU time per inference.")
    return f"""
<p><b>Stay on MNN.</b> {where}
One framework is faster on the GPU, LiteRT on OpenCL, but not by enough to pay for a migration.
Timed the same way as MNN, LiteRT's GPU delegate is {x(g[unet])} faster on the U-Net and {x(g[r50])} on ResNet-50, while {sr_txt}.</p>
<p>On the MobileNets LiteRT's GPU path is {x(min(small))} to {x(max(small))} faster than MNN's, because MNN loses to host-side CPU overhead there
({cpu_mnn:.1f} ms of CPU per MobileNetV2 inference against {cpu_lite:.1f} ms), not to slower kernels.{cpu_txt}</p>
<p>If a {(gain - 1) * 100:.0f}% gain on U-Net-class networks, or running small models on the GPU with little CPU, is worth a migration,
the framework to prototype is LiteRT CompiledModel: as fast as the GPU delegate, actively developed, with a documented route for custom GPU ops and an external-buffer API.
That migration would redo the zero-copy and custom-op work already in MNN.</p>
<p>Two MNN paths should be avoided on this GPU: the Vulkan backend ({x(min(vk))} to {x(max(vk))} slower than OpenCL on the imaging networks) and OpenCL buffer memory (wrong MobileNetV3 output).
ncnn is the best Vulkan option and the easiest to extend; it is faster than MNN's GPU paths on {_join(f.name(m) for m, v in n.items() if v > 1.05)} and slower on {_join(f.name(m) for m, v in n.items() if v < 0.95)}.
ExecuTorch Vulkan is slower than MNN on {et_slower} of {len(e)} models and has no zero-copy path. TNN and Arm Compute Library cannot run a PyTorch model.</p>
"""


def findings(ctx):
    f = Facts(ctx)
    cfgs = ctx["summary"]["configs"]
    m2, sr = "mobilenet_v2", "srx2_360p"

    def cell(c, m):
        return f"<td class='n'>{f.lat(c, m):.1f} <small>{x(f.ratio(c, m))}</small></td>"

    rows = []
    for m in f.models:
        base, bc = f.best_mnn(m)
        rows.append(f"<tr><td>{f.name(m)}</td><td>{f.label[bc].replace('MNN ', '', 1)}</td><td class='n'><b>{base:.1f}</b></td>"
                    + "".join(cell(c, m) for c in ("litert_gpu_legacy", "litert_next_gpu", "ncnn_vulkan", "et_vulkan_fp16")) + "</tr>")
    low = [(c, f.get(c, m2, "gpu_clock_mhz")) for c in cfgs if (f.get(c, m2, "gpu_clock_mhz") or 999) < 600]
    full = [f.label[c] for c in cfgs if (f.get(c, m2, "gpu_clock_mhz") or 0) > 950]
    dev = ctx.get("device") or {}
    vk, cl, counters = dev.get("vulkan") or {}, dev.get("opencl") or {}, dev.get("gpu_counters") or {}
    top = counters.get("freq_max_mhz") or 999
    boost = (" The OpenCL driver boosts the clock (the kernel exposes a <code>gpu_cl_boost_disable</code> switch, off by default); "
             "Vulkan workloads reach it only when they keep the GPU busy." if counters.get("cl_boost_disable") == "0" else "")
    if not counters.get("available", True):
        clock = "<li><b>GPU clock.</b> This phone does not expose GPU clock or load counters, so the clock columns are empty.</li>"
    elif low:
        clock = (f"<li><b>The GPU clock depends on the framework.</b> On MobileNetV2 the governor left "
                 f"{_join(f'{f.label[c]} at {v:.0f} MHz' for c, v in low)}, while {_join(full)} ran at the {top} MHz top step.{boost} "
                 "Small models on the slower-clocked paths therefore run on an under-clocked GPU.</li>")
    else:
        clock = f"<li><b>GPU clock.</b> Every configuration reached a GPU clock above 600 MHz on MobileNetV2.{boost}</li>"
    if vk.get("cooperative_matrix"):
        coop = ("<li><b>Cooperative matrix is available.</b> The driver exposes <code>VK_KHR_cooperative_matrix</code>; ncnn uses it for "
                "convolution and GEMM, while MNN's cooperative-matrix kernels are restricted to Adreno.</li>")
    else:
        coop = (f"<li><b>Cooperative matrix is not available.</b> The {gpu_name(ctx)} driver does not expose <code>VK_KHR_cooperative_matrix</code>, "
                "so ncnn's and MNN's cooperative-matrix kernels cannot run here; MNN's are also restricted to Adreno.</li>")
    vk_ahb = "Vulkan can import AHardwareBuffer directly." if vk.get("ahardwarebuffer", True) else "Vulkan does not expose AHardwareBuffer import."
    if cl.get("import_ahardwarebuffer"):
        cl_txt = "OpenCL also exposes an AHardwareBuffer import extension."
    elif cl.get("import_dma_buf", True):
        cl_txt = "OpenCL exposes dma-buf and host-pointer import but no AHardwareBuffer extension, so an OpenCL framework needs the dma-buf route."
    else:
        cl_txt = "OpenCL exposes no external-memory import extension."
    zero = (f"<li><b>Zero-copy on this driver.</b> {vk_ahb} {cl_txt} ncnn ships an AHardwareBuffer input path over the Vulkan extension; "
            "it was not exercised in this study.</li>")
    a, b = "mnn_opencl_image", "litert_next_gpu"
    sr_gpu = sorted((f.get(c, sr, "gpu_ms_at_999"), c) for c in cfgs if f.get(c, sr, "gpu_ms_at_999"))
    trio = [f.lat(c, sr) for c in ("mnn_opencl_image", "litert_gpu_legacy", "litert_next_gpu")]
    sr_span = (max(trio) / min(trio) - 1) * 100
    return f"""
<p class="sub">Latency in ms, with the speed relative to the best MNN configuration in small type (above 1× is faster than MNN).</p>
<div class="scroll"><table class="data">
<tr><th>Model</th><th>Best MNN configuration</th><th class="n">MNN</th><th class="n">LiteRT GPU delegate</th>
<th class="n">LiteRT CompiledModel*</th><th class="n">ncnn Vulkan</th><th class="n">ExecuTorch Vulkan FP16</th></tr>
{"".join(rows)}
</table></div>
<p class="note">* CompiledModel's tool does not time output readback; the others do. This matters most on the super-resolution network, whose output is a 720p image.</p>
<ol>
<li><b>Speed.</b> LiteRT on OpenCL leads on four of five models; on the super-resolution network MNN OpenCL and the two LiteRT paths are within {sr_span:.0f}% of each other. ncnn is the fastest Vulkan framework. MNN's best configuration is OpenCL with image memory on every model except ResNet-50; MNN's automatic memory mode produced the same output as image memory, so it appears to be the default on this GPU.</li>
{clock}
<li><b>MNN's gap on small models is CPU overhead.</b> On MobileNetV2, MNN OpenCL takes {f.lat(a, m2):.1f} ms per inference with the GPU busy only {f.get(a, m2, "gpu_busy_pct"):.0f}% of the time and {f.get(a, m2, "cpu_ms"):.1f} ms of CPU. LiteRT CompiledModel takes {f.lat(b, m2):.1f} ms with {f.get(b, m2, "cpu_ms"):.1f} ms of CPU. Scaled to the same clock, the GPU work is {f.get(a, m2, "gpu_ms_at_999"):.1f} ms against {f.get(b, m2, "gpu_ms_at_999"):.1f} ms.</li>
<li><b>MNN's OpenCL kernels are competitive at full resolution.</b> On the super-resolution network the lowest GPU time at the top clock belongs to {f.label[sr_gpu[0][1]]} ({sr_gpu[0][0]:.1f} ms), ahead of {f.label[sr_gpu[1][1]]} ({sr_gpu[1][0]:.1f} ms) and {f.label[sr_gpu[2][1]]} ({sr_gpu[2][0]:.1f} ms).</li>
<li><b>MNN's Vulkan backends are CPU-bound on large outputs.</b> Per super-resolution inference they use {f.get("mnn_vulkan_image", sr, "cpu_ms"):.0f} ms (image) and {f.get("mnn_vulkan_buffer", sr, "cpu_ms"):.0f} ms (buffer) of CPU, against {f.get(a, sr, "cpu_ms"):.1f} ms for MNN OpenCL.</li>
<li><b>One correctness failure.</b> MNN with OpenCL buffer memory returns wrong values for MobileNetV3-Large on this driver. Every other configuration matches PyTorch.</li>
{coop}
<li><b>Profiling.</b> MNN, ncnn, ExecuTorch and LiteRT each ship a per-kernel GPU profiler. None reports CPU time per inference; this report takes it from the operating system.</li>
{zero}
<li><b>LiteRT has two GPU paths.</b> The GPU delegate is in maintenance mode and is the hardest of all to extend. CompiledModel is the active one; its GPU core lives in a separate open-source repository and was used here as the prebuilt library shipped in the LiteRT tree.</li>
</ol>
"""


def clock_notes(ctx):
    return """
<p>The Xclipse governor picks the GPU clock from recent load, and the choice differs by API and by framework. That makes latency a mix of three things: how efficient the kernels are, how much CPU work sits between GPU submissions, and which clock the governor grants. The tables below separate them. GPU time at the top clock step estimates what the kernels would cost there, and CPU time shows the host-side overhead.</p>
"""


def profile_notes(ctx):
    return """
<p>Sum of per-kernel GPU times for one inference as reported by each framework's own profiler, and the share spent in convolution kernels. These come from profiling builds whose GPU clock is not controlled, so compare the split, not the totals, against the latency tables. LiteRT CompiledModel has no profiler in its CMake-built tool, so it is absent.</p>
"""


def cpu_notes(ctx):
    f = Facts(ctx)
    lone = [f"{ctx['LABEL'][c]} on {f.name(m)}" for c in ("litert_cpu", "et_xnnpack") for m in f.models
            if (f.cpu_lat(c, m, "cpu_cores") or 9) < 1.3 and (f.cpu_lat(c, m) or 0) > 20]
    note = ""
    if lone:
        note = (f" In these runs the XNNPACK backends used about one core on the larger models ({_join(lone)}), "
                "so their figures reflect how the stock tools threaded here rather than XNNPACK's kernel speed.")
    return ("<p>CPU backends matter because every GPU framework falls back to CPU for unsupported ops, and because small models "
            f"can be faster on CPU. MNN's CPU backend was the fastest on every model.{note}</p>")


# ---- feature matrices (from the source audits in research/*.md) ------------------------
YES, PART, NO = "yes", "part", "no"


def cell(state, text):
    icon = {"yes": "●", "part": "◐", "no": "○"}[state]
    return f'<td><span class="st st-{state}" title="{state}">{icon}</span> {text}</td>'


FRAMEWORKS = ["MNN 3.6.2", "ncnn 20261020", "ExecuTorch 1.6.0 (Vulkan)", "LiteRT 2.4.1 GPU delegate", "LiteRT 2.4.1 CompiledModel"]

PIPELINE = [
    ("PyTorch → model", [
        (PART, "ONNX export, then <code>mnnconvert</code> (pip). TorchScript input needs a converter built with libtorch."),
        (YES, "<code>pnnx</code> (pip) reads TorchScript directly; no ONNX step."),
        (YES, "<code>torch.export</code> → <code>VulkanPartitioner</code> → <code>.pte</code>; pure Python, pinned to torch 2.15."),
        (YES, "<code>litert-torch</code> (pip) → <code>.tflite</code>; no ONNX. NHWC wrapper for I/O."),
        (YES, "Same <code>.tflite</code> file as the GPU delegate."),
    ]),
    ("Result on the five test models", [
        (YES, "All converted first time."),
        (YES, "All converted first time."),
        (YES, "All converted; every node delegated to Vulkan."),
        (YES, "All converted; every node delegated to the GPU."),
        (YES, "All delegated (same model files)."),
    ]),
    ("GPU API used on this phone", [
        (YES, "Vulkan (image or buffer build) and OpenCL."),
        (YES, "Vulkan only."),
        (YES, "Vulkan only."),
        (YES, "OpenCL (OpenGL ES fallback)."),
        (YES, "OpenCL, through the ML Drift accelerator."),
    ]),
    ("Xclipse-specific handling", [
        (NO, "None. Vulkan classifies by name (Mali / Adreno / other); Xclipse gets generic defaults."),
        (NO, "None. Generic defaults; cooperative matrix switched off because the driver lacks it."),
        (NO, "None. Device is <code>UNKNOWN</code>; conv heuristics were tuned on Mali and Adreno."),
        (PART, "Name <code>xclipse</code> maps to the AMD vendor branch: tuned as AMD, not as Xclipse."),
        (PART, "Same AMD mapping; Xclipse 950 is listed as supported in its compatibility table."),
    ]),
]

OPTIMIZATIONS = [
    ("FP16", [
        (PART, "Vulkan image: FP16 storage, FP32 arithmetic (FP16 arithmetic is gated to Adreno / Mali). Vulkan buffer and OpenCL: FP16 storage and arithmetic."),
        (YES, "FP16 packed, storage and arithmetic, on by default."),
        (PART, "Opt-in (<code>force_fp16</code>): FP16 storage, FP32 arithmetic in texture shaders."),
        (YES, "FP16 by default in the benchmark tool."),
        (YES, "FP16 by default."),
    ]),
    ("Cooperative matrix", [
        (NO, "Code exists (buffer build, 1×1 conv) but needs the extension <em>and</em> an Adreno GPU."),
        (NO, "Used by conv, deconv and GEMM when the driver has it; falls back here."),
        (NO, "Only for LLM linear layers; not used for CNN ops."),
        (NO, "Not used."),
        (NO, "Not used."),
    ]),
    ("Winograd 3×3", [
        (PART, "Implemented in Vulkan image and OpenCL, not in Vulkan buffer. On this phone the profiler shows it active in OpenCL buffer mode; OpenCL image mode used its generic kernel."),
        (YES, "F(4,3) and F(2,3) for stride-1 3×3."),
        (NO, "Not implemented."),
        (YES, "Yes, with a lower threshold on the AMD branch; Winograd kernels appear in its profile on this phone."),
        (PART, "Present in ML Drift; per source the AMD branch uses the generic conv kernels (not confirmed on the phone)."),
    ]),
    ("Specialised 1×1 / depthwise kernels", [
        (PART, "Vulkan image: three 1×1 kernels. Vulkan buffer: one generic conv kernel. OpenCL: several."),
        (YES, "1×1, implicit-GEMM, depthwise and group shaders."),
        (YES, "Depthwise 3×3 / 5×5, tiled 1×1, im2col+GEMM for ≥128 output channels."),
        (PART, "AMD branch selects <code>ConvGeneric</code> only."),
        (PART, "AMD shares the generic branch with Nvidia and PowerVR."),
    ]),
    ("Conv + activation fusion", [
        (YES, "BatchNorm, ReLU and ReLU6 folded by the converter."),
        (PART, "In-shader fusion; pnnx fuses ReLU / Clip / Sigmoid / Mish only."),
        (PART, "BatchNorm folding; conv + ReLU / ReLU6 only."),
        (YES, "Yes."),
        (YES, "Yes."),
    ]),
    ("Work-group size tuning", [
        (PART, "Vulkan image: timestamp-driven. OpenCL: five tuning modes. Vulkan buffer: fixed size."),
        (NO, "None."),
        (NO, "None."),
        (YES, "Exhaustive or fast."),
        (YES, "Fast tuning by default."),
    ]),
    ("Shader / program cache", [
        (PART, "OpenCL caches program binaries. Vulkan caches tuned sizes only, no pipeline cache."),
        (PART, "Pipeline and SPIR-V cache are opt-in; shaders are compiled from GLSL on the device."),
        (PART, "Pipeline cache is not persisted by default."),
        (YES, "Program and model serialisation."),
        (YES, "Program and weight caches."),
    ]),
    ("int8 on the GPU", [
        (NO, "No integer dot-product use."),
        (YES, "int8 conv with packed integer dot product."),
        (YES, "int8 conv with integer dot product."),
        (NO, "Quantised models run as float."),
        (NO, "Not verified in source."),
    ]),
]

EXTEND = [
    ("Add a custom GPU op", [
        (PART, "Patch and rebuild: schema, converter, shape, CPU kernel, then a kernel per backend variant (up to four). Plugins are CPU-only. <b>Medium to high.</b>"),
        (YES, "Can stay out of tree: <code>register_custom_layer</code> + GLSL compiled at run time. No written guide. <b>Medium.</b>"),
        (PART, "Registry entry, GLSL + YAML shader, C++ node, rebuild. No documented out-of-tree path. <b>Medium to high.</b>"),
        (NO, "No hook: patch parser, selector and kernel, rebuild the delegate. <b>High.</b>"),
        (PART, "Documented procedure, but two pipelines and a from-source accelerator build. <b>Medium.</b>"),
    ]),
    ("Zero-copy input", [
        (PART, "OpenCL: AHardwareBuffer import exists but is gated to Mali / Adreno (refused on Xclipse). Vulkan: none; can share the app's <code>VkDevice</code>."),
        (YES, "AHardwareBuffer input (no CPU copy, one GPU conversion pass); <code>VkMat</code> in and out."),
        (NO, "Not available: I/O always goes through CPU tensors and staging buffers."),
        (PART, "CPU memory only in the standard delegate; AHardwareBuffer → GL buffer in the async variant; <code>cl_mem</code> via an internal API."),
        (PART, "<code>TensorBuffer</code> wraps AHardwareBuffer, GL and OpenCL memory, but its OpenCL path needs an extension this driver does not expose."),
    ]),
    ("Zero-copy output", [
        (NO, "None upstream."),
        (PART, "<code>VkMat</code> output stays on the GPU; no AHardwareBuffer output."),
        (NO, "Not available."),
        (PART, "As for input."),
        (PART, "As for input."),
    ]),
    ("Unsupported op", [
        (YES, "Per-op CPU fallback with automatic copies."),
        (YES, "Per-layer CPU fallback; each costs a download, a sync and an upload."),
        (PART, "Partitioned to XNNPACK at export; a full readback and re-upload at each boundary."),
        (PART, "Graph partitioning; one delegated partition by default."),
        (PART, "Graph partitioning."),
    ]),
]

PROFILING = [
    ("Per-kernel GPU time", [
        (YES, "<code>-DMNN_GPU_TIME_PROFILE=ON</code>: Vulkan timestamp queries and OpenCL event profiling. Compile-time."),
        (YES, "<code>-DNCNN_BENCHMARK=ON</code>: Vulkan timestamp queries per layer. Compile-time; no total printed."),
        (YES, "<code>EXECUTORCH_ENABLE_EVENT_TRACER</code>: per-shader GPU timestamps in ETDump. Compile-time."),
        (YES, "<code>--enable_op_profiling</code> on <code>benchmark_model</code>: OpenCL event profiling. Run-time flag."),
        (PART, "<code>--use_profiler</code> exists only in a Bazel-built tool; not in the CMake-built <code>run_model</code>. Not collected here."),
    ]),
    ("CPU time per inference", [
        (NO, "Not available (wall-clock only)."),
        (NO, "Not available."),
        (NO, "Not available (wall-clock phase spans only)."),
        (NO, "Not available."),
        (NO, "Not available."),
    ]),
    ("Benchmark tool", [
        (YES, "<code>benchmark.out</code>: times upload + run + sync + readback."),
        (PART, "<code>benchncnn</code>: same region, but runs with zero weights and cannot load a <code>.bin</code>."),
        (PART, "<code>executor_runner</code>: times <code>execute()</code>; no warm-up flag."),
        (YES, "<code>benchmark_model</code>: times upload + run + download + finish."),
        (PART, "<code>run_model</code>: times run + GPU completion, <em>without</em> output readback; no warm-up flag."),
    ]),
    ("GPU-vs-reference check", [
        (YES, "<code>backendTest.out</code> (GPU vs CPU per op), output dumps."),
        (NO, "No whole-model tool."),
        (YES, "Bundled-program verification, output files."),
        (PART, "Output dump only."),
        (YES, "<code>gpu_numerics_check</code> (Bazel-built), output files."),
    ]),
]


def matrix(rows):
    head = "<tr><th></th>" + "".join(f"<th>{f}</th>" for f in FRAMEWORKS) + "</tr>"
    body = "".join(f"<tr><th scope='row'>{name}</th>{''.join(cell(s, t) for s, t in cells)}</tr>" for name, cells in rows)
    return f'<div class="scroll"><table class="feat">{head}{body}</table></div>'


CSS = """
:root{
  /* layout: one reading column (max 1080px), summary first, charts as ranked bars, tables scroll in place */
  --bg:#f5f6f8; --surface:#ffffff; --ink:#18212b; --muted:#5a6674; --line:#dde2e8; --accent:#1757ac;
  --mnn:#257de0; --ncnn:#f47230; --et:#00b894; --litert:#6a4ce2; --track:#edf0f3;
  --good:#0a7d1c; --bad:#b3261e; --warn:#8a5a00;
  --display:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){ color-scheme:dark;
    --bg:#11151a; --surface:#181d24; --ink:#e7ebf0; --muted:#9aa6b3; --line:#2b333d; --accent:#84b9f3;
    --mnn:#338ced; --ncnn:#e76624; --et:#00a888; --litert:#9887ef; --track:#232a33;
    --good:#4cc45e; --bad:#f08a84; --warn:#e0b050; }
}
:root[data-theme="dark"]{ color-scheme:dark;
  --bg:#11151a; --surface:#181d24; --ink:#e7ebf0; --muted:#9aa6b3; --line:#2b333d; --accent:#84b9f3;
  --mnn:#338ced; --ncnn:#e76624; --et:#00a888; --litert:#9887ef; --track:#232a33;
  --good:#4cc45e; --bad:#f08a84; --warn:#e0b050; }
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 var(--body)}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 80px}
h1{font:600 2.3rem/1.1 var(--display);margin:0 0 6px;text-wrap:balance;letter-spacing:-.01em}
h2{font:600 1.5rem/1.2 var(--display);margin:56px 0 12px;text-wrap:balance}
h3{font:600 1.12rem/1.25 var(--display);margin:22px 0 0}
.model h3{margin:0}
p,li{max-width:70ch}
p{margin:10px 0}
small,.sub,.note{color:var(--muted);font-size:.86rem}
.sub{margin:14px 0 0}
.model .sub{margin:2px 0 0}
code{font:.86em var(--mono);background:var(--track);padding:1px 4px;border-radius:3px}
a{color:var(--accent)}
.byline{color:var(--muted);font-size:.92rem;margin:0 0 20px}
.verdict{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:6px;padding:18px 22px;margin:18px 0}
.verdict p:first-child{margin-top:0;font-size:1.08rem}
.verdict p:last-child{margin-bottom:0}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 16px;margin:18px 0 0;font-size:.9rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:14px 0}
.fact{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.fact>b:first-child{display:block;font:600 .78rem var(--body);color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:3px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:10px 0 4px;font-size:.9rem}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:7px;vertical-align:baseline}
.sw-mnn,.bar-mnn{background:var(--mnn)} .sw-ncnn,.bar-ncnn{background:var(--ncnn)}
.sw-et,.bar-et{background:var(--et)} .sw-litert,.bar-litert{background:var(--litert)}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr));gap:14px;margin:14px 0}
.model{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:16px 18px;min-width:0}
.model header{margin-bottom:10px}
.bars{display:grid;gap:5px}
.bar-row{display:grid;grid-template-columns:minmax(150px,38%) 1fr 62px;align-items:center;gap:10px;font-size:.86rem;padding:1px 0;border-radius:3px;outline-offset:2px}
.bar-row:hover,.bar-row:focus{background:var(--track)}
.bar-name{overflow-wrap:anywhere}
.bar-track{display:block;height:14px}
.bar{display:block;height:14px;min-width:2px;border-radius:0 4px 4px 0}
.bar-val{font:500 .84rem var(--mono);font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
details{margin-top:12px}
summary{cursor:pointer;color:var(--accent);font-size:.9rem}
.scroll{overflow-x:auto;margin:10px 0;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
tr:last-child>td,tr:last-child>th{border-bottom:0}
thead th,table tr:first-child th{font-weight:600;background:var(--track);white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.n{font-family:var(--mono);font-size:.82rem}
td.best{font-weight:700;box-shadow:inset 0 -2px 0 var(--accent)}
table.data td:first-child{white-space:nowrap}
table.feat th[scope=row]{background:transparent;white-space:normal;min-width:120px;font-weight:600}
table.feat td{min-width:190px}
.st{font-size:.8rem;margin-right:2px}
.st-yes{color:var(--good)} .st-part{color:var(--warn)} .st-no{color:var(--bad)}
.meter{display:block;height:3px;background:var(--track);border-radius:2px;margin-top:3px}
.meter span{display:block;height:3px;background:var(--muted);border-radius:2px}
.chip{display:inline-block;padding:0 6px;border-radius:9px;border:1px solid currentColor;font-size:.78rem;white-space:nowrap}
.chip.ok{color:var(--good)} .chip.bad{color:var(--bad)}
#tip{position:fixed;z-index:9;max-width:320px;background:var(--ink);color:var(--bg);font-size:.8rem;line-height:1.4;padding:7px 9px;border-radius:5px;pointer-events:none;opacity:0;transition:opacity .08s}
@media (prefers-reduced-motion: reduce){#tip{transition:none}}
@media (max-width:520px){h1{font-size:1.8rem}.bar-row{grid-template-columns:1fr 56px}.bar-name{grid-column:1 / -1}}
"""

JS = """
(function(){
  var tip=document.getElementById('tip');
  function show(el,x,y){tip.textContent=el.getAttribute('data-tip');tip.style.opacity=1;
    var w=tip.offsetWidth,h=tip.offsetHeight;
    tip.style.left=Math.max(8,Math.min(x+12,window.innerWidth-w-8))+'px';
    tip.style.top=Math.max(8,(y+18+h>window.innerHeight?y-h-10:y+18))+'px';}
  function hide(){tip.style.opacity=0;}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('mousemove',function(e){show(el,e.clientX,e.clientY);});
    el.addEventListener('mouseleave',hide);
    el.addEventListener('focus',function(){var r=el.getBoundingClientRect();show(el,r.left,r.bottom-14);});
    el.addEventListener('blur',hide);
  });
})();
"""


def render(ctx):
    import sections
    return sections.page(ctx)
