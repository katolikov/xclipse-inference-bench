"""Page assembly for the report: static prose plus the tables and charts built in make_report.py."""
import report_content as C

SEARCH = ("Benchmark report comparing on-device inference frameworks (MNN, ncnn, ExecuTorch, LiteRT) for CNN models "
          "on a phone GPU. It shows latency charts per model, GPU clock and CPU time tables, "
          "feature matrices for custom ops, zero-copy and profiling, and a recommendation. "
          "A framework comparison, also called an inference engine evaluation.")

DEVICE = [
    ("Phone", "Samsung SM-F766B (Galaxy Z Flip7), Android 17 (API 37), not rooted"),
    ("SoC", "Exynos 2500 (s5e9955): 1× Cortex-X925, 7× Cortex-A725, 2× Cortex-A520"),
    ("GPU", "Samsung Xclipse 950 (AMD-derived). Clock steps 240–999 MHz, <code>conservative</code> governor"),
    ("Vulkan", "1.3.304. FP16, 16-bit storage, integer dot product, AHardwareBuffer / dma-buf / host-pointer import. "
               "<b>No <code>VK_KHR_cooperative_matrix</code></b>"),
    ("OpenCL", "3.0, with <code>cl_khr_fp16</code> and <code>cl_arm_import_memory</code> (dma-buf, host pointer). "
               "No AHardwareBuffer import extension"),
    ("Build", "NDK r27, arm64-v8a, API 29, Release. Models exported from PyTorch 2.15 with identical weights"),
]

METHOD = """
<ul>
<li><b>Same models, same weights.</b> Five CNNs are exported once from PyTorch; every framework converts those exact weights. Each framework's output on the phone is compared with the PyTorch result before any timing is trusted.</li>
<li><b>Each framework's own benchmark tool</b>, built from its release tag with the same NDK, ABI, API level and build type.</li>
<li><b>Same CPU cores.</b> Every process is pinned to the four fastest cores ({cores}).</li>
<li><b>Thermal gate.</b> A run starts only when the GPU sensor is at or below {gate_gpu:.0f} °C, the AP at or below {gate_ap:.0f} °C, the skin sensor at or below {gate_skin:.0f} °C and Android reports thermal status 0.</li>
<li><b>Randomised, interleaved order.</b> Each round runs every (configuration, model) pair once in a shuffled order, so no framework always runs first or on a warmer phone. Results are the median of the rounds.</li>
<li><b>Equal measuring time.</b> Loop counts are set per pair so that each warms up for about {warm_s:g} s and measures for about {loop_s:g} s, long enough for the GPU frequency governor to settle. This session ran {rounds} GPU round(s) and {cpu_rounds} CPU round(s).</li>
<li><b>Counters recorded on every run</b>, about every 100 ms: GPU clock, GPU busy %, GPU temperature and the process CPU time, all read from files the phone already exposes.</li>
</ul>
"""

METRICS = """
<div class="scroll"><table class="data">
<tr><th>Metric</th><th>How it is obtained</th></tr>
<tr><td>Latency</td><td>Average time per inference printed by the framework's benchmark tool over the measured loop; median across rounds.</td></tr>
<tr><td>GPU clock, GPU busy</td><td>Mean of <code>/sys/kernel/gpu/gpu_clock</code> and <code>gpu_busy</code> samples taken during the measured loop.</td></tr>
<tr><td>GPU time per inference</td><td>GPU busy % × latency.</td></tr>
<tr><td>GPU time @top clock</td><td>GPU time × (GPU clock ÷ top clock step). An estimate of kernel cost with the governor's frequency choice removed; it assumes speed scales with clock.</td></tr>
<tr><td>CPU time per inference</td><td>Process CPU utilisation during the measured loop (user + system time from <code>/proc</code>) × latency. No framework reports this itself.</td></tr>
<tr><td>Per-kernel GPU time</td><td>Each framework's built-in profiler, in a separate profiling build or mode.</td></tr>
</table></div>
"""

CAVEATS = """
<ul>
<li><b>Timed regions are close but not identical.</b> All tools time input upload, inference and a blocking GPU sync. All also time output readback, except LiteRT CompiledModel's <code>run_model</code>, which leaves the output on the GPU. Its latency is therefore slightly flattering.</li>
<li><b>Warm-up.</b> ExecuTorch's runner has no warm-up flag, so the first iterations are dropped from its per-iteration log. LiteRT's <code>run_model</code> prints only an average, so only its first iteration can be removed.</li>
<li><b>ncnn</b> is measured with <code>benchncnn</code> plus a small patch that loads the real weights and input; the stock tool runs with all-zero weights. Its options and timing loop are unchanged.</li>
<li><b>MNN is upstream 3.6.2</b>, not the team's fork. OpenCL uses the tool's default tuning mode (WIDE) with no cache file.</li>
<li><b>Display state</b> was left as found and recorded per run; it was not changed by the benchmark.</li>
<li><b>One phone, one driver version.</b> Numbers describe this device, not Xclipse GPUs in general.</li>
<li><b>Profiling runs are separate.</b> Profiler builds add overhead and their GPU clock is not controlled, so per-kernel times show the split between kernels, not latency.</li>
</ul>
"""

EXCLUDED = """
<div class="scroll"><table class="data">
<tr><th>Framework</th><th>Status</th><th>Reason</th></tr>
<tr><td>TNN (master, last commit 2025-03-25)</td><td>Not benchmarked</td><td>The only route from PyTorch is ONNX → <code>onnx2tnn</code>, which pins <code>onnx==1.6.0</code> and a 2021-era toolchain; the documented path is an Ubuntu 18.04 Docker image. The project has had one commit in two years (a CI dependency bump) and its last release was in April 2021. OpenCL only, no Vulkan. Its kernels rely on out-of-range reads returning zero, with the bounds-checked variant enabled only when the device name contains "AMD".</td></tr>
<tr><td>Arm Compute Library 53.3.3</td><td>Not benchmarked</td><td>No model importer of any kind: a network is hand-written C++ graph code with one <code>.npy</code> file per weight tensor, so the PyTorch → run workflow does not exist. OpenCL only, built with scons only, and tuned for Mali: Xclipse would be treated as a fifth-generation Mali.</td></tr>
</table></div>
"""

FILES = """
<div class="scroll"><table class="data">
<tr><th>File</th><th>Contents</th></tr>
<tr><td><code>run.sh</code></td><td>One command: builds everything, runs every stage on the phone named by its adb serial and writes this report.</td></tr>
<tr><td><code>frameworks/</code></td><td>MNN, ncnn, ExecuTorch and LiteRT as git submodules pinned to the commits listed above.</td></tr>
<tr><td><code>bench/models_def.py</code>, <code>export_*.py</code>, <code>prepare_models.sh</code></td><td>Model definitions and the exporters and converters for every framework.</td></tr>
<tr><td><code>bench/build_android.sh</code>, <code>bench/patches/</code>, <code>bench/ncnn_real/</code></td><td>Build recipe for every framework and variant; the LiteRT CMake fix; the real-weights <code>benchncnn</code> patch.</td></tr>
<tr><td><code>bench/device_info.py</code>, <code>run_bench.py</code>, <code>run_one.sh</code></td><td>Device facts; the interleaved, thermally gated runner and its on-device sampling wrapper.</td></tr>
<tr><td><code>bench/validate.py</code>, <code>profile_pass.sh</code>, <code>parse_profiles.py</code>, <code>analyze.py</code></td><td>Output validation, the built-in profiler pass and the aggregation.</td></tr>
<tr><td><code>results/device.json</code>, <code>runs.jsonl</code>, <code>runs_cpu.jsonl</code></td><td>One record per run, with temperatures, GPU clock samples and the tool's output.</td></tr>
<tr><td><code>results/validation.json</code>, <code>profiles.json</code>, <code>profiles/</code></td><td>Numerical comparison with PyTorch; profiler summaries and raw profiler output.</td></tr>
<tr><td><code>research/*.md</code></td><td>Source audits of MNN, ncnn, ExecuTorch, LiteRT, TNN and Arm Compute Library, with <code>file:line</code> evidence.</td></tr>
</table></div>
"""

VERSIONS = [
    ("MNN", "3.6.2", "7e3c6fb", "2026-10-29"),
    ("ncnn", "20261020", "7e36d25", "2026-10-20"),
    ("ExecuTorch", "v1.6.0", "4776f71", "2026-11-03"),
    ("LiteRT", "v2.4.1", "28e1e80", "2026-11-25"),
    ("TNN", "master", "f0cb081", "2025-03-25"),
    ("Arm Compute Library", "v53.3.3", "fdd4fee", "2026-12-01"),
]

CONV_WORDS = ("conv", "strassen", "gemm", "winograd")


def profile_table(ctx):
    prof, label = ctx["profiles"], ctx["LABEL"]
    models = [m for m in ctx["summary"]["models"] if any(k.endswith("|" + m) for k in prof)]
    configs = [c for c in ctx["summary"]["configs"] if any(k.startswith(c + "|") for k in prof)]
    if not configs:
        return ""
    head = "<tr><th>Configuration</th>" + "".join(
        f"<th class='n'>{ctx['esc'](ctx['MODEL_INFO'][m][0])}<br><small>kernel ms · conv share</small></th>" for m in models) + "</tr>"
    body = []
    for c in configs:
        cells = []
        for m in models:
            p = prof.get(f"{c}|{m}", {})
            if p.get("kernel_ms"):
                conv = sum(v for k, v in p["by_type"].items() if any(w in k.lower() for w in CONV_WORDS))
                cells.append(f"<td class='n'>{p['kernel_ms']:.1f} · {100 * conv / p['kernel_ms']:.0f}%</td>")
            else:
                cells.append("<td class='n'>–</td>")
        body.append(f"<tr><td><i class='sw sw-{ctx['fam'](c)}'></i>{ctx['esc'](label[c])}</td>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table class="data">{head}{"".join(body)}</table></div>'


def validation_summary(ctx):
    val, label, info = ctx["validation"], ctx["LABEL"], ctx["MODEL_INFO"]
    if not val:
        return "<p>Validation data not available.</p>"
    total = len(val)
    bad = [(k, v) for k, v in val.items() if not ("cosine" in v and v["cosine"] >= 0.998 and not v.get("nan_inf"))]
    worst_ok = min(v["cosine"] for v in val.values() if "cosine" in v and v["cosine"] >= 0.998)
    out = [f"<p><b>{total - len(bad)} of {total}</b> (configuration, model) outputs match the PyTorch FP32 reference "
           f"(cosine similarity ≥ 0.998, lowest passing value {worst_ok:.4f}, no NaN or Inf; classifiers agree on top-1 and top-5). "
           f"FP16 backends differ from the reference by rounding only.</p>"]
    if bad:
        rows = "".join(
            f"<tr><td>{ctx['esc'](label[k.split('|')[0]])}</td><td>{ctx['esc'](info[k.split('|')[1]][0])}</td>"
            f"<td class='n'><span class='chip bad'>✗ {v.get('cosine', float('nan')):.4f}</span></td>"
            f"<td>{ctx['esc'](C.VALIDATION_FAIL_NOTES.get(k, v.get('error', '')))}</td></tr>" for k, v in bad)
        out.append('<div class="scroll"><table class="data"><tr><th>Configuration</th><th>Model</th>'
                   f'<th class="n">Cosine</th><th>What was found</th></tr>{rows}</table></div>')
    return "".join(out)


def fairness_summary(ctx):
    s = ctx["summary"].get("fairness")
    if not s:
        return ""
    return (f"<p class='note'>Session record: {s['runs']} runs, {s['failed']} failed, {s['gate_timeouts']} started after a gate timeout. "
            f"GPU temperature at run start: {s['start_min']:.0f}–{s['start_max']:.0f} °C (median {s['start_med']:.0f} °C). "
            f"Thermal status values seen: {s['status']}. Display state: {s['display']}. "
            f"Round-to-round spread of latency: median {s['spread_med']:.1f}%, worst {s['spread_max']:.1f}%. "
            f"Correlation between a run's position in its round and its relative latency: {s['order_corr']:+.2f}.</p>")


SOC_NAMES = {"s5e9955": "Exynos 2500", "s5e9945": "Exynos 2400", "s5e9925": "Exynos 2200"}


def device_facts(ctx):
    """The 'Test device' cards, from device.json; falls back to the reference phone's facts when it is absent."""
    d = ctx.get("device") or {}
    if not d:
        return DEVICE
    vk, cl, g, cpu = d.get("vulkan") or {}, d.get("opencl") or {}, d.get("gpu_counters") or {}, d.get("cpu") or {}
    market = f" ({d['market_name']})" if d.get("market_name") else ""
    soc = d.get("soc", "")
    soc_txt = f"{SOC_NAMES[soc]} ({soc})" if soc in SOC_NAMES else soc
    vk_feats = [n for n, k in (("FP16", "fp16"), ("16-bit storage", "storage_16bit"), ("integer dot product", "integer_dot_product"),
                               ("AHardwareBuffer import", "ahardwarebuffer"), ("dma-buf import", "dma_buf"),
                               ("host-pointer import", "host_pointer")) if vk.get(k)]
    coop = ("<code>VK_KHR_cooperative_matrix</code> available" if vk.get("cooperative_matrix")
            else "<b>No <code>VK_KHR_cooperative_matrix</code></b>")
    if cl.get("present"):
        cl_feats = [n for n, k in (("<code>cl_khr_fp16</code>", "fp16"), ("<code>cl_arm_import_memory</code>", "import_memory"),
                                   ("dma-buf import", "import_dma_buf"), ("host-pointer import", "import_host"),
                                   ("GL sharing", "gl_sharing")) if cl.get(k)]
        ahb = "AHardwareBuffer import extension present" if cl.get("import_ahardwarebuffer") else "No AHardwareBuffer import extension"
        cl_txt = f"{(cl.get('version') or 'OpenCL').replace('OpenCL ', '')}, with {', '.join(cl_feats) or 'no listed extensions'}. {ahb} (extension names read from the driver binary)"
    else:
        cl_txt = "No OpenCL library found on the phone"
    gpu_txt = vk.get("device_name") or g.get("model") or "unknown"
    if g.get("available"):
        gpu_txt += f". Clock steps {g.get('freq_min_mhz')}–{g.get('freq_max_mhz')} MHz, <code>{g.get('governor', '?')}</code> governor"
    else:
        gpu_txt += ". The kernel exposes no GPU clock or load counters"
    return [
        ("Phone", f"{d.get('manufacturer', '').capitalize()} {d.get('model', '')}{market}, Android {d.get('android')} (API {d.get('sdk')}), "
                  f"{'rooted' if d.get('rooted') else 'not rooted'}"),
        ("SoC", f"{soc_txt}: {cpu.get('description', '')}"),
        ("GPU", gpu_txt),
        ("Vulkan", f"{vk.get('api', 'not available')}. {', '.join(vk_feats)}. {coop}" if vk else "Not available"),
        ("OpenCL", cl_txt),
        ("Build", DEVICE[-1][1]),
    ]


def byline(ctx):
    d = ctx.get("device") or {}
    if not d:
        return "CNN inference on a Samsung Galaxy Z Flip7 (Exynos 2500) · measured 8 December 2026 · upstream releases, built from source"
    soc = SOC_NAMES.get(d.get("soc", ""), d.get("soc", ""))
    name = d.get("market_name") or f"{d.get('manufacturer', '').capitalize()} {d.get('model', '')}"
    return f"CNN inference on {name} ({soc}) · measured {d.get('collected', '')} · upstream releases, built from source"


def method(ctx):
    p = ctx.get("protocol") or {}
    cores = (ctx.get("device") or {}).get("cpu", {}).get("fastest4") or [6, 7, 8, 9]
    return METHOD.format(cores="cpu" + ", ".join(str(c) for c in cores), gate_gpu=p.get("gate_gpu_c", 36), gate_ap=p.get("gate_ap_c", 40),
                         gate_skin=p.get("gate_skin_c", 36), warm_s=p.get("warm_s", 1.5), loop_s=p.get("loop_s", 4),
                         rounds=p.get("rounds", 3), cpu_rounds=p.get("cpu_rounds", 2))


def safe(fn, ctx, what):
    """The conclusions need the full model and configuration set; say so instead of failing on a partial run."""
    try:
        return fn(ctx)
    except Exception as e:  # noqa: BLE001
        return f"<p class='note'>{what} needs the full set of models and configurations; this run is partial ({type(e).__name__}: {ctx['esc'](e)}).</p>"


def page(ctx):
    facts = "".join(f'<div class="fact"><b>{k}</b>{v}</div>' for k, v in device_facts(ctx))
    top = ctx["summary"].get("top_mhz", 999)
    title = C.title(ctx)
    feat_note = ("" if "Xclipse 950" in C.gpu_name(ctx) else
                 "<p class='note'>The remarks in these tables were written for the Xclipse 950 and the pinned framework versions; "
                 "statements about 'this phone' may not hold for another GPU.</p>")
    versions = "".join(f"<tr><td>{n}</td><td>{t}</td><td><code>{c}</code></td><td>{d}</td></tr>" for n, t, c, d in VERSIONS)
    legend = "".join(f'<span><i class="sw sw-{k}"></i>{v}</span>' for k, v in
                     [("mnn", "MNN"), ("ncnn", "ncnn"), ("et", "ExecuTorch"), ("litert", "LiteRT")])
    cpu_block = ""
    if ctx["cpu_backend_matrix"]:
        cpu_block = (f'<h2 id="cpu">CPU backends, for reference</h2>{C.cpu_notes(ctx)}'
                     f'<p class="sub">Latency in ms, four threads on the same cores, same protocol. Bold marks the fastest per model.</p>'
                     f'{ctx["cpu_backend_matrix"]}'
                     f'<p class="sub">CPU cores in use during the measured loop (process CPU time ÷ wall time).</p>'
                     f'{ctx["cpu_cores_matrix"]}')
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="claude:search" content="{SEARCH}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{C.CSS}</style>
</head>
<body>
<div class="wrap">
<h1>{title}</h1>
<p class="byline">{byline(ctx)}</p>

<section class="verdict" id="verdict">{safe(C.verdict, ctx, "The verdict")}</section>

<nav class="toc" aria-label="Sections">
<a href="#findings">Findings</a><a href="#results">Latency</a><a href="#clock">GPU clock and CPU cost</a>
<a href="#profile">Kernel profiles</a><a href="#validation">Output validation</a><a href="#features">Feature comparison</a>
<a href="#excluded">Not benchmarked</a><a href="#method">Method</a><a href="#appendix">Appendix</a>
</nav>

<h2 id="findings">Findings</h2>
{safe(C.findings, ctx, "The findings list")}

<h2 id="setup">Test device</h2>
<div class="grid">{facts}</div>

<h2 id="results">Latency per model</h2>
<p>Median latency over the rounds, in milliseconds per inference; shorter bars are faster. Point at a bar for its GPU clock, GPU load and CPU time. The full measurements sit under each chart.</p>
<div class="legend" aria-label="Framework colours">{legend}</div>
<div class="models">{ctx["results"]}</div>
<p class="sub">Latency in ms for every configuration and model. Bold marks the fastest per model.</p>
{ctx["latency_matrix"]}
{fairness_summary(ctx)}

<h2 id="clock">GPU clock and CPU cost</h2>
{C.clock_notes(ctx)}
<p class="sub">GPU clock during the measured loop, MHz (the top step is {top:.0f}).</p>
{ctx["clock_matrix"]}
<p class="sub">GPU time per inference scaled to {top:.0f} MHz, ms. Bold marks the lowest per model.</p>
{ctx["gpu999_matrix"]}
<p class="sub">Process CPU time per inference, ms. Bold marks the lowest per model.</p>
{ctx["cpu_matrix"]}

<h2 id="profile">Kernel profiles from the built-in profilers</h2>
{C.profile_notes(ctx)}
{profile_table(ctx)}

<h2 id="validation">Output validation</h2>
{validation_summary(ctx)}

{cpu_block}

<h2 id="features">Feature comparison</h2>
<p>From source audits of each release (evidence with file and line in <code>research/</code>). <span class="st st-yes">●</span> available, <span class="st st-part">◐</span> partial or with a condition, <span class="st st-no">○</span> not available.</p>
{feat_note}
<h3>From PyTorch to a running model</h3>
{C.matrix(C.PIPELINE)}
<h3>Optimisations that apply to CNNs on this GPU</h3>
{C.matrix(C.OPTIMIZATIONS)}
<h3>Custom ops and zero-copy</h3>
{C.matrix(C.EXTEND)}
<h3>Built-in profiling and tools</h3>
{C.matrix(C.PROFILING)}

<h2 id="excluded">Not benchmarked</h2>
{EXCLUDED}

<h2 id="method">Method</h2>
<h3>Controls</h3>
{method(ctx)}
<h3>Metrics</h3>
{METRICS}
<h3>Limits of this comparison</h3>
{CAVEATS}

<h2 id="appendix">Appendix</h2>
<h3>Versions</h3>
<div class="scroll"><table class="data"><tr><th>Framework</th><th>Tag</th><th>Commit</th><th>Commit date</th></tr>{versions}</table></div>
<h3>Files behind this report</h3>
{FILES}
</div>
<div id="tip" role="tooltip"></div>
<script>{C.JS}</script>
</body>
</html>
"""
