#!/usr/bin/env python3
"""Build report/index.html from the result files, so no measured number is typed by hand.

Inputs (all under results/):
  summary.json      per-(config, model) statistics from analyze.py (GPU session)
  summary_cpu.json  the same for the CPU reference session (optional)
  validation.json   output-vs-PyTorch comparison from validate.py
  profiles.json     per-kernel GPU-time summary from parse_profiles.py (optional)
  device.json       facts about the phone from device_info.py
  protocol.json     thermal gate limits, round counts and loop lengths used (written by run.sh)
  state_check.jsonl screen-on against screen-off spot check from state_check.py (optional)
Prose, feature matrices and device facts come from report_content.py.

Usage: make_report.py <results_dir> <out_html>
"""
import html
import json
import pathlib
import sys

import report_content as C

FAMILY = {"mnn": "MNN", "ncnn": "ncnn", "et": "ExecuTorch", "litert": "LiteRT"}
LABEL = {
    "mnn_vulkan_image": "MNN Vulkan image",
    "mnn_vulkan_buffer": "MNN Vulkan buffer",
    "mnn_opencl_buffer": "MNN OpenCL buffer",
    "mnn_opencl_image": "MNN OpenCL image",
    "ncnn_vulkan": "ncnn Vulkan",
    "et_vulkan_fp16": "ExecuTorch Vulkan FP16",
    "et_vulkan_fp32": "ExecuTorch Vulkan FP32",
    "litert_gpu_legacy": "LiteRT GPU delegate",
    "litert_next_gpu": "LiteRT CompiledModel",
    "mnn_cpu": "MNN CPU",
    "ncnn_cpu": "ncnn CPU",
    "et_xnnpack": "ExecuTorch XNNPACK",
    "litert_cpu": "LiteRT XNNPACK",
    "litert_next_cpu": "LiteRT CompiledModel CPU",
}
MODEL_INFO = {
    "mobilenet_v2": ("MobileNetV2", "224×224 · 0.30 GMACs · depthwise-separable classifier"),
    "mobilenet_v3_large": ("MobileNetV3-Large", "224×224 · 0.22 GMACs · hard-swish, squeeze-excite"),
    "resnet50": ("ResNet-50", "224×224 · 4.09 GMACs · dense 3×3 / 1×1 convolutions"),
    "unet16_512": ("U-Net (base 16)", "512×512 · 9.28 GMACs · 3×3 convs, transposed conv, concat"),
    "srx2_360p": ("SR ×2 (360p → 720p)", "640×360 · 4.74 GMACs · 16-channel full-resolution convs, PixelShuffle"),
}


TOP = 999.0  # top GPU clock step in MHz; set from summary.json in main()


def fam(cfg):
    return cfg.split("_")[0]


def esc(s):
    return html.escape(str(s))


def fmt(v, nd=1, dash="–"):
    if v is None:
        return dash
    return f"{v:.{nd}f}"


def bar_chart(model, rows, max_ms, validation):
    """Ranked horizontal bars for one model. rows: list of (cfg, summary) sorted fastest first."""
    out = [f'<div class="bars" role="list" aria-label="Latency for {esc(MODEL_INFO[model][0])}">']
    for cfg, s in rows:
        w = 100.0 * s["latency_ms"] / max_ms
        v = validation.get(f"{cfg}|{model}", {})
        flag = ""
        if v and not C.output_ok(v):
            flag = f' <span class="chip bad">✗ {"wrong output" if "cosine" in v else "output not checked"}</span>'
        tip = (f"{LABEL[cfg]}: {s['latency_ms']:.2f} ms median of {s['rounds_ok']} rounds "
               f"({s['latency_min']:.2f}–{s['latency_max']:.2f}); GPU {fmt(s.get('gpu_clock_mhz'), 0)} MHz, "
               f"{fmt(s.get('gpu_busy_pct'), 0)}% busy; CPU {fmt(s.get('cpu_ms'), 2)} ms per inference")
        out.append(
            f'<div class="bar-row" role="listitem" tabindex="0" data-tip="{esc(tip)}">'
            f'<span class="bar-name"><i class="sw sw-{fam(cfg)}"></i>{esc(LABEL[cfg])}{flag}</span>'
            f'<span class="bar-track"><span class="bar bar-{fam(cfg)}" style="width:{w:.2f}%"></span></span>'
            f'<span class="bar-val">{s["latency_ms"]:.1f} ms</span></div>')
    out.append("</div>")
    return "\n".join(out)


def model_table(model, rows, validation):
    head = ("<tr><th>Configuration</th><th class='n'>Latency, ms<br><small>median (range)</small></th>"
            "<th class='n'>Best<br><small>ms</small></th><th class='n'>GPU clock<br><small>MHz</small></th>"
            "<th class='n'>GPU busy<br><small>%</small></th><th class='n'>GPU time<br><small>ms / inf.</small></th>"
            f"<th class='n'>GPU time @{TOP:.0f} MHz<br><small>ms / inf.</small></th>"
            "<th class='n'>CPU time<br><small>ms / inf.</small></th>"
            "<th class='n'>Output vs PyTorch<br><small>cosine</small></th></tr>")
    body = []
    for cfg, s in rows:
        v = validation.get(f"{cfg}|{model}", {})
        if "cosine" in v:
            ok = C.output_ok(v)
            cos = f'<span class="chip {"ok" if ok else "bad"}">{"✓" if ok else "✗"} {v["cosine"]:.5f}</span>'
        elif v.get("error"):
            cos = '<span class="chip bad">✗ no output</span>'
        else:
            cos = "–"
        clock = s.get("gpu_clock_mhz")
        meter = (f'<span class="meter"><span style="width:{min(100.0, 100.0 * clock / TOP):.0f}%"></span></span>' if clock else "")
        body.append(
            f"<tr><td><i class='sw sw-{fam(cfg)}'></i>{esc(LABEL[cfg])}</td>"
            f"<td class='n'><b>{s['latency_ms']:.2f}</b> <small>({s['latency_min']:.1f}–{s['latency_max']:.1f})</small></td>"
            f"<td class='n'>{fmt(s.get('best_ms'), 2)}</td>"
            f"<td class='n'>{fmt(clock, 0)}{meter}</td><td class='n'>{fmt(s.get('gpu_busy_pct'), 0)}</td>"
            f"<td class='n'>{fmt(s.get('gpu_busy_ms'), 2)}</td><td class='n'>{fmt(s.get('gpu_ms_at_999'), 2)}</td>"
            f"<td class='n'>{fmt(s.get('cpu_ms'), 2)}</td><td class='n'>{cos}</td></tr>")
    return f'<div class="scroll"><table class="data">{head}{"".join(body)}</table></div>'


def results_section(summary, validation, configs):
    parts = []
    for model in summary["models"]:
        rows = [(c, summary["summary"][f"{c}|{model}"]) for c in configs
                if summary["summary"].get(f"{c}|{model}", {}).get("latency_ms") is not None]
        # a pair with no latency failed in its session or already in calibration: say so, never drop it silently
        failed = [c for c in configs if summary["summary"].get(f"{c}|{model}", {}).get("latency_ms") is None]
        rows.sort(key=lambda r: r[1]["latency_ms"])
        name, desc = MODEL_INFO[model]
        max_ms = max((r[1]["latency_ms"] for r in rows), default=1.0)
        note = ""
        if failed:
            note = "<p class='note'>Did not run: " + ", ".join(esc(LABEL[c]) for c in failed) + ".</p>"
        parts.append(
            f'<article class="model" id="m-{model}"><header><h3>{esc(name)}</h3><p class="sub">{esc(desc)}</p></header>'
            f'{bar_chart(model, rows, max_ms, validation)}{note}'
            f'<details><summary>All measurements for {esc(name)}</summary>{model_table(model, rows, validation)}</details>'
            f'</article>')
    return "\n".join(parts)


def overview_table(summary, configs, key="latency_ms", nd=1, mark=True):
    """Configs x models matrix; with mark, the lowest value per model is highlighted."""
    models = summary["models"]
    best = {}
    for m in models:
        vals = [(summary["summary"].get(f"{c}|{m}", {}).get(key), c) for c in configs]
        vals = [(v, c) for v, c in vals if v is not None]
        if vals and mark:
            best[m] = min(vals)[1]
    head = "<tr><th>Configuration</th>" + "".join(f"<th class='n'>{esc(MODEL_INFO[m][0])}</th>" for m in models) + "</tr>"
    body = []
    for c in configs:
        cells = []
        for m in models:
            v = summary["summary"].get(f"{c}|{m}", {}).get(key)
            cls = " class='n best'" if best.get(m) == c else " class='n'"
            cells.append(f"<td{cls}>{fmt(v, nd)}</td>")
        body.append(f"<tr><td><i class='sw sw-{fam(c)}'></i>{esc(LABEL[c])}</td>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table class="data">{head}{"".join(body)}</table></div>'


def main():
    res = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    global TOP
    summary = json.loads((res / "summary.json").read_text())
    TOP = float(summary.get("top_mhz", 999.0))
    validation = json.loads((res / "validation.json").read_text()) if (res / "validation.json").exists() else {}
    cpu = json.loads((res / "summary_cpu.json").read_text()) if (res / "summary_cpu.json").exists() else None
    profiles = json.loads((res / "profiles.json").read_text()) if (res / "profiles.json").exists() else {}
    device = json.loads((res / "device.json").read_text()) if (res / "device.json").exists() else {}
    protocol = json.loads((res / "protocol.json").read_text()) if (res / "protocol.json").exists() else {}
    state_check = ([json.loads(l) for l in (res / "state_check.jsonl").read_text().splitlines() if l.strip()]
                   if (res / "state_check.jsonl").exists() else [])
    order = list(LABEL)  # fixed display order: MNN, ncnn, ExecuTorch, LiteRT
    # configurations the session was asked to run (protocol.json) stay listed even when none of their runs succeeded
    summary["configs"] = sorted(set(summary["configs"]) | {c for c in protocol.get("gpu_configs", []) if c in LABEL}, key=order.index)
    if cpu:
        cpu["configs"] = sorted(set(cpu["configs"]) | {c for c in protocol.get("cpu_configs", []) if c in LABEL}, key=order.index)
    gpu_cfgs = summary["configs"]
    ctx = dict(
        results=results_section(summary, validation, gpu_cfgs),
        latency_matrix=overview_table(summary, gpu_cfgs, "latency_ms", 1),
        gpu999_matrix=overview_table(summary, gpu_cfgs, "gpu_ms_at_999", 1),
        cpu_matrix=overview_table(summary, gpu_cfgs, "cpu_ms", 2),
        clock_matrix=overview_table(summary, gpu_cfgs, "gpu_clock_mhz", 0, mark=False),
        cpu_backend_matrix=overview_table(cpu, cpu["configs"], "latency_ms", 1) if cpu else "",
        cpu_cores_matrix=overview_table(cpu, cpu["configs"], "cpu_cores", 1, mark=False) if cpu else "",
        # CPU clock columns exist only in sessions recorded with the CPU clock sampler
        cpu_clock_matrix=(overview_table(summary, gpu_cfgs, "cpu_clock_pct", 0, mark=False)
                          if any(v.get("cpu_clock_pct") is not None for v in summary["summary"].values()) else ""),
        cpu_backend_clock_matrix=(overview_table(cpu, cpu["configs"], "cpu_clock_pct", 0, mark=False)
                                  if cpu and any(v.get("cpu_clock_pct") is not None for v in cpu["summary"].values()) else ""),
        summary=summary, cpu=cpu, validation=validation, profiles=profiles, device=device, protocol=protocol,
        state_check=state_check,
        LABEL=LABEL, MODEL_INFO=MODEL_INFO, fmt=fmt, esc=esc, fam=fam,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(C.render(ctx))
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
