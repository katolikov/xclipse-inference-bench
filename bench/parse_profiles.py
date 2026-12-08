#!/usr/bin/env python3
"""Reduce the raw built-in profiler output (results/profiles/) to one JSON summary.

For every <config>__<model> it records, for one inference:
  kernel_ms   sum of the per-kernel GPU times the framework's own profiler reported
  by_type     the same split by operator / kernel type (ms), largest first
Profiling builds add overhead, so kernel_ms is for the split between kernels, not for latency.

Run with the ExecuTorch environment's Python (the ETDump Inspector lives there):
  parse_profiles.py results/profiles results/profiles.json
"""
import json
import pathlib
import re
import sys
from collections import defaultdict


def top(d):
    return dict(sorted(((k, round(v, 3)) for k, v in d.items()), key=lambda kv: -kv[1]))


def mnn_vulkan(text):
    blocks = text.split("Summary:")
    if len(blocks) < 2:
        return None
    last = blocks[-1]
    by = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\S+)\s+time is ([\d.]+) ms\.", last, re.M)}
    tot = re.search(r"Total time summed up is\s+([\d.]+) ms", last)
    cpu = re.search(r"Total time calculated by CPU is\s+([\d.]+) ms", last)
    return dict(kernel_ms=float(tot.group(1)) if tot else round(sum(by.values()), 3), by_type=top(by),
                submit_wait_ms=float(cpu.group(1)) if cpu else None)


def mnn_opencl(text):
    parts = re.split(r"total kernel time = (\d+)\s+us", text)
    if len(parts) < 3:
        return None
    block, total = parts[-3], int(parts[-2])
    by = defaultdict(float)
    for m in re.finditer(r"kernel time = (\d+)\s+us (\S+)", block):
        # kernel names carry shapes ("ConvBuf2D-conv1x1-b1ci960...", "Strassen-0-m224-..."): keep the kernel family
        name = re.sub(r"-(b\d|m\d|\d).*$", "", re.sub(r"\d+$", "", m.group(2)))
        by[name] += int(m.group(1)) / 1000.0
    return dict(kernel_ms=total / 1000.0, by_type=top(by))


def ncnn(text, inferences=12):  # benchncnn: 10 Vulkan warm-up runs + loop count 2
    rows = re.findall(r"^(\w+)\s+(\S+)\s+([\d.]+)us", text, re.M)
    if not rows or len(rows) % inferences:
        return None
    n = len(rows) // inferences
    by = defaultdict(float)
    for typ, _, us in rows[-n:]:
        by[typ] += float(us) / 1000.0
    return dict(kernel_ms=round(sum(by.values()), 3), by_type=top(by))


def litert(text):
    sec = text.split("Operator-wise Profiling Info for Regular Benchmark Runs")
    if len(sec) < 2:
        return None
    summ = sec[-1].split("Summary by node type")
    if len(summ) < 2:
        return None
    by = defaultdict(float)
    for line in summ[1].splitlines()[2:]:
        cols = [c.strip() for c in line.split("\t") if c.strip()]
        if len(cols) < 3 or not re.match(r"^[\d.]+$", cols[2]):
            if by:
                break
            continue
        first_op = re.sub(r"\s+\d+$", "", cols[0].split("->")[0].strip())
        by[first_op] += float(cols[2])
    return dict(kernel_ms=round(sum(by.values()), 3), by_type=top(by))


def executorch(path):
    from executorch.devtools import Inspector
    df = Inspector(etdump_path=str(path)).to_dataframe()
    by = defaultdict(float)
    extra = {}
    for name, avg in zip(df["event_name"], df["avg (ms)"]):
        if isinstance(name, str) and name.startswith("{"):
            try:
                by[json.loads(name)["kernel_name"]] += float(avg)
            except (ValueError, KeyError):
                pass
        elif name in ("ETVK_COMPUTE_GRAPH_EXECUTE", "ETVK_COPY_INPUTS", "ETVK_COPY_OUTPUTS", "Method::execute"):
            extra[name] = round(float(avg), 3)
    return dict(kernel_ms=round(sum(by.values()), 3), by_type=top(by), phases_ms=extra)


def main():
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    res = {}
    for f in sorted(src.iterdir()):
        cfg, _, model = f.stem.partition("__")
        key = f"{cfg}|{model}"
        try:
            if f.suffix == ".etdump":
                r = executorch(f)
            elif cfg.startswith("et_"):
                continue
            else:
                text = f.read_text(errors="replace")
                r = (mnn_vulkan(text) if cfg.startswith("mnn_vulkan") else mnn_opencl(text) if cfg.startswith("mnn_opencl")
                     else ncnn(text) if cfg.startswith("ncnn") else litert(text))
        except Exception as e:
            r = dict(error=f"{type(e).__name__}: {e}"[:200])
        res[key] = r or dict(error="profiler output not found")
        k = res[key]
        print(f"{key:40s} kernel_ms={k.get('kernel_ms')} top={list(k.get('by_type', {}).items())[:3]} {k.get('error', '')}")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
