#!/usr/bin/env python3
"""Fair on-device benchmark runner (host side; drives the phone over adb).

Every (framework config, model) pair is measured with the framework's own benchmark
binary under identical conditions:

  * every process is started with the same CPU mask (all cores but the slowest cluster),
    and the affinity its threads really have is recorded, since some frameworks set their own;
  * a thermal gate before each run: GPU temperature, AP and skin temperature must be
    back under fixed limits and the Android thermal status must be 0; the display
    state (awake / dozing) is recorded with every run and never changed by the runner;
  * randomized order inside each round, so no config always runs first or hottest;
  * time-targeted loop counts: every pair warms up and then measures for a comparable
    wall-clock time, so the GPU frequency governor settles for all of them. Loop counts
    come from the pair's latest latency: the calibration run first, then each finished
    run, because a short cold run misjudges the steady latency;
  * while a run executes, the phone's own counters are sampled about seven times a second: GPU
    clock, GPU busy %, GPU temperature, the clock of each pinned CPU core and the
    process CPU ticks.

Latency comes from the benchmark tool itself. CPU time per inference is the process
CPU utilisation during the timed loop multiplied by the latency; GPU busy time per
inference is GPU busy % during the timed loop multiplied by the latency.

Results are appended to a JSONL file, one line per run, and a run is skipped when its
(round, config, model) is already present, so an interrupted session can be resumed.

Examples:
  run_bench.py --calibrate                     # estimate latency per pair (unrecorded)
  run_bench.py --rounds 3                      # full interleaved matrix
  run_bench.py --rounds 1 --configs ncnn_vulkan --models resnet50
"""
import argparse
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time

# Device-specific settings come from the environment (run.sh fills them from device.json).
D = os.environ.get("FWCMP_DEVICE_DIR", "/data/local/tmp/fwcmp")
CPU_MASK = os.environ.get("BENCH_CPU_MASK", "3fc")                  # affinity mask every benchmark process is started with
SAMPLER_MASK = os.environ.get("BENCH_SIDE_MASK", "")                # cores outside that mask: the on-device sampling loop is kept there
GPU_COUNTERS = os.environ.get("BENCH_GPU_COUNTERS", "1") == "1"     # /sys/kernel/gpu clock, busy and temperature readable
GATE_GPU_C = float(os.environ.get("BENCH_GATE_GPU_C", 36.0))        # start a run only when the GPU sensor is at or below this
GATE_AP_C = float(os.environ.get("BENCH_GATE_AP_C", 40.0))
GATE_SKIN_C = float(os.environ.get("BENCH_GATE_SKIN_C", 36.0))
MIN_REST_S = 12.0
GATE_TIMEOUT_S = 300.0
TARGET_LOOP_S = 4.0         # measured loop length
TARGET_WARM_S = 1.5         # warm-up length (lets the GPU governor settle)

MODELS = {
    "mobilenet_v2": dict(ncnn_shape="[224,224,3]"),
    "mobilenet_v3_large": dict(ncnn_shape="[224,224,3]"),
    "resnet50": dict(ncnn_shape="[224,224,3]"),
    "unet16_512": dict(ncnn_shape="[512,512,3]"),
    "srx2_360p": dict(ncnn_shape="[640,360,3]"),
}


def mnn(build, forward, mode, precision=2):
    return (f"env LD_LIBRARY_PATH={D}/{build} {D}/{build}/benchmark.out "
            f"{D}/mnn1/{{model}} {{loops}} {{warmup}} {forward} {mode} {precision}")


def ncnn(gpu):
    # benchncnn_real = stock benchncnn + real weights and input (see ncnn_real/).
    # threads=4, powersave=0 (affinity is set from outside), cooling_down=0
    return (f"{D}/ncnn/benchncnn_real {{loops}} 4 0 {gpu} 0 "
            f"param={D}/models/{{model}}/model.ncnn.param bin={D}/models/{{model}}/model.ncnn.bin "
            f"in={D}/models/{{model}}/input.bin warmup={{warmup}} shape={{ncnn_shape}} affinity=inherit")


def et(pte):
    return (f"{D}/et/executor_runner --model_path {D}/models/{{model}}/{pte} "
            f"--inputs {D}/models/{{model}}/input.bin --num_executions {{total}} "
            f"--print_output none --cpu_threads 4")


def tflite(gpu):
    # LiteRT legacy path: benchmark_model with the TfLiteGpuDelegateV2 (OpenCL) or XNNPACK
    accel = "--use_gpu=true --gpu_precision_loss_allowed=true" if gpu else "--use_gpu=false --use_xnnpack=true"
    return (f"{D}/tflite/benchmark_model --graph={D}/models/{{model}}/model.tflite {accel} "
            f"--num_threads=4 --num_runs={{loops}} --warmup_runs={{warmup}} --min_secs=0 --warmup_min_secs=0")


def litert_next(accel):
    # LiteRT CompiledModel API via run_model. It has no warm-up flag, so warm-up iterations
    # run inside the same loop and only the first (compile-carrying) iteration can be removed.
    # Its timer covers Run() plus GPU completion, but not output readback to CPU memory.
    return (f"env LD_LIBRARY_PATH={D}/litert_next {D}/litert_next/run_model "
            f"--graph={D}/models/{{model}}/model.tflite --accelerator={accel} --iterations={{total}}")


# kind: "gpu" or "cpu". parser: which output format to parse.
CONFIGS = {
    "mnn_vulkan_image": dict(fw="MNN 3.6.2", backend="Vulkan, image storage (default build)", kind="gpu",
                             parser="mnn", cmd=mnn("mnn", 7, 4)),
    "mnn_vulkan_buffer": dict(fw="MNN 3.6.2", backend="Vulkan, buffer storage (MNN_VULKAN_IMAGE=OFF)", kind="gpu",
                              parser="mnn", cmd=mnn("mnn_vkbuf", 7, 4)),
    "mnn_opencl_buffer": dict(fw="MNN 3.6.2", backend="OpenCL, buffer memory, WIDE tuning", kind="gpu",
                              parser="mnn", cmd=mnn("mnn", 3, 68)),
    "mnn_opencl_image": dict(fw="MNN 3.6.2", backend="OpenCL, image memory, WIDE tuning", kind="gpu",
                             parser="mnn", cmd=mnn("mnn", 3, 132)),
    "mnn_cpu": dict(fw="MNN 3.6.2", backend="CPU, 4 threads, FP16", kind="cpu",
                    parser="mnn", cmd=mnn("mnn", 0, 4)),
    "ncnn_vulkan": dict(fw="ncnn 20261020", backend="Vulkan", kind="gpu", parser="ncnn", cmd=ncnn(0)),
    "ncnn_cpu": dict(fw="ncnn 20261020", backend="CPU, 4 threads", kind="cpu", parser="ncnn", cmd=ncnn(-1)),
    "et_vulkan_fp16": dict(fw="ExecuTorch 1.6.0", backend="Vulkan, force_fp16", kind="gpu",
                           parser="et", cmd=et("et_vulkan_fp16.pte")),
    "et_vulkan_fp32": dict(fw="ExecuTorch 1.6.0", backend="Vulkan, default (FP32)", kind="gpu",
                           parser="et", cmd=et("et_vulkan_fp32.pte")),
    "litert_gpu_legacy": dict(fw="LiteRT 2.4.1", backend="GPU delegate V2 (OpenCL), FP16", kind="gpu",
                              parser="tflite", cmd=tflite(True)),
    "litert_next_gpu": dict(fw="LiteRT 2.4.1", backend="CompiledModel + ML Drift GPU accelerator (OpenCL)",
                            kind="gpu", parser="litert_next", cmd=litert_next("gpu")),
    "litert_next_cpu": dict(fw="LiteRT 2.4.1", backend="CompiledModel, CPU (XNNPACK)", kind="cpu",
                            parser="litert_next", cmd=litert_next("cpu")),
    "litert_cpu": dict(fw="LiteRT 2.4.1", backend="CPU (XNNPACK), 4 threads", kind="cpu",
                       parser="tflite", cmd=tflite(False)),
    "et_xnnpack": dict(fw="ExecuTorch 1.6.0", backend="CPU (XNNPACK), 4 threads", kind="cpu",
                       parser="et", cmd=et("et_xnnpack.pte")),
}


def adb(script, timeout=600):
    p = subprocess.run(["adb", "shell", script], capture_output=True, text=True, timeout=timeout)
    return p.stdout


def temps():
    """GPU sensor from sysfs; AP / skin / battery and thermal status from the thermal service."""
    out = adb(("cat /sys/kernel/gpu/gpu_tmu; " if GPU_COUNTERS else "echo NA; ") + "dumpsys thermalservice | "
              "sed -n '/Thermal Status/p;/Current temperatures from HAL/,/Current cooling/p'; "
              "dumpsys power 2>/dev/null | grep mWakefulness=")
    first = out.split()[0] if out.split() else "NA"
    t = {"gpu": float(first) if first != "NA" else None}
    m = re.search(r"mWakefulness=(\w+)", out)
    t["wakefulness"] = m.group(1) if m else None
    m = re.search(r"Thermal Status: (\d+)", out)
    t["status"] = int(m.group(1)) if m else -1
    for name in ("AP", "SKIN", "BAT"):
        m = re.search(rf"mValue=([\d.]+), mType=\d+, mName={name},", out)
        t[name.lower()] = float(m.group(1)) if m else None
    if t["gpu"] is None:  # no GPU sysfs counters: use the thermal service's GPU sensor, else the AP sensor
        m = re.search(r"mValue=([\d.]+), mType=1, mName=", out)
        t["gpu"] = float(m.group(1)) if m else (t["ap"] or 0.0)
    return t


def gpu_temp():
    if not GPU_COUNTERS:
        return temps()["gpu"]
    return float(adb("cat /sys/kernel/gpu/gpu_tmu").split()[0])


def thermal_gate(last_end):
    """Block until the phone is back at the common starting temperature. Returns (temps, waited, timed_out)."""
    start = time.time()
    while True:
        rest_ok = time.time() - last_end >= MIN_REST_S
        if rest_ok and gpu_temp() <= GATE_GPU_C:
            t = temps()
            if (t["gpu"] <= GATE_GPU_C and t["status"] == 0 and (t["ap"] or 0) <= GATE_AP_C
                    and (t["skin"] or 0) <= GATE_SKIN_C):
                time.sleep(2.0)  # let the dumpsys call itself settle
                return t, time.time() - start, False
        if time.time() - start > GATE_TIMEOUT_S:
            return temps(), time.time() - start, True
        time.sleep(3.0)


def parse_out(parser, text, warmup):
    """Return per-iteration latency stats in ms for the timed loop, or None when the tool failed."""
    if parser == "mnn":
        m = re.search(r"max =\s*([\d.]+) ms\s+min =\s*([\d.]+) ms\s+avg =\s*([\d.]+) ms", text)
        if not m:
            return None
        return dict(max_ms=float(m.group(1)), min_ms=float(m.group(2)), avg_ms=float(m.group(3)))
    if parser == "ncnn":
        m = re.search(r"min =\s*([\d.]+)\s+max =\s*([\d.]+)\s+avg =\s*([\d.]+)", text)
        if not m:
            return None
        return dict(min_ms=float(m.group(1)), max_ms=float(m.group(2)), avg_ms=float(m.group(3)))
    if parser == "et":
        its = [float(x) for x in re.findall(r"Iteration \d+ of \d+: ([\d.]+) ms", text)]
        if len(its) <= warmup or "executed successfully" not in text:
            return None
        its = its[warmup:]
        its_sorted = sorted(its)
        return dict(avg_ms=sum(its) / len(its), min_ms=its_sorted[0], max_ms=its_sorted[-1],
                    median_ms=its_sorted[len(its) // 2], n_timed=len(its))
    if parser == "tflite":
        runs = re.findall(r"count=(\d+) first=\d+ curr=\d+ min=(\d+) max=(\d+) avg=([\d.]+) std=(\d+)"
                          r"(?: p5=\d+ median=(\d+))?", text)
        if len(runs) < 2 or "Inference timings in us" not in text:
            return None
        n, mn, mx, avg, std, med = runs[-1]
        res = dict(avg_ms=float(avg) / 1000, min_ms=int(mn) / 1000, max_ms=int(mx) / 1000,
                   std_ms=int(std) / 1000, n_timed=int(n))
        if med:
            res["median_ms"] = int(med) / 1000
        m = re.search(r"Replacing (\d+) out of (\d+) node", text)
        if m:
            res["delegated_nodes"] = f"{m.group(1)}/{m.group(2)}"
        return res
    if parser == "litert_next":
        m = re.search(r"First run took (\d+) microseconds.*?Fastest run took\s+(\d+)\s+microseconds.*?"
                      r"All runs took average\s+(\d+)\s+microseconds", text, re.S)
        n = re.search(r"Run model for (\d+) times", text)
        if not m or not n or "Model run completed" not in text:
            return None
        first, fastest, avg, total = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(n.group(1))
        res = dict(avg_ms=(avg * total - first) / (total - 1) / 1000.0, min_ms=fastest / 1000.0,
                   max_ms=first / 1000.0, n_timed=total - 1, first_ms=first / 1000.0)
        d = re.search(r"Replacing (\d+) out of (\d+) node", text)
        if d:
            res["delegated_nodes"] = f"{d.group(1)}/{d.group(2)}"
        return res
    raise ValueError(parser)


def parse_clock_stats(text):
    res = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
            res[int(p[0]) // 1000] = int(p[1])
    return res


def run_once(cfg_name, model, loops, warmup):
    cfg = CONFIGS[cfg_name]
    total = loops + warmup if cfg["parser"] in ("et", "litert_next") else loops
    cmd = cfg["cmd"].format(model=model, loops=loops, warmup=warmup, total=total, **MODELS[model])
    t_host = time.time()
    raw = adb(f"SAMPLER_MASK={SAMPLER_MASK} sh {D}/run_one.sh {CPU_MASK} {D} {cmd}", timeout=900)
    sec = {}
    cur = "HEAD"
    for line in raw.splitlines():
        if line.startswith("====="):
            cur = line[5:]
            continue
        sec.setdefault(cur, []).append(line)
    head = "\n".join(sec.get("HEAD", []))
    out_text = "\n".join(sec.get("OUT", []))
    rec = dict(config=cfg_name, model=model, loops=loops, warmup=warmup, cmd=cmd,
               host_wall_s=round(time.time() - t_host, 2))
    m = re.search(r"EXIT (\d+)", head)
    rec["exit"] = int(m.group(1)) if m else None
    m = re.search(r"^AFFINITY (.*)$", head, re.M)   # core lists the threads were allowed on, about a second into the run
    rec["affinity"] = sorted(set(m.group(1).split())) if m else None
    stats = parse_out(cfg["parser"], out_text, warmup)
    rec["ok"] = stats is not None and rec["exit"] == 0
    rec["out_tail"] = out_text[-600:]
    if not rec["ok"]:
        return rec
    rec.update({k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()})

    # counters sampled on the phone during the timed loop (the last loops*avg seconds)
    m = re.search(r"^CPUFREQ(.*)$", head, re.M)   # "cpu:max_khz" of every pinned core, in sample order
    pinned = [(int(c), int(k)) for c, k in (t.split(":") for t in m.group(1).split())] if m else []
    samples, cpu_clk = [], []   # cpu_clk: (time, khz of the core the main thread last ran on, that core's max khz, highest khz of any pinned core)
    for line in sec.get("SAMPLES", []):
        p = line.split()
        if len(p) < 6 or p[0] != "S":
            continue
        b = 6 if p[5].startswith("f") else 5           # index of /proc/<pid>/stat field 3 (state)
        if len(p) < b + 37:
            continue
        # stat fields 14 and 15 are utime and stime, field 39 is the core the main thread last ran on
        samples.append((float(p[1]), int(p[2]), int(p[3]), float(p[4]), int(p[b + 11]) + int(p[b + 12])))
        khz = [int(v) for v in p[5][1:].split(",") if v] if b == 6 else []
        if khz and len(khz) == len(pinned):
            on = {c: (k, mx) for (c, mx), k in zip(pinned, khz)}.get(int(p[b + 36]))
            cpu_clk.append((float(p[1]), on[0] if on else None, on[1] if on else None, max(khz)))
    if samples:
        t_end = samples[-1][0]
        loop_s = stats.get("n_timed", loops) * stats["avg_ms"] / 1000.0
        win = [s for s in samples if t_end - loop_s <= s[0] <= t_end - 0.15]
        rec["gpu_temp_max_c"] = max(s[3] for s in samples)
        if len(win) >= 5:
            dt = win[-1][0] - win[0][0]
            ticks = win[-1][4] - win[0][4]
            on = [s[1] for s in win if s[1] > 0]
            rec["steady"] = dict(
                n_samples=len(win),
                gpu_clock_mean_mhz=round(sum(s[1] for s in win) / len(win) / 1000.0, 1),
                gpu_clock_on_mean_mhz=round(sum(on) / len(on) / 1000.0, 1) if on else 0.0,
                gpu_clock_max_mhz=round(max(s[1] for s in win) / 1000.0, 1),
                gpu_busy_mean_pct=round(sum(s[2] for s in win) / len(win), 1),
                cpu_util_cores=round(ticks / 100.0 / dt, 3) if dt > 0 else None,
            )
            st = rec["steady"]
            cw = [c for c in cpu_clk if win[0][0] <= c[0] <= win[-1][0]]
            main = [c for c in cw if c[1]]
            if cw:   # CPU clock: the core the main thread ran on, and the fastest clock among the pinned cores
                st["cpu_clock_top_mhz"] = round(sum(c[3] for c in cw) / len(cw) / 1000.0, 1)
            if main:
                st["cpu_clock_main_mhz"] = round(sum(c[1] for c in main) / len(main) / 1000.0, 1)
                st["cpu_clock_main_pct"] = round(100.0 * sum(c[1] / c[2] for c in main) / len(main), 1)
            if st["cpu_util_cores"] is not None:
                st["cpu_ms_per_inf"] = round(st["cpu_util_cores"] * stats["avg_ms"], 3)
            st["gpu_busy_ms_per_inf"] = round(st["gpu_busy_mean_pct"] / 100.0 * stats["avg_ms"], 3)
            if not GPU_COUNTERS:  # nothing to sample: leave the GPU columns empty rather than zero
                for k in ("gpu_clock_mean_mhz", "gpu_clock_on_mean_mhz", "gpu_clock_max_mhz", "gpu_busy_mean_pct", "gpu_busy_ms_per_inf"):
                    st[k] = None
                rec["gpu_temp_max_c"] = None
    a = parse_clock_stats("\n".join(sec.get("STATS_A", [])))
    b = parse_clock_stats("\n".join(sec.get("STATS_B", [])))
    rec["gpu_freq_residency_ms"] = {str(f): round((b[f] - a.get(f, 0)) / 1000.0, 1)
                                    for f in sorted(b) if b[f] - a.get(f, 0) > 0}
    return rec


def loops_for(avg_ms, loop_s=TARGET_LOOP_S, warm_s=TARGET_WARM_S):
    loops = max(15, min(3000, round(loop_s * 1000.0 / avg_ms)))
    warmup = max(5, min(1000, round(warm_s * 1000.0 / avg_ms)))
    return loops, warmup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/runs.jsonl")
    ap.add_argument("--calib", default="results/calibration.json")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--first-round", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--loop-s", type=float, default=TARGET_LOOP_S, help="measured loop length per run")
    ap.add_argument("--warm-s", type=float, default=TARGET_WARM_S, help="warm-up length per run")
    args = ap.parse_args()

    configs = [c for c in args.configs.split(",") if c]
    models = [m for m in args.models.split(",") if m]
    results = pathlib.Path(args.results)
    results.parent.mkdir(parents=True, exist_ok=True)
    calib_path = pathlib.Path(args.calib)
    calib = json.loads(calib_path.read_text()) if calib_path.exists() else {}
    last_end = 0.0

    if args.calibrate:
        for c in configs:
            for m in models:
                key = f"{c}|{m}"
                if calib.get(key):
                    continue
                _, waited, _ = thermal_gate(last_end)
                rec = run_once(c, m, 8, 3)
                last_end = time.time()
                calib[key] = rec.get("avg_ms") if rec["ok"] else None
                calib_path.write_text(json.dumps(calib, indent=1))
                print(f"calib {key}: {calib[key]} ms (gate {waited:.0f}s)"
                      + ("" if rec["ok"] else f"  FAILED exit={rec['exit']} tail={rec['out_tail'][-200:]!r}"),
                      flush=True)
        return

    done = set()
    if results.exists():
        for line in results.read_text().splitlines():
            r = json.loads(line)
            done.add((r["round"], r["config"], r["model"]))
    for rnd in range(args.first_round, args.first_round + args.rounds):
        pairs = [(c, m) for c in configs for m in models if calib.get(f"{c}|{m}")]
        random.Random(args.seed + rnd).shuffle(pairs)
        for idx, (c, m) in enumerate(pairs):
            if (rnd, c, m) in done:
                continue
            pre, waited, timed_out = thermal_gate(last_end)
            loops, warmup = loops_for(calib[f"{c}|{m}"], args.loop_s, args.warm_s)
            rec = run_once(c, m, loops, warmup)
            last_end = time.time()
            if rec["ok"]:   # size the next round's loops from the latency just measured
                calib[f"{c}|{m}"] = rec["avg_ms"]
                calib_path.write_text(json.dumps(calib, indent=1))
            rec.update(round=rnd, order=idx, ts=time.strftime("%Y-%m-%dT%H:%M:%S"), pre=pre,
                       gate_wait_s=round(waited, 1), gate_timed_out=timed_out, post_gpu_temp_c=gpu_temp())
            with results.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            st = rec.get("steady", {})
            print(f"r{rnd} {idx + 1}/{len(pairs)} {c:20s} {m:20s} "
                  + (f"avg={rec['avg_ms']:.2f} min={rec['min_ms']:.2f} ms  gpu={st.get('gpu_clock_mean_mhz')}MHz "
                     f"busy={st.get('gpu_busy_mean_pct')}% cpu={st.get('cpu_ms_per_inf')}ms/inf "
                     f"T={pre['gpu']}->{rec.get('gpu_temp_max_c')}C gate={waited:.0f}s"
                     if rec["ok"] else f"FAILED exit={rec['exit']}"), flush=True)


if __name__ == "__main__":
    sys.exit(main())
