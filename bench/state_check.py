#!/usr/bin/env python3
"""Spot check: how much do the results depend on the phone's power state and on CPU pinning?

The main sessions leave the display as they find it, which on an unattended phone means off, and
pin every process to all cores except the slowest cluster. This check measures a few
(configuration, model) pairs again, with the same runner, thermal gate and loop sizes:

  off   the screen is put to sleep first (KEYCODE_SLEEP); pinning as in the sessions
  on    the screen is held on for the whole run by a wake key every second, sent from a loop
        pinned to the cores outside the benchmark mask so that it does not compete with the benchmark
  pin4  screen off, the process pinned to the four fastest cores only (BENCH_TOP4_MASK)

Holding the screen on this way also triggers the phone's input boost and puts lock-screen
rendering on the GPU. The check therefore shows how sensitive a figure is to the phone's state;
it is not a second benchmark. It is the only part of the suite that sends key events to the phone.

Results are appended to a JSONL file, one line per run; finished runs are skipped on a re-run.

Usage: state_check.py --calib results/calibration.json --out results/state_check.jsonl [--pairs cfg:model,...]
"""
import argparse
import json
import os
import pathlib
import subprocess
import time

import run_bench as rb

SIDE_MASK = os.environ.get("BENCH_SIDE_MASK", "")  # cores outside the benchmark mask, for the wake-key loop
TOP4_MASK = os.environ.get("BENCH_TOP4_MASK", "")  # the four fastest cores, for the pin4 runs
DEFAULT_PAIRS = [
    ("mnn_opencl_image", "unet16_512"), ("litert_gpu_legacy", "unet16_512"), ("litert_gpu_legacy", "mobilenet_v2"),
    ("mnn_cpu", "resnet50"), ("litert_cpu", "resnet50"), ("mnn_cpu", "mobilenet_v2"),
    ("litert_next_gpu", "mobilenet_v2"), ("et_vulkan_fp16", "mobilenet_v2"), ("ncnn_vulkan", "unet16_512"),
    ("mnn_vulkan_image", "unet16_512"), ("et_xnnpack", "resnet50"), ("ncnn_cpu", "resnet50"),
    ("mnn_opencl_image", "mobilenet_v2"), ("mnn_vulkan_image", "mobilenet_v2"), ("ncnn_vulkan", "mobilenet_v2"),
    ("mnn_vulkan_image", "resnet50"), ("litert_gpu_legacy", "resnet50"), ("ncnn_vulkan", "resnet50"),
]
PIN4_MODEL = "resnet50"  # pin4 runs cover the default pairs on this model: four CPU backends and three GPU ones
WAKE_LOOP = "i=0; while [ $i -lt 60 ]; do input keyevent 224; sleep 1; i=$((i+1)); done"  # 224 = KEYCODE_WAKEUP


def key(name):
    subprocess.run(["adb", "shell", f"input keyevent {name}"], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="results/calibration.json")
    ap.add_argument("--out", default="results/state_check.jsonl")
    ap.add_argument("--pairs", default="", help="cfg:model,cfg:model (default: a fixed set of small, large and CPU pairs)")
    a = ap.parse_args()
    calib = json.loads(pathlib.Path(a.calib).read_text())
    pairs = [tuple(p.split(":")) for p in a.pairs.split(",") if p] or DEFAULT_PAIRS
    pairs = [(c, m) for c, m in pairs if calib.get(f"{c}|{m}")]
    out = pathlib.Path(a.out)
    done = {(r["config"], r["model"], r["state"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    last_end, session_mask = 0.0, rb.CPU_MASK
    for i, (c, m) in enumerate(pairs):
        states = ("on", "off") if i % 2 else ("off", "on")   # alternate which state goes first
        if m == PIN4_MODEL and TOP4_MASK and TOP4_MASK != session_mask:
            states += ("pin4",)
        for state in states:
            if (c, m, state) in done:
                continue
            pre, waited, timed_out = rb.thermal_gate(last_end)
            loops, warmup = rb.loops_for(calib[f"{c}|{m}"])
            keeper = None
            if state == "on":
                keeper = subprocess.Popen(["adb", "shell", (f"taskset {SIDE_MASK} " if SIDE_MASK else "") + f"sh -c '{WAKE_LOOP}'"],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(2.0)
            else:
                key("KEYCODE_SLEEP")
                time.sleep(3.0)
            start = rb.temps()["wakefulness"]
            rb.CPU_MASK = TOP4_MASK if state == "pin4" else session_mask
            rec = rb.run_once(c, m, loops, warmup)
            rb.CPU_MASK = session_mask
            end = rb.temps()["wakefulness"]
            if keeper:
                keeper.kill()
                subprocess.run(["adb", "shell", "pkill -f 'i=0; while'"], capture_output=True)
            last_end = time.time()
            st = rec.get("steady", {})
            row = dict(config=c, model=m, state=state, display_start=start, display_end=end, ok=rec["ok"],
                       mask=TOP4_MASK if state == "pin4" else session_mask, affinity=rec.get("affinity"),
                       avg_ms=rec.get("avg_ms"), min_ms=rec.get("min_ms"), cores=st.get("cpu_util_cores"),
                       cpu_ms=st.get("cpu_ms_per_inf"), cpu_clock_pct=st.get("cpu_clock_main_pct"),
                       clk=st.get("gpu_clock_on_mean_mhz"), busy=st.get("gpu_busy_mean_pct"),
                       pre_gpu=pre["gpu"], peak_gpu=rec.get("gpu_temp_max_c"), gate_s=round(waited, 1), timed_out=timed_out)
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            what = {"on": "screen on ", "off": "screen off", "pin4": "four cores"}[state]
            print(f"{c:20s} {m:20s} {what} ({start}->{end}) "
                  + (f"avg={row['avg_ms']:.2f} ms gpu={row['clk']}MHz cpu={row['cores']} cores" if rec["ok"] else "FAILED"), flush=True)
    key("KEYCODE_SLEEP")


if __name__ == "__main__":
    main()
