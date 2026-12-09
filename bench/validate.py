#!/usr/bin/env python3
"""Numerical validation: run every config once on the phone with the fixed input and
compare its output with the PyTorch FP32 reference (ref.npy).

A benchmark run that exits 0 proves nothing about values, so each (config, model) gets:
cosine similarity, max abs error, relative RMS error, NaN/Inf count and, for classifiers,
top-1 agreement and top-5 overlap. Each framework's CPU backend is validated the same way,
which separates conversion error (CPU differs from PyTorch) from GPU-kernel error.

Usage: validate.py <models_dir> [--configs a,b] [--models x,y] [--out results/validation.json]
"""
import argparse
import json
import os
import pathlib
import subprocess
import tempfile

import numpy as np

D = os.environ.get("FWCMP_DEVICE_DIR", "/data/local/tmp/fwcmp")
MODELS = {
    "mobilenet_v2": "[224,224,3]", "mobilenet_v3_large": "[224,224,3]", "resnet50": "[224,224,3]",
    "unet16_512": "[512,512,3]", "srx2_360p": "[640,360,3]",
}
# name -> (family, args)
CONFIGS = {
    "mnn_vulkan_image": ("mnn", ("mnn", 7, 4)),
    "mnn_vulkan_buffer": ("mnn", ("mnn_vkbuf", 7, 4)),
    "mnn_opencl_buffer": ("mnn", ("mnn", 3, 68)),
    "mnn_opencl_image": ("mnn", ("mnn", 3, 132)),
    "mnn_cpu": ("mnn", ("mnn", 0, 4)),
    "ncnn_vulkan": ("ncnn", (0,)),
    "ncnn_cpu": ("ncnn", (-1,)),
    "et_vulkan_fp16": ("et", ("et_vulkan_fp16.pte",)),
    "et_vulkan_fp32": ("et", ("et_vulkan_fp32.pte",)),
    "et_xnnpack": ("et", ("et_xnnpack.pte",)),
    "litert_gpu_legacy": ("tflite", (True,)),
    "litert_cpu": ("tflite", (False,)),
    "litert_next_gpu": ("litert_next", ("gpu",)),
    "litert_next_cpu": ("litert_next", ("cpu",)),
}


def sh(script, timeout=600):
    return subprocess.run(["adb", "shell", script], capture_output=True, text=True, timeout=timeout).stdout


class NoOutput(RuntimeError):
    """The tool ran but left no output file: a crash or a refused model, not a wrong result."""


def pull(remote, local, log=""):
    """Fetch one output file. The local copy of the previous run is removed first and a missing or
    empty remote file is an error, so a failed run can never be compared using an older run's output."""
    local.unlink(missing_ok=True)
    p = subprocess.run(["adb", "pull", remote, str(local)], capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or not local.exists() or local.stat().st_size == 0:
        raise NoOutput("tool wrote no output; last lines: " + " | ".join(log.strip().splitlines()[-3:])[-220:])


def push(local, remote):
    p = subprocess.run(["adb", "push", str(local), remote], capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"adb push failed: {p.stderr.strip()[-200:]}")


def run_config(name, model, mdir, tmp):
    """Run one config on the device; return the output as a flat float32 array in NCHW order."""
    family, args = CONFIGS[name]
    ref = np.load(mdir / "ref.npy")
    sh(f"mkdir -p {D}/out && rm -rf {D}/out/val*")
    if family == "mnn":
        build, forward, mode = args
        txt = tmp / "input_0.txt"
        np.savetxt(txt, np.load(mdir / "input.npy").ravel(), fmt="%.8g")
        push(txt, f"{D}/{build}/input_0.txt")
        log = sh(f"cd {D}/{build} && rm -f output.txt && LD_LIBRARY_PATH=. ./MNNV2Basic.out "
                 f"{D}/models/{model}/model.mnn 1 0 {forward} {mode} 2 > {D}/out/val.log 2>&1; tail -3 {D}/out/val.log")
        local = tmp / "out.txt"
        pull(f"{D}/{build}/output.txt", local, log)
        return np.loadtxt(local, dtype=np.float32).ravel(), log
    if family == "ncnn":
        log = sh(f"{D}/ncnn/benchncnn_real 1 4 0 {args[0]} 0 param={D}/models/{model}/model.ncnn.param "
                 f"bin={D}/models/{model}/model.ncnn.bin in={D}/models/{model}/input.bin "
                 f"out={D}/out/val.bin warmup=1 shape={MODELS[model]} affinity=inherit 2>&1 | tail -2")
        local = tmp / "out.bin"
        pull(f"{D}/out/val.bin", local, log)
        return np.fromfile(local, dtype=np.float32), log
    if family == "et":
        log = sh(f"{D}/et/executor_runner --model_path {D}/models/{model}/{args[0]} "
                 f"--inputs {D}/models/{model}/input.bin --output_file {D}/out/val --num_executions 1 "
                 f"--print_output none 2>&1 | tail -2")
        local = tmp / "out.bin"
        pull(f"{D}/out/val-0.bin", local, log)
        return np.fromfile(local, dtype=np.float32), log
    if family == "tflite":
        shape = np.load(mdir / "input.npy").shape
        nhwc = f"{shape[0]},{shape[2]},{shape[3]},{shape[1]}"
        accel = "--use_gpu=true --gpu_precision_loss_allowed=true" if args[0] else "--use_gpu=false --use_xnnpack=true"
        log = sh(f"{D}/tflite/benchmark_model --graph={D}/models/{model}/model.tflite {accel} --num_threads=4 "
                 f"--num_runs=1 --warmup_runs=1 --min_secs=0 --warmup_min_secs=0 "
                 f"--input_layer=serving_default_args_0 --input_layer_shape={nhwc} "
                 f"--input_layer_value_files=serving_default_args_0:{D}/models/{model}/input_nhwc.bin "
                 f"--output_filepath={D}/out/val.bin 2>&1 | grep -E 'Replacing|applied|rror' | tail -3")
        local = tmp / "out.bin"
        pull(f"{D}/out/val.bin", local, log)
        out = np.fromfile(local, dtype=np.float32)
        if ref.ndim == 4:  # NHWC -> NCHW
            out = out.reshape(ref.shape[0], ref.shape[2], ref.shape[3], ref.shape[1]).transpose(0, 3, 1, 2).ravel()
        return out, log
    if family == "litert_next":
        sh(f"mkdir -p {D}/out/val_in {D}/out/val_out && cp {D}/models/{model}/input_nhwc.bin {D}/out/val_in/args_0.raw")
        log = sh(f"cd {D}/litert_next && LD_LIBRARY_PATH=. ./run_model --graph={D}/models/{model}/model.tflite "
                 f"--accelerator={args[0]} --input_dir={D}/out/val_in --output_dir={D}/out/val_out 2>&1 | tail -4; "
                 f"ls {D}/out/val_out")
        local = tmp / "out.bin"
        name = sh(f"ls {D}/out/val_out | head -1").strip()
        if not name:
            raise NoOutput("tool wrote no output; last lines: " + " | ".join(log.strip().splitlines()[-3:])[-220:])
        pull(f"{D}/out/val_out/{name}", local, log)
        out = np.fromfile(local, dtype=np.float32)
        if ref.ndim == 4:
            out = out.reshape(ref.shape[0], ref.shape[2], ref.shape[3], ref.shape[1]).transpose(0, 3, 1, 2).ravel()
        return out, log
    raise ValueError(family)


def compare(out, ref):
    ref = ref.ravel().astype(np.float64)
    res = dict(n=int(out.size), n_expected=int(ref.size))
    if out.size != ref.size:
        res["error"] = "size mismatch"
        return res
    res["nan_inf"] = int((~np.isfinite(out)).sum())
    o = np.nan_to_num(out.astype(np.float64))
    res["cosine"] = float(np.dot(o, ref) / (np.linalg.norm(o) * np.linalg.norm(ref) + 1e-30))
    res["max_abs_err"] = float(np.abs(o - ref).max())
    res["rel_rms_err"] = float(np.sqrt(np.mean((o - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))
    if ref.size == 1000:
        res["top1_match"] = bool(o.argmax() == ref.argmax())
        res["top5_overlap"] = int(len(set(o.argsort()[-5:]) & set(ref.argsort()[-5:])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models_dir")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default="results/validation.json")
    a = ap.parse_args()
    out_path = pathlib.Path(a.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for c in a.configs.split(","):
            for m in a.models.split(","):
                mdir = pathlib.Path(a.models_dir) / m
                try:
                    out, log = run_config(c, m, mdir, tmp)
                    res = compare(out, np.load(mdir / "ref.npy"))
                except Exception as e:  # keep going; a failed run is itself a result
                    res = dict(error=f"{type(e).__name__}: {e}"[:300])
                results[f"{c}|{m}"] = res
                out_path.write_text(json.dumps(results, indent=1))
                print(c, m, json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
