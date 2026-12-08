# xclipse-inference-bench

Compares on-device inference frameworks for CNN models on a phone GPU and writes an HTML report:
latency per model, GPU clock, GPU and CPU time per inference, per-kernel GPU profiles, output validation
against PyTorch, and a feature comparison.

Frameworks (git submodules under `frameworks/`, pinned to release tags):

| Framework | Tag | Backends measured |
|---|---|---|
| MNN | 3.6.2 | Vulkan (image and buffer storage), OpenCL (image and buffer memory), CPU |
| ncnn | 20261020 | Vulkan, CPU |
| ExecuTorch | v1.6.0 | Vulkan (FP16 and FP32), XNNPACK |
| LiteRT | v2.4.1 | GPU delegate (OpenCL), CompiledModel + ML Drift (OpenCL), XNNPACK |

It was written for the Samsung Xclipse 950 (Exynos 2500). The reference run on a Galaxy Z Flip7 is in
`reference/SM-F766B/`.

## Run it

```bash
git clone <this repo> && cd xclipse-inference-bench
adb devices                      # find the phone's serial
./run.sh <adb-serial>            # full run
./run.sh <adb-serial> --quick    # one round, short loops
```

The report is written to `out/<serial>/report/index.html`; the data behind it is in `out/<serial>/results/`.

Clone into a path **without spaces**: the native builds break otherwise.

A full run takes about 50 minutes of building (first time only) and about 2.5 hours on the phone.
`--quick` cuts the phone time to about 1 hour. Finished stages are skipped when you run it again, so an
interrupted run continues where it stopped, and a second phone reuses the builds.

### Requirements

- macOS or Linux host with about 25 GB free
- Android NDK r27 (found under the Android SDK, or set `ANDROID_NDK_HOME`)
- `adb`, `git`, `cmake` (3.22 or newer), `ninja`, `python3`
- [`uv`](https://docs.astral.sh/uv/) for the Python environments
- `glslc` for ExecuTorch's Vulkan shaders (Vulkan SDK, or `brew install shaderc`)
- A phone with USB debugging enabled. Root is not needed.

### Options

| Option | Effect |
|---|---|
| `--quick` | 1 GPU round, 1 CPU round, 2 s loops |
| `--rounds N`, `--cpu-rounds N` | Number of interleaved rounds (default 3 and 2) |
| `--from STAGE` | Redo from this stage on |
| `--only STAGE` | Run a single stage |
| `--fresh` | Set this phone's earlier results aside and measure again |

Stages: `submodules python models build deploy device calibrate validate profile gpu cpu report`.

Environment overrides: `WORK` (build and model directory, default `./work`), `BENCH_GATE_GPU_C`,
`BENCH_GATE_AP_C`, `BENCH_GATE_SKIN_C` (thermal gate limits in °C, default 36 / 40 / 36),
`FWCMP_DEVICE_DIR` (directory on the phone, default `/data/local/tmp/fwcmp`).

## What it measures and how

- **Same models, same weights.** Five CNNs (MobileNetV2, MobileNetV3-Large, ResNet-50, a 512×512 U-Net,
  a 360p→720p super-resolution net) are exported once from PyTorch and converted for each framework.
- **Each framework's own benchmark tool**, built from the pinned tag with the same NDK, ABI and flags.
- **Fair conditions.** Every process is pinned to the phone's four fastest cores. A run starts only when
  the GPU, AP and skin temperatures are under fixed limits and the thermal status is 0. Each round runs
  every (configuration, model) pair once in a shuffled order; results are the median of the rounds.
- **Counters per run.** GPU clock, GPU busy % and GPU temperature are sampled about every 100 ms from
  `/sys/kernel/gpu`, and the process CPU time from `/proc`. Nothing on the phone is changed.
- **Validation.** Every backend's output is compared with the PyTorch FP32 result before timing is trusted.
- **Profiling.** Only profilers the frameworks already ship are used; where one does not exist, the
  report says so.

The method and its limits are spelled out in the report itself.

## Limits

- **GPU counters are Samsung-specific.** Clock, load and temperature come from `/sys/kernel/gpu`, which
  Exynos phones expose without root. On a phone without those files the run still works, the thermal gate
  falls back to the Android thermal service, and the GPU clock and GPU time columns stay empty. That fallback has not been tested on another phone yet.
- **Thermal gate limits are absolute.** If the phone idles warmer than the limits (hot room, charging),
  runs start after a five-minute timeout and are flagged in the report. Raise the `BENCH_GATE_*` limits
  instead.
- **Feature tables are static text** from source audits of the pinned versions (`research/`), written for
  the Xclipse 950. Latency, clocks, validation and the verdict are computed from the measurements.
- **TNN and Arm Compute Library are not included**: TNN's converter needs a 2021-era toolchain and ACL
  has no model importer. The audits are in `research/`.
- Keep the phone still, on the same surface and plugged into the same port for a whole run, and do not
  use it meanwhile.

## Layout

```
run.sh                  one command: clone -> report
frameworks/             MNN, ncnn, ExecuTorch, LiteRT (submodules, pinned)
bench/
  env.sh                shared paths, NDK lookup
  setup_python.sh       three pinned Python environments (uv)
  models_def.py         the five models; export_*.py and prepare_models.sh convert them
  build_android.sh      cross-compiles every framework and variant
  patches/              build-only fix for LiteRT's CMake GPU delegate on Android
  ncnn_real/            benchncnn with real weights (stock benchncnn runs with zeros)
  deploy.sh             pushes binaries and models to the phone
  device_info.py        phone facts -> results/device.json (CPU mask, GPU features, counters)
  run_bench.py          interleaved, thermally gated runner; run_one.sh samples on the phone
  validate.py           output vs PyTorch
  profile_pass.sh       built-in per-kernel profilers; parse_profiles.py summarises them
  analyze.py            aggregation and fairness diagnostics
  make_report.py        builds the HTML report (sections.py, report_content.py)
research/               source audits with file:line evidence
reference/SM-F766B/     results and report of the reference run (8 Dec 2026)
```

## Changing things

- **Another framework version:** move the submodule to the new tag, update the pinned pip versions in
  `bench/setup_python.sh` (converter and runtime must match), then `./run.sh <serial> --from models`.
  Re-read the feature tables in `bench/report_content.py`; they describe the pinned versions.
- **Another model:** add it to `MODELS` in `bench/models_def.py` and to the lists in `bench/env.sh`,
  `bench/run_bench.py`, `bench/validate.py` and `bench/analyze.py`, then `--from models`.
- **Your own build of a framework:** set `FRAMEWORKS_DIR` to a directory that holds `MNN`, `ncnn`,
  `executorch` and `LiteRT` checkouts and run with `--from build`.
