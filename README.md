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
- Internet access for the first run: the framework sources, the pinned Python packages and three
  pretrained weight files are downloaded.

### Options

| Option | Effect |
|---|---|
| `--quick` | 1 GPU round, 1 CPU round, 2 s loops |
| `--rounds N`, `--cpu-rounds N` | Number of interleaved rounds (default 3 and 2) |
| `--from STAGE` | Redo from this stage on |
| `--only STAGE` | Run a single stage |
| `--fresh` | Set this phone's earlier results aside and measure again |
| `--only statecheck` | Optional, after a full run: measure a few pairs with the screen off, with it held on, and pinned to the four fastest cores (about 35 min; sends wake and sleep key events to the phone). Add it to the report with `--only report` |

Stages: `submodules python models build deploy device calibrate validate profile gpu cpu report`.

Environment overrides: `WORK` (build and model directory, default `./work`), `BENCH_GATE_GPU_C`,
`BENCH_GATE_AP_C`, `BENCH_GATE_SKIN_C` (thermal gate limits in °C, default 36 / 40 / 36),
`FWCMP_DEVICE_DIR` (directory on the phone, default `/data/local/tmp/fwcmp`).

## The models

No model file is stored in this repository. The `models` stage builds all of them on the host from
`bench/models_def.py` and writes them to `work/models/<model>/`:

| Model | Input (NCHW) | Weights |
|---|---|---|
| MobileNetV2, MobileNetV3-Large, ResNet-50 | 1×3×224×224 | torchvision `IMAGENET1K_V2`, downloaded from `download.pytorch.org` on first use (about 135 MB, kept in torch's cache) |
| U-Net, base width 16 | 1×3×512×512 | untrained: seeded random weights, rescaled layer by layer so activations stay inside the FP16 range |
| Super-resolution ×2 | 1×3×360×640 | untrained, same scheme |

Each model is exported once (`state.pt`) and every converter reads those weights: `model.onnx` → `model.mnn`,
TorchScript → `model.ncnn.param/.bin`, `et_vulkan_fp16.pte`, `et_vulkan_fp32.pte`, `et_xnnpack.pte`, `model.tflite`.
`input.bin` is the one fixed input (seeded Gaussian noise) and `ref.npy` the PyTorch FP32 output on it, which is
the reference for validation.

The two imaging networks are untrained, so their figures describe the cost of those layer stacks and the
numerical agreement with PyTorch, not image quality. To measure a production network, add it to `MODELS`
(see "Changing things").

## What it measures and how

- **Same models, same weights.** Five CNNs (MobileNetV2, MobileNetV3-Large, ResNet-50, a 512×512 U-Net,
  a 360p→720p super-resolution net) are exported once from PyTorch and converted for each framework.
- **Each framework's own benchmark tool**, built from the pinned tag with the same NDK, ABI and flags.
- **Fair conditions.** Every process is started pinned to the same cores: all but the phone's slowest
  cluster. The affinity each tool's threads really have is read back and reported, because some frameworks
  set their own. A run starts only when
  the GPU, AP and skin temperatures are under fixed limits and the thermal status is 0. Each round runs
  every (configuration, model) pair once in a shuffled order; results are the median of the rounds.
- **Counters per run.** GPU clock, GPU busy % and GPU temperature are sampled about every 150 ms from
  `/sys/kernel/gpu`, the clock of the pinned CPU cores from `cpufreq`, and the process CPU time from `/proc`.
  Nothing on the phone is changed.
- **Validation.** Every backend's output on one fixed input is compared with the PyTorch FP32 result:
  cosine similarity of at least 0.998, no NaN or Inf and, for classifiers, the same top-1 class. A
  configuration that fails is flagged in the report and left out of every "best" figure. A tool that
  writes no output is reported as such, never compared against an earlier file.
- **Profiling.** Only profilers the frameworks already ship are used; where one does not exist, the
  report says so.

The method and its limits are spelled out in the report itself.

## Limits

- **The numbers describe an idle phone running command-line tools.** The display is left as found (off, on
  an unattended phone) and recorded per run; the tools are shell processes without a foreground app's
  scheduling boost. That is the clean state for GPU-bound networks, but small models depend on the
  phone's power state: with the screen off the CPU cores a GPU backend's host thread runs on stay at
  about a quarter of their top clock, and the GPU governor under-clocks the lighter Vulkan paths. The
  report shows the GPU clock and the CPU clock next to every latency.
  `./run.sh <serial> --only statecheck` measures a few pairs with the screen off and on and adds the
  comparison to the report. Treat small-model figures as valid for that state, not as in-app numbers.
- **Vulkan latency follows the GPU clock the governor grants.** A Vulkan backend whose GPU load sits near
  the governor's threshold can run at the top clock in one setting and well below it in another. On the
  reference phone MNN Vulkan on ResNet-50 took 10.4 to 12.8 ms with the sessions' pinning and about
  16 ms when pinned to the four fastest cores, where the governor held the GPU near 600 MHz. The state
  check records this comparison too.
- **Pinning is to all cores but the slowest cluster, not to the fastest few.** On the Exynos 2500, with
  the screen off, four threads confined to the four fastest cores got between one and three cores' worth
  of time, which slowed the CPU backends that kept that mask by up to 2×. Some frameworks also replace the mask they
  are started with (stock `benchncnn` re-pins to all cores, MNN's CPU backend to its own set), so the
  affinity of every run is read back and deviations are listed in the report. The state check repeats
  seven ResNet-50 pairs with four-core pinning and shows the difference.
- **The recommendation follows one rule.** Stay on MNN unless another framework's fastest option that is
  timed the same way is at least 1.5× faster than MNN's best option (GPU or CPU) on some model. The
  threshold is a judgement, set as `MIGRATE_X` in `bench/report_content.py`. Every figure and every
  sentence of the verdict and the findings is computed from the results or printed only when its
  condition holds; the migration cost itself (zero-copy, custom ops) is not measured.
- **Validation uses one input per model**, seeded noise. It shows numerical agreement with PyTorch, not
  accuracy on a dataset.
- **Not measured:** start-up cost (model load, shader or kernel compilation, MNN's OpenCL tuning), memory
  use, energy, quantised models, batch sizes above one. The custom-op and zero-copy entries of the feature
  tables come from reading the sources; none of those paths was built or run.
- **GPU counters are Samsung-specific.** Clock, load and temperature come from `/sys/kernel/gpu`, which
  Exynos phones expose without root. On a phone without those files the run still works, the thermal gate
  falls back to the Android thermal service, and the GPU clock and GPU time columns stay empty. That fallback has not been tested on another phone yet.
- **Thermal gate limits are absolute.** If the phone idles warmer than the limits (hot room, charging),
  runs start after a five-minute timeout and are flagged in the report. Raise the `BENCH_GATE_*` limits
  instead.
- **Feature tables are static text** from source audits of the pinned versions (`research/`), written for
  the Xclipse 950. Latency, clocks, validation and the figures in the verdict are computed from the
  measurements.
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
  ncnn_real/            benchncnn with real weights and the inherited CPU mask (stock: zeros, re-pins)
  deploy.sh             pushes binaries and models to the phone
  device_info.py        phone facts -> results/device.json (CPU mask, GPU features, counters)
  run_bench.py          interleaved, thermally gated runner; run_one.sh samples on the phone
  validate.py           output vs PyTorch
  state_check.py        optional: screen off against screen on, and four-core pinning, for a few pairs
  profile_pass.sh       built-in per-kernel profilers; parse_profiles.py summarises them
  analyze.py            aggregation and fairness diagnostics
  make_report.py        builds the HTML report (sections.py, report_content.py)
research/               source audits with file:line evidence
reference/SM-F766B/     results and report of the reference run (9 Dec 2026)
```

## Changing things

- **Another framework version:** move the submodule to the new tag, update the pinned pip versions in
  `bench/setup_python.sh` (converter and runtime must match), then `./run.sh <serial> --from models`.
  Re-read the feature tables in `bench/report_content.py`; they describe the pinned versions.
- **Another model:** the model list is repeated in several files. Add the model to `MODELS` in
  `bench/models_def.py` (definition and input shape), `bench/env.sh`, `bench/run_bench.py` (with its ncnn
  input shape), `bench/validate.py` and `bench/analyze.py`, to `MODEL_INFO` in `bench/make_report.py`
  (display name) and to the model list and `shape()` in `bench/profile_pass.sh`; then `--from models`.
  The report's recommendation text refers to the five built-in models, so with a different set it prints
  the neutral comparison instead.
- **Your own build of a framework:** set `FRAMEWORKS_DIR` to a directory that holds `MNN`, `ncnn`,
  `executorch` and `LiteRT` checkouts and run with `--from build`.
