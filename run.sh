#!/bin/bash
# One command from a fresh clone to the report.
#
#   ./run.sh <adb-serial> [options]
#
#   --quick          1 GPU round, 1 CPU round, 2 s loops: about 1 h on the phone instead of about 2.5 h
#   --rounds N       GPU rounds (default 3)
#   --cpu-rounds N   CPU rounds (default 2)
#   --from STAGE     redo from this stage on
#   --only STAGE     run just this stage
#   --fresh          set this phone's earlier results aside and measure again
#
# Optional extra, after a full run:
#   --only statecheck   measure a few pairs with the screen off, with it held on, and pinned to the four
#                       fastest cores, to show how much the figures depend on the phone's power state and
#                       on CPU pinning. About 35 min; sends wake and sleep key events to the phone. Add the
#                       result to the report with --only report.
#
# Stages, in order:
#   submodules  fetch the pinned framework sources              (host, once)
#   python      three pinned Python environments                (host, once)
#   models      export from PyTorch and convert                 (host, once)
#   build       cross-compile every framework and variant       (host, once, about 50 min)
#   deploy      push binaries and models to the phone
#   device      collect the phone's facts -> results/device.json
#   calibrate   estimate latency per pair to size the loops
#   validate    compare every backend's output with PyTorch
#   profile     per-kernel GPU time from the built-in profilers
#   gpu         interleaved, thermally gated GPU session
#   cpu         CPU-backend reference session
#   report      aggregate and write report/index.html
#
# Output: out/<serial>/report/index.html and out/<serial>/results/. Finished stages are skipped on a re-run.
set -euo pipefail
cd "$(dirname "$0")"
STAGES=(submodules python models build deploy device calibrate validate profile gpu cpu report)
usage() { sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[ $# -ge 1 ] || usage 2
case "$1" in -h|--help) usage;; esac
SERIAL=$1; shift
ROUNDS=3; CPU_ROUNDS=2; LOOP_S=4; WARM_S=1.5; CPU_LOOP_S=3; CPU_WARM_S=1; QUICK=false; FROM=""; ONLY=""; FRESH=false
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=true; ROUNDS=1; CPU_ROUNDS=1; LOOP_S=2; WARM_S=1; CPU_LOOP_S=2; CPU_WARM_S=1 ;;
    --rounds) ROUNDS=$2; shift ;;
    --cpu-rounds) CPU_ROUNDS=$2; shift ;;
    --from) FROM=$2; shift ;;
    --only) ONLY=$2; shift ;;
    --fresh) FRESH=true ;;
    -h|--help) usage ;;
    *) echo "unknown option $1" >&2; usage 2 ;;
  esac
  shift
done
. bench/env.sh
export ANDROID_SERIAL=$SERIAL FWCMP_DEVICE_DIR=$DEV
OUT="$ROOT/out/$SERIAL"; RES="$OUT/results"
GPU_CFGS=mnn_vulkan_image,mnn_vulkan_buffer,mnn_opencl_buffer,mnn_opencl_image,ncnn_vulkan,et_vulkan_fp16,et_vulkan_fp32,litert_gpu_legacy,litert_next_gpu
CPU_CFGS=mnn_cpu,ncnn_cpu,et_xnnpack,litert_cpu

# ---- preflight ---------------------------------------------------------------------------
need() { command -v "$1" > /dev/null || { echo "error: '$1' not found. $2" >&2; exit 2; }; }
need git ""; need adb "Install Android platform-tools."; need cmake ""; need ninja ""; need python3 ""
need uv "See https://docs.astral.sh/uv/"; need glslc "ExecuTorch's Vulkan build needs glslc (Vulkan SDK or 'brew install shaderc')."
[ -d "$NDK" ] || { echo "error: Android NDK not found; set ANDROID_NDK_HOME (built with r27)." >&2; exit 2; }
[ "$(adb get-state 2>/dev/null)" = device ] || { echo "error: no authorised adb device with serial $SERIAL (see 'adb devices')." >&2; exit 2; }
if $FRESH && [ -d "$OUT" ]; then mv "$OUT" "$OUT.$(date +%Y%m%d-%H%M%S)"; fi
mkdir -p "$RES" "$OUT/report" "$OUT/.done" "$WORK/.done" "$WORK/logs"

stamp() { case "$1" in submodules|python|models|build) echo "$WORK/.done/$1";; *) echo "$OUT/.done/$1";; esac; }
if [ -n "$FROM" ]; then
  hit=false
  for s in "${STAGES[@]}"; do [ "$s" = "$FROM" ] && hit=true; $hit && rm -f "$(stamp "$s")"; done
  $hit || { echo "unknown stage $FROM" >&2; exit 2; }
fi
[ -z "$ONLY" ] || rm -f "$(stamp "$ONLY")"

device_env() {  # settings the runner takes from the collected device facts
  [ -f "$RES/device.json" ] || return 0
  eval "$(python3 - "$RES/device.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); g = d.get("gpu_counters", {}); cpu = d["cpu"]
pinned = set(cpu.get("pinned") or cpu.get("fastest4") or [])
side = sum(1 << c["cpu"] for c in cpu["cores"] if c["cpu"] not in pinned)   # cores left for the sampling loop
side = format(side, "x") if side else ""
top4 = sorted(cpu["cores"], key=lambda c: (c.get("capacity") or 0, c.get("max_khz") or 0, c["cpu"]))[-4:]   # four fastest cores, for the state check
top4 = format(sum(1 << c["cpu"] for c in top4), "x")
print(f"export BENCH_CPU_MASK={cpu['mask_hex']} BENCH_GPU_COUNTERS={1 if g.get('available') else 0} BENCH_SIDE_MASK={side} BENCH_TOP4_MASK={top4}; TOP_MHZ={g.get('freq_max_mhz') or 999}")
PY
)"
}

do_submodules() {
  [ -n "${FRAMEWORKS_DIR:-}" ] && return 0
  git submodule update --init --depth 1 frameworks/MNN frameworks/ncnn frameworks/executorch frameworks/LiteRT
}
do_python()    { bench/setup_python.sh; }
do_models()    { bench/prepare_models.sh; }
do_build()     { bench/build_android.sh all; }
do_deploy()    { bench/deploy.sh; }
do_device()    { python3 bench/device_info.py "$RES/device.json"; }
do_calibrate() { python3 bench/run_bench.py --calibrate --calib "$RES/calibration.json" --configs "$GPU_CFGS,$CPU_CFGS"; }
do_validate()  { "$WORK/venvs/base/bin/python" bench/validate.py "$WORK/models" --out "$RES/validation.json" \
                   --configs "$GPU_CFGS,$CPU_CFGS,litert_next_cpu" | cut -c1-150; }
do_profile()   { bash bench/profile_pass.sh "$RES/profiles"
                 "$WORK/venvs/et/bin/python" bench/parse_profiles.py "$RES/profiles" "$RES/profiles.json" 2>&1 | grep kernel_ms | cut -c1-110; }
do_gpu()       { python3 bench/run_bench.py --rounds "$ROUNDS" --configs "$GPU_CFGS" --calib "$RES/calibration.json" \
                   --results "$RES/runs.jsonl" --loop-s "$LOOP_S" --warm-s "$WARM_S"; }
do_cpu()       { python3 bench/run_bench.py --rounds "$CPU_ROUNDS" --configs "$CPU_CFGS" --calib "$RES/calibration.json" \
                   --results "$RES/runs_cpu.jsonl" --loop-s "$CPU_LOOP_S" --warm-s "$CPU_WARM_S"; }
do_report() {
  local l real_work
  real_work="$(cd "$WORK" && pwd -P)"
  for l in export_et.log export_litert.log; do  # converter logs (delegated and left-over nodes), with this machine's paths replaced
    [ ! -f "$WORK/logs/$l" ] || sed -e "s|$real_work|\$WORK|g" -e "s|$WORK|\$WORK|g" "$WORK/logs/$l" > "$RES/$l"
  done
  python3 bench/analyze.py "$RES/runs.jsonl" --json "$RES/summary.json" --top-mhz "${TOP_MHZ:-999}" > "$RES/summary.txt"
  [ ! -s "$RES/runs_cpu.jsonl" ] || python3 bench/analyze.py "$RES/runs_cpu.jsonl" --json "$RES/summary_cpu.json" --top-mhz "${TOP_MHZ:-999}" > "$RES/summary_cpu.txt"
  ( cd bench && python3 make_report.py "$RES" "$OUT/report/index.html" )
  sed -n '/fairness diagnostics/,$p' "$RES/summary.txt" | cut -c1-200
}

if [ "$ONLY" = statecheck ]; then  # opt-in: not part of the default stages
  [ -f "$RES/calibration.json" ] || { echo "error: run the calibrate stage first" >&2; exit 2; }
  device_env
  ( cd bench && python3 state_check.py --calib "$RES/calibration.json" --out "$RES/state_check.jsonl" )
  echo "State check written. Add it to the report with: ./run.sh $SERIAL --only report"
  exit 0
fi

for s in "${STAGES[@]}"; do
  [ -z "$ONLY" ] || [ "$s" = "$ONLY" ] || continue
  device_env
  if [ "$s" = calibrate ]; then  # record the protocol this session uses, for the report's method section
    python3 - "$RES/protocol.json" <<PY
import json, os, sys
json.dump(dict(gate_gpu_c=float(os.environ.get("BENCH_GATE_GPU_C", 36)), gate_ap_c=float(os.environ.get("BENCH_GATE_AP_C", 40)),
               gate_skin_c=float(os.environ.get("BENCH_GATE_SKIN_C", 36)), rounds=$ROUNDS, cpu_rounds=$CPU_ROUNDS,
               loop_s=$LOOP_S, warm_s=$WARM_S, quick=("$QUICK" == "true"),
               gpu_configs="$GPU_CFGS".split(","), cpu_configs="$CPU_CFGS".split(",")), open(sys.argv[1], "w"))
PY
  fi
  if [ -f "$(stamp "$s")" ]; then echo "== $s: done earlier, skipping"; continue; fi
  echo "== $s  ($(date +%H:%M:%S))"
  "do_$s"
  touch "$(stamp "$s")"
done
[ -n "$ONLY" ] && [ "$ONLY" != report ] || echo "Report: $OUT/report/index.html"
