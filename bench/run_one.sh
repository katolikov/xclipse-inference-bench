#!/system/bin/sh
# Device-side wrapper: run one benchmark command pinned to a CPU mask while sampling,
# every 100 ms, the GPU clock, GPU busy %, GPU temperature and the process CPU ticks.
# Only counters the phone already exposes are read; nothing is written to the system.
# The GPU counters are Samsung's /sys/kernel/gpu nodes; where they are missing, zeros are logged.
#
# usage: run_one.sh <cpu_mask_hex> <cwd> <cmd...>
mask=$1; cwd=$2; shift 2
cd "$cwd" || exit 9
R=$cwd/run
G=/sys/kernel/gpu
mkdir -p $R
gpu=0; [ -r $G/gpu_clock ] && [ -r $G/gpu_busy ] && [ -r $G/gpu_tmu ] && gpu=1
: > $R/stats_a.txt; : > $R/stats_b.txt
[ -r $G/gpu_clock_stats ] && cat $G/gpu_clock_stats > $R/stats_a.txt
echo "T0 $EPOCHREALTIME"
taskset $mask "$@" > $R/out.txt 2>&1 &
pid=$!
clk=0; busy=0; tmu=0
while [ -d /proc/$pid ]; do
  if [ $gpu = 1 ]; then
    read clk < $G/gpu_clock
    read busy < $G/gpu_busy
    read tmu < $G/gpu_tmu
  fi
  st=""
  read -r st < /proc/$pid/stat 2>/dev/null
  echo "S $EPOCHREALTIME $clk $busy $tmu ${st##*) }"
  sleep 0.1
done > $R/samples.txt
wait $pid
echo "EXIT $?"
echo "T1 $EPOCHREALTIME"
[ -r $G/gpu_clock_stats ] && cat $G/gpu_clock_stats > $R/stats_b.txt
echo "=====STATS_A"; cat $R/stats_a.txt
echo "=====STATS_B"; cat $R/stats_b.txt
echo "=====SAMPLES"; cat $R/samples.txt
echo "=====OUT"; cat $R/out.txt
