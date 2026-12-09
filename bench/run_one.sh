#!/system/bin/sh
# Device-side wrapper: run one benchmark command pinned to a CPU mask while sampling, about seven
# times a second (a 100 ms sleep plus the reads), the GPU clock, GPU busy %, GPU temperature, the
# clock of each pinned CPU core and the process CPU ticks. Only counters the phone already exposes are read; nothing is written to the system.
# The GPU counters are Samsung's /sys/kernel/gpu nodes; where they are missing, zeros are logged.
#
# Sample line: S <time> <gpu clock> <gpu busy> <gpu temp> f,<khz of each pinned core> <fields 3.. of /proc/<pid>/stat>
#
# usage: [SAMPLER_MASK=<hex>] run_one.sh <cpu_mask_hex> <cwd> <cmd...>
# With SAMPLER_MASK this sampling loop (about a tenth of one core) is confined to those cores,
# normally the ones outside the benchmark mask, so it never shares a core with the benchmark.
# About a second into the run the affinity of every thread of the benchmark is read once and
# printed as "AFFINITY <core list> ...": some frameworks replace the mask they were started with.
mask=$1; cwd=$2; shift 2
[ -n "${SAMPLER_MASK:-}" ] && taskset -p $SAMPLER_MASK $$ > /dev/null 2>&1
cd "$cwd" || exit 9
R=$cwd/run/$$   # one directory per invocation: a wrapper that is still alive cannot write into this run's files
G=/sys/kernel/gpu
mkdir -p $R
trap 'rm -rf $R' INT TERM HUP
gpu=0; [ -r $G/gpu_clock ] && [ -r $G/gpu_busy ] && [ -r $G/gpu_tmu ] && gpu=1
: > $R/stats_a.txt; : > $R/stats_b.txt
# cpufreq nodes of the cores in the mask, lowest core first
cf=""; cores=""; i=0; m=$((0x$mask))
while [ $m -gt 0 ]; do
  f=/sys/devices/system/cpu/cpu$i/cpufreq
  if [ $((m & 1)) -eq 1 ] && [ -r $f/scaling_cur_freq ]; then
    cf="$cf $f/scaling_cur_freq"; v=0; read v < $f/cpuinfo_max_freq; cores="$cores $i:$v"
  fi
  m=$((m >> 1)); i=$((i + 1))
done
echo "CPUFREQ$cores"
[ -r $G/gpu_clock_stats ] && cat $G/gpu_clock_stats > $R/stats_a.txt
echo "T0 $EPOCHREALTIME"
taskset $mask "$@" > $R/out.txt 2>&1 &
pid=$!
clk=0; busy=0; tmu=0; n=0; aff=""
while [ -d /proc/$pid ]; do
  n=$((n + 1))
  [ $n -eq 8 ] && aff=$(grep -h Cpus_allowed_list /proc/$pid/task/*/status 2>/dev/null | sort -u | while read k v; do echo -n "$v "; done)
  if [ $gpu = 1 ]; then
    read clk < $G/gpu_clock
    read busy < $G/gpu_busy
    read tmu < $G/gpu_tmu
  fi
  fq=""
  for f in $cf; do v=0; read v < $f; fq="$fq,$v"; done
  st=""
  read -r st < /proc/$pid/stat 2>/dev/null
  echo "S $EPOCHREALTIME $clk $busy $tmu f$fq ${st##*) }"
  sleep 0.1
done > $R/samples.txt
wait $pid
echo "EXIT $?"
echo "AFFINITY $aff"
echo "T1 $EPOCHREALTIME"
[ -r $G/gpu_clock_stats ] && cat $G/gpu_clock_stats > $R/stats_b.txt
echo "=====STATS_A"; cat $R/stats_a.txt
echo "=====STATS_B"; cat $R/stats_b.txt
echo "=====SAMPLES"; cat $R/samples.txt
echo "=====OUT"; cat $R/out.txt
rm -rf $R
