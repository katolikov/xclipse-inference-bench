#!/usr/bin/env python3
"""Aggregate results/runs*.jsonl into per-(config, model) statistics and fairness diagnostics.

Per pair, across rounds:
  latency_ms          median of the per-round average latency (tool-reported)
  latency_min/max     spread of the per-round averages
  best_ms             fastest single iteration seen in any round
  gpu_clock_mhz       median GPU clock during the timed loop (0 MHz samples = GPU powered off)
  gpu_busy_pct        median GPU busy % during the timed loop
  gpu_busy_ms         GPU busy time per inference  = busy % x latency
  gpu_ms_at_999       GPU busy time scaled to the top clock step = gpu_busy_ms x clock / top (--top-mhz, 999 on Xclipse 950;
                      the key keeps its name on other phones)
                      (an estimate of kernel cost that removes the governor's frequency choice)
  cpu_ms              process CPU time per inference = CPU utilisation x latency
  cpu_clock_pct       clock of the core the benchmark's main thread ran on, % of that core's maximum
                      (cpu_clock_mhz is the same in MHz; both are absent in sessions recorded before the sampler had it)

Usage: analyze.py results/runs.jsonl [more.jsonl ...] [--json results/summary.json]
"""
import argparse
import json
import statistics as st
from collections import defaultdict

MODELS = ["mobilenet_v2", "mobilenet_v3_large", "resnet50", "unet16_512", "srx2_360p"]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--top-mhz", type=float, default=999.0, help="top GPU clock step of the phone")
    a = ap.parse_args()
    runs = [json.loads(l) for f in a.files for l in open(f) if l.strip()]
    groups = defaultdict(list)
    for r in runs:
        groups[(r["config"], r["model"])].append(r)

    summary = {}
    for (c, m), rs in groups.items():
        ok = [r for r in rs if r.get("ok")]
        s = dict(config=c, model=m, rounds_ok=len(ok), rounds_failed=len(rs) - len(ok))
        if ok:
            avgs = [r["avg_ms"] for r in ok]
            steady = [r.get("steady", {}) for r in ok]
            s.update(
                latency_ms=med(avgs), latency_min=round(min(avgs), 3), latency_max=round(max(avgs), 3),
                best_ms=round(min(r["min_ms"] for r in ok), 3),
                gpu_clock_mhz=med([x.get("gpu_clock_on_mean_mhz") for x in steady]),
                gpu_busy_pct=med([x.get("gpu_busy_mean_pct") for x in steady]),
                gpu_busy_ms=med([x.get("gpu_busy_ms_per_inf") for x in steady]),
                cpu_ms=med([x.get("cpu_ms_per_inf") for x in steady]),
                cpu_cores=med([x.get("cpu_util_cores") for x in steady]),
                cpu_clock_mhz=med([x.get("cpu_clock_main_mhz") for x in steady]),
                cpu_clock_pct=med([x.get("cpu_clock_main_pct") for x in steady]),
                start_gpu_c=med([r["pre"]["gpu"] for r in ok]),
                peak_gpu_c=med([r.get("gpu_temp_max_c") for r in ok]),
                loops=ok[0]["loops"], warmup=ok[0]["warmup"],
                delegated_nodes=ok[0].get("delegated_nodes"),
                affinity=sorted({a for r in ok for a in (r.get("affinity") or [])}) or None,
            )
            norm = [x["gpu_busy_ms_per_inf"] * x["gpu_clock_on_mean_mhz"] / a.top_mhz for x in steady
                    if x.get("gpu_busy_ms_per_inf") is not None and x.get("gpu_clock_on_mean_mhz")]
            s["gpu_ms_at_999"] = med(norm)
        else:
            s["error_tail"] = rs[-1].get("out_tail", "")[-300:]
        summary[f"{c}|{m}"] = s

    configs = []
    for r in runs:
        if r["config"] not in configs:
            configs.append(r["config"])

    def table(title, key, fmt="%.2f"):
        print(f"\n== {title} ==")
        print("%-20s" % "config" + "".join("%20s" % m for m in MODELS))
        for c in configs:
            row = "%-20s" % c
            for m in MODELS:
                v = summary.get(f"{c}|{m}", {}).get(key)
                row += "%20s" % ("-" if v is None else (fmt % v))
            print(row)

    table("latency, ms (median of per-round averages)", "latency_ms")
    table("fastest single iteration, ms", "best_ms")
    table("GPU clock during timed loop, MHz", "gpu_clock_mhz", "%.0f")
    table("GPU busy, %", "gpu_busy_pct", "%.0f")
    table("GPU busy time per inference, ms", "gpu_busy_ms")
    table("GPU busy time per inference scaled to 999 MHz, ms", "gpu_ms_at_999")
    table("process CPU time per inference, ms", "cpu_ms")
    table("CPU clock on the main thread's core, % of its maximum", "cpu_clock_pct", "%.0f")

    # fairness diagnostics
    ok = [r for r in runs if r.get("ok")]
    print("\n== fairness diagnostics ==")
    print("runs:", len(runs), "ok:", len(ok), "failed:", len(runs) - len(ok),
          "gate timeouts:", sum(1 for r in runs if r.get("gate_timed_out")))
    print("start GPU temp C: min %.1f median %.1f max %.1f" % (
        min(r["pre"]["gpu"] for r in runs), st.median(r["pre"]["gpu"] for r in runs), max(r["pre"]["gpu"] for r in runs)))
    print("thermal status values seen:", sorted({r["pre"]["status"] for r in runs}),
          "| display states:", sorted({str(r["pre"].get("wakefulness")) for r in runs}))
    by_cfg = defaultdict(list)
    for r in runs:
        by_cfg[r["config"]].append(r["pre"]["gpu"])
    print("mean start GPU temp per config:", {c: round(st.mean(v), 2) for c, v in by_cfg.items()})
    spreads = []
    for s in summary.values():
        if s.get("rounds_ok", 0) >= 2:
            s["spread_pct"] = round(100.0 * (s["latency_max"] - s["latency_min"]) / s["latency_ms"], 1)
            spreads.append(s["spread_pct"])
    loop_s = sorted(r.get("n_timed", r["loops"]) * r["avg_ms"] / 1000.0 for r in ok)  # length of the measured loops
    fairness = dict(
        loop_s_min=round(loop_s[0], 1) if loop_s else None, loop_s_med=round(st.median(loop_s), 1) if loop_s else None,
        loop_s_max=round(loop_s[-1], 1) if loop_s else None,
        runs=len(runs), failed=len(runs) - len(ok), gate_timeouts=sum(1 for r in runs if r.get("gate_timed_out")),
        start_min=min(r["pre"]["gpu"] for r in runs), start_max=max(r["pre"]["gpu"] for r in runs),
        start_med=st.median(r["pre"]["gpu"] for r in runs),
        status=", ".join(str(x) for x in sorted({r["pre"]["status"] for r in runs})),
        display=", ".join(sorted({str(r["pre"].get("wakefulness")) for r in runs})),
        spread_med=st.median(spreads) if spreads else 0.0, spread_max=max(spreads) if spreads else 0.0, order_corr=0.0)
    if spreads:
        print("round-to-round latency spread (max-min)/median: median %.1f%%, worst %.1f%%" % (
            st.median(spreads), max(spreads)))
    # order effect: does position inside a round predict latency relative to the pair's median?
    rel = [(r["order"], r["avg_ms"] / summary[f"{r['config']}|{r['model']}"]["latency_ms"]) for r in ok
           if summary[f"{r['config']}|{r['model']}"].get("rounds_ok", 0) >= 2]
    if len(rel) > 10:
        n = len(rel)
        mx, my = sum(x for x, _ in rel) / n, sum(y for _, y in rel) / n
        cov = sum((x - mx) * (y - my) for x, y in rel)
        vx, vy = sum((x - mx) ** 2 for x, _ in rel), sum((y - my) ** 2 for _, y in rel)
        fairness["order_corr"] = cov / (vx * vy) ** 0.5 if vx and vy else 0.0
        print("correlation(run position in round, relative latency): %.3f" % fairness["order_corr"])
    if a.json:
        json.dump(dict(summary=summary, configs=configs, models=MODELS, fairness=fairness, top_mhz=a.top_mhz), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
