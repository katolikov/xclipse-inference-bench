"""Prose, feature matrices and page template for the report.

Every measured figure in the prose is computed from the result files by make_report.py and the
functions below. The verdict's recommendation is printed only when the results have the shape it
was written for (see verdict()); otherwise a neutral comparison is printed. The feature matrices
are static text from the source audits in research/."""

def gpu_name(ctx):
    """GPU name without the manufacturer prefix, e.g. 'Xclipse 950'."""
    d = ctx.get("device") or {}
    name = (d.get("vulkan") or {}).get("device_name") or (d.get("gpu_counters") or {}).get("model") or "this GPU"
    maker = (d.get("manufacturer") or "").lower()
    return name[len(maker):].strip() if maker and name.lower().startswith(maker) else name


def title(ctx):
    return f"MNN vs alternatives on {gpu_name(ctx)}"

# ---- output validation: one rule, used by every table, chart and conclusion -------------
COS_MIN = 0.998  # half-precision inference against an FP32 reference


def output_ok(v):
    """True when a validation record matches the PyTorch reference: cosine similarity at or above
    COS_MIN, no NaN or Inf and, for classifiers, the same top-1 class."""
    return bool(v) and "cosine" in v and v["cosine"] >= COS_MIN and not v.get("nan_inf") and v.get("top1_match") is not False


# ---- conclusions: every figure below is computed from the result files -----------------
MNN_CFGS = ["mnn_vulkan_image", "mnn_vulkan_buffer", "mnn_opencl_buffer", "mnn_opencl_image"]
VALIDATION_FAIL_NOTES = {
    "mnn_opencl_buffer|mobilenet_v3_large":
        "Wrong values, different on every run, in FP16 and FP32 and with tuning off. MNN's own backendTest.out "
        "places the first divergence at a depthwise 3x3 convolution. Image memory, which MNN's automatic mode appears to select on this GPU, is correct.",
}


class Facts:
    """Derived comparisons used in the prose."""

    def __init__(self, ctx):
        self.s = ctx["summary"]["summary"]
        self.models = ctx["summary"]["models"]
        self.val = ctx["validation"]
        self.cpu = (ctx.get("cpu") or {}).get("summary", {})
        self.name = lambda m: ctx["MODEL_INFO"][m][0]
        self.label = ctx["LABEL"]
        self.configs = ctx["summary"]["configs"]

    def lat(self, c, m):
        return self.s.get(f"{c}|{m}", {}).get("latency_ms")

    def get(self, c, m, key):
        return self.s.get(f"{c}|{m}", {}).get(key)

    def cpu_lat(self, c, m, key="latency_ms"):
        return self.cpu.get(f"{c}|{m}", {}).get(key)

    def best_gpu(self, m):
        return min(v["latency_ms"] for k, v in self.s.items() if k.endswith("|" + m) and v.get("latency_ms")
                   and self.valid(k.split("|")[0], m))

    def valid(self, c, m):
        v = self.val.get(f"{c}|{m}")
        return v is None or output_ok(v)

    def best_mnn(self, m):
        cands = [(self.lat(c, m), c) for c in MNN_CFGS if self.lat(c, m) is not None and self.valid(c, m)]
        return min(cands) if cands else (None, None)

    def ratio(self, c, m):
        """How many times faster config c is than the best valid MNN configuration (>1 = faster)."""
        base, _ = self.best_mnn(m)
        return base / self.lat(c, m) if base and self.lat(c, m) else None

    def ratios(self, c):
        return {m: self.ratio(c, m) for m in self.models if self.ratio(c, m)}

    def span(self, c):
        r = list(self.ratios(c).values())
        return (min(r), max(r)) if r else (None, None)


def x(v):
    return f"{v:.1f}×"


def _join(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if names else "no model"


MIGRATE_X = 1.5  # a like-for-like speed-up below this is treated as not worth a migration
FAMILY = {"mnn": "MNN", "ncnn": "ncnn", "et": "ExecuTorch", "litert": "LiteRT"}
MNN_OPTION = {"mnn_cpu": "its CPU backend", "mnn_vulkan_image": "Vulkan with image memory", "mnn_vulkan_buffer": "Vulkan with buffer memory",
              "mnn_opencl_image": "OpenCL with image memory", "mnn_opencl_buffer": "OpenCL with buffer memory"}
STATE_TEXT = {"on": "with the screen held on", "pin4": "when pinned to the four fastest cores"}


def _vulkan_leader(f):
    """(family, wins, exceptions) for the Vulkan backend that is fastest on the most models."""
    wins = {}
    for m in f.models:
        cands = [(f.lat(c, m), c) for c in f.configs if "vulkan" in c and f.lat(c, m) is not None and f.valid(c, m)]
        if cands:
            wins.setdefault(min(cands)[1].split("_")[0], []).append(m)
    if not wins:
        return None, [], []
    fam = max(wins, key=lambda k: len(wins[k]))
    return fam, wins[fam], [m for k, v in wins.items() if k != fam for m in v]


def _mnn_options(f, m):
    """Valid MNN options on model m as (latency, config), fastest first. The CPU backend counts."""
    opts = [(f.lat(c, m), c) for c in MNN_CFGS if f.lat(c, m) is not None and f.valid(c, m)]
    if f.cpu_lat("mnn_cpu", m) and f.valid("mnn_cpu", m):
        opts.append((f.cpu_lat("mnn_cpu", m), "mnn_cpu"))
    return sorted(opts)


def _alternatives(f, m):
    """Valid options of the other frameworks on model m that are timed like MNN (so not CompiledModel), as
    (latency, config), fastest first. Their CPU backends count."""
    gpu = [(f.lat(c, m), c) for c in f.configs if not c.startswith("mnn") and c != "litert_next_gpu"
           and f.lat(c, m) is not None and f.valid(c, m)]
    cpu = [(v["latency_ms"], k.split("|")[0]) for k, v in f.cpu.items() if k.endswith("|" + m) and not k.startswith("mnn")
           and v.get("latency_ms") and f.valid(k.split("|")[0], m)]
    return sorted(gpu + cpu)


def _like_timed_gain(f, m):
    """(ratio, config): the fastest like-timed option of another framework against the best MNN has on
    that model, GPU or CPU. Above 1 the alternative is faster."""
    alts, mnn = _alternatives(f, m), _mnn_options(f, m)
    if not alts or not mnn:
        return None, None
    return mnn[0][0] / alts[0][0], alts[0][1]


def _spot_rows(ctx, f):
    """Valid spot-check runs by (state, model): [(latency, config)], CompiledModel left out as above."""
    rows = {}
    for r in ctx.get("state_check") or []:
        if r.get("ok") and r.get("avg_ms") and r["config"] != "litert_next_gpu" and f.valid(r["config"], r["model"]):
            rows.setdefault((r["state"], r["model"]), []).append((r["avg_ms"], r["config"]))
    return rows


def _spot_gains(ctx, f):
    """Largest like-timed gain over MNN in each extra state of the spot check: {state: (gain, model)}."""
    best = {}
    for (state, m), lst in _spot_rows(ctx, f).items():
        mnn = sorted(v for v in lst if v[1].startswith("mnn"))
        alt = sorted(v for v in lst if not v[1].startswith("mnn"))
        if state != "off" and mnn and alt and (state not in best or mnn[0][0] / alt[0][0] > best[state][0]):
            best[state] = (mnn[0][0] / alt[0][0], m)
    return best


def _spot_shifts(ctx, c, m, limit=0.2):
    """Spot-check runs of (c, m) whose latency differs from the screen-off run by more than `limit`:
    [(state, latency, GPU clock)]."""
    rs = {r["state"]: r for r in ctx.get("state_check") or []
          if r.get("ok") and r.get("avg_ms") and r["config"] == c and r["model"] == m}
    if "off" not in rs:
        return []
    return [(s, r["avg_ms"], r.get("clk")) for s, r in sorted(rs.items())
            if s != "off" and abs(r["avg_ms"] / rs["off"]["avg_ms"] - 1) > limit]


def _neutral_verdict(f, why):
    rows = []
    for m in f.models:
        alts, mnn = _alternatives(f, m), _mnn_options(f, m)
        if alts and mnn:
            rows.append(f"{f.name(m)}: {f.label[alts[0][1]]} {alts[0][0]:.1f} ms against {f.label[mnn[0][1]]} {mnn[0][0]:.1f} ms")
    return f"""
<p><b>No automatic recommendation for this run:</b> {why}. Draw the conclusion from the tables below.</p>
<p>Fastest valid option of another framework that is timed like MNN, against MNN's best: {"; ".join(rows) or "no complete pair"}.</p>
"""


def verdict(ctx):
    """The recommendation and the reasons for it. One rule decides: stay on MNN unless another framework's
    fastest like-timed option is at least MIGRATE_X times faster than MNN's best on some model. Every
    sentence is either computed from the results or printed only when its condition holds."""
    f = Facts(ctx)
    rows = {}
    for m in f.models:
        alts, mnn = _alternatives(f, m), _mnn_options(f, m)
        if not alts or not mnn:
            return _neutral_verdict(f, f"{f.name(m)} has no valid result for MNN or for the other frameworks")
        rows[m] = dict(gain=mnn[0][0] / alts[0][0], alt=alts[0][1], alt_ms=alts[0][0], mnn=mnn[0][1], mnn_ms=mnn[0][0], mnn_all=mnn)
    n = len(rows)
    top_m = max(rows, key=lambda m: rows[m]["gain"])
    top = rows[top_m]
    big = [m for m in rows if rows[m]["gain"] >= MIGRATE_X]
    behind = [m for m in rows if rows[m]["gain"] > 1.05]   # another framework is clearly ahead
    ahead = [m for m in rows if rows[m]["gain"] < 0.95]    # MNN is clearly ahead
    level = n - len(behind) - len(ahead)

    # ---- the decision ----
    spot = _spot_gains(ctx, f)
    spot_txt = ""
    if spot and not big:
        parts = [f"{x(g)} {STATE_TEXT.get(s, s)} ({f.name(m)})" for s, (g, m) in sorted(spot.items())]
        spot_txt = (f" The spot checks under Method agree: the largest gain is {_join(parts)}." if all(g < MIGRATE_X for g, _ in spot.values())
                    else f" The spot checks under Method do not all agree: the largest gain is {_join(parts)}.")
    cost = "would redo the zero-copy and custom-op work already in MNN"
    if big:
        fam = FAMILY[max((rows[m]["alt"].split("_")[0] for m in big), key=[rows[m]["alt"].split("_")[0] for m in big].count)]
        cases = "; ".join(f"{f.name(m)}: {f.label[rows[m]['alt']]} {rows[m]['alt_ms']:.1f} ms against {rows[m]['mnn_ms']:.1f} ms "
                          f"for {f.label[rows[m]['mnn']]} ({x(rows[m]['gain'])})" for m in big)
        decision = (f"<p><b>Another framework is at least {MIGRATE_X}× faster than MNN on {len(big)} of {n} models.</b> {cases}. "
                    f"This report treats a like-for-like gain of {MIGRATE_X}× or more as enough to justify a prototype, here of {fam}. "
                    f"Weigh it against the feature comparison below: a migration {cost}.</p>")
    else:
        if top["gain"] > 1.05:
            lead = (f"The largest gain is {x(top['gain'])}: {f.label[top['alt']]} on {f.name(top_m)}, {top['alt_ms']:.1f} ms against "
                    f"{top['mnn_ms']:.1f} ms for {f.label[top['mnn']]}. MNN is ahead on {len(ahead)} of {n} models"
                    + (f" and level (within 5%) on {level}." if level else "."))
        else:
            lead = f"MNN's best option is ahead on {len(ahead)} of {n} models" + (f" and level (within 5%) on {level}." if level else ".")
        decision = (f"<p><b>Stay on MNN.</b> Timed the same way, no other framework is {MIGRATE_X}× faster than MNN's best option "
                    f"on any of the {n} models. {lead}{spot_txt} "
                    f"This report treats a like-for-like gain under {MIGRATE_X}× as too small to pay for a migration, which {cost}.</p>")

    # ---- which MNN backend, and how stable that choice is ----
    groups = {}
    for m in rows:
        groups.setdefault(rows[m]["mnn"], []).append(m)
    which = _join(f"{MNN_OPTION[c]} on {_join(f.name(m) for m in ms)} ({_join(format(rows[m]['mnn_ms'], '.1f') for m in ms)} ms)"
                  for c, ms in groups.items())
    shaky = []
    for m in rows:
        shifts = _spot_shifts(ctx, rows[m]["mnn"], m)
        if shifts:
            runs = _join(f"{ms:.1f} ms {STATE_TEXT.get(s, s)}" + (f" (GPU at {clk:.0f} MHz)" if clk else "") for s, ms, clk in shifts)
            api = rows[m]["mnn"].split("_")[1]   # cpu, vulkan or opencl: the fallback named is on another backend
            nxt = next((o for o in rows[m]["mnn_all"][1:] if o[1].split("_")[1] != api), None)
            shaky.append(f"{f.label[rows[m]['mnn']]} on {f.name(m)} took {runs}"
                         + (f"; MNN's next option on another backend is {MNN_OPTION[nxt[1]]} at {nxt[0]:.1f} ms" if nxt else ""))
    shaky_txt = (" Not all of these are equally stable. In the spot checks " + "; ".join(shaky) + "." if shaky else "")
    backend = f"<p><b>Which MNN backend.</b> MNN's fastest option is {which}.{shaky_txt}</p>"

    # ---- GPU against GPU on the small models ----
    small_models = [m for m in ("mobilenet_v2", "mobilenet_v3_large") if m in rows]
    m2, top_clock = "mobilenet_v2", ((ctx.get("device") or {}).get("gpu_counters") or {}).get("freq_max_mhz") or 999
    g = f.ratios("litert_gpu_legacy")      # against MNN's best GPU configuration
    small_txt, small_gpu_lead = "", False
    if len(small_models) == 2 and all(g.get(m, 0) >= MIGRATE_X for m in small_models):
        small_gpu_lead = True
        small = [g[m] for m in small_models]
        why = []
        cpu_mnn, cpu_lite = f.get("mnn_opencl_image", m2, "cpu_ms"), f.get("litert_gpu_legacy", m2, "cpu_ms")
        if cpu_mnn and cpu_lite and cpu_mnn > 2 * cpu_lite:
            why.append(f"MNN OpenCL spends {cpu_mnn:.1f} ms of CPU per MobileNetV2 inference against {cpu_lite:.1f} ms")
        vk_clk = f.get("mnn_vulkan_image", m2, "gpu_clock_mhz")
        if vk_clk and vk_clk < 0.6 * top_clock:
            why.append(f"the GPU governor leaves MNN Vulkan at {vk_clk:.0f} of {top_clock} MHz")
        why_txt = f" Most of that gap is not kernel time: {_join(why)}." if why else ""
        cpu_txt = ""
        c = [f.cpu_lat("mnn_cpu", m) for m in small_models]
        bg = [f.best_gpu(m) for m in small_models]
        # small-model GPU latency moves by about 15% between sessions, so claim "faster" only beyond that
        if all(c) and all(c[i] <= 1.15 * bg[i] for i in range(2)):
            rel = "faster than" if all(c[i] < bg[i] for i in range(2)) else "on a par with or faster than"
            cpu_txt = (f" MNN's CPU backend avoids both: at {c[0]:.1f} and {c[1]:.1f} ms with four threads it is {rel} "
                       f"the fastest GPU configuration on both MobileNets ({bg[0]:.1f} and {bg[1]:.1f} ms), at a cost of about "
                       f"{f.cpu_lat('mnn_cpu', m2, 'cpu_ms'):.0f} ms of CPU time per inference.")
        # small models are the ones whose latency follows the phone's power state: say which state this was
        shown = {d.strip() for d in str((ctx["summary"].get("fairness") or {}).get("display", "")).split(",")} - {"", "None"}
        screen = ("with the screen off" if shown and shown <= {"Dozing", "Asleep"} else "with the screen on" if shown == {"Awake"}
                  else "in mixed display states" if shown else "on an idle phone")
        small_txt = (f"<p>GPU against GPU, LiteRT's delegate is {x(min(small))} to {x(max(small))} faster than MNN on the MobileNets.{why_txt}{cpu_txt} "
                     f"Small-model figures depend on the phone's power state and were measured {screen}; see the limits under Method.</p>")

    # ---- where another framework is ahead, and what to prototype ----
    proto = ""
    lite_behind = [m for m in behind if rows[m]["alt"].startswith("litert")]
    nxt_dev = [abs(f.lat("litert_next_gpu", m) / f.lat("litert_gpu_legacy", m) - 1) for m in rows
               if f.lat("litert_next_gpu", m) and f.lat("litert_gpu_legacy", m)]
    if behind:
        cases = _join(f"{f.name(m)} ({f.label[rows[m]['alt']]}, {x(rows[m]['gain'])})" for m in behind)
        proto = f"Another framework is ahead of MNN's best option on {len(behind)} of {n} models: {cases}."
    if nxt_dev and (lite_behind or small_gpu_lead):
        reasons = ([f"{'that gain' if len(lite_behind) == 1 and len(behind) == 1 else 'such a gain'} on {_join(f.name(m) for m in lite_behind)}"]
                   if lite_behind else []) + (["running small models on the GPU with little CPU"] if small_gpu_lead else [])
        close = (f"its latency is within {max(nxt_dev) * 100:.0f}% of the GPU delegate's on every model (its tool does not time output readback), "
                 if max(nxt_dev) <= 0.25 else "")
        proto += (f" If {', or '.join(reasons)}{',' if len(reasons) > 1 else ''} is worth a migration, the framework to prototype is LiteRT CompiledModel: "
                  f"{close}it is actively developed, and it has a documented route for custom GPU ops and an external-buffer API.")
    proto = f"<p>{proto.strip()}</p>" if proto else ""

    # ---- MNN paths to avoid, and the other frameworks ----
    avoid = []
    buf_bad = [f.name(m) for m in f.models if not f.valid("mnn_opencl_buffer", m)]
    if buf_bad:
        avoid.append(f"OpenCL buffer memory (wrong output on {_join(buf_bad)})")
    vk = {m: f.lat("mnn_vulkan_image", m) / f.lat("mnn_opencl_image", m) for m in f.models
          if f.lat("mnn_vulkan_image", m) and f.lat("mnn_opencl_image", m)}
    vk_slow = [m for m, v in vk.items() if v > 1.2]
    if vk_slow:
        r = [vk[m] for m in vk_slow]
        avoid.append(f"the Vulkan backend on {_join(f.name(m) for m in vk_slow)} "
                     f"({x(min(r)) + ' to ' + x(max(r)) if len(r) > 1 else x(r[0])} slower than OpenCL)")
    avoid_txt = (f"{['One', 'Two', 'Three'][len(avoid) - 1]} MNN path{'s' if len(avoid) > 1 else ''} should be avoided on this GPU: "
                 f"{_join(avoid)}. " if avoid else "")
    nc, et = f.ratios("ncnn_vulkan"), f.ratios("et_vulkan_fp16")
    vk_fam, vk_wins, _ = _vulkan_leader(f)
    others = []
    if nc:
        faster, slower = [f.name(m) for m, v in nc.items() if v > 1.05], [f.name(m) for m, v in nc.items() if v < 0.95]
        cmp_txt = " and ".join(t for t in ([f"faster than MNN's GPU paths on {_join(faster)}"] if faster else [])
                               + ([f"slower on {_join(slower)}"] if slower else []))
        others.append((f"ncnn is the fastest Vulkan framework on {len(vk_wins)} of {n} models and the easiest to extend"
                       if vk_fam == "ncnn" else "ncnn is the easiest framework to extend") + (f"; it is {cmp_txt}." if cmp_txt else "."))
    if et:
        others.append(f"ExecuTorch Vulkan is slower than MNN's GPU paths on {sum(1 for v in et.values() if v < 1)} of {len(et)} models and has no zero-copy path.")
    others.append("TNN and Arm Compute Library were not benchmarked: neither has a usable route from a PyTorch model.")
    return f"""
{decision}
{backend}
{small_txt}
{proto}
<p>{avoid_txt}{" ".join(others)}</p>
"""


def findings(ctx):
    f = Facts(ctx)
    cfgs = ctx["summary"]["configs"]
    m2, sr = "mobilenet_v2", "srx2_360p"
    ref_gpu = "Xclipse 950" in gpu_name(ctx)  # statements checked by hand in the reference session only

    def cell(c, m):
        return f"<td class='n'>{f.lat(c, m):.1f} <small>{x(f.ratio(c, m))}</small></td>" if f.ratio(c, m) else "<td class='n'>–</td>"

    rows, best_cfg = [], {}
    for m in f.models:
        base, bc = f.best_mnn(m)
        if base is None:
            continue
        best_cfg.setdefault(bc, []).append(f.name(m))
        cpu = f.cpu_lat("mnn_cpu", m)
        rows.append(f"<tr><td>{f.name(m)}</td><td>{f.label[bc].replace('MNN ', '', 1)}</td><td class='n'><b>{base:.1f}</b></td>"
                    + (f"<td class='n'>{cpu:.1f}</td>" if cpu else "<td class='n'>–</td>")
                    + "".join(cell(c, m) for c in ("litert_gpu_legacy", "litert_next_gpu", "ncnn_vulkan", "et_vulkan_fp16")) + "</tr>")

    def fastest_gpu(m):  # fastest valid GPU configuration among those timed alike (so not CompiledModel)
        c = [(f.lat(c, m), c) for c in cfgs if c != "litert_next_gpu" and f.lat(c, m) is not None and f.valid(c, m)]
        return min(c)[1] if c else None

    # speed: every count below is taken from the latency table
    lead = [m for m in f.models if fastest_gpu(m) == "litert_gpu_legacy"]
    speed = (f"Timed like the other tools, LiteRT's GPU delegate is the fastest GPU configuration on {len(lead)} of {len(f.models)} models."
             if lead else "No LiteRT configuration that is timed like the other tools is the fastest GPU configuration on any model.")
    trio = [f.lat(c, sr) for c in ("mnn_opencl_image", "litert_gpu_legacy", "litert_next_gpu")]
    if all(trio) and sr not in lead:
        speed += (f" On the super-resolution network MNN OpenCL and the two LiteRT paths are within {(max(trio) / min(trio) - 1) * 100:.0f}% of each other.")
    vk_fam, vk_wins, vk_rest = _vulkan_leader(f)
    if vk_fam:
        fam_name = {"mnn": "MNN", "ncnn": "ncnn", "et": "ExecuTorch", "litert": "LiteRT"}[vk_fam]
        speed += (f" Among the Vulkan backends {fam_name} is the fastest on {len(vk_wins)} of {len(vk_wins) + len(vk_rest)} models"
                  + (f" (not on {_join(f.name(m) for m in vk_rest)})." if vk_rest else "."))
    if best_cfg:
        speed += " MNN's best GPU configuration is " + _join(f"{f.label[c].replace('MNN ', '', 1)} on {_join(ms)}" for c, ms in best_cfg.items()) + "."
    if ref_gpu:
        speed += " MNN's automatic memory mode produced the same output as image memory, so it appears to be the default on this GPU."
    low = [(c, f.get(c, m2, "gpu_clock_mhz")) for c in cfgs if (f.get(c, m2, "gpu_clock_mhz") or 999) < 600]
    full = [f.label[c] for c in cfgs if (f.get(c, m2, "gpu_clock_mhz") or 0) > 950]
    dev = ctx.get("device") or {}
    vk, cl, counters = dev.get("vulkan") or {}, dev.get("opencl") or {}, dev.get("gpu_counters") or {}
    top = counters.get("freq_max_mhz") or 999
    boost = (" The OpenCL driver boosts the clock (the kernel exposes a <code>gpu_cl_boost_disable</code> switch, off by default); "
             "Vulkan workloads reach it only when they keep the GPU busy." if counters.get("cl_boost_disable") == "0" else "")
    if not counters.get("available", True):
        clock = "<li><b>GPU clock.</b> This phone does not expose GPU clock or load counters, so the clock columns are empty.</li>"
    elif low:
        clock = (f"<li><b>The GPU clock depends on the framework.</b> On MobileNetV2 the governor left "
                 f"{_join(f'{f.label[c]} at {v:.0f} MHz' for c, v in low)}, while {_join(full)} ran at the {top} MHz top step.{boost} "
                 "Small models on the slower-clocked paths therefore run on an under-clocked GPU.</li>")
    else:
        clock = f"<li><b>GPU clock.</b> Every configuration reached a GPU clock above 600 MHz on MobileNetV2.{boost}</li>"
    if vk.get("cooperative_matrix"):
        coop = ("<li><b>Cooperative matrix is available.</b> The driver exposes <code>VK_KHR_cooperative_matrix</code>; ncnn uses it for "
                "convolution and GEMM, while MNN's cooperative-matrix kernels are restricted to Adreno.</li>")
    else:
        coop = (f"<li><b>Cooperative matrix is not available.</b> The {gpu_name(ctx)} driver does not expose <code>VK_KHR_cooperative_matrix</code>, "
                "so ncnn's and MNN's cooperative-matrix kernels cannot run here; MNN's are also restricted to Adreno.</li>")
    vk_ahb = "Vulkan can import AHardwareBuffer directly." if vk.get("ahardwarebuffer", True) else "Vulkan does not expose AHardwareBuffer import."
    if cl.get("import_ahardwarebuffer"):
        cl_txt = "OpenCL also exposes an AHardwareBuffer import extension."
    elif cl.get("import_dma_buf", True):
        cl_txt = "OpenCL exposes dma-buf and host-pointer import but no AHardwareBuffer extension, so an OpenCL framework needs the dma-buf route."
    else:
        cl_txt = "OpenCL exposes no external-memory import extension."
    zero = (f"<li><b>Zero-copy on this driver.</b> {vk_ahb} {cl_txt} ncnn ships an AHardwareBuffer input path over the Vulkan extension; "
            "it was not exercised in this study.</li>")
    a, b = "mnn_opencl_image", "litert_next_gpu"
    items = []
    if all(f.get(c, m2, k) is not None for c in (a, b) for k in ("latency_ms", "cpu_ms", "gpu_ms_at_999")) and f.get(a, m2, "gpu_busy_pct") is not None:
        head = ("MNN's gap on small models is CPU overhead." if f.get(a, m2, "cpu_ms") > 2 * f.get(b, m2, "cpu_ms") and f.lat(a, m2) > 1.5 * f.lat(b, m2)
                else "Where the time goes on a small model.")
        items.append(f"<li><b>{head}</b> On MobileNetV2, MNN OpenCL takes {f.lat(a, m2):.1f} ms per inference with the GPU busy only "
                     f"{f.get(a, m2, 'gpu_busy_pct'):.0f}% of the time and {f.get(a, m2, 'cpu_ms'):.1f} ms of CPU. LiteRT CompiledModel takes "
                     f"{f.lat(b, m2):.1f} ms with {f.get(b, m2, 'cpu_ms'):.1f} ms of CPU. Scaled to the same clock, the GPU work is "
                     f"{f.get(a, m2, 'gpu_ms_at_999'):.1f} ms against {f.get(b, m2, 'gpu_ms_at_999'):.1f} ms.</li>")
    sr_gpu = sorted((f.get(c, sr, "gpu_ms_at_999"), c) for c in cfgs if f.get(c, sr, "gpu_ms_at_999") and f.valid(c, sr))
    if len(sr_gpu) >= 3:
        head = ("MNN's OpenCL kernels are competitive at full resolution." if sr_gpu[0][1].startswith("mnn_opencl")
                else "GPU kernel cost at full resolution.")
        items.append(f"<li><b>{head}</b> On the super-resolution network the lowest GPU time at the top clock belongs to {f.label[sr_gpu[0][1]]} "
                     f"({sr_gpu[0][0]:.1f} ms), ahead of {f.label[sr_gpu[1][1]]} ({sr_gpu[1][0]:.1f} ms) and {f.label[sr_gpu[2][1]]} ({sr_gpu[2][0]:.1f} ms).</li>")
    vkc = [f.get(c, sr, "cpu_ms") for c in ("mnn_vulkan_image", "mnn_vulkan_buffer", a)]
    if all(v is not None for v in vkc):
        head = ("MNN's Vulkan backends are CPU-bound on large outputs." if min(vkc[0], vkc[1]) > 3 * vkc[2]
                else "CPU cost of MNN's backends on large outputs.")
        items.append(f"<li><b>{head}</b> Per super-resolution inference they use {vkc[0]:.0f} ms (image) and {vkc[1]:.0f} ms (buffer) of CPU, "
                     f"against {vkc[2]:.1f} ms for MNN OpenCL.</li>")
    bad = [k for k, v in f.val.items() if not output_ok(v)]
    if not f.val:
        items.append("<li><b>Output validation.</b> No validation data in this run.</li>")
    elif bad:
        what = "; ".join(f"{f.label.get(k.split('|')[0], k.split('|')[0])} on {f.name(k.split('|')[1])} "
                         f"{'returns wrong values' if 'cosine' in f.val[k] else 'wrote no output to check'}" for k in bad)
        items.append(f"<li><b>{'One correctness failure' if len(bad) == 1 else f'{len(bad)} correctness failures'}.</b> {what} "
                     "on this driver (details under Output validation). Every other configuration matches PyTorch.</li>")
    else:
        items.append("<li><b>No correctness failure.</b> Every configuration matches the PyTorch output.</li>")
    return f"""
<p class="sub">Latency in ms, with the speed relative to MNN's best GPU configuration in small type (above 1× is faster than MNN's GPU path).</p>
<div class="scroll"><table class="data">
<tr><th>Model</th><th>Best MNN GPU configuration</th><th class="n">MNN GPU</th><th class="n">MNN CPU<br><small>4 threads</small></th><th class="n">LiteRT GPU delegate</th>
<th class="n">LiteRT CompiledModel*</th><th class="n">ncnn Vulkan</th><th class="n">ExecuTorch Vulkan FP16</th></tr>
{"".join(rows)}
</table></div>
<p class="note">* CompiledModel's tool does not time output readback; the others do. This matters most on the super-resolution network, whose output is a 720p image.</p>
<ol>
<li><b>Speed.</b> {speed}</li>
{clock}
{"".join(items)}
{coop}
<li><b>Profiling.</b> MNN, ncnn, ExecuTorch and LiteRT each ship a per-kernel GPU profiler. None reports CPU time per inference; this report takes it from the operating system.</li>
{zero}
<li><b>LiteRT has two GPU paths.</b> The GPU delegate is in maintenance mode and is the hardest of all to extend. CompiledModel is the active one; its GPU core lives in a separate open-source repository and was used here as the prebuilt library shipped in the LiteRT tree.</li>
</ol>
"""


def clock_notes(ctx):
    return """
<p>The Xclipse governor picks the GPU clock from recent load, and the choice differs by API and by framework. That makes latency a mix of three things: how efficient the kernels are, how much CPU work sits between GPU submissions, and which clock the governor grants. The tables below separate them. GPU time at the top clock step estimates what the kernels would cost there, and CPU time shows the host-side overhead.</p>
"""


def profile_notes(ctx):
    return """
<p>Sum of per-kernel GPU times for one inference as reported by each framework's own profiler, and the share spent in convolution kernels. These come from profiling builds whose GPU clock is not controlled, so compare the split, not the totals, against the latency tables. LiteRT CompiledModel has no profiler in its CMake-built tool, so it is absent.</p>
"""


def cpu_notes(ctx):
    f = Facts(ctx)
    cfgs = (ctx.get("cpu") or {}).get("configs", [])
    label = ctx["LABEL"]

    def leads(m):  # MNN is the fastest, or within 2% of the fastest
        lat = [f.cpu_lat(c, m) for c in cfgs if f.cpu_lat(c, m) is not None]
        return bool(lat) and f.cpu_lat("mnn_cpu", m) is not None and f.cpu_lat("mnn_cpu", m) <= 1.02 * min(lat)

    measured = [m for m in f.models if any(f.cpu_lat(c, m) is not None for c in cfgs)]
    wins = [m for m in measured if leads(m)]
    notes = []
    # threads: compare the cores actually used with the four requested
    cores = {c: [v for v in (f.cpu_lat(c, m, "cpu_cores") for m in f.models) if v is not None] for c in cfgs}
    starved = [c for c in cfgs if cores[c] and min(cores[c]) < 3.0]
    if starved:
        notes.append(f"{_join(label[c] for c in starved)} did not use the four threads they were given: between "
                     f"{min(min(cores[c]) for c in starved):.1f} and {max(max(cores[c]) for c in starved):.1f} cores were busy "
                     "(second table). How many of their threads run depends on the phone's power state and on the pinning, "
                     "so these figures understate those backends.")
    # precision: half-precision arithmetic shows as an error of 0.1% or more against the FP32 reference
    err = {c: [v["rel_rms_err"] for m in f.models for v in [f.val.get(f"{c}|{m}")] if v and "rel_rms_err" in v] for c in cfgs}
    half = [label[c] for c in cfgs if err[c] and max(err[c]) > 1e-3]
    full = [label[c] for c in cfgs if err[c] and max(err[c]) <= 1e-3]
    if half and full:
        notes.append(f"Precision differs: judged by their error against the FP32 reference, {_join(half)} "
                     f"compute in half precision on this CPU and {_join(full)} in FP32.")
    out = ["<p>CPU backends matter because every GPU framework falls back to CPU for unsupported ops, and because small models can be faster on CPU."]
    if measured:
        out.append(f" MNN's CPU backend was the fastest, or within 2% of the fastest, on {len(wins)} of {len(measured)} models"
                   + {0: ".", 1: ", with one reservation.", 2: ", with two reservations."}[len(notes)])
    out.extend(" " + t for t in notes)
    if cores and not starved:
        out.append(" Every backend kept at least three of its four threads busy (second table).")
    out.append("</p>")
    return "".join(out)


# ---- feature matrices (from the source audits in research/*.md) ------------------------
YES, PART, NO = "yes", "part", "no"


def cell(state, text):
    icon = {"yes": "●", "part": "◐", "no": "○"}[state]
    return f'<td><span class="st st-{state}" title="{state}">{icon}</span> {text}</td>'


FRAMEWORKS = ["MNN 3.6.2", "ncnn 20261020", "ExecuTorch 1.6.0 (Vulkan)", "LiteRT 2.4.1 GPU delegate", "LiteRT 2.4.1 CompiledModel"]

PIPELINE = [
    ("PyTorch → model", [
        (PART, "ONNX export, then <code>mnnconvert</code> (pip). TorchScript input needs a converter built with libtorch."),
        (YES, "<code>pnnx</code> (pip) reads TorchScript directly; no ONNX step."),
        (YES, "<code>torch.export</code> → <code>VulkanPartitioner</code> → <code>.pte</code>; pure Python, pinned to torch 2.15."),
        (YES, "<code>litert-torch</code> (pip) → <code>.tflite</code>; no ONNX. NHWC wrapper for I/O."),
        (YES, "Same <code>.tflite</code> file as the GPU delegate."),
    ]),
    ("Result on the five test models", [
        (YES, "All converted first time."),
        (YES, "All converted first time."),
        (YES, "All converted; every node delegated to Vulkan."),
        (YES, "All converted; every node delegated to the GPU."),
        (YES, "All delegated (same model files)."),
    ]),
    ("GPU API used on this phone", [
        (YES, "Vulkan (image or buffer build) and OpenCL."),
        (YES, "Vulkan only."),
        (YES, "Vulkan only."),
        (YES, "OpenCL (OpenGL ES fallback)."),
        (YES, "OpenCL, through the ML Drift accelerator."),
    ]),
    ("Xclipse-specific handling", [
        (NO, "None. Vulkan classifies by name (Mali / Adreno / other); Xclipse gets generic defaults."),
        (NO, "None. Generic defaults; cooperative matrix switched off because the driver lacks it."),
        (NO, "None. Device is <code>UNKNOWN</code>; conv heuristics were tuned on Mali and Adreno."),
        (PART, "Name <code>xclipse</code> maps to the AMD vendor branch: tuned as AMD, not as Xclipse."),
        (PART, "Same AMD mapping; Xclipse 950 is listed as supported in its compatibility table."),
    ]),
]

OPTIMIZATIONS = [
    ("FP16", [
        (PART, "Vulkan image: FP16 storage, FP32 arithmetic (FP16 arithmetic is gated to Adreno / Mali). Vulkan buffer and OpenCL: FP16 storage and arithmetic."),
        (YES, "FP16 packed, storage and arithmetic, on by default."),
        (PART, "Opt-in (<code>force_fp16</code>): FP16 storage, FP32 arithmetic in texture shaders."),
        (YES, "FP16 by default in the benchmark tool."),
        (YES, "FP16 by default."),
    ]),
    ("Cooperative matrix", [
        (NO, "Code exists (buffer build, 1×1 conv) but needs the extension <em>and</em> an Adreno GPU."),
        (NO, "Used by conv, deconv and GEMM when the driver has it; falls back here."),
        (NO, "Only for LLM linear layers; not used for CNN ops."),
        (NO, "Not used."),
        (NO, "Not used."),
    ]),
    ("Winograd 3×3", [
        (PART, "Implemented in Vulkan image and OpenCL, not in Vulkan buffer. On this phone the profiler shows it active in OpenCL buffer mode; OpenCL image mode used its generic kernel."),
        (YES, "F(4,3) and F(2,3) for stride-1 3×3."),
        (NO, "Not implemented."),
        (YES, "Yes, with a lower threshold on the AMD branch; Winograd kernels appear in its profile on this phone."),
        (PART, "Present in ML Drift; per source the AMD branch uses the generic conv kernels (not confirmed on the phone)."),
    ]),
    ("Specialised 1×1 / depthwise kernels", [
        (PART, "Vulkan image: three 1×1 kernels. Vulkan buffer: one generic conv kernel. OpenCL: several."),
        (YES, "1×1, implicit-GEMM, depthwise and group shaders."),
        (YES, "Depthwise 3×3 / 5×5, tiled 1×1, im2col+GEMM for ≥128 output channels."),
        (PART, "AMD branch selects <code>ConvGeneric</code> only."),
        (PART, "AMD shares the generic branch with Nvidia and PowerVR."),
    ]),
    ("Conv + activation fusion", [
        (YES, "BatchNorm, ReLU and ReLU6 folded by the converter."),
        (PART, "In-shader fusion; pnnx fuses ReLU / Clip / Sigmoid / Mish only."),
        (PART, "BatchNorm folding; conv + ReLU / ReLU6 only."),
        (YES, "Yes."),
        (YES, "Yes."),
    ]),
    ("Work-group size tuning", [
        (PART, "Vulkan image: timestamp-driven. OpenCL: five tuning modes. Vulkan buffer: fixed size."),
        (NO, "None."),
        (NO, "None."),
        (YES, "Exhaustive or fast."),
        (YES, "Fast tuning by default."),
    ]),
    ("Shader / program cache", [
        (PART, "OpenCL caches program binaries. Vulkan caches tuned sizes only, no pipeline cache."),
        (PART, "Pipeline and SPIR-V cache are opt-in; shaders are compiled from GLSL on the device."),
        (PART, "Pipeline cache is not persisted by default."),
        (YES, "Program and model serialisation."),
        (YES, "Program and weight caches."),
    ]),
    ("int8 on the GPU", [
        (NO, "No integer dot-product use."),
        (YES, "int8 conv with packed integer dot product."),
        (YES, "int8 conv with integer dot product."),
        (NO, "Quantised models run as float."),
        (NO, "Not verified in source."),
    ]),
]

EXTEND = [
    ("Add a custom GPU op", [
        (PART, "Patch and rebuild: schema, converter, shape, CPU kernel, then a kernel per backend variant (up to four). Plugins are CPU-only. <b>Medium to high.</b>"),
        (YES, "Can stay out of tree: <code>register_custom_layer</code> + GLSL compiled at run time. No written guide. <b>Medium.</b>"),
        (PART, "Registry entry, GLSL + YAML shader, C++ node, rebuild. No documented out-of-tree path. <b>Medium to high.</b>"),
        (NO, "No hook: patch parser, selector and kernel, rebuild the delegate. <b>High.</b>"),
        (PART, "Documented procedure, but two pipelines and a from-source accelerator build. <b>Medium.</b>"),
    ]),
    ("Zero-copy input", [
        (PART, "OpenCL: AHardwareBuffer import exists but is gated to Mali / Adreno (refused on Xclipse). Vulkan: none; can share the app's <code>VkDevice</code>."),
        (YES, "AHardwareBuffer input (no CPU copy, one GPU conversion pass); <code>VkMat</code> in and out."),
        (NO, "Not available: I/O always goes through CPU tensors and staging buffers."),
        (PART, "CPU memory only in the standard delegate; AHardwareBuffer → GL buffer in the async variant; <code>cl_mem</code> via an internal API."),
        (PART, "<code>TensorBuffer</code> wraps AHardwareBuffer, GL and OpenCL memory, but its OpenCL path needs an extension this driver does not expose."),
    ]),
    ("Zero-copy output", [
        (NO, "None upstream."),
        (PART, "<code>VkMat</code> output stays on the GPU; no AHardwareBuffer output."),
        (NO, "Not available."),
        (PART, "As for input."),
        (PART, "As for input."),
    ]),
    ("Unsupported op", [
        (YES, "Per-op CPU fallback with automatic copies."),
        (YES, "Per-layer CPU fallback; each costs a download, a sync and an upload."),
        (PART, "Partitioned to XNNPACK at export; a full readback and re-upload at each boundary."),
        (PART, "Graph partitioning; one delegated partition by default."),
        (PART, "Graph partitioning."),
    ]),
]

PROFILING = [
    ("Per-kernel GPU time", [
        (YES, "<code>-DMNN_GPU_TIME_PROFILE=ON</code>: Vulkan timestamp queries and OpenCL event profiling. Compile-time."),
        (YES, "<code>-DNCNN_BENCHMARK=ON</code>: Vulkan timestamp queries per layer. Compile-time; no total printed."),
        (YES, "<code>EXECUTORCH_ENABLE_EVENT_TRACER</code>: per-shader GPU timestamps in ETDump. Compile-time."),
        (YES, "<code>--enable_op_profiling</code> on <code>benchmark_model</code>: OpenCL event profiling. Run-time flag."),
        (PART, "<code>--use_profiler</code> exists only in a Bazel-built tool; not in the CMake-built <code>run_model</code>. Not collected here."),
    ]),
    ("CPU time per inference", [
        (NO, "Not available (wall-clock only)."),
        (NO, "Not available."),
        (NO, "Not available (wall-clock phase spans only)."),
        (NO, "Not available."),
        (NO, "Not available."),
    ]),
    ("Benchmark tool", [
        (YES, "<code>benchmark.out</code>: times upload + run + sync + readback."),
        (PART, "<code>benchncnn</code>: same region, but runs with zero weights, cannot load a <code>.bin</code> and re-pins its threads to all cores."),
        (PART, "<code>executor_runner</code>: times <code>execute()</code>; no warm-up flag."),
        (YES, "<code>benchmark_model</code>: times upload + run + download + finish."),
        (PART, "<code>run_model</code>: times run + GPU completion, <em>without</em> output readback; no warm-up flag."),
    ]),
    ("GPU-vs-reference check", [
        (YES, "<code>backendTest.out</code> (GPU vs CPU per op), output dumps."),
        (NO, "No whole-model tool."),
        (YES, "Bundled-program verification, output files."),
        (PART, "Output dump only."),
        (YES, "<code>gpu_numerics_check</code> (Bazel-built), output files."),
    ]),
]


def matrix(rows):
    head = "<tr><th></th>" + "".join(f"<th>{f}</th>" for f in FRAMEWORKS) + "</tr>"
    body = "".join(f"<tr><th scope='row'>{name}</th>{''.join(cell(s, t) for s, t in cells)}</tr>" for name, cells in rows)
    return f'<div class="scroll"><table class="feat">{head}{body}</table></div>'


CSS = """
:root{
  /* layout: one reading column (max 1080px), summary first, charts as ranked bars, tables scroll in place */
  --bg:#f5f6f8; --surface:#ffffff; --ink:#18212b; --muted:#5a6674; --line:#dde2e8; --accent:#1757ac;
  --mnn:#257de0; --ncnn:#f47230; --et:#00b894; --litert:#6a4ce2; --track:#edf0f3;
  --good:#0a7d1c; --bad:#b3261e; --warn:#8a5a00;
  --display:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){ color-scheme:dark;
    --bg:#11151a; --surface:#181d24; --ink:#e7ebf0; --muted:#9aa6b3; --line:#2b333d; --accent:#84b9f3;
    --mnn:#338ced; --ncnn:#e76624; --et:#00a888; --litert:#9887ef; --track:#232a33;
    --good:#4cc45e; --bad:#f08a84; --warn:#e0b050; }
}
:root[data-theme="dark"]{ color-scheme:dark;
  --bg:#11151a; --surface:#181d24; --ink:#e7ebf0; --muted:#9aa6b3; --line:#2b333d; --accent:#84b9f3;
  --mnn:#338ced; --ncnn:#e76624; --et:#00a888; --litert:#9887ef; --track:#232a33;
  --good:#4cc45e; --bad:#f08a84; --warn:#e0b050; }
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 var(--body)}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 80px}
h1{font:600 2.3rem/1.1 var(--display);margin:0 0 6px;text-wrap:balance;letter-spacing:-.01em}
h2{font:600 1.5rem/1.2 var(--display);margin:56px 0 12px;text-wrap:balance}
h3{font:600 1.12rem/1.25 var(--display);margin:22px 0 0}
.model h3{margin:0}
p,li{max-width:70ch}
p{margin:10px 0}
small,.sub,.note{color:var(--muted);font-size:.86rem}
.sub{margin:14px 0 0}
.model .sub{margin:2px 0 0}
code{font:.86em var(--mono);background:var(--track);padding:1px 4px;border-radius:3px}
a{color:var(--accent)}
.byline{color:var(--muted);font-size:.92rem;margin:0 0 20px}
.verdict{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:6px;padding:18px 22px;margin:18px 0}
.verdict p:first-child{margin-top:0;font-size:1.08rem}
.verdict p:last-child{margin-bottom:0}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 16px;margin:18px 0 0;font-size:.9rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:14px 0}
.fact{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.fact>b:first-child{display:block;font:600 .78rem var(--body);color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:3px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:10px 0 4px;font-size:.9rem}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:7px;vertical-align:baseline}
.sw-mnn,.bar-mnn{background:var(--mnn)} .sw-ncnn,.bar-ncnn{background:var(--ncnn)}
.sw-et,.bar-et{background:var(--et)} .sw-litert,.bar-litert{background:var(--litert)}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr));gap:14px;margin:14px 0}
.model{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:16px 18px;min-width:0}
.model header{margin-bottom:10px}
.bars{display:grid;gap:5px}
.bar-row{display:grid;grid-template-columns:minmax(150px,38%) 1fr 62px;align-items:center;gap:10px;font-size:.86rem;padding:1px 0;border-radius:3px;outline-offset:2px}
.bar-row:hover,.bar-row:focus{background:var(--track)}
.bar-name{overflow-wrap:anywhere}
.bar-track{display:block;height:14px}
.bar{display:block;height:14px;min-width:2px;border-radius:0 4px 4px 0}
.bar-val{font:500 .84rem var(--mono);font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
details{margin-top:12px}
summary{cursor:pointer;color:var(--accent);font-size:.9rem}
.scroll{overflow-x:auto;margin:10px 0;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
tr:last-child>td,tr:last-child>th{border-bottom:0}
thead th,table tr:first-child th{font-weight:600;background:var(--track);white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.n{font-family:var(--mono);font-size:.82rem}
td.best{font-weight:700;box-shadow:inset 0 -2px 0 var(--accent)}
table.data td:first-child{white-space:nowrap}
table.feat th[scope=row]{background:transparent;white-space:normal;min-width:120px;font-weight:600}
table.feat td{min-width:190px}
.st{font-size:.8rem;margin-right:2px}
.st-yes{color:var(--good)} .st-part{color:var(--warn)} .st-no{color:var(--bad)}
.meter{display:block;height:3px;background:var(--track);border-radius:2px;margin-top:3px}
.meter span{display:block;height:3px;background:var(--muted);border-radius:2px}
.chip{display:inline-block;padding:0 6px;border-radius:9px;border:1px solid currentColor;font-size:.78rem;white-space:nowrap}
.chip.ok{color:var(--good)} .chip.bad{color:var(--bad)}
#tip{position:fixed;z-index:9;max-width:320px;background:var(--ink);color:var(--bg);font-size:.8rem;line-height:1.4;padding:7px 9px;border-radius:5px;pointer-events:none;opacity:0;transition:opacity .08s}
@media (prefers-reduced-motion: reduce){#tip{transition:none}}
@media (max-width:520px){h1{font-size:1.8rem}.bar-row{grid-template-columns:1fr 56px}.bar-name{grid-column:1 / -1}}
"""

JS = """
(function(){
  var tip=document.getElementById('tip');
  function show(el,x,y){tip.textContent=el.getAttribute('data-tip');tip.style.opacity=1;
    var w=tip.offsetWidth,h=tip.offsetHeight;
    tip.style.left=Math.max(8,Math.min(x+12,window.innerWidth-w-8))+'px';
    tip.style.top=Math.max(8,(y+18+h>window.innerHeight?y-h-10:y+18))+'px';}
  function hide(){tip.style.opacity=0;}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('mousemove',function(e){show(el,e.clientX,e.clientY);});
    el.addEventListener('mouseleave',hide);
    el.addEventListener('focus',function(){var r=el.getBoundingClientRect();show(el,r.left,r.bottom-14);});
    el.addEventListener('blur',hide);
  });
})();
"""


def render(ctx):
    import sections
    return sections.page(ctx)
