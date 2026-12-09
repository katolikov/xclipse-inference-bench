#!/usr/bin/env python3
"""Collect the facts about the attached phone that the benchmark and the report need.

Writes a JSON file with: model, SoC, Android version, GPU name and driver, the Vulkan and OpenCL
features that matter for inference, which GPU counters the kernel exposes, the CPU topology and
the affinity mask the benchmark processes are started with. Nothing on the phone is changed. The adb serial is
taken from ANDROID_SERIAL and is not written to the file.

Usage: device_info.py <out.json>
"""
import datetime
import json
import re
import subprocess
import sys

GPU_SYSFS = "/sys/kernel/gpu"


def sh(cmd, binary=False):
    p = subprocess.run(["adb", "shell", cmd], capture_output=True, timeout=120)
    return p.stdout if binary else p.stdout.decode(errors="replace").strip()


def prop(name):
    return sh(f"getprop {name}")


def vulkan():
    try:
        d = json.loads(sh("cmd gpu vkjson"))
        dev = d["devices"][0]
    except Exception:
        return {}
    p = dev["properties"]
    v = int(p["apiVersion"])
    ext = sorted(e["extensionName"] for e in dev.get("extensions", []))
    has = lambda n: n in ext
    return dict(
        device_name=p["deviceName"], api=f"{v >> 22}.{(v >> 12) & 0x3ff}.{v & 0xfff}",
        vendor_id=hex(int(p["vendorID"])), driver_version=int(p["driverVersion"]), n_extensions=len(ext),
        cooperative_matrix=has("VK_KHR_cooperative_matrix") or has("VK_NV_cooperative_matrix"),
        fp16=has("VK_KHR_shader_float16_int8"), storage_16bit=has("VK_KHR_16bit_storage"),
        integer_dot_product=has("VK_KHR_shader_integer_dot_product"),
        ahardwarebuffer=has("VK_ANDROID_external_memory_android_hardware_buffer"),
        dma_buf=has("VK_EXT_external_memory_dma_buf"), host_pointer=has("VK_EXT_external_memory_host"),
        max_push_constants=int(p["limits"]["maxPushConstantsSize"]), timestamp_period_ns=float(p["limits"]["timestampPeriod"]))


def opencl():
    """OpenCL presence and the extension names found in the vendor driver binary (not a runtime query)."""
    libs = sh("ls /vendor/lib64/ 2>/dev/null | grep -E 'OpenCL|libCL[.]so|libGLES_mali|libadreno_cl|PVROCL'").split()
    if not libs:
        return dict(present=False)
    names, vers = set(), set()
    for lib in libs:
        size = sh(f"stat -c %s /vendor/lib64/{lib} 2>/dev/null")
        if not size.isdigit() or int(size) < 500_000:  # skip the small ICD loader
            continue
        blob = subprocess.run(["adb", "exec-out", f"cat /vendor/lib64/{lib}"], capture_output=True, timeout=300).stdout
        names |= {m.decode() for m in re.findall(rb"cl_(?:arm|khr|ext|amd|img|qcom|samsung)_[a-z0-9_]{3,60}", blob)}
        vers |= {m.decode() for m in re.findall(rb"OpenCL [123]\.[0-2](?![0-9.])", blob)}
    has = lambda n: n in names
    return dict(present=True, libs=libs, version=(sorted(vers)[-1] if vers else None),
                fp16=has("cl_khr_fp16"), import_memory=has("cl_arm_import_memory"),
                import_dma_buf=has("cl_arm_import_memory_dma_buf"), import_host=has("cl_arm_import_memory_host"),
                import_ahardwarebuffer=has("cl_arm_import_memory_android_hardware_buffer") or has("cl_qcom_android_ahardwarebuffer_host_ptr"),
                gl_sharing=has("cl_khr_gl_sharing"), n_extension_names=len(names))


def gpu_counters():
    files = sh(f"for f in gpu_model gpu_clock gpu_busy gpu_tmu gpu_clock_stats gpu_freq_table gpu_governor gpu_cl_boost_disable; do "
               f"[ -r {GPU_SYSFS}/$f ] && echo $f; done").split()
    out = dict(available=all(f in files for f in ("gpu_clock", "gpu_busy", "gpu_tmu", "gpu_clock_stats")), files=files)
    if "gpu_model" in files:
        out["model"] = sh(f"cat {GPU_SYSFS}/gpu_model")
    if "gpu_freq_table" in files:
        fr = [int(x) // 1000 for x in sh(f"cat {GPU_SYSFS}/gpu_freq_table").split() if x.isdigit()]
        out["freq_min_mhz"], out["freq_max_mhz"] = (min(fr), max(fr)) if fr else (None, None)
    if "gpu_governor" in files:
        out["governor"] = sh(f"cat {GPU_SYSFS}/gpu_governor")
    if "gpu_cl_boost_disable" in files:
        out["cl_boost_disable"] = sh(f"cat {GPU_SYSFS}/gpu_cl_boost_disable")
    return out


CORE_NAMES = {"0xd80": "Cortex-A520", "0xd81": "Cortex-A720", "0xd82": "Cortex-X4", "0xd85": "Cortex-X925",
              "0xd87": "Cortex-A725", "0xd46": "Cortex-A510", "0xd47": "Cortex-A710", "0xd48": "Cortex-X2",
              "0xd4d": "Cortex-A715", "0xd4e": "Cortex-X3", "0xd05": "Cortex-A55", "0xd0d": "Cortex-A77",
              "0xd41": "Cortex-A78", "0xd44": "Cortex-X1", "0xd0b": "Cortex-A76"}


def cpus():
    rows = sh("for c in /sys/devices/system/cpu/cpu[0-9]*; do echo \"${c##*cpu} $(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null) "
              "$(cat $c/cpu_capacity 2>/dev/null)\"; done")
    cores = []
    for line in rows.splitlines():
        p = line.split()
        if p and p[0].isdigit():
            cores.append(dict(cpu=int(p[0]), max_khz=int(p[1]) if len(p) > 1 and p[1].isdigit() else 0,
                              capacity=int(p[2]) if len(p) > 2 and p[2].isdigit() else 0))
    cores.sort(key=lambda c: c["cpu"])
    # Benchmark cores: every core except the slowest cluster (all cores when that would leave fewer than four).
    # Pinning to just the few fastest cores is avoided on purpose: on the Exynos 2500, with the screen off, four
    # threads confined to the big cores were packed onto one or two of them.
    speed = lambda c: c["capacity"] or c["max_khz"]
    slowest = min(speed(c) for c in cores)
    pinned = [c for c in cores if speed(c) > slowest]
    if len(pinned) < 4:
        pinned = cores
    mask = sum(1 << c["cpu"] for c in pinned)
    side = sum(1 << c["cpu"] for c in cores if c not in pinned)   # left for the sampling loop
    parts = re.findall(r"CPU part\s*:\s*(0x[0-9a-f]+)", sh("cat /proc/cpuinfo"))
    counts = {}
    for part in parts:
        counts[part] = counts.get(part, 0) + 1
    desc = ", ".join(f"{n}× {CORE_NAMES.get(p, p)}" for p, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    return dict(cores=cores, pinned=sorted(c["cpu"] for c in pinned), mask_hex=f"{mask:x}",
                side_mask_hex=f"{side:x}" if side else "", description=desc)


def main():
    info = dict(
        collected=datetime.datetime.now().strftime("%Y-%m-%d"),
        manufacturer=prop("ro.product.manufacturer"), model=prop("ro.product.model"),
        market_name=prop("ro.product.marketname") or prop("ro.config.marketing_name") or None,
        soc=prop("ro.soc.model") or prop("ro.hardware"), soc_manufacturer=prop("ro.soc.manufacturer"),
        android=prop("ro.build.version.release"), sdk=prop("ro.build.version.sdk"), abi=prop("ro.product.cpu.abi"),
        rooted=("uid=0" in sh("su -c id 2>/dev/null")),
        mem_gb=round(int(re.search(r"MemTotal:\s+(\d+)", sh("cat /proc/meminfo")).group(1)) / 1e6, 1),
        vulkan=vulkan(), opencl=opencl(), gpu_counters=gpu_counters(), cpu=cpus(),
    )
    json.dump(info, open(sys.argv[1], "w"), indent=1)
    v, c = info["vulkan"], info["cpu"]
    print(f"{info['manufacturer']} {info['model']} · {info['soc']} · Android {info['android']} · GPU {v.get('device_name')} "
          f"(Vulkan {v.get('api')}) · GPU counters {'yes' if info['gpu_counters']['available'] else 'NO'} · "
          f"benchmark cores {c['pinned']} mask {c['mask_hex']}")


if __name__ == "__main__":
    main()
