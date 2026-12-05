#!/usr/bin/env python3
"""M0 hardware profile for the heterogeneous (whole-laptop) inference programme.

Measures what the scheduler needs to know about every resource, writes
hetero/results/m0/<UTC>/hardware_profile.json (+ raw JSONL) and copies it to
hetero/hardware_profile.json. Changes nothing on the machine: no sudo, no
clock/power/fan settings, no driver calls beyond nvidia-smi queries and a
CUDA-runtime memcpy test.

Sections (all on by default, --skip to drop some):
  static    lab/hardware_audit.py facts (CPU, GPU, RAM, disks, driver); --sudo-dmidecode FILE
            adds the DIMM layout from a `sudo dmidecode -t memory` dump the user saved
  state     what else is running (load, top processes, tmux sessions, GPU processes, AC power)
  cpu       memory bandwidth per thread count, AVX2 int8 dot throughput per thread count
  storage   NVMe model + link, O_DIRECT sequential and random reads of a model file
  pcie      host<->GPU copies (pageable, pinned, 2-stream) and on-card copy, with clocks sampled
  sustained all-core int8 load for --sustained-seconds, sampling clocks, temperatures, RAPL power

Quick by default (~3-4 min). Refuses the cpu/pcie/sustained sections while another GPU
compute process is running unless --force, because the numbers would be wrong.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import mmap
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
NVCC_CANDIDATES = ["/usr/lib/nvidia-cuda-toolkit/bin/nvcc", "/usr/local/cuda-12.0/bin/nvcc", "nvcc"]
THREADS = "1,2,3,4,5,6,8,10,12"


def sh(cmd, timeout=60, check=False):
    try:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
        if check and p.returncode:
            raise RuntimeError(f"{cmd}: {p.stderr.strip()[:400]}")
        return p.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        if check:
            raise
        return ""


def read(path, default=None):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def jsonl(text):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def log(msg):
    print(f"[m0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ telemetry
GPU_FIELDS = ("clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,power.limit,"
              "enforced.power.limit,temperature.gpu,pstate,pcie.link.gen.current,pcie.link.gen.max,"
              "pcie.link.width.current,pcie.link.width.max,utilization.gpu,memory.used,memory.total,"
              "clocks_event_reasons.active")


def gpu_snapshot():
    if not shutil.which("nvidia-smi"):
        return None
    out = sh(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"], timeout=15).strip()
    if not out:
        return None
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    d = {}
    for k, v in zip(GPU_FIELDS.split(","), vals):
        try:
            d[k] = float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v) else v
        except ValueError:
            d[k] = v
    return d


def cpu_mhz():
    vals = [float(m) for m in re.findall(r"cpu MHz\s*:\s*([\d.]+)", read("/proc/cpuinfo", ""))]
    return {"avg": round(statistics.mean(vals)), "min": round(min(vals)), "max": round(max(vals))} if vals else None


def temps():
    out = {}
    for hw in glob.glob("/sys/class/hwmon/hwmon*"):
        name = read(f"{hw}/name", "?")
        for f in glob.glob(f"{hw}/temp*_input"):
            label = read(f.replace("_input", "_label"), Path(f).name)
            v = read(f)
            if v and v.lstrip("-").isdigit():
                out[f"{name}/{label}"] = int(v) / 1000
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        v = read(f"{z}/temp")
        if v and v.lstrip("-").isdigit():
            out[f"zone/{read(f'{z}/type', z)}"] = int(v) / 1000
    return out


def rapl_uj():
    v = read("/sys/class/powercap/intel-rapl:0/energy_uj")
    return int(v) if v and v.isdigit() else None


class Sampler(threading.Thread):
    """Samples CPU clocks, temperatures, RAPL and (optionally) GPU every `period` s."""

    def __init__(self, period=1.0, gpu=False):
        super().__init__(daemon=True)
        self.period, self.gpu, self.samples, self._halt = period, gpu, [], threading.Event()

    def run(self):
        last_e, last_t = rapl_uj(), time.time()
        while not self._halt.is_set():
            t = time.time()
            s = {"t": round(t, 2), "cpu_mhz": cpu_mhz(), "temps": temps()}
            e = rapl_uj()
            if e is not None and last_e is not None and t > last_t:
                s["pkg_watts"] = round((e - last_e) / 1e6 / (t - last_t), 1) if e >= last_e else None
            last_e, last_t = e, t
            if self.gpu:
                s["gpu"] = gpu_snapshot()
            self.samples.append(s)
            self._halt.wait(self.period)

    def stop(self):
        self._halt.set()
        self.join(5)
        return self.samples


def summarize_samples(samples):
    if not samples:
        return {}
    out = {"n": len(samples)}
    mhz = [s["cpu_mhz"]["avg"] for s in samples if s.get("cpu_mhz")]
    if mhz:
        out["cpu_mhz_avg"] = {"first": mhz[0], "last": mhz[-1], "min": min(mhz), "max": max(mhz)}
    pw = [s["pkg_watts"] for s in samples if s.get("pkg_watts")]
    if pw:
        out["cpu_pkg_watts"] = {"median": statistics.median(pw), "max": max(pw)}
    keys = set().union(*(s["temps"].keys() for s in samples))
    hot = {}
    for k in keys:
        v = [s["temps"][k] for s in samples if k in s["temps"]]
        if v and max(v) > 0:
            hot[k] = {"max": max(v), "last": v[-1]}
    out["temps"] = hot
    g = [s["gpu"] for s in samples if s.get("gpu")]
    if g:
        def col(k):
            return [x[k] for x in g if isinstance(x.get(k), float)]
        out["gpu"] = {k: max(col(k)) for k in ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu",
                                               "pcie.link.gen.current", "pcie.link.width.current") if col(k)}
    return out


# ------------------------------------------------------------------ sections
def section_state():
    st = {
        "loadavg": read("/proc/loadavg"),
        "uptime_s": float(read("/proc/uptime", "0 0").split()[0]),
        "top_cpu": sh("ps -eo pid,pcpu,pmem,rss,comm --sort=-pcpu | head -8").strip().splitlines(),
        "tmux_sessions": sh("tmux ls 2>/dev/null").strip().splitlines(),
        "gpu_compute_apps": sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory "
                               "--format=csv,noheader 2>/dev/null").strip().splitlines(),
        "meminfo_mib": {k: int(v) // 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", read("/proc/meminfo", ""), re.M)
                        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Cached", "Dirty")},
        "power_supply": {Path(p).name: {k: read(f"{p}/{k}") for k in ("type", "online", "status", "capacity")
                                        if read(f"{p}/{k}") is not None}
                         for p in glob.glob("/sys/class/power_supply/*")},
        "governor": sorted(set(read(p) for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"))),
        "epp": sorted(set(read(p) for p in glob.glob(
            "/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference"))),
        "no_turbo": read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "cpu_max_khz": read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
        "gpu": gpu_snapshot(),
    }
    load1 = float(st["loadavg"].split()[0]) if st["loadavg"] else 0
    st["contended"] = bool(st["gpu_compute_apps"]) or load1 > 1.5
    return st


def section_static(outdir, dmidecode_file):
    audit = REPO / "lab" / "hardware_audit.py"
    out = outdir / "static_audit.json"
    sh([sys.executable, str(audit), "--out", str(out), "--raw-dir", str(outdir / "audit_raw"),
        "--idle-seconds", "3"], timeout=300)
    static = json.loads(out.read_text()) if out.exists() else {"error": "hardware_audit failed"}
    raw = outdir / "audit_raw"   # system inventory dumps: one archive, not dozens of files in the diff
    if raw.is_dir():
        import tarfile
        with tarfile.open(outdir / "audit_raw.tar.xz", "w:xz") as tf:
            tf.add(raw, arcname="audit_raw")
        shutil.rmtree(raw)
    if dmidecode_file:
        sys.path.insert(0, str(REPO))
        try:
            from lab.hardware_audit import parse_dmidecode_memory
            static["dimms"] = parse_dmidecode_memory(Path(dmidecode_file).read_text())
        except Exception as e:  # noqa: BLE001
            static["dimms"] = {"error": str(e)}
    dmi = {k: read(f"/sys/class/dmi/id/{k}") for k in ("sys_vendor", "product_name", "board_name", "bios_version")}
    static["dmi_sysfs"] = dmi
    static["cpu_model"] = (re.search(r"model name\s*:\s*(.+)", read("/proc/cpuinfo", "")) or [None, None])[1]
    static["cpu_caches"] = {Path(p).parent.name + "/" + read(f"{Path(p).parent}/type", "?"): read(p)
                            for p in glob.glob("/sys/devices/system/cpu/cpu0/cache/index*/size")}
    static["smt_siblings_cpu0"] = read("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
    return static


def build(name, cmd):
    log(f"build {name}: {' '.join(cmd)}")
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"build {name} failed: {p.stderr[-1500:]}")


def section_cpu(bindir, raw, mib, reps):
    exe = bindir / "cpubench"
    build("cpubench", ["gcc", "-O3", "-march=native", "-fopenmp", "-o", str(exe), str(HERE / "cpubench.c")])
    avail = int(re.search(r"MemAvailable:\s+(\d+)", read("/proc/meminfo", "MemAvailable: 0")).group(1)) // 1024
    if 3 * mib + 1024 > avail:   # never push the machine into swap for a bandwidth test
        mib = max(64, (avail - 1024) // 3)
        log(f"membw: only {avail} MiB available, using {mib} MiB per array")
    log(f"membw: {mib} MiB x3 arrays, threads {THREADS}")
    mb = sh([str(exe), "membw", str(mib), THREADS, str(reps)], timeout=900, check=True)
    log("int8dot: 1 s per point")
    dot = sh([str(exe), "int8dot", "1", THREADS], timeout=300, check=True)
    (raw / "cpu.jsonl").write_text(mb + dot)
    rows = jsonl(mb)
    bw = {}
    for r in rows:
        bw.setdefault(r["kernel"], {})[r["threads"]] = {"best": r["best_gbs"], "median": r["median_gbs"]}
    return {"membw_gbs": bw, "int8dot_gops": {r["threads"]: r["gops"] for r in jsonl(dot)}}


def find_models(models_dir):
    files = sorted(Path(models_dir).expanduser().glob("*.gguf"), key=lambda p: p.stat().st_size, reverse=True)
    return files


def direct_read(path, block, total_bytes, random_offsets=False, qd=1, seconds=None):
    """O_DIRECT reads (bypass page cache). Returns GB/s. QD>1 = that many threads."""
    size = os.path.getsize(path)
    nblocks = size // block
    lock, done, stop_at = threading.Lock(), [0], time.time() + (seconds or 1e9)

    def worker(idx):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        buf = mmap.mmap(-1, block)  # page aligned
        rng = random.Random(idx)
        i = idx
        try:
            while True:
                with lock:
                    if done[0] >= total_bytes or time.time() > stop_at:
                        return
                    done[0] += block
                off = (rng.randrange(nblocks) if random_offsets else (i % nblocks)) * block
                i += qd
                os.preadv(fd, [buf], off)
        finally:
            os.close(fd)
            buf.close()

    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(qd)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    el = time.time() - t0
    return {"block": block, "qd": qd, "random": random_offsets, "bytes": done[0], "seconds": round(el, 2),
            "gbs": round(done[0] / el / 1e9, 3), "iops": round(done[0] / block / el)}


def section_storage(models_dir, seq_gib):
    st = {"nvme": []}
    for n in sorted(glob.glob("/sys/class/nvme/nvme*")):
        dev = f"{n}/device"
        st["nvme"].append({
            "name": Path(n).name, "model": read(f"{n}/model"), "firmware": read(f"{n}/firmware_rev"),
            "pcie_link": f"{read(f'{dev}/current_link_speed')} x{read(f'{dev}/current_link_width')}",
            "pcie_link_max": f"{read(f'{dev}/max_link_speed')} x{read(f'{dev}/max_link_width')}",
        })
    st["lsblk"] = sh("lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN,TYPE -J 2>/dev/null")
    try:
        st["lsblk"] = json.loads(st["lsblk"])
    except json.JSONDecodeError:
        pass
    models = find_models(models_dir)
    if not models:
        st["read_tests"] = "no .gguf files found"
        return st
    f = models[0]
    st["test_file"] = {"path": str(f), "bytes": f.stat().st_size}
    tests = []
    log(f"storage: O_DIRECT sequential read of {f.name} ({seq_gib} GiB, 4 MiB blocks)")
    tests.append(direct_read(f, 4 << 20, int(seq_gib * (1 << 30))))
    tests.append(direct_read(f, 4 << 20, int(seq_gib * (1 << 30)), qd=4))
    for block, qd in ((1 << 20, 1), (1 << 20, 8), (64 << 10, 1), (64 << 10, 8), (4 << 10, 32)):
        log(f"storage: random {block >> 10} KiB QD{qd}, 4 s")
        tests.append(direct_read(f, block, 1 << 40, random_offsets=True, qd=qd, seconds=4))
    st["read_tests"] = tests
    return st


def section_pcie(bindir, raw):
    nvcc = next((c for c in NVCC_CANDIDATES if shutil.which(c)), None)
    if not nvcc:
        return {"error": "no nvcc found"}
    exe = bindir / "pcie_bw"
    cmd = [nvcc, "-O2", "-arch=sm_61", "-o", str(exe), str(HERE / "pcie_bw.cu")]
    if shutil.which("g++-12"):
        cmd[1:1] = ["-ccbin", "g++-12"]
    build("pcie_bw", cmd)
    log("pcie: host<->device copies 64 KiB..256 MiB")
    smp = Sampler(0.5, gpu=True)
    smp.start()
    out = sh([str(exe), "256", "7"], timeout=300, check=True)
    samples = smp.stop()
    (raw / "pcie.jsonl").write_text(out)
    rows = jsonl(out)
    res = {"device": next((r for r in rows if r["bench"] == "device"), None), "cases": {},
           "telemetry": summarize_samples(samples)}
    for r in rows:
        if r["bench"] == "pcie":
            res["cases"].setdefault(r["case"], {})[r["bytes"]] = {"gbs": r["gbs"], "ms": r["median_ms"]}
    return res


def section_sustained(bindir, seconds):
    exe = bindir / "cpubench"
    if not exe.exists():
        build("cpubench", ["gcc", "-O3", "-march=native", "-fopenmp", "-o", str(exe), str(HERE / "cpubench.c")])
    log(f"sustained: all-thread int8 load for {seconds} s")
    smp = Sampler(1.0)
    smp.start()
    t_end, points = time.time() + seconds, []
    while time.time() < t_end:
        r = jsonl(sh([str(exe), "int8dot", "2", "12"], timeout=60))
        if r:
            points.append(round(r[0]["gops"]))
    samples = smp.stop()
    return {"seconds": seconds, "gops_series": points, "telemetry": summarize_samples(samples)}


# ------------------------------------------------------------------ derived
def derive(p):
    d = {}
    cpu = p.get("cpu") or {}
    rd = (cpu.get("membw_gbs") or {}).get("read") or {}
    if rd:
        best_t, best = max(((int(t), v["best"]) for t, v in rd.items()), key=lambda x: x[1])
        d["ram_read_gbs_best"] = {"gbs": best, "threads": best_t}
        d["ram_read_gbs_1thread"] = rd.get(1, rd.get("1", {})).get("best")
        # DDR4-2666: 21.3 GB/s per channel theoretical; achievable read ~75-85% of that.
        if best <= 22:
            ch = "single channel (likely): adding a matching second DIMM should roughly double CPU decode"
        elif best >= 26:
            ch = "dual channel (likely)"
        else:
            ch = "ambiguous: check with `sudo dmidecode -t memory`"
        d["ram_channels_inferred"] = ch
        d["ram_theoretical_gbs"] = {"ddr4_2666_single": 21.3, "ddr4_2666_dual": 42.7}
        d["cpu_decode_ceiling_tok_s"] = {
            name: round(best / gb, 1) for name, gb in
            (("bonsai_4b_q2_0_1.21GB", 1.21), ("bonsai_9b_q2_0_2.56GB", 2.56), ("bonsai_27b_ptq1_0_5.95GB", 5.95),
             ("bonsai_27b_q2_0_7.63GB", 7.63))}
        d["note_decode_ceiling"] = ("upper bound = best read GB/s / bytes of weights per token; dense models read "
                                    "every weight once per token, real engines reach 60-85% of it")
    dot = cpu.get("int8dot_gops") or {}
    if dot:
        d["int8dot_gops_best"] = max(dot.values())
        if rd:
            # ternary/Q2_0 at 2.25 bpw: one byte of weights = 3.6 weights = 7.1 int8 ops (mul+add)
            d["cpu_compute_vs_bandwidth"] = round(max(dot.values()) / (best * 7.1), 2)
            d["note_compute_vs_bandwidth"] = (">1 means AVX2 int8 math is faster than RAM can feed Q2_0 weights, "
                                              "so CPU decode is bandwidth-bound unless unpacking costs >1/ratio")
    pc = (p.get("pcie") or {}).get("cases") or {}

    def big(case):
        c = pc.get(case) or {}
        return c[max(c, key=int)]["gbs"] if c else None
    if pc:
        d["pcie_gbs"] = {k: big(k) for k in pc}
        h2d = big("h2d_pinned_2stream") or big("h2d_pinned")
        if h2d and rd:
            d["ram_to_gpu_vs_cpu_read"] = round(h2d / best, 2)
            d["note_transfer"] = ("bytes/s the GPU can pull from RAM over PCIe divided by bytes/s the CPU can read "
                                  "from RAM: <1 means for weights that live in RAM and are used once per token, the "
                                  "CPU computing them beats shipping them to the GPU")
        d2d = big("d2d")
        if d2d:
            d["vram_copy_gbs"] = d2d
    stor = p.get("storage") or {}
    seq = [t for t in stor.get("read_tests", []) if isinstance(t, dict) and not t["random"]]
    if seq:
        d["nvme_seq_gbs"] = max(t["gbs"] for t in seq)
    sus = p.get("sustained") or {}
    if sus.get("gops_series"):
        s = sus["gops_series"]
        d["sustained_int8_drop_pct"] = round(100 * (1 - s[-1] / max(s)), 1)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skip", default="", help="comma list of sections to skip")
    ap.add_argument("--models-dir", default="~/1060/models")
    ap.add_argument("--membw-mib", type=int, default=512, help="MiB per array (3 arrays)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seq-gib", type=float, default=2.0)
    ap.add_argument("--sustained-seconds", type=int, default=60)
    ap.add_argument("--sudo-dmidecode", default=None, help="file with `sudo dmidecode -t memory` output")
    ap.add_argument("--force", action="store_true", help="run even if another GPU process / high load is present")
    ap.add_argument("--out-root", default=str(REPO / "hetero" / "results" / "m0"))
    a = ap.parse_args(argv)
    skip = set(filter(None, a.skip.split(",")))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = Path(a.out_root) / stamp
    raw = outdir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    bindir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "hetero-m0"
    bindir.mkdir(parents=True, exist_ok=True)

    prof = {"schema": "hetero.hardware_profile/1", "created_utc": stamp, "host": platform.node(),
            "git_commit": sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]).strip(), "args": vars(a)}
    log("state")
    prof["state_before"] = section_state()
    if prof["state_before"]["contended"] and not a.force:
        log("machine is busy (GPU compute process or load > 1.5): " + json.dumps(
            {k: prof["state_before"][k] for k in ("loadavg", "gpu_compute_apps")}))
        log("skipping cpu, pcie, sustained (use --force to run anyway; numbers will be marked contended)")
        skip |= {"cpu", "pcie", "sustained"}
        prof["skipped_because_busy"] = True
    sections = [("static", lambda: section_static(outdir, a.sudo_dmidecode)),
                ("cpu", lambda: section_cpu(bindir, raw, a.membw_mib, a.reps)),
                ("storage", lambda: section_storage(a.models_dir, a.seq_gib)),
                ("pcie", lambda: section_pcie(bindir, raw)),
                ("sustained", lambda: section_sustained(bindir, a.sustained_seconds))]
    for name, fn in sections:
        if name in skip:
            continue
        log(f"section {name}")
        t0 = time.time()
        try:
            prof[name] = fn()
        except Exception as e:  # noqa: BLE001
            prof[name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"section {name} failed: {e}")
        prof.setdefault("section_seconds", {})[name] = round(time.time() - t0, 1)
        (outdir / "hardware_profile.json").write_text(json.dumps(prof, indent=1, default=str) + "\n")
    prof["state_after"] = section_state()
    prof["derived"] = derive(prof)
    text = json.dumps(prof, indent=1, default=str) + "\n"
    (outdir / "hardware_profile.json").write_text(text)
    (REPO / "hetero" / "hardware_profile.json").write_text(text)
    log(f"wrote {outdir / 'hardware_profile.json'} and hetero/hardware_profile.json")
    print(json.dumps(prof["derived"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
