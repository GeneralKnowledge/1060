"""What does the studio cost the 9B? Interleaved A/B on the laptop: studio off vs studio on (1080p, 720p).

  python3 tools/measure_cost.py --serve-url http://127.0.0.1:8197 --out DIR [--phase-s 90] [--rounds 2]
                                [--browser chromium] [--chessbot URL]

Phases run interleaved (off, on-1080, off, on-720, repeated --rounds times) so drift (heat, clocks) hits both
sides equally; the summary compares medians. In every phase the same greedy request (200 tokens) is sent to the 9B
back to back; generation tok/s is completion tokens / request time. A sampler reads, once a second: nvidia-smi
(GPU load, VRAM, power, temperature, SM clock), total CPU %, CPU package temperature, and CPU % + memory of the
browser's whole process tree and of the broadcast server.

"Studio on" = the broadcast server with DreamForge playback of the sample painting (looping), git, sensors and, if
--chessbot is given, chess games (Stockfish's own CPU time is then part of the cost and reported apart), a headless
browser showing the studio at that size, and the scene/focus cycling every 15 s (lab: ai, chess, dreamforge,
engineering; standby) so scene changes are part of the load. Nothing is streamed or encoded: NVENC is the next,
separate step, measured with --phases:

  --phases on1080,on720                       (default) the studio in a browser, nothing encoded
  --phases on720,hls720-nvenc,hls720-x264     the same studio turned into an HLS video by tools/stream_hls.py:
                                              browser screencast -> FFmpeg (NVENC on the GPU, or x264 on the CPU)
Each listed phase is paired with an 'off' phase. An hls phase reports the segments written and the frames the
browser delivered, so a stream that silently stalled under load shows up.

Thermal guard: stops the run if the CPU passes 95 °C or the GPU 88 °C (the lab's limits), and says so.
Standard library only.
"""
from __future__ import annotations

import argparse
import re
import gzip
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from sources.system import cpu_temp, gpu  # noqa: E402

PROMPT = ("Explain, step by step, how a binary search finds a number in a sorted list of one million numbers, "
          "and how many comparisons it needs in the worst case.")
PHASE = re.compile(r"on(1080|720)|hls(1080|720)-(nvenc|x264)")


def size_of(phase):
    return (1920, 1080) if "1080" in phase else (1280, 720)
CPU_LIMIT, GPU_LIMIT = 95, 88
TICKS = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


# ---------- /proc readers ----------
def cpu_times():
    f = open("/proc/stat").readline().split()[1:]
    v = [int(x) for x in f]
    return sum(v), v[3] + v[4]


def children(pid):
    out, todo = set(), [pid]
    while todo:
        p = todo.pop()
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                for c in open(f"/proc/{p}/task/{t}/children").read().split():
                    if int(c) not in out:
                        out.add(int(c))
                        todo.append(int(c))
        except OSError:
            pass
    return out


def tree_usage(pid):
    """(cpu seconds, RSS bytes) of a process and all its descendants."""
    if pid is None:
        return 0.0, 0
    cpu = rss = 0
    for p in {pid} | children(pid):
        try:
            st = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            cpu += int(st[11]) + int(st[12])
            rss += int(open(f"/proc/{p}/statm").read().split()[1]) * PAGE
        except (OSError, IndexError):
            pass
    return cpu / TICKS, rss


# ---------- the measured workload ----------
def generate(url, n_tokens=200):
    body = {"model": "bonsai", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": n_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    dt = time.time() - t0
    toks = (out.get("usage") or {}).get("completion_tokens", 0)
    return toks, dt


class Sampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.f = open(path, "a", buffering=1)
        self.phase, self.browser, self.server, self.chess = "start", None, None, None
        self.stop = threading.Event()
        self.rows, self.too_hot = [], None

    def run(self):
        last = cpu_times()
        lastp = {k: tree_usage(None)[0] for k in ("browser", "server", "chess")}
        pids = {}
        while not self.stop.wait(1.0):
            now = cpu_times()
            busy = 1 - (now[1] - last[1]) / max(1, now[0] - last[0])
            last = now
            row = {"t": round(time.time(), 1), "phase": self.phase, "cpu_pct": round(100 * busy, 1),
                   "cpu_temp": cpu_temp()}
            g = gpu() or {}
            row.update({"gpu_util": g.get("util"), "vram_mib": g.get("mem_used"), "gpu_power": g.get("power"),
                        "gpu_temp": g.get("temp")})
            for k, pid in (("browser", self.browser), ("server", self.server), ("chess", self.chess)):
                if pids.get(k) != pid:
                    pids[k], lastp[k] = pid, tree_usage(pid)[0]
                c, rss = tree_usage(pid)
                row[f"{k}_cpu_pct"] = round(100 * (c - lastp[k]), 1) if pid else None   # % of one core
                row[f"{k}_rss_mib"] = round(rss / 2**20) if pid else None
                lastp[k] = c
            self.rows.append(row)
            self.f.write(json.dumps(row) + "\n")
            if (row["cpu_temp"] or 0) > CPU_LIMIT or (row["gpu_temp"] or 0) > GPU_LIMIT:
                self.too_hot = f"CPU {row['cpu_temp']} °C / GPU {row['gpu_temp']} °C"


def find_browser(name):
    """A system Chromium/Chrome, else Playwright's own full Chromium (not its headless_shell, which lacks
    --headless=new)."""
    import glob
    pw = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")), reverse=True)
    for b in ([name] if name else []) + ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"] + pw:
        p = shutil.which(b) or (b if os.path.isfile(b) else None)
        if p:
            return p
    return None


def viewers(url):
    """Open studio pages (SSE connections): proves the headless browser really loaded and runs the page."""
    try:
        return json.loads(urllib.request.urlopen(url + "/api/health", timeout=3).read()).get("viewers", 0)
    except (OSError, ValueError):
        return 0


def post(url, path, body, token):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Broadcast-Token": token})
    urllib.request.urlopen(req, timeout=5).read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve-url", required=True, help="the running 9B server (serve.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase-s", type=float, default=90)
    ap.add_argument("--settle-s", type=float, default=10)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--browser", help="browser binary (default: chromium / chromium-browser / google-chrome)")
    ap.add_argument("--chessbot", help="ChessBot URL: also play games during 'on' phases")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--git", default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument("--phases", default="on1080,on720",
                    help="comma list of on1080|on720|hls720-nvenc|hls720-x264|hls1080-nvenc|hls1080-x264")
    a = ap.parse_args()
    phases = [p.strip() for p in a.phases.split(",") if p.strip()]
    for p in phases:
        if not PHASE.fullmatch(p):
            ap.error(f"unknown phase {p}")

    os.makedirs(a.out, exist_ok=True)
    browser = find_browser(a.browser)
    if not browser:
        print("RESULT: FAIL (no headless browser: install chromium, or pass --browser PATH)")
        return 2
    urllib.request.urlopen(a.serve_url.rstrip("/") + "/health", timeout=5).read()
    tmp = tempfile.mkdtemp(prefix="bcast-measure-")
    df = os.path.join(tmp, "dreamforge", "demo-painting")
    os.makedirs(df)
    with gzip.open(os.path.join(HERE, "samples", "dreamforge-demo", "ops.json.gz")) as src, \
            open(os.path.join(df, "ops.json"), "wb") as dst:
        dst.write(src.read())
    token_file = os.path.join(tmp, "token")
    url = f"http://127.0.0.1:{a.port}"

    sam = Sampler(os.path.join(a.out, "samples.jsonl"))
    sam.start()
    print(f"browser {browser}; 9B at {a.serve_url}; phases {a.phase_s:.0f} s; warm-up request …", flush=True)
    generate(a.serve_url)                      # warm the 9B (first request compiles/caches)

    order = []
    for _ in range(a.rounds):
        for p in phases:
            order += ["off", p]
    results = []
    proc = br = None
    hls_out = {}
    broken = False
    try:
        for i, ph in enumerate(order):
            sam.phase = f"{ph}#{i}"
            if ph != "off":
                cmd = [sys.executable, os.path.join(HERE, "server.py"), "--port", str(a.port), "--token-file", token_file,
                       "--dreamforge", os.path.join(tmp, "dreamforge"), "--dreamforge-existing", "--git", a.git,
                       "--system", "--idle", "30"]
                if a.chessbot:
                    cmd += ["--chessbot", a.chessbot, "--move-gap", "2"]
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(os.path.join(a.out, "server.log"), "a"))
                for _ in range(50):
                    try:
                        urllib.request.urlopen(url + "/api/health", timeout=1).read()
                        break
                    except OSError:
                        time.sleep(0.2)
                w, h = size_of(ph)
                if ph.startswith("hls"):
                    hdir = os.path.join(tmp, f"hls-{i}")
                    br = subprocess.Popen([sys.executable, os.path.join(HERE, "tools", "stream_hls.py"), "--url", url + "/",
                                           "--out", hdir, "--size", f"{w}x{h}", "--encoder", ph.split("-")[1],
                                           "--browser", browser, "--browser-log", os.path.join(a.out, f"hls-{i}-browser.log"),
                                           "--ffmpeg-log", os.path.join(a.out, f"hls-{i}-ffmpeg.log")],
                                          stdout=open(os.path.join(a.out, f"hls-{i}.log"), "w"), stderr=subprocess.STDOUT,
                                          start_new_session=True)
                    hls_out[i] = hdir
                else:
                    br = subprocess.Popen([browser, "--headless=new", "--disable-gpu", "--no-zygote", "--disable-dev-shm-usage", f"--window-size={w},{h}", "--hide-scrollbars",
                                           "--mute-audio", "--no-first-run", "--disable-background-networking",
                                           "--disable-component-update", f"--user-data-dir={tmp}/profile-{i}",
                                           "--autoplay-policy=no-user-gesture-required",
                                           "--no-sandbox", url + "/"],   # our own local page only; Ubuntu 24.04
                                          stdout=subprocess.DEVNULL,                # blocks the userns sandbox
                                          stderr=open(os.path.join(a.out, f"browser-{i}.log"), "w"),
                                          start_new_session=True)
                sam.browser, sam.server = br.pid, proc.pid
            time.sleep(a.settle_s)
            if br and br.poll() is not None:
                log = os.path.join(a.out, f"browser-{i}.log" if not ph.startswith("hls") else f"hls-{i}.log")
                tail = open(log).read().strip().splitlines()[-3:] if os.path.exists(log) else []
                print(f"RESULT: FAIL (the {'streamer' if ph.startswith('hls') else 'browser'} exited in phase {ph}, "
                      f"code {br.returncode}): {' | '.join(tail)[:400]}", flush=True)
                broken = True
                break
            if br and not viewers(url):
                print(f"RESULT: FAIL (the studio page is not open in the browser in phase {ph}: no live viewer on "
                      f"/api/stream, so nothing is rendering)", flush=True)
                broken = True
                break
            if proc and proc.poll() is not None:
                print(f"RESULT: FAIL (the broadcast server exited in phase {ph}; see server.log)", flush=True)
                broken = True
                break
            t_end, n, cycle = time.time() + a.phase_s, 0, 0
            foci = [("lab", "ai"), ("lab", "chess"), ("lab", "dreamforge"), ("lab", "engineering"), ("standby", "auto")]
            next_switch = time.time()
            while time.time() < t_end and not sam.too_hot:
                if ph != "off" and time.time() >= next_switch:
                    sc, fo = foci[cycle % len(foci)]
                    post(url, "/api/control", {"scene": sc, "focus": fo}, open(token_file).read().strip())
                    cycle, next_switch = cycle + 1, time.time() + 15
                toks, dt = generate(a.serve_url)
                results.append({"phase": ph, "i": i, "tokens": toks, "s": round(dt, 3), "tok_s": round(toks / dt, 2)})
                n += 1
            print(f"phase {i + 1}/{len(order)} {ph}: {n} requests, median "
                  f"{statistics.median([r['tok_s'] for r in results if r['i'] == i]) if n else 0:.1f} tok/s", flush=True)
            if i in hls_out:
                segs = [f for f in os.listdir(hls_out[i]) if f.endswith(".ts")] if os.path.isdir(hls_out[i]) else []
                alive = br.poll() is None
                hls_out[i] = {"phase": ph, "segments_now": len(segs), "running_at_end": alive}
                if not alive or not segs:
                    print(f"RESULT: FAIL (the streamer stopped during {ph}; its numbers don't measure encoding)", flush=True)
                    broken = True
            if br:
                try:
                    os.killpg(br.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    br.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(br.pid, signal.SIGKILL)
                    br.wait(timeout=5)
            if proc:
                proc.terminate()
                proc.wait(timeout=10)
            br = proc = None
            sam.browser = sam.server = None
            if sam.too_hot:
                print(f"STOPPED: too hot ({sam.too_hot})")
                break
    finally:
        for p in (br, proc):
            if p and p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM) if p is br else p.terminate()
                except OSError:
                    pass
        sam.stop.set()
        time.sleep(1.2)
        shutil.rmtree(tmp, ignore_errors=True)

    json.dump(results, open(os.path.join(a.out, "requests.json"), "w"), indent=1)
    for i, h in list(hls_out.items()):
        if not isinstance(h, dict):          # the phase stopped before its summary (streamer died)
            h = hls_out[i] = {"phase": order[i], "segments_now": 0, "running_at_end": False}
        log = os.path.join(a.out, f"hls-{i}.log")
        tail = open(log).read().strip().splitlines()[-1:] if os.path.exists(log) else []
        h["log_tail"] = tail[0] if tail else ""
    md = summarise(results, sam.rows, sam.too_hot, phases, hls_out)
    if broken:
        md = md.replace("RESULT: DONE (a measurement, no pass/fail threshold was set in advance)",
                        "RESULT: FAIL (a studio process died, see the FAIL line; its phase doesn't measure what it says)")
    open(os.path.join(a.out, "SUMMARY.md"), "w").write(md)
    print(md)
    return 3 if broken else 0


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def mx(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def summarise(results, rows, too_hot, phases=("on1080", "on720"), hls=None):
    lines = ["# Studio cost next to the 9B (interleaved off / on)", "",
             "| phase | requests | gen tok/s (median) | vs off | CPU % (all) | browser CPU (% of a core) | browser MiB "
             "| server CPU | GPU load % | VRAM MiB | GPU W | CPU °C max | GPU °C max |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    base = med([r["tok_s"] for r in results if r["phase"] == "off"])
    for ph in ("off", *phases):
        rs = [r["tok_s"] for r in results if r["phase"] == ph]
        sm = [x for x in rows if x["phase"].split("#")[0] == ph]
        if not rs:
            continue
        m = med(rs)
        d = f"{100 * (m - base) / base:+.1f}%" if base and ph != "off" else "-"
        lines.append(f"| {ph} | {len(rs)} | {m} | {d} | {med([x['cpu_pct'] for x in sm])} | "
                     f"{med([x['browser_cpu_pct'] for x in sm])} | {med([x['browser_rss_mib'] for x in sm])} | "
                     f"{med([x['server_cpu_pct'] for x in sm])} | {med([x['gpu_util'] for x in sm])} | "
                     f"{med([x['vram_mib'] for x in sm])} | {med([x['gpu_power'] for x in sm])} | "
                     f"{mx([x['cpu_temp'] for x in sm])} | {mx([x['gpu_temp'] for x in sm])} |")
    lines += ["", "Per phase in order (median tok/s): " +
              ", ".join(f"{ph}#{i} {med([r['tok_s'] for r in results if r['i'] == i])}"
                        for i, ph in sorted({(r['i'], r['phase']) for r in results}))]
    for i, h in sorted((hls or {}).items()):
        if isinstance(h, dict):
            lines.append(f"- {h['phase']}#{i}: {h['segments_now']} segments in the playlist folder at the end, "
                         f"streamer {'running' if h['running_at_end'] else 'HAD EXITED'}; {h['log_tail']}")
    if too_hot:
        lines += ["", f"STOPPED EARLY by the thermal guard: {too_hot}"]
    verdict = "INCOMPLETE" if too_hot else "DONE"
    lines += ["", f"RESULT: {verdict} (a measurement, no pass/fail threshold was set in advance)"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
