"""Turn the studio into a video stream: headless Chromium -> screencast frames -> FFmpeg -> HLS files.

  python3 tools/stream_hls.py --url http://127.0.0.1:8095/ --out ~/broadcast-hls [--size 1280x720] [--fps 30]
                              [--encoder nvenc|x264] [--bitrate 3000k] [--browser PATH]

The server publishes the folder at /hls/ (`server.py --hls-dir`), and /watch plays it (Safari and the iPhone play
HLS natively). Stdlib only: Chromium is driven over --remote-debugging-pipe (Chrome DevTools Protocol on fds 3/4),
Page.startScreencast delivers JPEG frames when the page changes, and a writer thread feeds FFmpeg the newest frame
at a steady --fps. No audio track yet (Twitch wants one: add `-f lavfi -i anullsrc` at that step).

This writes files locally only. Sending to Twitch is a separate step that needs the person's go and their stream
key (never in the repo or in logs). NVENC runs on the GTX 1060's encoder block, which shares memory bandwidth and
power with the 9B: measure it first (tools/measure_cost.py hls phases).
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
from measure_cost import find_browser  # noqa: E402

ENC = {
    "nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-rc", "cbr"],
    "x264": ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency"],
}


class CDP:
    """Chrome DevTools Protocol over --remote-debugging-pipe (messages are JSON, NUL-terminated)."""

    def __init__(self, browser, url, w, h, stderr=subprocess.DEVNULL):
        r_cmd, w_cmd = os.pipe()           # we write commands -> chrome reads fd 3
        r_out, w_out = os.pipe()           # chrome writes fd 4 -> we read
        # Lift the child's ends above 4 so dup2 onto 3/4 can't clobber them. Popen closes every fd not in
        # pass_fds *after* preexec_fn runs, so the dup2'd 3/4 would vanish: use close_fds=False instead (Python's
        # own fds are close-on-exec since PEP 446, so nothing else leaks into Chromium).
        hi_cmd, hi_out = fcntl.fcntl(r_cmd, fcntl.F_DUPFD_CLOEXEC, 10), fcntl.fcntl(w_out, fcntl.F_DUPFD_CLOEXEC, 10)
        os.close(r_cmd)
        os.close(w_out)
        self.profile = tempfile.mkdtemp(prefix="bcast-hls-")

        def child():
            os.dup2(hi_cmd, 3)             # dup2 clears close-on-exec on 3 and 4 only
            os.dup2(hi_out, 4)
            os.setsid()
        # our own local page only: Chromium can't sandbox as root, and Ubuntu 24.04 blocks its user-namespace sandbox
        # no zygote and no /dev/shm: renderers start as plain child processes (a laptop run hung waiting for a renderer)
        extra = ["--no-sandbox", "--no-zygote", "--disable-dev-shm-usage"]
        if os.environ.get("STREAM_CHROME_DEBUG"):
            extra += ["--enable-logging=stderr", "--v=1"]
        self.proc = subprocess.Popen(
            [browser, "--headless=new", "--remote-debugging-pipe", "--disable-gpu", f"--window-size={w},{h}", "--hide-scrollbars",
             "--mute-audio", "--no-first-run", "--disable-background-networking", "--disable-component-update",
             f"--user-data-dir={self.profile}", *extra, url],
            close_fds=False, preexec_fn=child, stdout=subprocess.DEVNULL, stderr=stderr)
        os.close(hi_cmd)
        os.close(hi_out)
        self.wf, self.rf = os.fdopen(w_cmd, "wb", buffering=0), os.fdopen(r_out, "rb", buffering=0)
        self.id, self.waiting, self.handlers = 0, {}, {}
        self.lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        buf = b""
        while True:
            chunk = self.rf.read(1 << 16)
            if not chunk:
                return
            buf += chunk
            while b"\0" in buf:
                msg, buf = buf.split(b"\0", 1)
                m = json.loads(msg)
                if "id" in m and m["id"] in self.waiting:
                    ev = self.waiting.pop(m["id"])
                    ev.result = m
                    ev.set()
                elif "method" in m and m["method"] in self.handlers:
                    self.handlers[m["method"]](m)

    def send(self, method, params=None, session=None, wait=True, timeout=20):
        with self.lock:
            self.id += 1
            i = self.id
        msg = {"id": i, "method": method, "params": params or {}}
        if session:
            msg["sessionId"] = session
        ev = threading.Event()
        if wait:
            self.waiting[i] = ev
        self.wf.write(json.dumps(msg).encode() + b"\0")
        if wait:
            if not ev.wait(timeout):
                raise TimeoutError(f"{method} (browser {'exited ' + str(self.proc.returncode) if self.proc.poll() is not None else 'running'})")
            if "error" in ev.result:
                raise RuntimeError(f"{method}: {ev.result['error']}")
            return ev.result.get("result", {})

    def close(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        shutil.rmtree(self.profile, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8095/")
    ap.add_argument("--out", required=True, help="HLS folder (stream.m3u8 + segments)")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--encoder", choices=(*ENC, "none"), default="nvenc",
                    help="none = only show the studio in our own tab (no frames, no FFmpeg): the plain viewer for "
                         "measurements; the browser's start-up tab doesn't render on the laptop")
    ap.add_argument("--bitrate", default="3000k")
    ap.add_argument("--browser")
    ap.add_argument("--ffmpeg-log", help="where FFmpeg's messages go (default: OUT/ffmpeg.log)")
    ap.add_argument("--browser-log", help="where Chromium's stderr goes (default: OUT/browser.log)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until killed)")
    a = ap.parse_args(argv)
    w, h = (int(x) for x in a.size.split("x"))
    browser, ffmpeg = find_browser(a.browser), shutil.which("ffmpeg")
    if not browser or (not ffmpeg and a.encoder != "none"):
        print(f"FAIL: needs a Chromium ({browser}) and ffmpeg ({ffmpeg})")
        return 2
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        if f.endswith((".ts", ".m3u8")):
            os.remove(os.path.join(a.out, f))
    blog = open(a.browser_log or os.path.join(a.out, "browser.log"), "w")
    cdp = CDP(browser, "about:blank", w, h, stderr=blog)
    latest = {"jpg": None, "frames": 0}
    stop = threading.Event()
    ff = None
    try:
        ver = cdp.send("Browser.getVersion")
        print(f"browser {ver.get('product')}", flush=True)
        # Our own fresh tab (the browser starts on about:blank): the start-up tab is not always a rendering target
        tid = cdp.send("Target.createTarget", {"url": "about:blank"})["targetId"]
        sess = cdp.send("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]

        def on_frame(m):
            p = m["params"]
            latest["jpg"] = base64.b64decode(p["data"])
            latest["frames"] += 1
            cdp.send("Page.screencastFrameAck", {"sessionId": p["sessionId"]}, session=m.get("sessionId"), wait=False)
        cdp.handlers["Page.screencastFrame"] = on_frame
        cdp.send("Page.enable", session=sess)
        cdp.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1,
                                                        "mobile": False}, session=sess)
        # close every other tab so ours is the active, rendering one ("Not attached to an active page" otherwise)
        for t in cdp.send("Target.getTargets")["targetInfos"]:
            if t["type"] == "page" and t["targetId"] != tid:
                cdp.send("Target.closeTarget", {"targetId": t["targetId"]})
        cdp.send("Page.bringToFront", session=sess)
        # don't block on the navigation's reply (one laptop build never answered it): frames show it loaded
        # Wait for the page to finish loading before asking for frames: a command sent while the tab swaps from
        # about:blank to the studio's renderer can be lost (seen on the laptop: startScreencast never answered).
        loaded = threading.Event()
        cdp.handlers["Page.loadEventFired"] = lambda m: loaded.set()
        cdp.send("Page.navigate", {"url": a.url}, session=sess, wait=False)
        if a.encoder != "none" and not loaded.wait(30):
            print("note: no load event after 30 s, asking for frames anyway", flush=True)
        time.sleep(0.5)
        if a.encoder == "none":
            print(f"viewing {a.url} at {w}x{h} (no capture, no encoding)", flush=True)
            signal.signal(signal.SIGTERM, lambda *_: stop.set())
            end = time.time() + a.seconds if a.seconds else None
            while not stop.is_set() and cdp.proc.poll() is None and (end is None or time.time() < end):
                time.sleep(0.5)
            return 0 if cdp.proc.poll() is None else 5
        for attempt in range(3):
            try:
                cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 85, "maxWidth": w, "maxHeight": h,
                                                  "everyNthFrame": 1}, session=sess, timeout=8)
                break
            except TimeoutError:
                print(f"note: startScreencast not answered (try {attempt + 1}/3)", flush=True)
        else:
            print("note: screencast never started; using screenshots", flush=True)
        t0 = time.time()
        while latest["jpg"] is None and time.time() - t0 < 8:
            time.sleep(0.1)
        mode = "screencast"
        if latest["jpg"] is None:
            # Some builds send no screencast frames headless: fall back to asking for screenshots as fast as
            # they come (slower, costs more CPU; the log says which mode ran).
            mode = "screenshots"
            cdp.send("Page.stopScreencast", session=sess)

            def grab():
                while not stop.is_set():
                    try:
                        r = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 85}, session=sess)
                        latest["jpg"] = base64.b64decode(r["data"])
                        latest["frames"] += 1
                    except (TimeoutError, RuntimeError, OSError) as e:
                        print(f"screenshot failed: {e}", flush=True)
                        time.sleep(0.5)
                    time.sleep(max(0.0, 1.0 / a.fps - 0.005))
            threading.Thread(target=grab, daemon=True).start()
            t0 = time.time()
            while latest["jpg"] is None and time.time() - t0 < 10:
                time.sleep(0.1)
        if latest["jpg"] is None:
            tg = [(t["type"], t["url"][:60]) for t in cdp.send("Target.getTargets")["targetInfos"]]
            print(f"FAIL: no frames from the browser (screencast nor screenshots); targets {tg}")
            return 3
        print(f"frames by {mode}", flush=True)
        g = str(a.fps * 2)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(a.fps),
               "-c:v", "mjpeg", "-i", "-", "-vf", f"scale={w}:{h},format=yuv420p", *ENC[a.encoder],
               "-b:v", a.bitrate, "-maxrate", a.bitrate, "-bufsize", a.bitrate, "-g", g, "-keyint_min", g,
               "-f", "hls", "-hls_time", "2", "-hls_list_size", "6",
               "-hls_flags", "delete_segments+omit_endlist+independent_segments",
               "-hls_segment_filename", os.path.join(a.out, "seg%05d.ts"), os.path.join(a.out, "stream.m3u8")]
        flog_path = a.ffmpeg_log or os.path.join(a.out, "ffmpeg.log")
        flog = open(flog_path, "w")
        flog.write(" ".join(cmd) + "\n")
        flog.flush()
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=flog)
        print(f"streaming {w}x{h}@{a.fps} {a.encoder} -> {a.out}/stream.m3u8", flush=True)
        period, nxt, written = 1.0 / a.fps, time.time(), 0
        end = time.time() + a.seconds if a.seconds else None
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        while not stop.is_set() and ff.poll() is None and (end is None or time.time() < end):
            try:
                ff.stdin.write(latest["jpg"])
            except BrokenPipeError:
                break
            written += 1
            nxt += period
            d = nxt - time.time()
            if d > 0:
                time.sleep(d)
            elif d < -1:                     # fell behind (machine busy): drop, don't pile up
                nxt = time.time()
        print(f"done: {written} frames written, {latest['frames']} distinct frames from the browser", flush=True)
        if ff.poll() not in (None, 0):
            time.sleep(0.2)
            tail = open(flog_path).read().strip().splitlines()[1:][-6:]
            print(f"FAIL: ffmpeg exited {ff.returncode}: " + " | ".join(tail), flush=True)
            return 4
        return 0
    finally:
        if ff:
            try:
                ff.stdin.close()
                ff.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                ff.kill()
        cdp.close()


if __name__ == "__main__":
    sys.exit(main())
