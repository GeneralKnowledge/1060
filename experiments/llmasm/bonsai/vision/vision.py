"""Image input for serve.py (thread "Add image input to Bonsai-9B", 2026-12-15).

Prism's vision projector (Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf, a Qwen3-VL-style tower + merger) runs in a
separate process, mmproj_embed (CPU by default, so no VRAM next to the engine). Its output rows go into the
engine's image pool (bonsai_serve IMG command) and the prompt carries them as token ids IMG_BASE + row in place
of the chat template's single <|image_pad|>. The engine embeds those rows instead of a token and uses the
model's M-RoPE positions for them (vision_kernels.cuh).

Only data: URLs (base64) are accepted as images: the server does not fetch remote URLs or read local paths.
"""
import base64
import hashlib
import os
import subprocess
import tempfile
import threading

IMG_BASE = 0x40000000
PAD, VSTART, VEND = "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"


class VisionError(ValueError):
    pass


def image_items(messages):
    """(message index, item index, data URL) of every image content part, in prompt order"""
    out = []
    for mi, m in enumerate(messages or []):
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            continue
        for ii, it in enumerate(c):
            if not isinstance(it, dict):
                continue
            if it.get("type") == "image_url" or "image_url" in it:
                u = it.get("image_url")
                u = u.get("url") if isinstance(u, dict) else u
                out.append((mi, ii, u))
            elif it.get("type") == "image" or "image" in it:
                out.append((mi, ii, it.get("image") or it.get("url")))
    return out


def decode_data_url(u):
    if not isinstance(u, str) or not u.startswith("data:"):
        raise VisionError("image_url: only data: URLs (base64) are accepted; this server does not fetch remote images")
    head, _, data = u.partition(",")
    if ";base64" not in head:
        raise VisionError("image_url: the data: URL must be base64")
    try:
        return base64.b64decode(data, validate=False)
    except Exception as e:   # noqa: BLE001
        raise VisionError(f"image_url: bad base64 ({e})") from None


def strip_images(messages, items):
    """messages with each image part replaced by {"type": "image"} (the template renders the vision pad for it)"""
    msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
    for mi, ii, _ in items:
        c = list(msgs[mi]["content"])
        c[ii] = {"type": "image"}
        msgs[mi]["content"] = c
    return msgs


class Vision:
    def __init__(self, exe, model, mmproj, tok, rows, gpu=False, threads=4, max_tokens=1024, min_tokens=0, log=print):
        self.log = log
        self.rows = rows
        self.pad, self.vstart, self.vend = (tok.special.get(x) for x in (PAD, VSTART, VEND))
        if None in (self.pad, self.vstart, self.vend):
            raise SystemExit("--mmproj: the tokenizer has no <|image_pad|> / <|vision_start|> / <|vision_end|>")
        self.dir = tempfile.mkdtemp(prefix="bonsai-img-")
        cmd = [exe, model, mmproj, "--threads", str(threads)]
        if gpu:
            cmd.append("--gpu")
        if max_tokens:
            cmd += ["--max-tokens", str(max_tokens)]
        if min_tokens:
            cmd += ["--min-tokens", str(min_tokens)]
        self.cmd = cmd
        self.enc_lock = threading.Lock()
        self.lock = threading.Lock()   # pool bookkeeping
        self.enc = {}       # sha -> (path, n, nx, ny)
        self.place = {}     # sha -> first pool row
        self.loaded = set()  # shas uploaded to the current engine process
        self.next = 0
        self.epoch = None
        self.proc = None
        self._start()

    def _start(self):
        self.log("starting image encoder:", " ".join(self.cmd))
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                raise SystemExit(f"image encoder exited (code {self.proc.poll()})")
            ln = ln.decode("utf-8", "replace").strip()
            if ln.startswith("READY"):
                self.log("image encoder:", ln)
                return
            if ln.startswith("ERR"):
                raise SystemExit("image encoder: " + ln)

    def encode(self, data):
        """image bytes -> (sha, n, nx, ny); encodes once per distinct image (kept on disk for the server's life)"""
        sha = hashlib.sha256(data).hexdigest()
        with self.enc_lock:
            if sha in self.enc:
                return (sha,) + self.enc[sha][1:]
            src = os.path.join(self.dir, sha + ".img")
            out = os.path.join(self.dir, sha + ".f32")
            with open(src, "wb") as f:
                f.write(data)
            if self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(f"ENC {src} {out}\n".encode())
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline().decode("utf-8", "replace").strip()
            os.unlink(src)
            if not ln.startswith("OK"):
                raise VisionError("image: " + (ln[4:] if ln.startswith("ERR") else f"encoder failed ({ln!r})"))
            f = ln.split()
            n, nx, ny, ms = int(f[1]), int(f[2]), int(f[3]), float(f[5])
            pre = [int(x) for x in f[6].split(",")] if f[6] != "-" else []
            post = [int(x) for x in f[7].split(",")] if f[7] != "-" else []
            if pre != [self.vstart] or post != [self.vend]:
                raise VisionError(f"image: unexpected marker tokens around the image ({pre} / {post})")
            if n > self.rows:
                os.unlink(out)
                raise VisionError(f"image: {n} image tokens, the pool holds {self.rows} (--img-rows)")
            self.enc[sha] = (out, n, nx, ny)
            self.log(f"image {sha[:12]}: {n} tokens ({nx} x {ny}), encoded in {ms:.0f} ms")
            return sha, n, nx, ny

    def expand(self, prompt, imgs, epoch):
        """prompt with one <|image_pad|> per image -> prompt with each image's pool rows; assigns rows (a full pool
        starts over at row 0, so the engine drops caches that held the overwritten rows)"""
        with self.lock:
            if epoch != self.epoch:   # a new engine process: empty pool
                self.epoch, self.place, self.loaded, self.next = epoch, {}, set(), 0
            need = sum(n for sha, n, _, _ in {i[0]: i for i in imgs}.values() if sha not in self.place)
            if self.next + need > self.rows:
                if sum(n for _, n, _, _ in {i[0]: i for i in imgs}.values()) > self.rows:
                    raise VisionError(f"images: more image tokens than the pool holds ({self.rows}, --img-rows)")
                self.place, self.loaded, self.next = {}, set(), 0
            for sha, n, _, _ in imgs:
                if sha not in self.place:
                    self.place[sha] = self.next
                    self.next += n
            out, k = [], 0
            for t in prompt:
                if t == self.pad:
                    if k >= len(imgs):
                        raise VisionError("prompt has more image pads than images")
                    sha, n = imgs[k][0], imgs[k][1]
                    r = self.place[sha]
                    out += range(IMG_BASE + r, IMG_BASE + r + n)
                    k += 1
                else:
                    out.append(t)
            if k != len(imgs):
                raise VisionError(f"prompt has {k} image pads for {len(imgs)} images")
            return out

    def upload(self, eng, imgs):
        """IMG for every image of the request not yet in this engine's pool (call under the engine lock)"""
        with self.lock:
            todo = [i for i in dict((i[0], i) for i in imgs).values() if i[0] not in self.loaded]
            for sha, n, nx, ny in todo:
                path = self.enc[sha][0]
                eng.send(f"IMG {self.place[sha]} {n} {nx} {ny} {path}")
                r = eng.readline()
                if not r.startswith("OK"):
                    raise VisionError("engine: " + r)
                self.loaded.add(sha)

    def stop(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.write(b"QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except Exception:   # noqa: BLE001
            pass
