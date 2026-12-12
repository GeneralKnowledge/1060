"""Perception and speech specialists around the Bonsai server (Experiment B).

Each specialist is small and loads only when used:
  Hearing  faster-whisper (CPU, int8). Loaded on first use, freed after IDLE_UNLOAD_S without use.
  Vision   llama.cpp's llama-mtmd-cli with SmolVLM-500M, run as a one-shot process per image, so it holds no
           memory between images. device "cpu" (default) or "gpu": GPU runs only under the GPU gate (lock +
           free-VRAM check) and falls back to CPU when the 9B leaves too little room.
  Voice    Kokoro-82M through kokoro-onnx (CPU, int8 model). Stays loaded (~0.3 GB RAM): it speaks every turn.
"""
import os
import re
import subprocess
import threading
import time

import numpy as np

from gpu_gate import GpuGate

IDLE_UNLOAD_S = float(os.environ.get("MM_IDLE_UNLOAD_S", "120"))


def load_audio_16k(path_or_array, sr=None):
    """Mono float32 at 16 kHz from a WAV/FLAC path or an array (+ its sample rate)."""
    if isinstance(path_or_array, (str, bytes, os.PathLike)):
        import soundfile as sf
        x, sr = sf.read(path_or_array, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    else:
        x = np.asarray(path_or_array, dtype=np.float32)
    if sr != 16000 and len(x):
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


class Hearing:
    """Speech to text. faster-whisper on CPU; a watcher thread drops the model after IDLE_UNLOAD_S without speech."""

    def __init__(self, model="base.en", threads=None, download_root=None, idle_s=IDLE_UNLOAD_S):
        self.name, self.threads, self.root = model, threads or max(1, (os.cpu_count() or 4) // 2), download_root
        self.m, self.last_use, self.lock, self.idle_s = None, 0.0, threading.Lock(), idle_s
        self.loads = self.unloads = 0
        self.watcher = None

    def _model(self):
        if self.m is None:
            from faster_whisper import WhisperModel
            self.m = WhisperModel(self.name, device="cpu", compute_type="int8", cpu_threads=self.threads,
                                  download_root=self.root)
            self.loads += 1
            if self.watcher is None:
                self.watcher = threading.Thread(target=self._watch, daemon=True)
                self.watcher.start()
        return self.m

    def warm(self):
        with self.lock:
            self._model()
            self.last_use = time.time()

    def _watch(self):
        while True:
            time.sleep(min(10.0, max(0.05, self.idle_s / 4)))
            self.unload_if_idle()

    def unload_if_idle(self, now=None):
        """Drop the model if nothing was transcribed for idle_s. Returns True if it was dropped."""
        with self.lock:
            if self.m is not None and (now or time.time()) - self.last_use > self.idle_s:
                self.m = None
                self.unloads += 1
                return True
        return False

    def transcribe(self, audio, sr=None):
        x = load_audio_16k(audio, sr)
        with self.lock:
            t0 = time.time()
            loaded = self.m is not None
            segs, _info = self._model().transcribe(x, beam_size=1, language="en", vad_filter=True)
            text = " ".join(s.text.strip() for s in segs).strip()
            self.last_use = time.time()
        return text, {"asr_s": round(time.time() - t0, 3), "audio_s": round(len(x) / 16000, 2),
                      "asr_cold": not loaded}


class Vision:
    """Image to text with a small VLM run once per image (llama-mtmd-cli). Nothing stays resident."""

    PROMPT = ("Describe this image for someone who cannot see it: the scene, the main objects and people, "
              "colours, and any readable text. Be factual and brief.")

    def __init__(self, bin_path, model, mmproj, device="cpu", gpu_need_mb=900, threads=None, max_tokens=160,
                 gate=None):
        self.bin, self.model, self.mmproj = bin_path, model, mmproj
        self.device, self.need, self.max_tokens = device, gpu_need_mb, max_tokens
        self.threads = threads or (os.cpu_count() or 4)
        self.gate = gate or GpuGate()

    def _run(self, image, prompt, ngl):
        cmd = [self.bin, "-m", self.model, "--mmproj", self.mmproj, "--image", image, "-p", prompt,
               "-n", str(self.max_tokens), "--temp", "0", "-t", str(self.threads), "-ngl", str(ngl)]
        if ngl == 0:
            cmd += ["--no-mmproj-offload"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"vision failed ({r.returncode}): {r.stderr[-400:]}")
        return r.stdout.strip()

    def describe(self, image, question=None):
        prompt = self.PROMPT
        if question:
            prompt += f" If it helps answer this question, mention the relevant details: {question}"
        t0, used = time.time(), "cpu"
        if self.device == "gpu":
            with self.gate.lease(self.need, who="vision") as ok:
                if ok:
                    used = "gpu"
                    text = self._run(image, prompt, 99)
            if used != "gpu":
                text = self._run(image, prompt, 0)
                used = "cpu (gpu gate: " + self.gate.last_reason + ")"
        else:
            text = self._run(image, prompt, 0)
        return clean_vlm(text), {"vision_s": round(time.time() - t0, 3), "vision_device": used}


def clean_vlm(t):
    t = re.sub(r"<\|?end[^>]*>|<end_of_utterance>", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    cut = max(t.rfind(". "), t.rfind("! "), t.rfind("? "), t.rfind("."))
    return t[:cut + 1] if cut > len(t) // 2 else t     # drop a sentence cut off by the token limit


class Voice:
    """Text to speech with Kokoro on CPU."""

    def __init__(self, model, voices, voice="af_heart", speed=1.0):
        from kokoro_onnx import Kokoro
        t0 = time.time()
        self.k, self.voice, self.speed = Kokoro(model, voices), voice, speed
        self.load_s = round(time.time() - t0, 3)
        self.lock = threading.Lock()

    def say(self, text):
        """(float32 samples, sample rate, seconds spent)."""
        text = speakable(text)
        if not text:
            return np.zeros(0, np.float32), 24000, 0.0
        with self.lock:
            t0 = time.time()
            a, sr = self.k.create(text, voice=self.voice, speed=self.speed, lang="en-us")
            return a.astype(np.float32), sr, time.time() - t0


def speakable(t):
    """Strip markdown and symbols a voice should not read out."""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"[*_#`>|]+", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(buf, final=False):
    """(complete sentences, remainder) of streamed text, so speech can start before the reply ends."""
    parts = SENT_END.split(buf)
    if final:
        return [p for p in parts if p.strip()], ""
    return [p for p in parts[:-1] if p.strip()], parts[-1]
