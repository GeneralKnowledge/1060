#!/usr/bin/env python3
"""Modular multimodal assistant (Experiment B, milestone 1).

Small specialists around the Bonsai engine server (bonsai serve.py, OpenAI-style API):
  spoken question -> Whisper (CPU) -> text
  image           -> SmolVLM one-shot (CPU, or GPU when the gate allows) -> text observation
  text + observations + conversation history + recalled memory -> 9B on the GPU (stays resident)
  reply           -> Kokoro (CPU), sentence by sentence while the 9B is still generating
  after the turn  -> the 9B extracts facts to remember (JSON schema), saved to memory.json

The language model only ever sees text: images and audio are compressed into short descriptions first.

    python3 assistant.py turn --image photo.jpg --audio question.wav     # one turn, writes reply wav
    python3 assistant.py repl                                             # typed turns; ':image path', ':audio path'
    python3 assistant.py script turns.json                                # scripted conversation (tests)
"""
import argparse
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpu_gate import GpuGate                                         # noqa: E402
from memory import Memory                                            # noqa: E402
from perception import Hearing, Vision, Voice, split_sentences      # noqa: E402

SYSTEM = (
    "You are a helpful voice assistant running on a small home computer. The user talks to you by voice and "
    "sometimes shows you pictures; you see a picture only through the observation written in brackets. Reply in "
    "plain spoken English: short sentences, no lists, no markdown, at most four sentences unless asked for more. "
    "If the observation does not contain what is asked, say you cannot tell from the picture.")


class LLM:
    """Minimal OpenAI-style client (stdlib). Holds the GPU gate's lock while the server generates."""

    def __init__(self, base, model="bonsai", gate=None, timeout=600):
        self.base, self.model, self.gate, self.timeout = base.rstrip("/"), model, gate, timeout

    def _post(self, body, stream):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def chat(self, messages, max_tokens=256, on_text=None, **extra):
        """(reply text, timings). on_text(delta) is called while streaming."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "stream": on_text is not None, "chat_template_kwargs": {"enable_thinking": False}, **extra}
        cm = self.gate.lock() if self.gate else _null()
        t0, first, n = time.time(), None, 0
        with cm:
            with self._post(body, stream=on_text is not None) as r:
                if on_text is None:
                    d = json.load(r)
                    text = d["choices"][0]["message"].get("content") or ""
                    n = d.get("usage", {}).get("completion_tokens", 0)
                    first = time.time()
                else:
                    parts = []
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        ch = json.loads(data)
                        for c in ch.get("choices", []):
                            delta = c.get("delta", {}).get("content")
                            if delta:
                                if first is None:
                                    first = time.time()
                                n += 1
                                parts.append(delta)
                                on_text(delta)
                    text = "".join(parts)
        t1 = time.time()
        return strip_think(text), {"llm_ttft_s": round((first or t1) - t0, 3), "llm_total_s": round(t1 - t0, 3),
                                   "llm_chunks": n}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def strip_think(t):
    if "</think>" in t:
        t = t.split("</think>")[-1]
    return t.replace("<think>", "").strip()


class Session:
    def __init__(self, a):
        os.makedirs(a.state, exist_ok=True)
        self.dir = a.state
        self.gate = GpuGate()
        self.llm = LLM(a.server, gate=self.gate)
        self.mem = Memory(os.path.join(a.state, "memory.json"))
        self.hist_path = os.path.join(a.state, "history.json")
        self.hist = json.load(open(self.hist_path)) if os.path.exists(self.hist_path) else []
        self.turn = sum(1 for m in self.hist if m["role"] == "user")
        self.hist_chars, self.max_tokens = a.history_chars, a.max_tokens
        self.hearing = Hearing(a.whisper, download_root=a.whisper_dir) if a.whisper else None
        self.vision = Vision(a.vision_bin, a.vision_model, a.vision_mmproj, device=a.vision_device,
                             gate=self.gate) if a.vision_bin else None
        self.voice = Voice(a.kokoro_model, a.kokoro_voices, voice=a.voice) if a.kokoro_model else None
        self.no_memory = a.no_memory
        if self.hearing and os.environ.get("MM_WARM", "1") == "1":   # load (and download) Whisper now, not on the first question
            threading.Thread(target=self.hearing.warm, daemon=True).start()

    def _messages(self, user_text, query):
        sys_msg = SYSTEM
        facts = self.mem.recall(query)
        if facts:
            sys_msg += "\n\nYour long-term memory (\"the user\" is the person talking to you now; use these facts):\n" + "\n".join("- " + f for f in facts)
        hist, total = [], 0
        for m in reversed(self.hist):            # newest turns first, within the character budget
            total += len(m["content"])
            if total > self.hist_chars:
                break
            hist.append(m)
        return [{"role": "system", "content": sys_msg}] + hist[::-1] + [{"role": "user", "content": user_text}], facts

    def run_turn(self, text=None, audio=None, image=None, wav_out=None, defer_memory=False, on_event=None):
        """One turn. on_event(dict), if given, gets the turn as it happens (web.py streams these to the page):
        {"type": "heard"|"observation", "text"}, {"type": "text", "delta"}, and for each spoken sentence
        {"type": "audio", "samples" (float32), "sr", "sentence", "t" (s since turn start)}. Called from two threads."""
        T0, tm = time.time(), {}
        emit = on_event or (lambda ev: None)
        self.turn += 1
        if audio is not None:
            heard, t = self.hearing.transcribe(audio)
            tm.update(t)
            text = ((text or "") + " " + heard).strip()
            emit({"type": "heard", "text": heard})
        text = text or ""
        observation = None
        if image is not None:
            observation, t = self.vision.describe(image, question=text or None)
            tm.update(t)
            emit({"type": "observation", "text": observation})
        user_text = (f"[Picture {self.turn}: {observation}]\n" if observation else "") + (text or "(no words)")
        msgs, facts = self._messages(user_text, text + " " + (observation or ""))

        # speak while generating: complete sentences go to Kokoro as soon as they arrive
        q, pieces, sr_box, tts_s, first_audio = queue.Queue(), [], [24000], [0.0], [None]

        def speaker():
            while True:
                s = q.get()
                if s is None:
                    return
                a, sr, dt = self.voice.say(s)
                if first_audio[0] is None and len(a):
                    first_audio[0] = time.time()
                pieces.append(a)
                sr_box[0] = sr
                if len(a):
                    emit({"type": "audio", "samples": a, "sr": sr, "sentence": s, "t": round(time.time() - T0, 3)})
                tts_s[0] += dt

        th = threading.Thread(target=speaker, daemon=True) if self.voice else None
        if th:
            th.start()
        buf = [""]

        def on_text(d):
            buf[0] += d
            emit({"type": "text", "delta": d})
            done, buf[0] = split_sentences(buf[0])
            if th:
                for s in done:
                    q.put(s)

        tm["llm_start_s"] = round(time.time() - T0, 3)
        reply, t = self.llm.chat(msgs, max_tokens=self.max_tokens, on_text=on_text)
        tm.update(t)
        if th:
            for s in split_sentences(buf[0], final=True)[0]:
                q.put(s)
            q.put(None)
            th.join()
            tm["tts_s"] = round(tts_s[0], 3)
            tm["first_audio_s"] = round(first_audio[0] - T0, 3) if first_audio[0] else None
            audio_out = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
            tm["reply_audio_s"] = round(len(audio_out) / sr_box[0], 2)
            if wav_out:
                import soundfile as sf
                sf.write(wav_out, audio_out, sr_box[0])
        tm["turn_s"] = round(time.time() - T0, 3)

        self.hist += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
        with open(self.hist_path, "w") as f:
            json.dump(self.hist, f, indent=1)
        self.pending = (text, user_text, reply, self.turn)
        added = [] if defer_memory else self.flush_memory(tm)
        return {"turn": self.turn, "said": None, "heard": text if audio is not None else None, "observation": observation,
                "reply": reply, "recalled": facts, "remembered": added, "timings": tm, "wav": wav_out}

    def flush_memory(self, tm=None):
        """Update long-term memory from the last turn. Called after the reply is out (web.py sends the reply
        first, so the user never waits for this)."""
        if not getattr(self, "pending", None) or self.no_memory:
            return []
        text, user_text, reply, turn = self.pending
        self.pending, added, t1 = None, [], time.time()
        if text and re.search(r"\bremember (this|that)\b|\bdon't forget\b|\bplease remember\b", text, re.I):
            # an explicit request is kept word for word, whatever the extraction below makes of it
            if self.mem.add("The user said: " + text, turn, source="explicit"):
                added.append("The user said: " + text)
        more, _ = self.mem.extract(self.llm, f"User: {user_text}\nAssistant: {reply}", turn)
        added += more
        if tm is not None:
            tm["memory_s"] = round(time.time() - t1, 3)
        return added

    def reset(self, keep_memory=True):
        self.hist = []          # the turn counter keeps counting, so picture numbers stay unique
        if os.path.exists(self.hist_path):
            os.remove(self.hist_path)
        if not keep_memory:
            self.turn = 0
            self.mem.facts = []
            self.mem.save()


def add_common(ap):
    e = os.environ.get
    ap.add_argument("--server", default=e("MM_SERVER", "http://127.0.0.1:8099"), help="OpenAI-style LLM server")
    ap.add_argument("--state", default=e("MM_STATE", os.path.expanduser("~/mm-state")), help="history + memory dir")
    ap.add_argument("--whisper", default=e("MM_WHISPER", "base.en"), help="faster-whisper model ('' = no hearing)")
    ap.add_argument("--whisper-dir", default=e("MM_WHISPER_DIR"))
    ap.add_argument("--vision-bin", default=e("MM_VISION_BIN", ""), help="llama-mtmd-cli path ('' = no vision)")
    ap.add_argument("--vision-model", default=e("MM_VISION_MODEL", ""))
    ap.add_argument("--vision-mmproj", default=e("MM_VISION_MMPROJ", ""))
    ap.add_argument("--vision-device", choices=("cpu", "gpu"), default=e("MM_VISION_DEVICE", "gpu"),
                    help="gpu (default since the 2026-12-12 laptop run showed no effect on the 9B) falls back to cpu")
    ap.add_argument("--kokoro-model", default=e("MM_KOKORO_MODEL", ""), help="kokoro .onnx ('' = no voice)")
    ap.add_argument("--kokoro-voices", default=e("MM_KOKORO_VOICES", ""))
    ap.add_argument("--voice", default=e("MM_VOICE", "af_heart"))
    ap.add_argument("--history-chars", type=int, default=6000, help="conversation history kept in the prompt")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--no-memory", action="store_true", help="skip fact extraction")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("turn")
    t.add_argument("--text")
    t.add_argument("--audio")
    t.add_argument("--image")
    t.add_argument("--out", default="reply.wav")
    r = sub.add_parser("repl")
    s = sub.add_parser("script", help="JSON list of {text?, audio?, image?}; prints one JSON line per turn")
    s.add_argument("file")
    s.add_argument("--outdir", default=".")
    s.add_argument("--fresh", action="store_true", help="start with empty history and memory")
    for p in (t, r, s):
        add_common(p)
    a = ap.parse_args()
    S = Session(a)
    if a.cmd == "turn":
        print(json.dumps(S.run_turn(a.text, a.audio, a.image, a.out), indent=1))
    elif a.cmd == "script":
        os.makedirs(a.outdir, exist_ok=True)
        if a.fresh:
            S.reset(keep_memory=False)
        turns = json.load(open(a.file))
        base = os.path.dirname(os.path.abspath(a.file))
        for i, tr in enumerate(turns, 1):
            if tr.get("reset_history"):      # new conversation; long-term memory stays
                S.reset(keep_memory=True)
            p = lambda k: os.path.join(base, tr[k]) if tr.get(k) else None   # noqa: E731
            res = S.run_turn(tr.get("text"), p("audio"), p("image"), os.path.join(a.outdir, f"reply_{i}.wav"))
            res["expect"], res["said"], res["had_image"] = tr.get("expect"), tr.get("said"), bool(tr.get("image"))
            print(json.dumps(res), flush=True)
    else:
        img = aud = None
        while True:
            try:
                line = input("you> ").strip()
            except EOFError:
                break
            if line.startswith(":image "):
                img = line[7:].strip()
                continue
            if line.startswith(":audio "):
                aud = line[7:].strip()
                line = ""
            if line == ":reset":
                S.reset()
                continue
            res = S.run_turn(line or None, aud, img, os.path.join(S.dir, f"reply_{S.turn + 1}.wav"))
            img = aud = None
            if res["observation"]:
                print("  [saw]", res["observation"])
            if res["heard"]:
                print("  [heard]", res["heard"])
            print("bot>", res["reply"])
            print("  ", res["timings"], "remembered:", res["remembered"])


if __name__ == "__main__":
    main()
