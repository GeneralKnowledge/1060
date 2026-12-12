#!/usr/bin/env python3
"""Test inputs for the assistant: a picture with known content, and spoken questions made with Kokoro
(a different voice from the assistant's), so the test exercises real speech recognition.

    python3 make_fixtures.py OUTDIR --kokoro-model M --kokoro-voices V

Writes OUTDIR/scene.png, OUTDIR/q*.wav (16 kHz) and OUTDIR/turns.json. The picture needs Pillow; without it,
the committed fixtures/scene.png is copied.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Turn 4 starts a new conversation: its answer must come from long-term memory, not from the history.
TURNS = [
    {"image": "scene.png", "say": "What can you see in this picture?",
     "expect": {"any": ["red", "blue", "bus", "42", "sign", "car", "house"]}},
    {"say": "My name is Sam, and I keep my green bicycle next to that bus stop. Please remember that.",
     "expect": {"memory_any": ["sam", "bicycle", "bike"]}},
    {"say": "What number was written on the sign in the picture?", "expect": {"any": ["42", "forty-two", "forty two"]}},
    {"reset_history": True, "say": "Do you remember my name, and where I keep my bicycle?",
     "expect": {"any": ["sam"], "recall_any": ["sam"]}},
]


def draw_scene(path):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (640, 480), (135, 206, 235))           # sky
    d = ImageDraw.Draw(im)
    d.rectangle([0, 340, 640, 480], fill=(90, 90, 90))           # road
    d.rectangle([40, 160, 260, 340], fill=(200, 30, 30))         # red house
    d.polygon([(30, 160), (150, 80), (270, 160)], fill=(120, 60, 20))
    d.rectangle([120, 260, 170, 340], fill=(80, 40, 10))         # door
    d.rectangle([330, 300, 560, 360], fill=(30, 60, 200))        # blue car
    d.ellipse([350, 340, 400, 390], fill=(20, 20, 20))
    d.ellipse([490, 340, 540, 390], fill=(20, 20, 20))
    d.rectangle([585, 150, 595, 340], fill=(60, 60, 60))         # sign post
    d.rectangle([440, 90, 630, 170], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    try:
        font = ImageFont.load_default(size=44)
    except TypeError:
        font = ImageFont.load_default()
    d.text((458, 105), "BUS 42", fill=(0, 0, 0), font=font)
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--kokoro-model", required=True)
    ap.add_argument("--kokoro-voices", required=True)
    ap.add_argument("--voice", default="am_michael")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    png = os.path.join(a.outdir, "scene.png")
    try:
        draw_scene(png)
    except ImportError:
        shutil.copy(os.path.join(HERE, "fixtures", "scene.png"), png)
    sys.path.insert(0, HERE)
    import soundfile as sf
    from perception import Voice, load_audio_16k
    v = Voice(a.kokoro_model, a.kokoro_voices, voice=a.voice)
    out = []
    for i, t in enumerate(TURNS, 1):
        samples, sr, _ = v.say(t["say"])
        wav = f"q{i}.wav"
        sf.write(os.path.join(a.outdir, wav), load_audio_16k(samples, sr), 16000)
        tr = {k: t[k] for k in ("image", "reset_history", "expect") if k in t}
        tr["audio"], tr["said"] = wav, t["say"]
        out.append(tr)
    with open(os.path.join(a.outdir, "turns.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("fixtures in", a.outdir)


if __name__ == "__main__":
    main()
