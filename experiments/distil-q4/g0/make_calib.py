#!/usr/bin/env python3
"""Turn the teacher's DEV-tier replies into chat-formatted text files for llama-imatrix, one file per task group.

Only dev items (never eval) feed the expert statistics, so any expert selection made from them can be scored on
the frozen eval set without leakage.  python3 make_calib.py GEN.jsonl ITEMS_DIR OUT_DIR
Groups: maths (gsm8k, math500), code (mbppplus), stem (mmlupro_stem), knowledge (mmlupro_know, trivia), all.
"""
import json
import sys
from pathlib import Path

import tasks  # capability benchmark (PYTHONPATH)

GROUPS = {"maths": ("gsm8k", "math500"), "code": ("mbppplus",), "stem": ("mmlupro_stem",),
          "knowledge": ("mmlupro_know", "trivia")}


def main():
    gen, items, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    byid = {}
    for f in items.glob("*.dev.jsonl"):
        t = f.name.split(".")[0]
        for line in open(f):
            it = json.loads(line)
            byid[(t, it["id"])] = it
    texts = {g: [] for g in GROUPS}
    for line in open(gen):
        r = json.loads(line)
        it = byid.get((r["task"], r["id"]))
        if it is None or r.get("finish") == "error" or not r.get("text"):
            continue
        g = next((k for k, v in GROUPS.items() if r["task"] in v), None)
        if g:
            texts[g].append(f"<|im_start|>user\n{tasks.TASKS[r['task']][0](it)}<|im_end|>\n"
                            f"<|im_start|>assistant\n{r['text']}<|im_end|>\n")
    for g, xs in texts.items():
        (out / f"{g}.txt").write_text("".join(xs))
        print(f"{g}: {len(xs)} samples, {sum(map(len, xs)) / 1e3:.0f} K chars")
    (out / "all.txt").write_text("".join(x for xs in texts.values() for x in xs))


if __name__ == "__main__":
    main()
