#!/usr/bin/env python3
"""Frozen long-context prompt set for the M1 indexer study (Older Model Modernisation Study).

Five prompts of about LEN tokens each, built from the repo's own prose/code corpus (kvq_corpus) so nothing is
downloaded, wrapped in the model's chat template with thinking off:
  prose      natural text, then "summarise the last section" (general attention statistics)
  code       source code, then "what does the last function do"
  needle1    one planted fact at 30% depth, question at the end
  needle4    four planted facts at 10/35/60/85% depth, one question asking for all four
  multihop   two facts that must be chained (20% and 70% depth), question needs both
Facts are inserted at paragraph boundaries, so their token spans are exact; spans are written to prompts.json.
Usage: build_prompts.py MODEL.gguf OUTDIR [--len 16384]
"""
import argparse, json, lzma, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BON = os.path.join(HERE, "..", "..", "llmasm", "bonsai")
sys.path.insert(0, BON)
import serve  # noqa: E402

N1 = ("The access code for the blue filing cabinet in room 214 is 7391.", "What is the access code for the blue filing cabinet in room 214? Answer with the number only.", ["7391"])
N4 = [("The harbour pilot on duty last Tuesday was named Oskarine Vell.", "Oskarine Vell"),
      ("The spare key to the boathouse is hidden under the third green flowerpot.", "third green flowerpot"),
      ("The expedition's emergency radio frequency is 147.825 megahertz.", "147.825"),
      ("The winning entry in the bread contest used cardamom and rye flour.", "cardamom")]
N4Q = ("Answer four questions from the document above, one per line: 1) Who was the harbour pilot on duty last Tuesday? "
       "2) Where is the spare key to the boathouse hidden? 3) What is the expedition's emergency radio frequency? "
       "4) Which spice did the winning bread contest entry use?")
MH = ("Mira Castellan was assigned locker number 482 at the research station.", "Locker 482 at the research station contains a green field notebook and a brass compass.",
      "What two items are in Mira Castellan's locker? Answer briefly.", ["notebook", "compass"])


def paras(text):
    return [p for p in text.split("\n\n") if p.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--len", type=int, default=16384)
    a = ap.parse_args()
    meta = serve.gguf_meta(a.model)
    tok = serve.Tokenizer(meta)
    tpl = serve.Template(meta)
    corp = {k: lzma.open(os.path.join(BON, "kvq_corpus", k + ".txt.xz"), "rt", encoding="utf-8").read() for k in ("prose", "code")}
    # chat wrapper: everything before the document and after the question, measured once
    probe = tpl.render([{"role": "user", "content": "\x00DOC\x00"}], add_generation_prompt=True, enable_thinking=False)
    pre_s, post_s = probe.split("\x00DOC\x00")
    os.makedirs(a.out, exist_ok=True)
    items = []

    def build(name, src, facts, question, answers):
        pre = tok.encode(pre_s, add_bos=False)
        qtoks = tok.encode("\n\n" + question + post_s, add_bos=False)
        budget = a.len - len(pre) - len(qtoks) - sum(len(tok.encode("\n\n" + f + "\n\n", add_bos=False)) for f, _ in facts)
        body, n = [], 0
        for p in paras(corp[src]):
            t = tok.encode(p + "\n\n", add_bos=False)
            if n + len(t) > budget:
                break
            body.append(t); n += len(t)
        # insert facts at their depths (paragraph boundaries)
        out, spans = list(pre), []
        cum, k = 0, 0
        fs = sorted(facts, key=lambda f: f[1])
        for t in body:
            while k < len(fs) and cum >= fs[k][1] * n:
                ft = tok.encode(fs[k][0] + "\n\n", add_bos=False)
                spans.append([len(out), len(out) + len(ft)]); out += ft; k += 1
            out += t; cum += len(t)
        while k < len(fs):
            ft = tok.encode(fs[k][0] + "\n\n", add_bos=False); spans.append([len(out), len(out) + len(ft)]); out += ft; k += 1
        qstart = len(out)
        out += qtoks
        open(os.path.join(a.out, name + ".tok"), "w").write(",".join(map(str, out)))
        items.append(dict(name=name, tokens=len(out), fact_spans=spans, question_start=qstart, answers=answers))
        print(f"{name}: {len(out)} tokens, facts at {[s[0] for s in spans]}")

    build("prose", "prose", [], "Summarise the last section of the document above in two sentences.", [])
    build("code", "code", [], "What does the last function in the code above do? Answer in one sentence.", [])
    build("needle1", "prose", [(N1[0], 0.30)], N1[1], N1[2])
    build("needle4", "prose", [(f, d) for (f, _), d in zip(N4, (0.10, 0.35, 0.60, 0.85))], N4Q, [x for _, x in N4])
    build("multihop", "prose", [(MH[0], 0.20), (MH[1], 0.70)], MH[2], MH[3])
    json.dump(dict(len=a.len, items=items), open(os.path.join(a.out, "prompts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
