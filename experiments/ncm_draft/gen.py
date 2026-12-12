"""Step 1: make self-distilled data for the draft-head experiment.

The target (verifier) model answers a mix of GSM8K and Alpaca prompts with
greedy decoding. Then one teacher-forced pass over each prompt+answer saves
  - token ids,
  - the verifier's own greedy prediction at every position (g[t] = argmax logits),
  - fused context features: hidden states of three layers (fp16),
so the draft heads can be trained and their greedy acceptance measured exactly
offline, without running the verifier again.

Usage: python gen.py --model /path/Qwen3-0.6B --out data.pt --n 384 --max-new 160
"""
import argparse, time, random
import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM


def prompts(gsm, alpaca, n, seed):
    rnd = random.Random(seed)
    g = pq.read_table(gsm).column("question").to_pylist()
    a = pq.read_table(alpaca)
    a = [i if not x else i + "\n\n" + x for i, x in zip(a.column("instruction").to_pylist(), a.column("input").to_pylist())]
    rnd.shuffle(g); rnd.shuffle(a)
    ng = int(n * 0.5)
    out = [("gsm8k", p) for p in g[:ng]] + [("alpaca", p) for p in a[: n - ng]]
    rnd.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gsm", default="/tmp/data/main/train-00000-of-00001.parquet")
    ap.add_argument("--alpaca", default="/tmp/data/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--layers", default="7,14,27")  # hidden_states index (0 = embeddings)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    dt = torch.float32 if a.device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt).to(a.device).eval()
    layers = [int(x) for x in a.layers.split(",")]
    ps = prompts(a.gsm, a.alpaca, a.n, a.seed)
    recs = []
    t0 = time.time(); ntok = 0
    for b in range(0, len(ps), a.bs):
        chunk = ps[b : b + a.bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for _, p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(a.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for i, (src, _) in enumerate(chunk):
            p = enc["input_ids"][i][enc["attention_mask"][i].bool()].tolist()
            r = out[i, plen:].tolist()
            if tok.eos_token_id in r:
                r = r[: r.index(tok.eos_token_id) + 1]
            r = [x for x in r if x != tok.pad_token_id or x == tok.eos_token_id]
            ids = torch.tensor(p + r)
            with torch.no_grad():
                o = model(ids[None].to(a.device), output_hidden_states=True)
            g = o.logits[0].argmax(-1).cpu()
            feats = torch.cat([o.hidden_states[l][0] for l in layers], -1).to(torch.float16).cpu()
            recs.append(dict(src=src, ids=ids, plen=len(p), greedy=g, feats=feats))
            ntok += len(r)
        el = time.time() - t0
        print(f"[gen] {b + len(chunk)}/{len(ps)} prompts, {ntok} answer tokens, {el:.0f}s", flush=True)
    torch.save(dict(records=recs, layers=layers, model=a.model,
                    embed=model.get_input_embeddings().weight.detach().float().cpu(),
                    norm=model.model.norm.weight.detach().float().cpu(),
                    gen_seconds=time.time() - t0), a.out)
    agree = sum(int((r["greedy"][r["plen"] - 1 : -1] == r["ids"][r["plen"] :]).sum()) for r in recs)
    print(f"[gen] done: {ntok} answer tokens; teacher-forced greedy agrees with generated text on {agree / ntok:.4f}")


if __name__ == "__main__":
    main()
