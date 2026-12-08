#!/usr/bin/env python3
"""serve27_check.py - drive bonsai_serve directly (its stdin/stdout protocol) on the 27B PTQ1_0 model.

Thread "Make the 27B practical" (2026-12-06, user choice "context first, MTP after"). Checks, in one engine start:
  A  greedy 48 tokens on the bundle's prompt with HOST-side greedy picks (GEN S: the engine sends the top 64
     logits per pass, we pick the best), so every position has its top-1 / top-2 gap; ids vs the bonsai_pascal
     reference: exact, or the first difference classed near-tie (gap < 0.1 nats, the project's rule) / genuine
  B  RESET, same prompt with GEN G (GPU argmax head): must equal A exactly (state zeroing, head kernels)
  C  prompt reuse: SEQ prompt + A's output + a follow-up must report "live" reuse; TTFT of the new part only
  D  long prompt (--long N tokens, a needle in the middle): TTFT, prompt tok/s, decode tok/s at depth, needle found
  M  with BONSAI_MTP (27B: one draft per pass): draft acceptance per GEN (A's host greedy also accepts drafts by the
     engine's rule, so both the accept and the reject path of the deferred DeltaNet update are exercised)
  E  (--ck) checkpoint restore: another prompt, then the first again must restore from a checkpoint and give A's ids
Usage: serve27_check.py MODEL CUBIN [--ctx N|auto] [--ref ids] [--long N] [--ck] [--json out.json]; the engine
environment passes through (BONSAI_PREFILL, BONSAI_KV, BONSAI_NCK, ...).
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve  # noqa: E402  (GGUF tokenizer)

PROMPT = ("The history of the printing press is a story about how ideas spread. Before Gutenberg, books in Europe were copied by hand, mostly in monasteries, and a single Bible could take a scribe more than a year. Around 1440, Johannes Gutenberg combined several existing technologies: a screw press adapted from wine and olive presses, oil-based ink, and above all movable metal type cast from an alloy of lead, tin and antimony. The result was not only faster printing but also standardised text, which mattered for scholarship, law and religion. Within fifty years printing shops had appeared in more than two hundred European cities, and millions of books were in circulation. Historians still argue about how much the press caused the Reformation, the Scientific Revolution and the rise of literacy, and how much it merely accelerated changes that were already under way. Summarise the main argument of this passage in three sentences, then give one counter-argument.")
TIE = 0.1


class Engine:
    def __init__(self, exe, model, cubin, ctx, log):
        args = [exe, model, cubin] + ([str(ctx)] if ctx else [])
        self.log = open(log, "w")
        self.t0 = time.time()
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.startup = []
        while True:
            ln = self.line()
            if ln.startswith("READY"):
                f = ln.split()
                self.V, self.ctx = int(f[1]), int(f[2])
                break
            self.startup.append(ln)
        self.load_s = time.time() - self.t0

    def line(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                self.log.flush()
                raise SystemExit(f"engine exited (code {self.p.poll()}); see {self.log.name}")
            ln = ln.rstrip("\n")
            self.log.write(ln + "\n")
            if ln.startswith("[") and getattr(self, "ctx", None):   # logs after READY
                continue
            return ln

    def send(self, s):
        self.log.write(">> " + (s if len(s) < 300 else s[:300] + "...") + "\n")
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def seq(self, toks, ck="-"):
        self.send(f"SEQ {len(toks)} {ck} " + ",".join(map(str, toks)))
        ln = self.line()
        while ln.startswith("["):
            ln = self.line()
        if not ln.startswith("OK"):
            raise SystemExit(f"SEQ failed: {ln}")
        f = ln.split()
        return int(f[1]), f[2]

    def gen(self, mode, n):
        """returns ids, gaps (S mode), DONE fields"""
        self.send(f"GEN {mode} {n} -")
        ids, gaps = [], []
        while True:
            ln = self.line()
            if ln.startswith("["):
                continue
            if ln.startswith("T"):
                ids += [int(x) for x in ln.split()[1:]]
            elif ln.startswith("S "):
                # "S T d1 .. d(T-1)" (drafts), then "K c id:logit ..." per column, "E". Host greedy: column 0's best,
                # then column c's best while the draft fed to column c equals the previous pick (the engine's own rule)
                f = ln.split(); T = int(f[1]); drafts = [int(x) for x in f[2:]]
                cands = [[] for _ in range(T)]
                while True:
                    k = self.line()
                    if k == "E":
                        break
                    if k.startswith("K "):
                        kk = k.split(); c = int(kk[1])
                        for it in kk[2:]:
                            i, v = it.split(":")
                            cands[c].append((float(v), int(i)))
                picks = []
                for c in range(T):
                    if c > 0 and drafts[c - 1] != picks[-1]:
                        break
                    cs = sorted(cands[c], key=lambda x: (-x[0], x[1]))
                    gaps.append(cs[0][0] - cs[1][0] if len(cs) > 1 else 99.0)
                    picks.append(cs[0][1])
                self.send(f"P {len(picks)} " + " ".join(map(str, picks)))
            elif ln.startswith("DONE"):
                f = ln.split()
                d = dict(n=int(f[1]), reason=f[2], prompt_new=int(f[3]), prompt_ms=float(f[4]), decode_ms=float(f[5]),
                         passes=int(f[6]), drafted=int(f[7]), accepted=int(f[8]), cached=int(f[9]))
                return ids, gaps, d
            elif ln.startswith("ERR"):
                raise SystemExit(f"GEN failed: {ln}")

    def quit(self):
        try:
            self.send("QUIT"); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def classify(ids, ref, gaps):
    d = next((i for i, (a, b) in enumerate(zip(ids, ref)) if a != b), None)
    if d is None and len(ids) == len(ref):
        return "exact", f"EXACT ({len(ids)}/{len(ref)} tokens)"
    if d is None:
        return "short", f"length differs ({len(ids)} vs {len(ref)})"
    g = gaps[d] if d < len(gaps) else None
    kind = "near-tie" if g is not None and g < TIE else "genuine"
    return kind, f"{kind.upper()}: first difference at generated token {d} (ours {ids[d]}, ref {ref[d]}, our top-1/top-2 gap {g:.3f} nats)"


def filler(tok, n_tokens):
    """repository text (docs and sources) up to about n_tokens"""
    files = []
    for root in (os.path.join(HERE, ".."), HERE):
        for dp, _, fs in os.walk(root):
            if "/." in dp or "__pycache__" in dp or "serve_results" in dp or "tweaks_data" in dp:
                continue
            files += [os.path.join(dp, f) for f in sorted(fs) if f.endswith((".md", ".py", ".c", ".h"))]
    out, n = [], 0
    for f in sorted(set(files)):
        try:
            t = open(f, encoding="utf-8").read()
        except Exception:
            continue
        k = len(tok.encode(t, add_bos=False))
        out.append(t); n += k
        if n >= n_tokens:
            break
    return "\n\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("cubin")
    ap.add_argument("--ctx", default=None, help="max_ctx (default: engine default = auto for PTQ1_0)")
    ap.add_argument("--ref", default="", help="reference generated ids (bonsai_pascal), comma separated")
    ap.add_argument("--ngen", type=int, default=48)
    ap.add_argument("--long", type=int, default=0, help="long-prompt tokens (0 = skip; capped to the context)")
    ap.add_argument("--ck", action="store_true", help="checkpoint restore check (needs BONSAI_NCK >= 1)")
    ap.add_argument("--prof", action="store_true", help="at the end: PROF (per-kernel GPU times of the decode and prefill passes; needs BONSAI_SV_PROFILE=1)")
    ap.add_argument("--log", default="serve27_engine.log"); ap.add_argument("--json", default="")
    a = ap.parse_args()
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    P = tok.encode(PROMPT, add_bos=False)
    exe = os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")
    E = Engine(exe, a.model, a.cubin, a.ctx if a.ctx and a.ctx != "default" else None, a.log)
    R = {"ctx": E.ctx, "load_s": round(E.load_s, 1), "env": {k: v for k, v in os.environ.items() if k.startswith("BONSAI_")}}
    print(f"[check] engine ready in {E.load_s:.0f} s, max_ctx {E.ctx}, env {R['env'] or '(defaults)'}")
    for ln in E.startup:
        if any(s in ln for s in ("startup", "max_ctx auto", "buffers", "tuning", "MTP layer", "RECONCILIATION", "   ", "vram ", "arena", "kv cache", "uploaded", "upload:", "prefill pass")):
            print("  " + ln)
    # A: host-greedy (S mode) with gaps
    reuse, how = E.seq(P)
    ids_s, gaps, dA = E.gen("S", a.ngen)
    R["A"] = dict(dA, ids=ids_s, min_gap=round(min(gaps), 4), seq=how)
    print(f"[check] A  host-greedy {len(ids_s)} tokens: prompt {len(P)} tok in {dA['prompt_ms']:.0f} ms (TTFT), decode {1000 * (len(ids_s) - 1) / max(dA['decode_ms'], 1):.2f} tok/s "
          f"(S mode: logits to the host every token); smallest top-2 gap {min(gaps):.3f}")
    if a.ref:
        ref = [int(x) for x in a.ref.replace(" ", ",").split(",") if x]
        kind, msg = classify(ids_s, ref, gaps)
        R["A"]["vs_ref"] = kind
        print(f"[check] A  vs bonsai_pascal: {msg}")
    # B: GPU greedy after RESET
    E.send("RESET"); E.line()
    reuse, how = E.seq(P)
    ids_g, _, dB = E.gen("G", a.ngen)
    sameB = ids_g == ids_s
    R["B"] = dict(dB, same_as_A=sameB, seq=how)
    print(f"[check] B  GPU greedy after RESET (reuse {reuse} {how}): {'IDENTICAL to A' if sameB else 'DIFFERS from A at ' + str(next((i for i, (x, y) in enumerate(zip(ids_g, ids_s)) if x != y), '?'))}; "
          f"TTFT {dB['prompt_ms']:.0f} ms ({len(P) / (dB['prompt_ms'] / 1000):.1f} prompt tok/s incl. first token), decode {1000 * (len(ids_g) - 1) / max(dB['decode_ms'], 1):.2f} tok/s")
    print(f"[check]    text: {tok.decode(ids_g)[:300]!r}")
    for k, d in (("A", dA), ("B", dB)):
        if d["drafted"]:
            print(f"[check] M  {k}: drafts accepted {d['accepted']}/{d['drafted']} ({100 * d['accepted'] / d['drafted']:.0f}%), {d['passes']} passes for {d['n']} tokens")
    # C: prompt reuse
    follow = tok.encode("\n\nNow give the passage a one-line title.", add_bos=False)
    P2 = P + ids_g + follow
    reuse, how = E.seq(P2)
    ids_c, _, dC = E.gen("G", 24)
    R["C"] = dict(dC, reuse=reuse, how=how, n=len(P2))
    okC = how == "live" and reuse >= len(P) + len(ids_g) - 1
    print(f"[check] C  prompt reuse: {'OK' if okC else 'NOT REUSED'} ({reuse} of {len(P2)} tokens reused, {how}); new part {dC['prompt_new']} tok, TTFT {dC['prompt_ms']:.0f} ms, "
          f"decode {1000 * (len(ids_c) - 1) / max(dC['decode_ms'], 1):.2f} tok/s; text {tok.decode(ids_c)[:120]!r}")
    # E: checkpoint restore
    if a.ck:
        other = tok.encode("Explain in two sentences why the sky is blue.", add_bos=False)
        E.seq(other); E.gen("G", 8)
        reuse, how = E.seq(P)
        ids_e, _, dE = E.gen("G", a.ngen)
        R["E"] = dict(dE, reuse=reuse, how=how, same_as_A=ids_e == ids_s)
        print(f"[check] E  checkpoint restore: reuse {reuse} ({how}); ids {'IDENTICAL to A' if ids_e == ids_s else 'DIFFER from A'}")
    # F: what an agent conversation does: a checkpoint requested mid-prompt (odd position, like an assistant header),
    # then a new prompt that shares only that prefix and adds ~60 tokens (batched prefill after the restore); its ids
    # must equal a fresh run of the same prompt after RESET
    if a.ck:
        k = len(P) // 2 | 1
        # RESET first: otherwise P restores from E's checkpoint at len(P) - 1, which is past k, so k is never saved
        E.send("RESET"); E.line()
        E.seq(P, ck=str(k)); E.gen("G", 8)
        Y = P[:k] + tok.encode(" (A side note: list three practical consequences of cheap printing for ordinary readers, "
                                "each in one short sentence, before going on.)", add_bos=False) + P[k:k + 20]
        reuse, how = E.seq(Y)
        ids_f, _, dF = E.gen("G", 32)
        E.send("RESET"); E.line()
        E.seq(Y)
        ids_fr, _, _ = E.gen("G", 32)
        okF = how == "checkpoint" and reuse == k and ids_f == ids_fr
        R["F"] = dict(dF, reuse=reuse, how=how, k=k, n=len(Y), same_as_fresh=ids_f == ids_fr)
        print(f"[check] F  mid-prompt checkpoint (pos {k}) + {len(Y) - k} new tokens: reuse {reuse} ({how}); ids "
              f"{'IDENTICAL to a fresh run' if ids_f == ids_fr else 'DIFFER from a fresh run'}; TTFT {dF['prompt_ms']:.0f} ms -> {'PASS' if okF else 'FAIL'}")
    # D: long prompt with a needle
    if a.long:
        n = min(a.long, E.ctx - 128)
        needle = "Important: the secret launch code for the lighthouse project is 4817-KESTREL."
        body = filler(tok, n)
        bt = tok.encode(body, add_bos=False)
        q = tok.encode("\n\nQuestion: what is the secret launch code for the lighthouse project? Answer: the secret launch code is", add_bos=False)
        nt = tok.encode("\n" + needle + "\n", add_bos=False)
        room = n - len(q) - len(nt)
        bt = bt[:room]
        cut = int(len(bt) * 0.4)
        L = bt[:cut] + nt + bt[cut:] + q
        E.send("RESET"); E.line()
        reuse, how = E.seq(L)
        ids_d, _, dD = E.gen("G", 16)
        txt = tok.decode(ids_d)
        found = "4817" in txt
        pre_s = dD["prompt_ms"] / 1000
        R["D"] = dict(dD, n=len(L), found=found, text=txt)
        print(f"[check] D  long prompt {len(L)} tokens (ctx {E.ctx}): TTFT {pre_s:.1f} s ({len(L) / pre_s:.1f} tok/s), decode at depth "
              f"{1000 * (len(ids_d) - 1) / max(dD['decode_ms'], 1):.2f} tok/s; needle {'FOUND' if found else 'NOT found'}: {txt[:80]!r}")
    if a.prof:
        E.send("PROF")
        R["prof"] = []
        while True:
            ln = E.p.stdout.readline()
            if not ln:
                break
            ln = ln.rstrip("\n"); E.log.write(ln + "\n")
            if ln.startswith("[prof]"):
                print("  " + ln); R["prof"].append(ln)
            if ln.startswith("OK prof") or ln.startswith("ERR"):
                print("  " + ln); break
    E.quit()
    if a.json:
        json.dump(R, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
