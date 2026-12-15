#!/usr/bin/env python3
"""OpenAI-compatible HTTP server around the no-CUDA Bonsai engine (bonsai_serve). Standard library only
(jinja2 is used for the GGUF's chat template when installed, else a built-in Qwen ChatML template).

    python3 serve.py --model Ternary-Bonsai-2-9B-Q2_0.gguf --mtp Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf \
        --ctx 32768 --port 8099

Endpoints: POST /v1/chat/completions (stream or not; temperature/top_p/top_k/min_p/seed, stop, max_tokens,
response_format json_schema / json_object, chat_template_kwargs.enable_thinking), GET /v1/models, GET /health,
and llama-server style helpers POST /tokenize, /detokenize, /apply-template (used by the tests).
One request at a time (one slot); a request reuses the longest token prefix still cached by the engine.
Throughput mode (--agents N, 1..16, opt-in): N requests run at once, decoded together over one copy of the
weights (no MTP). Each request takes a free agent (preferring the one whose last conversation it continues, so
only the new tokens are processed); system prompts are snapshotted in a shared prefix cache. Judge it by total
tok/s across requests: one request alone is as fast as the default path without MTP.
K/V memory in throughput mode comes in two layouts. Contiguous (default): every agent owns K/V for its whole
--agent-ctx from the start, so any agent can always grow to --agent-ctx, and agents x context is bounded by VRAM.
Paged (BONSAI_AGENT_PAGED=1, which `--mode` sets when the profile picked it): agents share one pool of 32-token
blocks; --agent-ctx is then the most one conversation may use, a request reserves prompt + max_tokens blocks when
it starts (a running generation never loses its K/V), and if the pool is short the request waits, oldest first,
while idle agents' cached conversations are freed (their next turn re-reads its history). The engine's log line
"paged K/V: ... pool N blocks = T tokens" gives the pool; T / agents is what each gets when all are long at once.
"""
import argparse
import codecs
import functools
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vision"))
import vision as vis  # noqa: E402  (image input, --mmproj)
# Greedy requests with a JSON schema use GEN C (argmax per column + adaptive drafts) instead of GEN S (top-64
# candidates of every column, fixed 2 drafts). Same tokens by construction: the host's greedy pick is the first
# schema-valid candidate in logit order, i.e. the argmax when valid. Default since the 2026-12-08 A/B
# (json_runs/20261208T0247Z, db47f3c): 6/6 texts identical to GEN S, 73.2 vs 61.2 tok/s (= no schema 73.2;
# fork llama-server 59.4). BONSAI_JSON_GREEDY=0 reverts to GEN S.
JSON_GREEDY = os.environ.get("BONSAI_JSON_GREEDY", "1") == "1"
JSON_DEBUG = int(os.environ.get("BONSAI_JSON_DEBUG") or 0)
TRACE = open(os.environ["BONSAI_SERVE_TRACE"], "a") if os.environ.get("BONSAI_SERVE_TRACE") else None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ GGUF metadata (tokenizer, template)
def gguf_meta(path, want_prefixes=("tokenizer.", "general.", "qwen35.context_length")):
    with open(path, "rb") as f:
        hdr = f.read(24)
        if hdr[:4] != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        _ver, _nt, nkv = struct.unpack_from("<IQQ", hdr, 4)
        data = f.read(64 << 20)   # metadata of these models is ~10 MB
    p = 0
    scal = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rd(fmt):
        nonlocal p
        v = struct.unpack_from(fmt, data, p)[0]
        p += struct.calcsize(fmt)
        return v

    def rd_str():
        nonlocal p
        n = struct.unpack_from("<Q", data, p)[0]
        p += 8
        s = data[p:p + n]
        p += n
        return s

    def rd_val(t, keep):
        nonlocal p
        if t == 8:
            s = rd_str()
            return s.decode("utf-8", "replace") if keep else None
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            if et == 8:
                out = []
                for _ in range(n):
                    m = struct.unpack_from("<Q", data, p)[0]
                    if keep:
                        out.append(data[p + 8:p + 8 + m].decode("utf-8", "replace"))
                    p += 8 + m
                return out if keep else None
            sz = struct.calcsize(scal[et])
            if keep:
                vals = list(struct.unpack_from("<%d%s" % (n, scal[et][1]), data, p))
                p += n * sz
                return vals
            p += n * sz
            return None
        return rd(scal[t])

    meta = {}
    for _ in range(nkv):
        k = rd_str().decode()
        t = rd("<I")
        keep = k.startswith(want_prefixes)
        v = rd_val(t, keep)
        if keep:
            meta[k] = v
    return meta


# ------------------------------------------------------------------ tokenizer (byte-level BPE, Qwen pre-tokenizer)
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _ws(c):   # regex \s (Unicode White_Space): str.isspace() minus the \x1c-\x1f separators
    return c.isspace() and c not in "\x1c\x1d\x1e\x1f"


@functools.lru_cache(maxsize=65536)
def _cat(c):
    return unicodedata.category(c)[0]


class Tokenizer:
    def __init__(self, meta):
        self.tokens = meta["tokenizer.ggml.tokens"]
        types = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        merges = meta.get("tokenizer.ggml.merges") or []
        self.ranks = {}
        for i, m in enumerate(merges):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = i
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.pre = meta.get("tokenizer.ggml.pre", "qwen2")
        self.marks_are_letters = self.pre in ("qwen35",)
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.special = {self.tokens[i]: i for i, t in enumerate(types) if t in (3, 4)}
        self.special_ids = set(self.special.values())
        alts = sorted(self.special, key=len, reverse=True)
        self.special_re = re.compile("|".join(re.escape(s) for s in alts)) if alts else None
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", False))
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.cache = {}
        self.tbytes = [None] * len(self.tokens)

    # pre-tokenizer: the qwen2 / qwen35 regex, hand-coded (Python's re has no \p{..})
    #   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
    #    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+          (qwen2: no \p{M})
    def pretokenize(self, s):
        out = []
        i, n = 0, len(s)
        M = self.marks_are_letters

        def is_lm(c):
            k = _cat(c)
            return k == "L" or (M and k == "M")

        def is_punct(c):   # [^\s\p{L}\p{M}\p{N}]  (qwen2: [^\s\p{L}\p{N}])
            if _ws(c):
                return False
            k = _cat(c)
            return not (k == "L" or k == "N" or (M and k == "M"))

        while i < n:
            c = s[i]
            if c == "'" and i + 1 < n:
                t2 = s[i + 1:i + 3].lower()
                if t2 in ("re", "ve", "ll"):
                    out.append(s[i:i + 3]); i += 3; continue
                if t2[:1] in ("s", "t", "m", "d"):
                    out.append(s[i:i + 2]); i += 2; continue
            k = _cat(c)
            if k != "L" and k != "N" and c not in "\r\n" and i + 1 < n and is_lm(s[i + 1]):
                j = i + 1
                while j < n and is_lm(s[j]):
                    j += 1
                out.append(s[i:j]); i = j; continue
            if is_lm(c):
                j = i
                while j < n and is_lm(s[j]):
                    j += 1
                out.append(s[i:j]); i = j; continue
            if k == "N":
                out.append(c); i += 1; continue
            j = i + 1 if c == " " else i
            if j < n and is_punct(s[j]):
                while j < n and is_punct(s[j]):
                    j += 1
                while j < n and s[j] in "\r\n":
                    j += 1
                out.append(s[i:j]); i = j; continue
            if _ws(c):
                e = i
                while e < n and _ws(s[e]):
                    e += 1
                last_nl = -1
                for q in range(e - 1, i - 1, -1):
                    if s[q] in "\r\n":
                        last_nl = q
                        break
                if last_nl >= 0:
                    out.append(s[i:last_nl + 1]); i = last_nl + 1; continue
                if e == n or e - i == 1:
                    out.append(s[i:e]); i = e; continue
                out.append(s[i:e - 1]); i = e - 1; continue
            out.append(c); i += 1
        return out

    def bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        ranks = self.ranks
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi < 0:
                break
            parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
        ids = []
        for p in parts:
            t = self.vocab.get(p)
            if t is None:   # should not happen with byte-level BPE: fall back to single bytes
                ids.extend(self.vocab[ch] for ch in p)
            else:
                ids.append(t)
        if len(self.cache) < 200000:
            self.cache[word] = ids
        return ids

    def encode_plain(self, text):
        ids = []
        for w in self.pretokenize(text):
            ids.extend(self.bpe("".join(self.b2u[b] for b in w.encode("utf-8"))))
        return ids

    def encode(self, text, special=True, add_bos=None):
        ids = []
        if (self.add_bos if add_bos is None else add_bos) and self.bos is not None:
            ids.append(self.bos)
        if not special or not self.special_re:
            return ids + self.encode_plain(text)
        pos = 0
        for m in self.special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self.encode_plain(text[pos:m.start()]))
            ids.append(self.special[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(self.encode_plain(text[pos:]))
        return ids

    def token_bytes(self, t):
        b = self.tbytes[t]
        if b is None:
            s = self.tokens[t]
            if t in self.special_ids:
                b = s.encode()
            else:
                b = bytes(self.u2b.get(ch, 63) for ch in s)
            self.tbytes[t] = b
        return b

    def decode(self, ids):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", "replace")


def template_args(body):
    """Messages and template kwargs from a request body. "tools" (OpenAI format) goes to the chat template, which
    renders the model's own tool format; assistant tool_calls with JSON-string arguments become dicts (the Qwen3.5
    template iterates arguments|items). Output is not parsed server-side: the reply text carries <tool_call> blocks."""
    kw = dict(body.get("chat_template_kwargs") or {})
    if body.get("tools"):
        kw["tools"] = body["tools"]
    msgs = []
    for m in body.get("messages") or []:
        if isinstance(m, dict) and m.get("tool_calls"):
            m = dict(m)
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                f = tc.get("function", tc)
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except json.JSONDecodeError:
                        f["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        msgs.append(m)
    return msgs, kw


# ------------------------------------------------------------------ chat template
FALLBACK_NOTE = "built-in Qwen ChatML template"


FALLBACK_TOOLS = ("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
                  "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                  "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                  "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
                  "specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> "
                  "XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function "
                  "call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
                  "answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                  "</IMPORTANT>")


def _fallback_tool_calls(content, tool_calls):
    out = ""
    for i, tc in enumerate(tool_calls or []):
        f = tc.get("function", tc)
        sep = ("\n\n" if content.strip() else "") if i == 0 else "\n"
        out += f"{sep}<tool_call>\n<function={f.get('name')}>\n"
        for k, v in (f.get("arguments") or {}).items():
            v = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
            out += f"<parameter={k}>\n{v}\n</parameter>\n"
        out += "</function>\n</tool_call>"
    return out


def render_fallback(messages, add_generation_prompt=True, enable_thinking=True, tools=None, **_):
    """Qwen3-style ChatML: system first, reasoning stripped from earlier assistant turns, thinking switch.
    With tools: the Qwen3.5 tools block in the system turn and <function=...> tool calls (its own template's form)."""
    out = []
    if tools:
        sysc = messages[0].get("content") or "" if messages and messages[0].get("role") == "system" else ""
        if isinstance(sysc, list):
            sysc = "".join(p.get("text", "") for p in sysc if isinstance(p, dict))
        block = "# Tools\n\nYou have access to the following functions:\n\n<tools>" + "".join(
            "\n" + json.dumps(t, ensure_ascii=False) for t in tools) + "\n</tools>" + FALLBACK_TOOLS
        out.append(f"<|im_start|>system\n{block}" + (f"\n\n{sysc.strip()}" if sysc.strip() else "") + "<|im_end|>\n")
        if messages and messages[0].get("role") == "system":
            messages = messages[1:]
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for i, m in enumerate(messages):
        role, content = m.get("role"), m.get("content") or ""
        if isinstance(content, list):   # image parts (vision.strip_images: {"type": "image"}) -> the Qwen3.5 template's vision pad
            content = "".join(("<|vision_start|><|image_pad|><|vision_end|>" if p.get("type") == "image" else p.get("text", ""))
                              for p in content if isinstance(p, dict))
        if role == "assistant":
            reasoning = m.get("reasoning_content") or ""
            if "</think>" in content:
                reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                content = content.split("</think>")[-1].lstrip("\n")
            calls = _fallback_tool_calls(content, m.get("tool_calls"))
            if i > last_user and reasoning:
                out.append(f"<|im_start|>assistant\n<think>\n{reasoning.strip()}\n</think>\n\n{content.lstrip()}{calls}<|im_end|>\n")
            else:
                out.append(f"<|im_start|>assistant\n{content}{calls}<|im_end|>\n")
        elif role == "tool":   # consecutive tool results share one user turn (as the Qwen3.5 template does)
            prev = messages[i - 1].get("role") if i else None
            nxt = messages[i + 1].get("role") if i + 1 < len(messages) else None
            out.append(("<|im_start|>user" if prev != "tool" else "") + f"\n<tool_response>\n{content}\n</tool_response>"
                       + ("<|im_end|>\n" if nxt != "tool" else ""))
        else:
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if enable_thinking is False:
            out.append("<think>\n\n</think>\n\n")
    return "".join(out)


class Template:
    def __init__(self, meta, force_fallback=False):
        self.src = meta.get("tokenizer.chat_template")
        self.jt = None
        self.kind = FALLBACK_NOTE
        if self.src and not force_fallback:
            try:
                import jinja2
                from jinja2.sandbox import ImmutableSandboxedEnvironment

                def raise_exception(msg):
                    raise jinja2.exceptions.TemplateError(msg)

                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
                env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: \
                    json.dumps(x, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
                env.globals["raise_exception"] = raise_exception
                env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
                self.jt = env.from_string(self.src)
                self.kind = "GGUF chat template (jinja2)"
            except ImportError:
                self.kind = FALLBACK_NOTE + " (jinja2 not installed)"
            except Exception as e:   # noqa: BLE001 - any template error: use the fallback
                self.kind = FALLBACK_NOTE + f" (GGUF template failed to load: {e})"

    def render(self, messages, add_generation_prompt=True, **kw):
        if self.jt is not None:
            return self.jt.render(messages=messages, add_generation_prompt=add_generation_prompt, bos_token="",
                                  eos_token="<|im_end|>", **kw)
        return render_fallback(messages, add_generation_prompt=add_generation_prompt, **kw)


# ------------------------------------------------------------------ JSON-schema prefix checker (constrained decoding)
class JsonState:
    """Character-level pushdown checker: is the text so far a prefix of a JSON value matching the schema?
    Supports object (properties in schema order, required), string (maxLength, enum/const), number, integer,
    enum/const of numbers, booleans, null (alone or mixed with strings: exact JSON spelling),
    boolean, null, array (items), enum of strings, and untyped values. Whitespace between tokens is capped."""
    WS_MAX = 20

    def __init__(self, schema):
        self.stack = [{"t": "V", "s": schema or {}}]
        self.done = False
        self.ws = 0

    def clone(self):
        c = JsonState.__new__(JsonState)
        c.stack = [dict(f) for f in self.stack]
        c.done, c.ws = self.done, self.ws
        return c

    def in_free_string(self):
        if not self.stack:
            return False
        f = self.stack[-1]
        return f["t"] == "S" and not f["key"] and f["opts"] is None and f["esc"] == 0

    @staticmethod
    def _kinds(s):
        if "enum" in s or "const" in s:
            vals = s["enum"] if "enum" in s else [s["const"]]
            return {"string"} if all(isinstance(v, str) for v in vals) else None
        t = s.get("type")
        if t is None:
            if "properties" in s:
                return {"object"}
            return None   # anything
        return set(t) if isinstance(t, list) else {t}

    def _value_done(self):
        self.stack.pop()
        if not self.stack:
            self.done = True
            return
        p = self.stack[-1]
        if p["t"] == "O":
            p["st"] = "comma"
        elif p["t"] == "A":
            p["st"] = "comma"
            p["n"] += 1

    def _obj_allowed(self, f):
        s = f["s"]
        props = list(s.get("properties", {}))
        if not props:
            return None   # any key
        req = set(s.get("required", []))
        out = []
        for j in range(f["idx"], len(props)):
            out.append(props[j])
            if props[j] in req:
                break
        return out

    def _obj_can_close(self, f):
        s = f["s"]
        props = list(s.get("properties", {}))
        req = set(s.get("required", []))
        return not any(p in req for p in props[f["idx"]:])

    def _start_value(self, c, s):
        if ("enum" in s or "const" in s) and self._kinds(s) is None:
            vals = s["enum"] if "enum" in s else [s["const"]]
            if not any(isinstance(v, (list, dict)) for v in vals):
                opts = [json.dumps(v, ensure_ascii=False) for v in vals]
                if not any(o.startswith(c) for o in opts):
                    return False
                self.stack[-1] = {"t": "E", "buf": c, "opts": opts}
                self._enum_check_end()
                return True
        kinds = self._kinds(s)
        ok = lambda k: kinds is None or k in kinds  # noqa: E731
        if c == '"' and ok("string"):
            opts = None
            if "enum" in s or "const" in s:
                opts = list(s["enum"] if "enum" in s else [s["const"]])
            self.stack[-1] = {"t": "S", "s": s, "buf": "", "esc": 0, "n": 0, "key": False, "opts": opts}
            return True
        if c == "{" and ok("object"):
            self.stack[-1] = {"t": "O", "s": s, "st": "start", "idx": 0, "key": None}
            return True
        if c == "[" and ok("array"):
            self.stack[-1] = {"t": "A", "s": s, "st": "start", "n": 0}
            return True
        if (c == "-" or c.isdigit()) and (ok("number") or ok("integer")):
            self.stack[-1] = {"t": "N", "buf": c, "int": kinds is not None and "number" not in kinds}
            return True
        for lit, k in (("true", "boolean"), ("false", "boolean"), ("null", "null")):
            if c == lit[0] and ok(k):
                self.stack[-1] = {"t": "L", "rem": lit[1:]}
                return True
        return False

    _num_prefix = re.compile(r"-?(0|[1-9][0-9]*)?(\.[0-9]*)?([eE][+-]?[0-9]*)?\Z")
    _num_full = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?\Z")

    def feed(self, c):
        if self.done:
            return False
        f = self.stack[-1]
        t = f["t"]
        if t == "S":
            if f["esc"]:
                if f["esc"] == 1:
                    if c == "u":
                        f["esc"] = 2
                        return True
                    if c not in '"\\/bfnrt':
                        return False
                    f["esc"] = 0
                else:
                    if c not in "0123456789abcdefABCDEF":
                        return False
                    f["esc"] = f["esc"] + 1 if f["esc"] < 5 else 0
                    if f["esc"]:
                        return True
                f["n"] += 1
                return self._str_len_ok(f)
            if c == "\\":
                if f["opts"] is not None or f["key"]:
                    return False   # keep keys / enums literal
                f["esc"] = 1
                return True
            if c == '"':
                if f["opts"] is not None and f["buf"] not in f["opts"]:
                    return False
                if f["key"]:
                    o = self.stack[-2]
                    allowed = self._obj_allowed(o)
                    if allowed is not None:
                        if f["buf"] not in allowed:
                            return False
                        o["idx"] = list(o["s"]["properties"]).index(f["buf"]) + 1
                    o["key"] = f["buf"]
                    o["st"] = "colon"
                    self.stack.pop()
                    self.ws = 0
                    return True
                self._value_done()
                self.ws = 0
                return True
            if ord(c) < 0x20:
                return False
            f["n"] += 1
            if f["opts"] is not None or f["key"]:
                f["buf"] += c
                cands = f["opts"] if f["opts"] is not None else self._obj_allowed(self.stack[-2])
                if cands is not None and not any(o.startswith(f["buf"]) for o in cands):
                    return False
            return self._str_len_ok(f)
        if t == "N":
            if c in "0123456789-+.eE":
                b = f["buf"] + c
                if f["int"] and c in ".eE+":
                    return False
                if not self._num_prefix.match(b):
                    return False
                f["buf"] = b
                return True
            if not self._num_full.match(f["buf"]):
                return False
            self._value_done()
            if self.done:
                return False   # top-level number followed by a char
            return self.feed(c)
        if t == "E":
            b = f["buf"] + c
            if any(o.startswith(b) for o in f["opts"]):
                f["buf"] = b
                self._enum_check_end()
                return True
            if f["buf"] not in f["opts"]:
                return False
            self._value_done()
            if self.done:
                return False
            return self.feed(c)
        if t == "L":
            if f["rem"] and c == f["rem"][0]:
                f["rem"] = f["rem"][1:]
                if not f["rem"]:
                    self._value_done()
                    self.ws = 0
                return True
            return False
        if c in " \t\n\r":
            if t in ("V", "O", "A") and (t == "V" or f["st"] != "key"):
                self.ws += 1
                return self.ws <= self.WS_MAX
            return False
        self.ws = 0
        if t == "V":
            return self._start_value(c, f["s"])
        if t == "O":
            st = f["st"]
            if st in ("start", "next") and c == '"':
                self.stack.append({"t": "S", "s": {}, "buf": "", "esc": 0, "n": 0, "key": True, "opts": None})
                return True
            if st in ("start", "comma") and c == "}":
                if not self._obj_can_close(f):
                    return False
                self._value_done()
                return True
            if st == "colon" and c == ":":
                key = f["key"]
                props = f["s"].get("properties", {})
                f["st"] = "val"
                self.stack.append({"t": "V", "s": props.get(key, {}) if props else {}})
                return True
            if st == "comma" and c == ",":
                allowed = self._obj_allowed(f)
                if allowed is not None and not allowed:
                    return False
                f["st"] = "next"
                return True
            return False
        if t == "A":
            st = f["st"]
            if st == "start" and c == "]":
                self._value_done()
                return True
            if st == "comma" and c == "]":
                self._value_done()
                return True
            if st == "comma" and c == ",":
                f["st"] = "next"
                return True
            if st in ("start", "next"):
                f["st"] = "val"
                self.stack.append({"t": "V", "s": f["s"].get("items", {}) or {}})
                return self.feed(c)
            return False
        return False

    def _enum_check_end(self):
        f = self.stack[-1]
        if f["buf"] in f["opts"] and not any(o != f["buf"] and o.startswith(f["buf"]) for o in f["opts"]):
            if not f["buf"][-1].isdigit():
                self._value_done()
                self.ws = 0

    @staticmethod
    def _str_len_ok(f):
        ml = f["s"].get("maxLength")
        return ml is None or f["n"] <= ml


class Constraint:
    """JsonState plus the bytes of an unfinished UTF-8 character."""

    def __init__(self, schema):
        self.js = JsonState(schema)
        self.pend = b""

    def try_bytes(self, b):
        """New Constraint after these bytes, or None if they break the schema."""
        data = self.pend + b
        k = len(data)
        text = None
        for cut in range(0, 4):   # up to 3 trailing bytes may be an unfinished character
            if cut > len(data):
                break
            try:
                text = data[:len(data) - cut].decode("utf-8")
                k = len(data) - cut
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return None
        rest = data[k:]
        if rest:   # must be the start of a character: a lead byte and fewer bytes than it needs
            need = 2 if 0xC0 <= rest[0] < 0xE0 else 3 if 0xE0 <= rest[0] < 0xF0 else 4 if 0xF0 <= rest[0] < 0xF8 else 0
            if not need or len(rest) >= need or any(not 0x80 <= x < 0xC0 for x in rest[1:]):
                return None
        js = self.js
        if js.in_free_string() and '"' not in text and "\\" not in text and all(ord(ch) >= 0x20 for ch in text):
            js = js.clone()
            f = js.stack[-1]
            f["n"] += len(text)
            if not JsonState._str_len_ok(f):
                return None
        else:
            js = js.clone()
            for ch in text:
                if not js.feed(ch):
                    return None
        if rest and not js.in_free_string():
            return None
        c = Constraint.__new__(Constraint)
        c.js, c.pend = js, rest
        return c


# ------------------------------------------------------------------ reasoning / content split
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def split_think(t, starts_in_think, final=False):
    """(reasoning or None, content) of generated text t. Prefix-stable while t grows, so a stream can send
    the differences: unfinished tags are held back until final."""
    if not starts_in_think:
        u = t.lstrip()
        if u.startswith(THINK_OPEN):
            t = u[len(THINK_OPEN):]
        elif THINK_OPEN.startswith(u) and not final:   # also: only whitespace so far
            return None, ""                     # maybe the start of <think>: wait
        else:
            return None, t
    head, sep, rest = t.partition(THINK_CLOSE)
    if sep:
        return head.strip("\n"), rest.lstrip("\n")
    if final:
        return head.strip("\n"), ""
    for k in range(len(THINK_CLOSE) - 1, 0, -1):   # hold back a partial </think>
        if head.endswith(THINK_CLOSE[:k]):
            head = head[:-k]
            break
    return head.lstrip("\n"), ""


# ------------------------------------------------------------------ the engine process
class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, args):
        self.args = args
        self.proc = None
        self.lock = threading.Lock()
        self.ready = False

    def start(self):
        exe = os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")   # override: tests
        env = dict(os.environ)
        if self.args.mtp:
            env["BONSAI_MTP"] = self.args.mtp
            env["BONSAI_ND"] = str(self.args.nd)
        else:
            env.pop("BONSAI_MTP", None)
        if getattr(self.args, "mmproj", ""):   # image input: image pool + M-RoPE kernels (otherwise the text engine, unchanged)
            env["BONSAI_IMG_ROWS"] = str(self.args.img_rows)
            env["BONSAI_IMG_PAD"] = str(self.args.img_pad)
        else:
            env.pop("BONSAI_IMG_ROWS", None)
        self.epoch = getattr(self, "epoch", 0) + 1   # the image pool lives in this process
        cmd = [exe, self.args.model, os.path.join(HERE, getattr(self.args, "cubin", None) or "bonsai_kernels.cubin"), str(self.args.ctx)]
        log("starting engine:", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        if TRACE:
            TRACE.write("#START\n"); TRACE.flush()
        self.out = self.proc.stdout
        while True:
            ln = self.readline()
            if ln.startswith("READY"):
                v, ctx, t, mtp = (int(x) for x in ln.split()[1:5])
                self.vocab, self.ctx, self.T, self.has_mtp = v, ctx, t, mtp
                self.ready = True
                log(f"engine ready: vocab {v}, ctx {ctx}, {t} columns per pass, MTP {'on' if mtp else 'off'}")
                return

    def readline(self):
        while True:
            ln = self.out.readline()
            if not ln:
                code = self.proc.poll()
                raise EngineError(f"engine exited (code {code})")
            ln = ln.decode("utf-8", "replace").rstrip("\n")
            if ln.startswith("["):
                log("engine:", ln)
                if "FAIL" in ln:
                    raise EngineError(ln)
                continue
            return ln

    def send(self, s):
        if TRACE:   # BONSAI_SERVE_TRACE=<file>: every line sent to the engine, for replay_trace.py
            TRACE.write(s + "\n"); TRACE.flush()
        self.proc.stdin.write((s + "\n").encode())
        self.proc.stdin.flush()

    def restart(self):
        self.ready = False
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=60)
        except Exception:   # noqa: BLE001
            pass
        self.start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("QUIT")
                self.proc.wait(timeout=30)
            except Exception:   # noqa: BLE001
                self.proc.kill()


class AgentEngine:
    """Throughput mode (--agents N): bonsai_serve with BONSAI_AGENTS=N runs N conversations in lockstep over one
    copy of the weights (multi_agent.h). Each request takes a free agent for its whole generation; a request
    prefers the free agent whose last conversation its prompt continues (the engine then processes only the new
    tokens). Agent state and the prefix cache are reserved when the engine starts. K/V: contiguous (default) =
    every agent's full --agent-ctx reserved at start, so a request is admitted only onto an agent that already
    owns its memory; paged (BONSAI_AGENT_PAGED=1) = one shared block pool, a request reserves prompt + max_tokens
    when it starts and may wait inside the engine for blocks (it shows as a longer time to first token). Requests
    beyond the free agents wait in a bounded queue here."""
    def __init__(self, args):
        self.args = args
        self.proc = None
        self.lock = threading.Lock()   # restart
        self.cmd_lock = threading.Lock()   # one command with a reply (ASEQ, ASTAT, PCLEAR) at a time
        self.cv = threading.Condition()
        self.ready = False
        self.has_mtp = 0
        self.T = 1

    def start(self):
        import queue
        exe = os.environ.get("BONSAI_SERVE_EXE") or os.path.join(HERE, "bonsai_serve")
        env = dict(os.environ)
        env.pop("BONSAI_MTP", None)
        env["BONSAI_AGENTS"] = str(self.args.agents)
        env.pop("BONSAI_IMG_ROWS", None)   # image input: single-conversation mode only
        env["BONSAI_AGENT_CTX"] = str(self.args.agent_ctx)
        env["BONSAI_AGENT_MARGIN_MB"] = str(self.args.vram_margin_mb)   # admission: the engine refuses a plan that leaves less free
        if getattr(self.args, "agent_policy", False):
            env["BONSAI_AGENT_POLICY"] = "1"   # priority / rank / deadline / pausing / HRRN prompt order (multi_agent.h MA_POLICY)
        cmd = [exe, self.args.model, os.path.join(HERE, "bonsai_kernels.cubin"), str(self.args.agent_ctx)]
        log(f"starting engine in throughput mode ({self.args.agents} agents, context {self.args.agent_ctx} each):", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        self.out = self.proc.stdout
        while True:
            ln = self.out.readline()
            if not ln:
                code = self.proc.wait()
                raise EngineError(f"engine exited while starting (code {code})" + (": admission refused, the agents do not fit the free VRAM "
                                  "(the engine log line above says how many fit); use fewer --agents or a smaller --agent-ctx" if code == 3 else ""))
            ln = ln.decode("utf-8", "replace").rstrip("\n")
            if ln.startswith("["):
                log("engine:", ln)
                continue
            if ln.startswith("READY"):
                v, ctx, na, pf = (int(x) for x in ln.split()[1:5])
                break
        self.vocab, self.ctx, self.n = v, ctx, na
        self.replies = queue.Queue()
        self.queues = [queue.Queue() for _ in range(na)]
        self.free = list(range(na))
        self.seqs = [[] for _ in range(na)]   # each agent's last conversation (prompt + generated tokens)
        self.used = [0] * na
        self.clock = 0
        self.waiting = 0
        self.wq = []                        # --agent-policy: waiting requests in arrival order (interactive served first)
        self.slot_conv = [None] * na        # conversation id of each agent's cached state
        self.slot_keep = [True] * na        # whether that state is worth protecting (the request's "keep")
        self.slot_t = [0.0] * na            # when each agent's state was last used
        self.conv_gap = {}                  # conversation -> EWMA of the gap between its uses (s)
        self.conv_last = {}
        self.active = {}                    # request_id -> (rq, agent, queue): for POST /v1/cancel
        self.finished = {}                  # request_id -> final reason (recent ones), for too_late
        self.ready = True
        threading.Thread(target=self._reader, args=(self.proc, self.out, self.replies, self.queues), daemon=True).start()
        log(f"engine ready (throughput mode): {na} agents, context {ctx} each, vocab {v}, prefill pass {pf}")
        self._vram_check()

    def _vram_check(self):   # what is left after the engine reserved everything: report, warn under the margin
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            used, free = (int(x) for x in r.stdout.split("\n")[0].split(","))
        except Exception:   # noqa: BLE001  no nvidia-smi (tests)
            return
        log(f"VRAM after the engine reserved {self.n} agents: {used} MiB used, {free} MiB free")
        if free < self.args.vram_margin_mb:
            log(f"WARNING: only {free} MiB VRAM free, below the --vram-margin-mb {self.args.vram_margin_mb}: "
                "other GPU programs may fail; use fewer --agents or a smaller --agent-ctx")

    @staticmethod
    def _reader(proc, out, replies, queues):
        while True:
            ln = out.readline()
            if not ln:
                break
            ln = ln.decode("utf-8", "replace").rstrip("\n")
            if ln.startswith("["):
                log("engine:", ln)
                continue
            if ln.startswith("A "):
                try:
                    queues[int(ln.split(" ", 2)[1])].put(ln)
                except (ValueError, IndexError):
                    log("engine: unexpected line", ln)
                continue
            replies.put(ln)
        log(f"engine exited (code {proc.wait()})")
        replies.put(None)
        for q in queues:
            q.put(None)

    def send(self, s):
        try:
            self.proc.stdin.write((s + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise EngineError(f"engine gone: {e}") from e

    def command(self, s):   # a command the engine answers with one line
        with self.cmd_lock:
            self.send(s)
            r = self.replies.get()
        if r is None:
            raise EngineError("engine exited")
        return r

    def _lcp(self, a, prompt):
        s, n = self.seqs[a], 0
        for x, y in zip(s, prompt):
            if x != y:
                break
            n += 1
        return n

    def evict_cost_ms(self, a, now):
        """expected cost of losing agent a's cached conversation: rebuild tokens x prefill ms per token x P(it comes back),
        P = exp(-idle / max(120 s, 3 x that conversation's EWMA gap between uses)) (entity-activity-scheduling round 2)"""
        n = len(self.seqs[a])
        if not n or not self.slot_keep[a]:
            return 0.0
        c = self.slot_conv[a]
        gap = self.conv_gap.get(c, 0.0) if c is not None else 0.0
        return n * self.args.agent_rebuild_ms * math.exp(-max(0.0, now - self.slot_t[a]) / max(120.0, 3 * gap))

    def _best_slot(self, rq, now):
        """(score, agent) of the free agent this request would take, or None if it may take none now. A request without
        contract metadata takes the agent the plain rule picks (longest common prefix, then least recently used);
        interactive requests with metadata: longest common prefix, then the cheapest state to lose, then LRU;
        background: the lowest (cost of the state lost - prefill saved) among states it may displace."""
        if not rq.background:
            if not self.free:
                return None
            if not rq.has_meta:
                a = max(self.free, key=lambda a: (self._lcp(a, rq.prompt), -self.used[a]))
            else:
                a = min(self.free, key=lambda a: (-self._lcp(a, rq.prompt), self.evict_cost_ms(a, now), self.used[a]))
            return (0.0, a)
        best = None
        aged = rq.background and now - rq.t_arrive >= self.args.agent_bg_max_wait_s   # starvation bound
        for a in self.free:
            k = self._lcp(a, rq.prompt)
            own = rq.conversation is not None and self.slot_conv[a] == rq.conversation
            ev = 0.0 if (own or k >= len(self.seqs[a]) - 1) else self.evict_cost_ms(a, now)
            # the wait itself has a price (--agent-bg-wait-weight W, default 0 = off): the bar rises by W x ms waited
            lim = self.args.agent_bg_evict_ms + getattr(self.args, "agent_bg_wait_weight", 0.0) * (now - rq.t_arrive) * 1e3
            if rq.background and not aged and ev > lim:
                continue
            score = ev - k * self.args.agent_rebuild_ms
            if best is None or score < best[0] or (score == best[0] and self.used[a] < self.used[best[1]]):
                best = (score, a)
        return best

    def acquire_policy(self, rq):
        """--agent-policy: interactive requests are served before background ones (FIFO among interactive); each takes the
        free agent with the lowest (cost of the state it destroys - prefill it saves by continuing there). A background
        request takes an agent only while no interactive request waits, only one whose state costs <= --agent-bg-evict-ms
        to lose (its own conversation costs 0; a finished request with keep=false costs 0), unless it has waited
        --agent-bg-max-wait-s; background requests go in arrival order among those that can be placed (a blocked one does
        not hold up the others)."""
        prompt = rq.prompt  # noqa: F841
        with self.cv:
            if not self.free and self.waiting >= self.args.agent_queue:
                raise Overloaded(f"all {self.n} agents busy and {self.waiting} requests waiting (--agent-queue)")
            self.waiting += 1
            self.wq.append(rq)
            try:
                while True:
                    if rq.cancelled:
                        raise Cancelled(rq.request_id)
                    now = time.time()
                    first_fg = next((r for r in self.wq if not r.background), None)
                    best = None
                    if self.free:
                        if not rq.background:
                            if first_fg is rq:
                                best = self._best_slot(rq, now)
                        elif first_fg is None:
                            best = self._best_slot(rq, now)
                            if best is not None:   # an earlier background request that can be placed goes first
                                for r in self.wq:
                                    if r is rq:
                                        break
                                    if r.background and self._best_slot(r, now) is not None:
                                        best = None
                                        break
                    if best is not None:
                        break
                    self.cv.wait(timeout=5.0 if rq.background else None)   # background: the cost of idle states decays with time
            finally:
                self.waiting -= 1
                self.wq.remove(rq)
                self.cv.notify_all()
            a = best[1]
            self.free.remove(a)
            self.clock += 1
            self.used[a] = self.clock
            c = rq.conversation
            if c is not None:
                if c in self.conv_last:
                    g = now - self.conv_last[c]
                    self.conv_gap[c] = g if c not in self.conv_gap else 0.7 * self.conv_gap[c] + 0.3 * g
                self.conv_last[c] = now
            self.slot_conv[a] = c
            self.slot_keep[a] = rq.keep
            q = self.queues[a]
            while not q.empty():
                q.get_nowait()
            self.active[rq.request_id] = (rq, a, q)
            return a, q

    def cancel(self, request_id):
        """POST /v1/cancel (activity/1.0): a waiting request leaves the queue (completed); a running one is stopped by its
        own handler thread at the next pass (accepted: a CANCEL line in its agent's queue, so a late cancel can never stop
        the agent's next request); a finished one is too_late (with its final reason); else unknown."""
        out = {"request_id": request_id}
        with self.cv:
            for r in self.wq:
                if r.request_id == request_id:
                    r.cancelled = True
                    self.cv.notify_all()
                    return dict(out, result="completed", state_before="waiting")
            e = self.active.get(request_id)
            if e:
                e[0].cancelled = True
                e[2].put("CANCEL")
                return dict(out, result="accepted", state_before="running")
            if request_id in self.finished:
                return dict(out, result="too_late", state_before="finished", final_reason=self.finished[request_id])
        return dict(out, result="unknown", state_before=None)

    def note_finished(self, rq, reason):   # remembered (last 4096) so a late cancel answers too_late
        with self.cv:
            self.finished[rq.request_id] = reason
            while len(self.finished) > 4096:
                self.finished.pop(next(iter(self.finished)))

    def acquire(self, prompt, rq=None):
        """A free agent for this prompt (waits while all are busy): the one whose last conversation the prompt
        continues the furthest, else the least recently used."""
        if rq is not None and getattr(self.args, "agent_policy", False):
            return self.acquire_policy(rq)
        with self.cv:
            if not self.free and self.waiting >= self.args.agent_queue:
                raise Overloaded(f"all {self.n} agents busy and {self.waiting} requests waiting (--agent-queue)")
            self.waiting += 1
            try:
                while not self.free:
                    self.cv.wait()
            finally:
                self.waiting -= 1

            def lcp(a):
                s, n = self.seqs[a], 0
                for x, y in zip(s, prompt):
                    if x != y:
                        break
                    n += 1
                return n
            a = max(self.free, key=lambda a: (lcp(a), -self.used[a]))
            self.free.remove(a)
            self.clock += 1
            self.used[a] = self.clock
            q = self.queues[a]
            while not q.empty():   # nothing of an earlier request may leak into this one
                q.get_nowait()
            return a, q

    def release(self, a, q, rq=None):
        with self.cv:
            if rq is not None:
                self.active.pop(rq.request_id, None)
            self.slot_t[a] = time.time()
            if q is self.queues[a] and a not in self.free:   # not after a restart (new queues, all agents free)
                self.free.append(a)
                self.cv.notify_all() if getattr(self.args, "agent_policy", False) else self.cv.notify()

    def restart(self):
        self.ready = False
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=60)
        except Exception:   # noqa: BLE001
            pass
        self.start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("QUIT")
                self.proc.wait(timeout=30)
            except Exception:   # noqa: BLE001
                self.proc.kill()


class Overloaded(Exception):
    pass


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ sampling
def pick_sampled(cands, temp, top_k, top_p, min_p, rng):
    """cands: [(id, logit)] in logit order (already filtered). llama.cpp order: top_k, top_p, min_p, temperature."""
    if top_k > 0:
        cands = cands[:top_k]
    m = cands[0][1]
    ps = [math.exp(l - m) for _, l in cands]
    z = sum(ps)
    ps = [p / z for p in ps]
    if 0 < top_p < 1:
        acc, keep = 0.0, 0
        for p in ps:
            acc += p
            keep += 1
            if acc >= top_p:
                break
        cands, ps = cands[:keep], ps[:keep]
    if min_p > 0:
        keep = [i for i, p in enumerate(ps) if p >= min_p * ps[0]]
        cands = [cands[i] for i in keep]
    w = [math.exp((l - cands[0][1]) / temp) for _, l in cands]
    r = rng.random() * sum(w)
    for (t, _), x in zip(cands, w):
        r -= x
        if r <= 0:
            return t
    return cands[-1][0]


ACTIVITY_FIELDS = ("priority", "class", "rank", "deadline_ms", "pausable", "conversation", "request_id", "keep", "activity_id")
ACTIVITY_CLASSES = ("direct", "participate", "mention", "consider", "moderation", "community", "understand", "initiative",
                    "consolidate", "research", "tool")   # common/1.0 activity_class


class Request:
    def __init__(self, body, srv):
        self.srv = srv
        tok = srv.tok
        self.messages, kw = template_args(body)
        self.enable_thinking = kw.get("enable_thinking", True)
        # image parts (--mmproj): encoded here (outside the engine lock); the template renders one vision pad per image,
        # which generate() replaces by the image's pool rows (vision.Vision.expand)
        self.imgs = []
        items = vis.image_items(self.messages)
        if items:
            if srv.vision is None:
                raise ValueError("image input needs the server started with --mmproj" + (" (not in throughput mode)" if srv.args.agents else ""))
            self.imgs = [srv.vision.encode(vis.decode_data_url(u)) for _, _, u in items]
            self.messages = vis.strip_images(self.messages, items)
        self.prompt_text = srv.template.render(self.messages, add_generation_prompt=True, **kw)
        self.prompt = tok.encode(self.prompt_text, special=True)
        if self.imgs:   # provisional rows (length and layout only); generate() assigns the real ones
            self.prompt_pads = self.prompt
            npad = sum(1 for t in self.prompt if t == srv.vision.pad)
            if npad != len(self.imgs):
                raise ValueError(f"prompt has {npad} image pads for {len(self.imgs)} images (does the chat template render images?)")
            out, k = [], 0
            for t in self.prompt:
                if t == srv.vision.pad:
                    out += [vis.IMG_BASE] * self.imgs[k][1]
                    k += 1
                else:
                    out.append(t)
            self.prompt = out
        self.temperature = float(body.get("temperature", 0.8) if body.get("temperature") is not None else 0.8)
        self.top_k = int(body.get("top_k", 40))
        self.top_p = float(body.get("top_p", 0.95))
        self.min_p = float(body.get("min_p", 0.05))
        seed = body.get("seed")
        self.rng = random.Random(seed if seed is not None and seed >= 0 else None)
        mt = body.get("max_tokens", body.get("max_completion_tokens", body.get("n_predict")))
        self.max_tokens = int(mt) if mt is not None and int(mt) > 0 else 1 << 30
        stop = body.get("stop") or []
        self.stops = [stop] if isinstance(stop, str) else [s for s in stop if s]
        self.stream = bool(body.get("stream"))
        self.cache_prompt = body.get("cache_prompt", True) is not False
        rf = body.get("response_format") or {}
        self.schema = None
        if rf.get("type") == "json_schema":
            js = rf.get("json_schema") or {}
            self.schema = js.get("schema", js) or {}
        elif rf.get("type") == "json_object":
            self.schema = {"type": "object"}
        if body.get("json_schema"):
            self.schema = body["json_schema"]
        # scheduling contract (throughput mode with --agent-policy; ignored otherwise): priority interactive|background,
        # class (label, reported only), rank (lower first), deadline_ms (from arrival), pausable, conversation (id for
        # state-aware slot choice), keep (protect the agent's state afterwards), request_id (handle for POST /v1/cancel)
        # (activity/1.0 of experiments/contracts on the integration line: field rules checked here, absent fields = the
        # behaviour without --agent-policy)
        if "cancel" in body:
            raise ValueError("cancel is not a request field: cancel with POST /v1/cancel {request_id}")
        self.has_meta = any(k in body for k in ACTIVITY_FIELDS)
        pr = str(body.get("priority") or "interactive").lower()
        if pr not in ("interactive", "background"):
            raise ValueError("priority: interactive or background")
        self.background = pr == "background"
        self.klass = str(body.get("class") or "")
        if self.klass and self.klass not in ACTIVITY_CLASSES:
            raise ValueError("class: one of " + ", ".join(ACTIVITY_CLASSES))
        rk = body.get("rank")
        if rk is not None and (isinstance(rk, bool) or not isinstance(rk, int) or not 0 <= rk <= 9):
            raise ValueError("rank: an integer 0..9")
        self.rank = rk or 0
        dl = body.get("deadline_ms")
        self.deadline_ms = float(dl) if dl is not None and float(dl) > 0 else 0.0
        self.pausable = body.get("pausable", True) is not False
        self.conversation = body.get("conversation")
        # keep: whether the agent's state is worth protecting afterwards (default: a conversation, or interactive);
        # a finished one-shot background job's state costs nothing to lose
        kp = body.get("keep")
        self.keep = bool(kp) if kp is not None else (self.conversation is not None or not self.background)
        rid = body.get("request_id")
        if rid is not None and not (isinstance(rid, str) and re.fullmatch(r"req_[A-Za-z0-9_-]{4,80}", rid)):
            raise ValueError("request_id: req_ followed by 4-80 of [A-Za-z0-9_-]")
        self.request_id = rid or "req_%012x" % random.getrandbits(48)
        self.cancelled = False
        self.t_arrive = time.time()
        # thinking: the template's generation prompt may leave a <think> block open
        tail = self.prompt_text[-40:]
        self.in_think = tail.rstrip().endswith("<think>")


class Server:
    def __init__(self, args):
        self.args = args
        self.max_body = int(getattr(args, "max_body_mb", 16) * 2 ** 20)
        meta = gguf_meta(args.model)
        self.tok = Tokenizer(meta)
        self.template = Template(meta, force_fallback=args.builtin_template)
        log(f"tokenizer: {len(self.tok.tokens)} tokens, pre-tokenizer {self.tok.pre}; chat template: {self.template.kind}")
        ids = set()
        for name in ("<|im_end|>", "<|endoftext|>"):
            if name in self.tok.special:
                ids.add(self.tok.special[name])
        if self.tok.eos is not None:
            ids.add(self.tok.eos)
        self.stop_ids = sorted(ids)
        self.model_name = os.path.basename(args.model)
        self.vision = None
        if getattr(args, "mmproj", ""):
            if args.agents:
                raise SystemExit("--mmproj: image input is not in throughput mode (--agents)")
            self.vision = vis.Vision(args.embed_bin or os.path.join(HERE, "vision", "mmproj_embed"), args.model, args.mmproj, self.tok,
                                     args.img_rows, gpu=args.vision_gpu, threads=args.vision_threads,
                                     max_tokens=args.image_max_tokens, min_tokens=args.image_min_tokens, log=log)
            args.img_pad = self.vision.pad
        self.engine = AgentEngine(args) if args.agents else Engine(args)
        self.engine.start()

    def engine_failed(self, e):
        eng = self.engine
        with eng.lock:
            if self.args.agents and eng.proc.poll() is None:   # one request failed (or the engine was already restarted)
                log("engine error:", e)
                return
            log("engine error:", e, "- restarting the engine")
            eng.restart()

    # one generation; emit(text_delta) is called as text becomes final (stop strings held back)
    def generate(self, rq, emit=None):
        if self.args.agents:
            return self.generate_agent(rq, emit)
        eng, tok = self.engine, self.tok
        if len(rq.prompt) + 8 > eng.ctx:
            raise ValueError(f"prompt is {len(rq.prompt)} tokens; the context is {eng.ctx}")
        max_new = min(rq.max_tokens, eng.ctx - len(rq.prompt) - eng.T - 4)
        mode = "S" if (rq.temperature > 0 or rq.schema is not None) else "G"
        if mode == "S" and rq.temperature <= 0 and JSON_GREEDY:
            mode = "C"   # greedy + schema: the engine sends argmaxes only, candidates when argmax 0 breaks the schema
        # checkpoint at the last "<|im_start|>" (start of the assistant header): the next turn's prompt
        # shares at least that prefix even when the template re-renders this turn differently
        ims = tok.special.get("<|im_start|>")
        # and at the second one (end of a system prompt), which other conversations with the same system prompt share
        starts = [i for i, t in enumerate(rq.prompt) if t == ims] if ims is not None else []
        ck = sorted(set(starts[1:2] + starts[-1:]))
        with eng.lock:
            t0 = time.time()
            if not rq.cache_prompt:   # llama-server's cache_prompt: false = process the whole prompt
                eng.send("RESET")
                eng.readline()
            if rq.imgs:   # pool rows for this request's images (re-done here: another request may have refilled the pool)
                rq.prompt = self.vision.expand(rq.prompt_pads, rq.imgs, eng.epoch)
                self.vision.upload(eng, rq.imgs)
            eng.send(f"SEQ {len(rq.prompt)} {','.join(map(str, ck)) or '-'} {','.join(map(str, rq.prompt))}")
            r = eng.readline()
            if not r.startswith("OK"):
                raise EngineError(r)
            reused = int(r.split()[1])
            eng.send(f"GEN {mode} {max_new} {','.join(map(str, self.stop_ids)) or '-'}")
            D = Decode(self, rq, max_new, emit)
            stop_sent = False
            while True:
                ln = eng.readline()
                if ln.startswith("T"):
                    ids = [int(x) for x in ln.split()[1:]]
                    if mode == "G":
                        for t in ids:
                            if D.accept(t):
                                break
                        if D.finished and not stop_sent and (D.reason == "abort" or (D.reason == "stop" and D.gen_ids[-1] not in self.stop_ids)):
                            eng.send("STOP")
                            stop_sent = True
                    continue
                if ln.startswith("A"):   # GEN C pass: "A Tc argmax.. drafts.."
                    f = [int(x) for x in ln.split()[1:]]
                    tc, amax, drafts = f[0], f[1:1 + f[0]], f[1 + f[0]:]
                    if D.finished:
                        eng.send("X")
                        continue
                    picks = []
                    for c in range(tc):
                        t = D.choose([(amax[c], 0.0)])
                        if t is None:   # column 0: let the engine send candidates; later columns: the next pass redoes it
                            break
                        picks.append(t)
                        if D.accept(t):
                            break
                        if c + 1 >= tc or t != drafts[c]:
                            break
                    eng.send("P " + str(len(picks)) + " " + " ".join(map(str, picks)) if picks else "W")
                    if JSON_DEBUG and D.npass < JSON_DEBUG:   # BONSAI_JSON_DEBUG=n: the first n GEN C passes
                        D.npass += 1
                        log(f"json C pass: {ln!r} -> picks {picks} {[tok.token_bytes(t) for t in picks]} text {D.text[-60:]!r}")
                    continue
                if ln.startswith("S"):
                    drafts = [int(x) for x in ln.split()[2:]]
                    cand = []
                    while True:
                        k = eng.readline()
                        if k == "E":
                            break
                        cand.append(parse_cands(k.split()[2:]))
                    if D.finished:
                        eng.send("X")
                        continue
                    picks, need_all = [], False
                    got_all = len(cand[0]) > 64 if cand else True
                    for c in range(len(cand)):
                        t = D.choose(cand[c])
                        if t is None:
                            need_all = not picks and not got_all
                            break
                        picks.append(t)
                        if D.accept(t):
                            break
                        if c + 1 >= len(cand) or t != drafts[c]:
                            break
                    if need_all:
                        eng.send("W")   # the engine resends S/K/E with every candidate
                        continue
                    if not picks:   # nothing the schema allows among all candidates
                        D.finished, D.reason = True, "stop"
                        eng.send("X")
                        continue
                    eng.send("P " + str(len(picks)) + " " + " ".join(map(str, picks)))
                    if JSON_DEBUG and D.npass < JSON_DEBUG:
                        D.npass += 1
                        log(f"json S pass: drafts {drafts} -> picks {picks} text {D.text[-60:]!r}")
                    continue
                if ln.startswith("DONE"):
                    f = ln.split()
                    ereason = f[2]
                    prompt_new, prompt_ms, dec_ms = int(f[3]), float(f[4]), float(f[5])
                    passes, drafted, acc = int(f[6]), int(f[7]), int(f[8])
                    break
                if ln.startswith("ERR"):
                    raise EngineError(ln)
            D.end(ereason)
            wall = (time.time() - t0) * 1e3
        content, reasoning, reason, n_out = D.result()
        timings = {"prompt_n": prompt_new, "prompt_ms": prompt_ms, "cache_n": reused,
                   "predicted_n": n_out, "predicted_ms": dec_ms,
                   "prompt_per_second": prompt_new / prompt_ms * 1e3 if prompt_ms > 0 else 0,
                   "predicted_per_second": max(n_out - 1, 0) / dec_ms * 1e3 if dec_ms > 0 else 0,
                   "draft_n": drafted, "draft_n_accepted": acc, "passes": passes, "wall_ms": wall}
        return content, reasoning, reason, timings, len(rq.prompt), n_out

    # throughput mode (--agents N): the request runs on a free agent, next to the other agents' requests
    def generate_agent(self, rq, emit=None):
        eng, tok = self.engine, self.tok
        if len(rq.prompt) + 8 > eng.ctx:
            raise ValueError(f"prompt is {len(rq.prompt)} tokens; the context per agent is {eng.ctx} (--agent-ctx)")
        max_new = min(rq.max_tokens, eng.ctx - len(rq.prompt) - 4)
        pick = rq.temperature > 0 or rq.schema is not None
        # snapshot point for the shared prefix cache: the end of the system prompt (second "<|im_start|>"),
        # which other conversations with the same system prompt share
        ims = tok.special.get("<|im_start|>")
        starts = [i for i, t in enumerate(rq.prompt) if t == ims] if ims is not None else []
        save = starts[1] if len(starts) > 1 else 0
        # and a checkpoint of the agent's own state at the last one (the assistant header): the next turn re-renders
        # this answer (templates drop the thinking), so it shares the conversation only up to there
        ck = starts[-1] if starts else 0
        t0 = time.time()
        a, q = eng.acquire(rq.prompt, rq)
        done = False
        try:
            r = eng.command(f"ASEQ {a} {len(rq.prompt)} {','.join(map(str, rq.prompt))}" + (f" K {save}" if save else "") + (f" C {ck}" if ck else ""))
            if not r.startswith(f"OK {a} "):
                raise EngineError(r)
            f = r.split()
            reused, how = int(f[2]), f[4]
            eng.seqs[a] = list(rq.prompt)
            fl = ""
            if getattr(self.args, "agent_policy", False):   # scheduling contract flags (multi_agent.h AGEN)
                left = rq.deadline_ms - (time.time() - rq.t_arrive) * 1e3 if rq.deadline_ms else 0
                fl = (" B" if rq.background else "") + ("" if rq.pausable else " N") + (f" R{rq.rank}" if rq.rank else "") + (f" D{max(1.0, left):.0f}" if rq.deadline_ms else "")
            eng.send(f"AGEN {a} {max_new} {','.join(map(str, self.stop_ids)) or '-'}" + (" S" if pick else "") + fl)
            D = Decode(self, rq, max_new, emit)
            stop_sent = False
            while True:
                ln = q.get()
                if ln is None:
                    raise EngineError("engine exited")
                if ln == "CANCEL":   # POST /v1/cancel
                    if not stop_sent:
                        eng.send(f"ASTOP {a}")
                        stop_sent = True
                    if not D.finished:
                        D.finished, D.reason = True, "cancelled"
                    continue
                f = ln.split(" ", 3)
                kind = f[2]
                if kind == "T":
                    t = int(f[3])
                    eng.seqs[a].append(t)
                    if not D.finished:
                        D.accept(t)
                    if D.finished and not stop_sent and (D.reason == "abort" or (D.reason == "stop" and D.gen_ids[-1] not in self.stop_ids)):
                        eng.send(f"ASTOP {a}")
                        stop_sent = True
                    continue
                if kind == "C":
                    cands = parse_cands(f[3].split())
                    t = None if D.finished else D.choose(cands)
                    if t is None and not D.finished and len(cands) <= 64:
                        eng.send(f"AALL {a}")   # the engine resends every candidate
                        continue
                    if t is None:   # finished, or nothing the schema allows among all candidates
                        if not D.finished:
                            D.finished, D.reason = True, "stop"
                        eng.send(f"ASTOP {a}")
                        stop_sent = True
                        continue
                    eng.send(f"APICK {a} {t}")
                    eng.seqs[a].append(t)
                    D.accept(t)
                    if D.finished and not stop_sent and (D.reason == "abort" or (D.reason == "stop" and t not in self.stop_ids)):
                        eng.send(f"ASTOP {a}")
                        stop_sent = True
                    continue
                if kind == "DONE":
                    g = f[3].split()
                    ereason, prompt_ms, dec_ms, passes = g[1], float(g[3]), float(g[4]), int(g[5])
                    done = True
                    break
                if kind == "ERR":
                    raise EngineError(ln)
        finally:
            if not done and eng.proc.poll() is None and q is eng.queues[a]:   # failed mid-way: stop the agent, wait for its DONE
                try:
                    eng.send(f"ASTOP {a}")
                    t1 = time.time() + 5
                    while time.time() < t1:
                        ln = q.get(timeout=max(0.01, t1 - time.time()))
                        if ln is None or ln.split(" ", 3)[2] == "DONE":
                            break
                except Exception:   # noqa: BLE001
                    pass
            eng.release(a, q, rq)
            if getattr(self.args, "agent_policy", False):
                eng.note_finished(rq, D.reason if D.finished else ereason)
        D.end(ereason)
        wall = (time.time() - t0) * 1e3
        content, reasoning, reason, n_out = D.result()
        prompt_new = len(rq.prompt) - reused
        timings = {"prompt_n": prompt_new, "prompt_ms": prompt_ms, "cache_n": reused, "cache_from": how, "agent": a,
                   "predicted_n": n_out, "predicted_ms": dec_ms,
                   "prompt_per_second": prompt_new / prompt_ms * 1e3 if prompt_ms > 0 else 0,
                   "predicted_per_second": max(n_out - 1, 0) / dec_ms * 1e3 if dec_ms > 0 else 0,
                   "draft_n": 0, "draft_n_accepted": 0, "passes": passes, "wall_ms": wall}
        return content, reasoning, reason, timings, len(rq.prompt), n_out


def parse_cands(parts):
    return [(int(a), float(b)) for a, b in (p.split(":") for p in parts)]


class Decode:
    """Host-side bookkeeping of one generation: text, stop strings, thinking split, streaming, JSON schema."""
    def __init__(self, srv, rq, max_new, emit):
        self.srv, self.rq, self.max_new, self.emit = srv, rq, max_new, emit
        self.tok = srv.tok
        self.gen_ids = []
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.text, self.emitted = "", [0, 0]   # chars of reasoning / content already streamed
        self.hold = max((len(s) for s in rq.stops), default=1) - 1
        self.gone = False   # the streaming client went away: stop the engine cleanly, keep the protocol in step
        self.finished, self.reason = False, None
        self.in_think = rq.in_think
        self.constrained = rq.schema is not None
        self.con = Constraint(rq.schema) if self.constrained and not self.in_think else None
        self.think_buf = ""
        self.npass = 0

    def flush(self, final):   # stream what is final: stop strings and unfinished tags held back
        if not self.emit or self.gone:
            return
        vis = self.text if final else self.text[:max(0, len(self.text) - self.hold)]
        r, c = split_think(vis, self.rq.in_think, final)
        if r is not None and not final:
            r = r.rstrip("\n") if not c else r   # trailing newlines before </think> are stripped at the end
        for i, (kind, v) in enumerate((("reasoning_content", r or ""), ("content", c))):
            if len(v) > self.emitted[i]:
                try:
                    self.emit(kind, v[self.emitted[i]:])
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                    self.gone = True
                    return
                self.emitted[i] = len(v)

    def accept(self, t):   # a generated token; returns True when finished
        if self.finished:
            return True
        rq = self.rq
        self.gen_ids.append(t)
        if t in self.srv.stop_ids:
            self.finished, self.reason = True, "stop"
            return True
        piece = self.dec.decode(self.tok.token_bytes(t))
        self.text += piece
        if self.in_think:
            self.think_buf += piece
            if "</think>" in self.think_buf:
                self.in_think = False
                if self.constrained:
                    self.con = Constraint(rq.schema)
        for s in rq.stops:
            k = self.text.find(s, max(0, len(self.text) - len(piece) - len(s)))
            if k >= 0:
                self.text = self.text[:k]
                self.finished, self.reason = True, "stop"
                break
        self.flush(self.finished)
        if self.gone and not self.finished:
            self.finished, self.reason = True, "abort"
        if not self.finished and len(self.gen_ids) >= self.max_new:
            self.finished, self.reason = True, "length"
        return self.finished

    def choose(self, cands):   # host pick among [(id, logit)] (logit order): schema filter, then greedy or sampled
        rq, tok = self.rq, self.tok
        valid = []
        for t, l in cands:
            if self.con is not None and not self.in_think:
                if t in tok.special_ids:
                    if not (self.con.js.done and t in self.srv.stop_ids):
                        continue
                elif self.con.try_bytes(tok.token_bytes(t)) is None:
                    continue
            valid.append((t, l))
            if rq.temperature <= 0:
                break
        if not valid:
            return None
        t = valid[0][0] if rq.temperature <= 0 else pick_sampled(valid, rq.temperature, rq.top_k, rq.top_p, rq.min_p, rq.rng)
        if self.con is not None and not self.in_think and t not in tok.special_ids:
            self.con = self.con.try_bytes(tok.token_bytes(t))
        return t

    def end(self, ereason):   # the engine is idle again (DONE read)
        if self.gone:   # the next request starts cleanly
            log(f"client disconnected after {len(self.gen_ids)} tokens; generation stopped")
            raise BrokenPipeError("client disconnected")
        if not self.finished:
            self.reason = "length" if ereason in ("length", "context") else "stop"
        tail = self.dec.decode(b"", final=True)
        if tail and not self.finished:
            self.text += tail
        self.flush(True)

    def result(self):
        reasoning, content = split_think(self.text, self.rq.in_think, final=True)
        n_out = len([t for t in self.gen_ids if t not in self.srv.stop_ids])
        return content, reasoning, self.reason, n_out


# ------------------------------------------------------------------ HTTP
class BodyTooLarge(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    server_version = "bonsai-serve/0.1"

    def log_message(self, fmt, *a):
        log("http", self.address_string(), fmt % a)

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n < 0 or n > self.server.app.max_body:
            raise BodyTooLarge(n)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        S = self.server.app
        if self.path.startswith("/health"):
            return self._json(200, {"status": "ok"})
        if self.path.startswith("/v1/models") or self.path.startswith("/models"):
            return self._json(200, {"object": "list", "data": [{"id": S.model_name, "object": "model", "owned_by": "local",
                                                                  "meta": {"n_ctx": S.engine.ctx, "mtp": bool(S.engine.has_mtp)}}]})
        if self.path.startswith("/props"):
            return self._json(200, {"n_ctx": S.engine.ctx, "chat_template": S.template.src or "", "template_kind": S.template.kind})
        return self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        S = self.server.app
        try:
            body = self._body()
        except BodyTooLarge as e:   # answer without reading the body, then drop the connection
            self.close_connection = True
            return self._json(413, {"error": {"message": f"request body of {e.args[0]} bytes; the limit is {S.max_body} (--max-body-mb)",
                                              "type": "invalid_request_error"}})
        except Exception as e:   # noqa: BLE001
            return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
        try:
            if self.path.startswith("/tokenize"):
                return self._json(200, {"tokens": S.tok.encode(body.get("content", ""), special=body.get("parse_special", True),
                                                               add_bos=body.get("add_special", None))})
            if self.path.startswith("/detokenize"):
                return self._json(200, {"content": S.tok.decode(body.get("tokens", []))})
            if self.path.startswith("/apply-template"):
                msgs, kw = template_args(body)
                return self._json(200, {"prompt": S.template.render(msgs, add_generation_prompt=True, **kw)})
            if self.path.startswith("/v1/cancel"):   # activity/1.0: cancel a request by its request_id
                rid = str(body.get("request_id", ""))
                r = S.engine.cancel(rid) if S.args.agents and getattr(S.args, "agent_policy", False) else \
                    {"request_id": rid, "result": "unknown", "state_before": None}
                return self._json(200, r)
            if self.path.startswith("/v1/chat/completions") or self.path.startswith("/chat/completions"):
                return self.chat(S, body)
        except (ValueError, KeyError, TypeError) as e:
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Overloaded as e:
            return self._json(503, {"error": {"message": str(e), "type": "server_busy"}})
        except Cancelled as e:
            return self._json(409, {"error": {"message": f"request {e} cancelled while waiting for an agent", "type": "cancelled", "request_id": str(e)}})
        except EngineError as e:
            self._json(500, {"error": {"message": f"engine error: {e}"}})
            S.engine_failed(e)
            return None
        return self._json(404, {"error": {"message": "not found"}})

    def chat(self, S, body):
        rq = Request(body, S)
        cid = "chatcmpl-%x" % random.getrandbits(64)
        created = int(time.time())
        base = {"id": cid, "created": created, "model": S.model_name}
        if not rq.stream:
            content, reasoning, reason, tm, pn, gn = S.generate(rq)
            msg = {"role": "assistant", "content": content}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if getattr(S.args, "agent_policy", False):
                base["request_id"] = rq.request_id   # activity/1.0: always echoed
            return self._json(200, dict(base, object="chat.completion",
                                        choices=[{"index": 0, "message": msg, "finish_reason": reason}],
                                        usage={"prompt_tokens": pn, "completion_tokens": gn, "total_tokens": pn + gn},
                                        timings=tm))
        # refuse what can be refused before the 200 + event-stream header: after it, a 400 can't be sent
        if len(rq.prompt) + 8 > S.engine.ctx:
            what = "the context per agent is %d (--agent-ctx)" % S.engine.ctx if S.args.agents else "the context is %d" % S.engine.ctx
            raise ValueError(f"prompt is {len(rq.prompt)} tokens; {what}")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def chunk(delta, reason=None, extra=None):
            obj = dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": reason}])
            if extra:
                obj.update(extra)
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        chunk({"role": "assistant", "content": ""})
        try:
            content, reasoning, reason, tm, pn, gn = S.generate(rq, emit=lambda kind, d: chunk({kind: d}))
            chunk({}, reason, {"usage": {"prompt_tokens": pn, "completion_tokens": gn, "total_tokens": pn + gn}, "timings": tm})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            return
        except EngineError as e:
            chunk({}, "error", {"error": {"message": str(e)}})
            S.engine_failed(e)
        except (ValueError, KeyError, TypeError, Overloaded, Cancelled) as e:   # headers already sent: end the stream with an error
            kind = {Overloaded: "server_busy", Cancelled: "cancelled"}.get(type(e), "invalid_request_error")
            err = {"message": str(e), "type": kind}
            if isinstance(e, Cancelled):
                err["request_id"] = str(e)
            chunk({}, "error", {"error": err})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def apply_profile(args):
    """settings from autotune.py for this GPU, driver and model files (tune_key.py). Explicit --ctx / --nd and
    BONSAI_* / NVP_* variables already in the environment win over the profile."""
    prof, path = None, ""
    if args.profile not in ("off", "none", ""):
        try:
            import tune_key
            if args.profile == "auto":
                prof, path = tune_key.load_profile(args.model, args.mtp)
            else:
                path = args.profile
                with open(path) as f:
                    prof = json.load(f)
        except Exception as e:   # a broken profile must not stop the server
            log(f"profile: not used ({e})")
            prof = None
    if prof is None:
        if args.profile == "auto":
            log(f"profile: none for this GPU/driver/model ({os.path.basename(path) if path else '?'}); engine defaults. "
                "Run autotune.py to make one.")
        if args.mode != "single" and not args.agents:
            log(f"--mode {args.mode}: no profile, so one conversation at a time (give --agents N, or run autotune.py)")
    else:
        env = {k: str(v) for k, v in prof.get("env", {}).items()}
        nd = env.pop("BONSAI_ND", None)
        applied = {k: v for k, v in env.items() if k not in os.environ}
        os.environ.update(applied)
        if args.nd is None and nd is not None:
            if nd == "off":
                args.mtp = ""
            else:
                args.nd = int(nd)
        if args.ctx is None and prof.get("ctx"):
            args.ctx = int(prof["ctx"])
        md = (prof.get("modes") or {}).get(args.mode) if args.mode else None
        if args.mode in ("throughput", "interactive") and not args.agents:
            if md is None and args.mode == "throughput" and (prof.get("throughput") or {}).get("recommended"):
                b = prof["throughput"]["recommended"]   # profiles made before modes existed
                md = {"agents": b["agents"], "agent_ctx": b["ctx_per_agent"]}
            if md is None:
                log(f"profile: no {args.mode} mode in it (re-run autotune.py); one conversation at a time")
            elif md.get("agents"):
                args.agents = int(md["agents"])
                menv = {k: str(v) for k, v in (md.get("env") or {}).items() if k not in os.environ}
                os.environ.update(menv)
                if menv:
                    log(f"profile: {args.mode} mode env {menv}")
                if args.agent_ctx is None:
                    args.agent_ctx = int(md["agent_ctx"])
                log(f"profile: {args.mode} mode: {args.agents} agents x {args.agent_ctx} tokens"
                    + (f" ({md['decode_tok_s']} tok/s total, {md.get('per_agent_tok_s')} each when tuned)" if md.get("decode_tok_s") else ""))
            else:
                log(f"profile: {args.mode} mode = one conversation at a time ({md.get('why', '')})")
        git = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        tuned_on = prof.get("machine", {}).get("engine_git", "")
        log(f"profile: {path}: ctx {args.ctx}, nd {nd or 'default'}, env {applied or '(none)'}"
            + (f"; tuned on engine {tuned_on}, now {git}: re-run autotune.py to re-check" if tuned_on and git and tuned_on != git else ""))
    if args.nd is None:
        args.nd = 2
    if args.ctx is None:
        args.ctx = 32768
    if args.agent_ctx is None:
        args.agent_ctx = 8192


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Bonsai Q2_0 GGUF (trunk)")
    ap.add_argument("--mtp", default="", help="PQ2_0-MTP GGUF whose Q8_0 MTP layer drafts tokens (empty: no MTP)")
    ap.add_argument("--nd", type=int, default=None, help="drafts per pass (1 or 2; default: tuned profile, else 2). Fixed only with BONSAI_ND_ADAPT=0: by default the engine picks 1 or 2 per pass")
    ap.add_argument("--ctx", type=int, default=None, help="max context (default: tuned profile, else 32768)")
    ap.add_argument("--cubin", default="bonsai_kernels.cubin", help="kernel file next to this script (Track A tests: q2width_test.cubin for --nd 3)")
    ap.add_argument("--profile", default="auto", help="autotune.py profile: auto (this GPU + driver + model), off, or a path")
    ap.add_argument("--host", default="127.0.0.1", help="listen address (loopback by default: there is no authentication)")
    ap.add_argument("--max-body-mb", type=float, default=16, help="largest request body accepted (HTTP 413 above it)")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--builtin-template", action="store_true", help="ignore the GGUF's chat template")
    ap.add_argument("--agents", type=int, default=0, help="throughput mode: N (1..16) conversations decoded together on one copy of "
                    "the weights (no MTP; judge by total tok/s). 0 (default): one conversation at a time, MTP if --mtp")
    ap.add_argument("--agent-ctx", type=int, default=None, help="throughput mode: context per agent (default: profile mode, else 8192). Contiguous K/V reserves it for every agent "
                    "at start; with paged K/V (BONSAI_AGENT_PAGED=1) it is the most one conversation may use and the agents share one pool")
    ap.add_argument("--mode", choices=("single", "throughput", "interactive"), default="single",
                    help="workload profile from autotune.py: single = one conversation at a time, lowest latency (MTP); throughput = the "
                    "agent count with the most total tok/s (batch jobs); interactive = the most total tok/s that keeps each conversation "
                    "readable and joins short. --agents N overrides the mode's agent count")
    ap.add_argument("--agent-queue", type=int, default=64, help="throughput mode: requests that may wait for a free agent (more: HTTP 503)")
    ap.add_argument("--agent-policy", action="store_true", help="throughput mode: the scheduling contract (opt-in): request fields priority "
                    "interactive|background, class, rank, deadline_ms, pausable, conversation, request_id (+ POST /v1/cancel); background "
                    "requests pause while interactive ones run; cost-based agent choice that protects warm conversation state")
    ap.add_argument("--agent-rebuild-ms", type=float, default=3.5, help="--agent-policy: prefill ms per token, for the cost of rebuilding a lost state")
    ap.add_argument("--agent-bg-max-wait-s", type=float, default=60, help="--agent-policy: a background request that waited this long may displace any state (starvation bound)")
    ap.add_argument("--agent-bg-evict-ms", type=float, default=500, help="--agent-policy: a background request may only displace a state that costs at most this to lose")
    ap.add_argument("--agent-bg-wait-weight", type=float, default=0.0, help="--agent-policy: the bar above rises by this x the ms the background request "
                    "has waited (1: displace once the wait exceeds the expected rebuild; 0: off)")
    ap.add_argument("--mmproj", default="", help="image input: Prism's vision projector GGUF (Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf); images as "
                    "image_url data: URLs in chat messages. Off by default (the engine then runs without the image kernels)")
    ap.add_argument("--embed-bin", default="", help="--mmproj: the encoder binary (default vision/mmproj_embed, built by vision/build_embed.sh)")
    ap.add_argument("--vision-gpu", action="store_true", help="--mmproj: run the vision tower on the GPU through CUDA llama.cpp (needs ~1 GB of VRAM "
                    "next to the engine; default CPU)")
    ap.add_argument("--vision-threads", type=int, default=6, help="--mmproj: CPU threads for the vision tower")
    ap.add_argument("--image-max-tokens", type=int, default=1024, help="--mmproj: most image tokens per image (smaller images use fewer)")
    ap.add_argument("--image-min-tokens", type=int, default=0, help="--mmproj: least image tokens per image (0: the mmproj's default)")
    ap.add_argument("--img-rows", type=int, default=4096, help="--mmproj: engine image pool in rows (16 KB of VRAM each; images of all cached "
                    "conversations share it)")
    ap.add_argument("--vram-margin-mb", type=int, default=200, help="throughput mode: VRAM that must stay free after the engine reserved every agent (else it refuses to start)")
    args = ap.parse_args()
    apply_profile(args)
    if args.agents and not 1 <= args.agents <= 16:
        ap.error("--agents: 1..16")
    if args.agents and args.mtp:
        log("throughput mode: --mtp ignored (MTP is off with several agents)")
    app = Server(args)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.app = app
    import signal

    def bye(*_):
        log("shutting down")
        app.engine.stop()
        if app.vision:
            app.vision.stop()
        os._exit(0)

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    log(f"listening on http://{args.host}:{args.port}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
