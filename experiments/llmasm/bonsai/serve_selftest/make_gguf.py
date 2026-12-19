import os
# synthetic tokenizer-only GGUF for testing serve.py without the model
import struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import serve
b2u = serve.bytes_to_unicode()
toks = [b2u[b] for b in range(256)]
merges = []
def add(a, b):
    merges.append(f"{a} {b}"); toks.append(a + b)
G = b2u[ord(" ")]
for a, b in [("t","h"),("th","e"),(G,"the"),("i","n"),(G,"in"),("e","r"),(G,"w"),(G,"wor"),("o","r"),("l","d"),("\"",":"),(G,"\""),("p","r"),("pr","in"),("prin","t")]:
    add(a, b)
toks[toks.index("wor") if "wor" in toks else 0]
types = [1] * len(toks)
for sp in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]:
    toks.append(sp); types.append(3 if sp.startswith("<|") else 4)
tmpl = """{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- else %}
{{- '<think>\n' }}
{%- endif %}
{%- endif %}"""
def s_(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = []
def kstr(k, v): kv.append(s_(k) + struct.pack("<I", 8) + s_(v))
def ku32(k, v): kv.append(s_(k) + struct.pack("<I", 4) + struct.pack("<I", v))
def karr_s(k, arr): kv.append(s_(k) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(arr)) + b"".join(s_(a) for a in arr))
def karr_i(k, arr): kv.append(s_(k) + struct.pack("<I", 9) + struct.pack("<IQ", 5, len(arr)) + b"".join(struct.pack("<i", a) for a in arr))
kstr("general.architecture", "qwen35"); kstr("tokenizer.ggml.model", "gpt2"); kstr("tokenizer.ggml.pre", "qwen35")
karr_s("tokenizer.ggml.tokens", toks); karr_i("tokenizer.ggml.token_type", types); karr_s("tokenizer.ggml.merges", merges)
ku32("tokenizer.ggml.eos_token_id", toks.index("<|im_end|>")); kstr("tokenizer.chat_template", tmpl)
open(sys.argv[1], "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
print(len(toks), "tokens")
