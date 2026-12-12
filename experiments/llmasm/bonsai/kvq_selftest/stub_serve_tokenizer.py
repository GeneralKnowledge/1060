# test stub of serve.py's tokenizer (bytes -> 1000 + b; chat specials)
SPEC = {"<|im_start|>": 248045, "<|im_end|>": 248046}
def gguf_meta(path): return {}
class Tokenizer:
    def __init__(self, meta): pass
    def encode(self, text, special=False, add_bos=False):
        out, i = [], 0
        while i < len(text):
            for s, t in SPEC.items():
                if special and text.startswith(s, i): out.append(t); i += len(s); break
            else:
                out += [1000 + b for b in text[i].encode()]; i += 1
        return out
    def token_bytes(self, t):
        return bytes([t - 1000]) if 1000 <= t < 1256 else b""
