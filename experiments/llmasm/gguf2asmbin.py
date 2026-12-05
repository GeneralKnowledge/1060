#!/usr/bin/env python3
"""Export a Qwen3 dense GGUF (Q8_0/F16/BF16/F32 tensors) to llm.asm .asmbin by
feeding llm.asm's own exporter a GGUF-backed Checkpoint. Same weights as the
llama.cpp run, so a speed comparison is like for like.

Usage: gguf2asmbin.py LLMASM_REPO MODEL.gguf HF_DIR(config.json+tokenizer.json) OUT.asmbin [exporter args...]
Q8_0 -> dequant -> requant Q8_0 is (near) lossless: d = amax/127 reproduces the same scale.
"""
import os, sys
repo, gguf_path, hf_dir, out = sys.argv[1:5]
extra = sys.argv[5:]
sys.path.insert(0, os.path.join(repo, "scripts"))
import numpy as np
import gguf
from gguf.quants import dequantize
import export_weights as ew

MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}
LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}

def g_name(hf):
    if hf in MAP:
        return MAP[hf]
    if hf.startswith("model.layers."):
        _, _, n, rest = hf.split(".", 3)
        if rest in LAYER:
            return f"blk.{n}.{LAYER[rest]}"
    return None

class GGUFCheckpoint:
    def __init__(self, model_dir):
        self.r = gguf.GGUFReader(gguf_path)
        self.t = {t.name: t for t in self.r.tensors}
        self.files = [gguf_path]
        self.tensors = {}
        for t in self.r.tensors:
            pass
        # expose HF names that exist
        self._hf = {}
    def _g(self, name):
        g = g_name(name)
        if g is None or g not in self.t:
            raise ew.ExportError(f"tensor {name} ({g}) not found in the GGUF")
        return self.t[g]
    def __contains__(self, name):
        g = g_name(name)
        return g is not None and g in self.t
    def shape(self, name):
        t = self._g(name)
        return tuple(int(x) for x in reversed(t.shape))  # ggml ne -> row-major
    def read_rows_f32(self, name, r0, r1):
        t = self._g(name)
        shp = self.shape(name)
        data = t.data
        if len(shp) == 1:
            return np.asarray(dequantize(np.asarray(data), t.tensor_type), dtype=np.float32).reshape(-1)[r0:r1].copy()
        rows = np.asarray(data).reshape(shp[0], -1)[r0:r1]
        return np.asarray(dequantize(rows, t.tensor_type), dtype=np.float32).reshape((r1 - r0,) + shp[1:])
    def read_f32(self, name):
        return self.read_rows_f32(name, 0, self.shape(name)[0])
    def close(self):
        pass

_orig_write_q8 = ew.write_q8_matrix

def write_q8_matrix(out, ck, name, expected_shape, scale_dtype, tied_check=None):
    """Q8_0 GGUF tensor + fp16 scales: copy the ggml blocks bit-exactly
    ([fp16 d][32 x int8] per block -> per row [K int8][K/32 fp16])."""
    t = ck._g(name) if isinstance(ck, GGUFCheckpoint) else None
    if t is None or t.tensor_type != gguf.GGMLQuantizationType.Q8_0 or scale_dtype != "fp16" or tied_check:
        return _orig_write_q8(out, ck, name, expected_shape, scale_dtype, tied_check)
    shape = ck.shape(name)
    if shape != tuple(expected_shape):
        raise ew.ExportError(f"{name}: got {shape}, expected {tuple(expected_shape)}")
    M, K = shape
    nb = K // 32
    blk = np.asarray(t.data).reshape(M, nb, 34)
    step = 4096
    for r0 in range(0, M, step):
        b = blk[r0:r0 + step]
        q = b[:, :, 2:].reshape(b.shape[0], K)
        s = b[:, :, :2].reshape(b.shape[0], nb * 2)
        out.write(np.concatenate([q, s], axis=1).tobytes())
    COPIED.append(name)
    return 0.0

COPIED = []
ew.Checkpoint = GGUFCheckpoint
ew.write_q8_matrix = write_q8_matrix
sys.argv = ["export_weights.py", "--model-dir", hf_dir, "--out", out] + extra
ew.main()
print(f"gguf2asmbin: {len(COPIED)} Q8_0 matrices copied bit-exactly from the GGUF")
