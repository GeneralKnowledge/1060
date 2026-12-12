# Compression ladder: /tmp/mc/runs/v2-8m

File pytorch_model.bin 112.4 MB, dtypes ['bool', 'float32'], 19.70M params stored, 19.70M unique.

The file also stores 33.6 MB of attention-mask buffers (see lossless: derivable from the config, so 0 bits needed).

Exact duplicate tensors (stored twice): [['transformer.h.0.attn.attention.bias', 'transformer.h.2.attn.attention.bias', 'transformer.h.4.attn.attention.bias', 'transformer.h.6.attn.attention.bias'], ['transformer.h.0.attn.attention.masked_bias', 'transformer.h.1.attn.attention.masked_bias', 'transformer.h.2.attn.attention.masked_bias', 'transformer.h.3.attn.attention.masked_bias', 'transformer.h.4.attn.attention.masked_bias', 'transformer.h.5.attn.attention.masked_bias', 'transformer.h.6.attn.attention.masked_bias', 'transformer.h.7.attn.attention.masked_bias'], ['transformer.h.1.attn.attention.bias', 'transformer.h.3.attn.attention.bias', 'transformer.h.5.attn.attention.bias', 'transformer.h.7.attn.attention.bias']]

Naming: the checkpoint's label counts roughly the non-vocabulary parameters (6.8M here: blocks + positions + norms); the vocabulary matrix (tied, stored once) adds 12.9M. 'Stored' = every array in the file except buffers; 'unique' = after removing exact duplicates.

| part | params | share |
|---|---:|---:|
| embed | 12.87M | 65.3% |
| mlp | 4.19M | 21.3% |
| attn | 2.10M | 10.6% |
| pos | 0.52M | 2.7% |
| small | 0.02M | 0.1% |

Reference (numpy fp32): PPL 4.145 on 16352 tokens; prefill 673 tok/s, decode 247 tok/s (CPU numpy).
Vocabulary: 1455 of 50257 tokens appear in the eval text; reference puts 3.49e-02 probability on the rest.
Training text sample: 18313 distinct tokens; the reference puts 1.11e-04 probability outside them, and 1 eval tokens fall outside.

## Lossless (bit-exact, round trips verified)

Whole model, unique tensors: 27.01 bits/param byte-shuffled + zstd, 29.61 plain (fp32 = 32).

Stored buffers: 16, 33.6 MB, all exactly regenerated from the config: True.

| tensor | part | exact fp16 | exact bf16 | unique values | dup rows | coded bits | H(exp) |
|---|---|---:|---:|---:|---:|---:|---:|
| transformer.wte.weight | embed | 0.000 | 0.000 | 11805847 | 0 | 26.86 | 2.54 |
| transformer.wpe.weight | pos | 0.000 | 0.000 | 521309 | 0 | 26.57 | 2.68 |
| transformer.h.0.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65513 | 0 | 27.72 | 2.63 |
| transformer.h.0.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65512 | 0 | 27.58 | 2.57 |
| transformer.h.0.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65505 | 0 | 27.68 | 2.69 |
| transformer.h.0.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65507 | 0 | 27.65 | 2.57 |
| transformer.h.0.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261654 | 0 | 27.20 | 2.57 |
| transformer.h.0.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261698 | 0 | 27.13 | 2.56 |
| transformer.h.1.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65517 | 0 | 27.69 | 2.65 |
| transformer.h.1.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65513 | 0 | 27.63 | 2.58 |
| transformer.h.1.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65509 | 0 | 27.70 | 2.65 |
| transformer.h.1.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65501 | 0 | 27.73 | 2.58 |
| transformer.h.1.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261658 | 0 | 27.20 | 2.58 |
| transformer.h.1.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261671 | 0 | 27.10 | 2.55 |
| transformer.h.2.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65503 | 0 | 27.72 | 2.65 |
| transformer.h.2.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65510 | 0 | 27.68 | 2.59 |
| transformer.h.2.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65510 | 0 | 27.62 | 2.61 |
| transformer.h.2.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65503 | 0 | 27.66 | 2.57 |
| transformer.h.2.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261646 | 0 | 27.20 | 2.58 |
| transformer.h.2.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261698 | 0 | 27.10 | 2.55 |
| transformer.h.3.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65500 | 0 | 27.72 | 2.65 |
| transformer.h.3.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65510 | 0 | 27.66 | 2.58 |
| transformer.h.3.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65511 | 0 | 27.66 | 2.64 |
| transformer.h.3.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65509 | 0 | 27.66 | 2.57 |
| transformer.h.3.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261624 | 0 | 27.21 | 2.58 |
| transformer.h.3.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261688 | 0 | 27.10 | 2.55 |
| transformer.h.4.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65505 | 0 | 27.68 | 2.64 |
| transformer.h.4.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65507 | 0 | 27.69 | 2.59 |
| transformer.h.4.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65510 | 0 | 27.62 | 2.61 |
| transformer.h.4.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65511 | 0 | 27.67 | 2.56 |
| transformer.h.4.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261677 | 0 | 27.20 | 2.59 |
| transformer.h.4.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261676 | 0 | 27.10 | 2.56 |
| transformer.h.5.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65511 | 0 | 27.75 | 2.65 |
| transformer.h.5.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65505 | 0 | 27.70 | 2.59 |
| transformer.h.5.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65509 | 0 | 27.63 | 2.61 |
| transformer.h.5.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65506 | 0 | 27.68 | 2.57 |
| transformer.h.5.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261700 | 0 | 27.20 | 2.58 |
| transformer.h.5.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261704 | 0 | 27.12 | 2.55 |
| transformer.h.6.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65508 | 0 | 27.70 | 2.61 |
| transformer.h.6.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65502 | 0 | 27.70 | 2.59 |
| transformer.h.6.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65510 | 0 | 27.61 | 2.59 |
| transformer.h.6.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65498 | 0 | 27.66 | 2.56 |
| transformer.h.6.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261677 | 0 | 27.20 | 2.57 |
| transformer.h.6.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261683 | 0 | 27.14 | 2.55 |
| transformer.h.7.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 65507 | 0 | 27.72 | 2.59 |
| transformer.h.7.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 65506 | 0 | 27.69 | 2.61 |
| transformer.h.7.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 65505 | 0 | 27.61 | 2.57 |
| transformer.h.7.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 65504 | 0 | 27.68 | 2.61 |
| transformer.h.7.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 261685 | 0 | 27.19 | 2.55 |
| transformer.h.7.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 261631 | 0 | 27.20 | 2.56 |

Exact factorisation check (numerical rank at fp32 tolerance vs full rank):

| matrix | shape | full | numerical rank | rank for 90% / 99% / 99.9% energy |
|---|---|---:|---:|---|
| transformer.wte.weight | [50257, 256] | 256 | 256 | 191 / 248 / 255 |
| transformer.wpe.weight | [2048, 256] | 256 | 256 | 145 / 240 / 255 |
| transformer.h.0.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 101 / 180 / 221 |
| transformer.h.0.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 100 / 178 / 218 |
| transformer.h.0.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 123 / 192 / 226 |
| transformer.h.0.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 109 / 182 / 220 |
| transformer.h.0.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 184 / 243 / 254 |
| transformer.h.0.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 193 / 246 / 255 |
| transformer.h.1.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 106 / 181 / 220 |
| transformer.h.1.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 101 / 178 / 219 |
| transformer.h.1.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 124 / 194 / 226 |
| transformer.h.1.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 112 / 186 / 223 |
| transformer.h.1.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 177 / 241 / 253 |
| transformer.h.1.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 191 / 246 / 255 |
| transformer.h.2.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 110 / 185 / 222 |
| transformer.h.2.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 98 / 177 / 217 |
| transformer.h.2.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 121 / 191 / 226 |
| transformer.h.2.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 119 / 189 / 225 |
| transformer.h.2.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 178 / 241 / 253 |
| transformer.h.2.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 190 / 245 / 254 |
| transformer.h.3.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 106 / 180 / 219 |
| transformer.h.3.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 101 / 178 / 218 |
| transformer.h.3.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 120 / 191 / 226 |
| transformer.h.3.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 114 / 187 / 224 |
| transformer.h.3.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 179 / 241 / 253 |
| transformer.h.3.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 189 / 245 / 254 |
| transformer.h.4.attn.attention.q_proj.weight | [256, 256] | 256 | 255 | 107 / 182 / 221 |
| transformer.h.4.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 94 / 173 / 214 |
| transformer.h.4.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 119 / 190 / 226 |
| transformer.h.4.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 118 / 189 / 225 |
| transformer.h.4.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 179 / 242 / 254 |
| transformer.h.4.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 189 / 245 / 254 |
| transformer.h.5.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 101 / 179 / 219 |
| transformer.h.5.attn.attention.k_proj.weight | [256, 256] | 256 | 255 | 91 / 170 / 213 |
| transformer.h.5.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 119 / 190 / 226 |
| transformer.h.5.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 113 / 186 / 223 |
| transformer.h.5.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 176 / 240 / 253 |
| transformer.h.5.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 188 / 245 / 255 |
| transformer.h.6.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 99 / 178 / 219 |
| transformer.h.6.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 95 / 174 / 216 |
| transformer.h.6.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 119 / 190 / 225 |
| transformer.h.6.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 114 / 186 / 223 |
| transformer.h.6.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 175 / 240 / 253 |
| transformer.h.6.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 184 / 244 / 255 |
| transformer.h.7.attn.attention.q_proj.weight | [256, 256] | 256 | 256 | 89 / 168 / 213 |
| transformer.h.7.attn.attention.k_proj.weight | [256, 256] | 256 | 256 | 91 / 171 / 214 |
| transformer.h.7.attn.attention.v_proj.weight | [256, 256] | 256 | 256 | 115 / 186 / 223 |
| transformer.h.7.attn.attention.out_proj.weight | [256, 256] | 256 | 256 | 121 / 189 / 224 |
| transformer.h.7.mlp.c_fc.weight | [1024, 256] | 256 | 256 | 166 / 237 / 253 |
| transformer.h.7.mlp.c_proj.weight | [256, 1024] | 256 | 256 | 182 / 242 / 255 |

Low-rank predictor + exact residual (bits/param; rank 0 = coding W alone):

- transformer.wte.weight: r=0: 26.86, r=16: 28.25, r=64: 31.02, r=128: 34.77
- transformer.h.0.attn.attention.q_proj.weight: r=0: 27.68, r=16: 30.59, r=64: 35.89, r=128: 42.81
- transformer.h.0.attn.attention.k_proj.weight: r=0: 27.72, r=16: 30.45, r=64: 35.79, r=128: 42.66
- transformer.h.0.attn.attention.v_proj.weight: r=0: 27.58, r=16: 30.73, r=64: 36.05, r=128: 43.06
- transformer.h.0.attn.attention.out_proj.weight: r=0: 27.65, r=16: 30.62, r=64: 35.86, r=128: 42.69
- transformer.h.0.mlp.c_fc.weight: r=0: 27.20, r=16: 29.28, r=64: 32.62, r=128: 37.17
- transformer.h.0.mlp.c_proj.weight: r=0: 27.13, r=16: 29.34, r=64: 32.69, r=128: 37.24
- transformer.h.1.attn.attention.q_proj.weight: r=0: 27.70, r=16: 30.49, r=64: 35.81, r=128: 42.74
- transformer.h.1.attn.attention.k_proj.weight: r=0: 27.69, r=16: 30.45, r=64: 35.80, r=128: 42.71
- transformer.h.1.attn.attention.v_proj.weight: r=0: 27.63, r=16: 30.77, r=64: 36.04, r=128: 43.11
- transformer.h.1.attn.attention.out_proj.weight: r=0: 27.73, r=16: 30.66, r=64: 35.85, r=128: 42.77
- transformer.h.1.mlp.c_fc.weight: r=0: 27.20, r=16: 29.22, r=64: 32.56, r=128: 37.10
- transformer.h.1.mlp.c_proj.weight: r=0: 27.10, r=16: 29.33, r=64: 32.67, r=128: 37.21
- transformer.h.2.attn.attention.q_proj.weight: r=0: 27.62, r=16: 30.48, r=64: 35.85, r=128: 42.78
- transformer.h.2.attn.attention.k_proj.weight: r=0: 27.72, r=16: 30.45, r=64: 35.80, r=128: 42.73
- transformer.h.2.attn.attention.v_proj.weight: r=0: 27.68, r=16: 30.74, r=64: 36.00, r=128: 42.94
- transformer.h.2.attn.attention.out_proj.weight: r=0: 27.66, r=16: 30.69, r=64: 35.95, r=128: 42.85
- transformer.h.2.mlp.c_fc.weight: r=0: 27.20, r=16: 29.23, r=64: 32.57, r=128: 37.10
- transformer.h.2.mlp.c_proj.weight: r=0: 27.10, r=16: 29.33, r=64: 32.66, r=128: 37.18
- transformer.h.3.attn.attention.q_proj.weight: r=0: 27.66, r=16: 30.44, r=64: 35.78, r=128: 42.74
- transformer.h.3.attn.attention.k_proj.weight: r=0: 27.72, r=16: 30.44, r=64: 35.79, r=128: 42.70
- transformer.h.3.attn.attention.v_proj.weight: r=0: 27.66, r=16: 30.67, r=64: 35.94, r=128: 42.91
- transformer.h.3.attn.attention.out_proj.weight: r=0: 27.66, r=16: 30.65, r=64: 35.85, r=128: 42.77
- transformer.h.3.mlp.c_fc.weight: r=0: 27.21, r=16: 29.25, r=64: 32.59, r=128: 37.13
- transformer.h.3.mlp.c_proj.weight: r=0: 27.10, r=16: 29.33, r=64: 32.67, r=128: 37.20
- transformer.h.4.attn.attention.q_proj.weight: r=0: 27.62, r=16: 30.46, r=64: 35.80, r=128: 42.74
- transformer.h.4.attn.attention.k_proj.weight: r=0: 27.68, r=16: 30.34, r=64: 35.68, r=128: 42.57
- transformer.h.4.attn.attention.v_proj.weight: r=0: 27.69, r=16: 30.72, r=64: 36.00, r=128: 42.92
- transformer.h.4.attn.attention.out_proj.weight: r=0: 27.67, r=16: 30.68, r=64: 35.93, r=128: 42.83
- transformer.h.4.mlp.c_fc.weight: r=0: 27.20, r=16: 29.26, r=64: 32.61, r=128: 37.14
- transformer.h.4.mlp.c_proj.weight: r=0: 27.10, r=16: 29.33, r=64: 32.66, r=128: 37.19
- transformer.h.5.attn.attention.q_proj.weight: r=0: 27.63, r=16: 30.54, r=64: 35.73, r=128: 42.64
- transformer.h.5.attn.attention.k_proj.weight: r=0: 27.75, r=16: 30.44, r=64: 35.66, r=128: 42.52
- transformer.h.5.attn.attention.v_proj.weight: r=0: 27.70, r=16: 30.76, r=64: 36.00, r=128: 42.92
- transformer.h.5.attn.attention.out_proj.weight: r=0: 27.68, r=16: 30.65, r=64: 35.88, r=128: 42.77
- transformer.h.5.mlp.c_fc.weight: r=0: 27.20, r=16: 29.23, r=64: 32.56, r=128: 37.09
- transformer.h.5.mlp.c_proj.weight: r=0: 27.12, r=16: 29.32, r=64: 32.65, r=128: 37.18
- transformer.h.6.attn.attention.q_proj.weight: r=0: 27.61, r=16: 30.39, r=64: 35.66, r=128: 42.56
- transformer.h.6.attn.attention.k_proj.weight: r=0: 27.70, r=16: 30.32, r=64: 35.62, r=128: 42.55
- transformer.h.6.attn.attention.v_proj.weight: r=0: 27.70, r=16: 30.75, r=64: 36.02, r=128: 42.92
- transformer.h.6.attn.attention.out_proj.weight: r=0: 27.66, r=16: 30.65, r=64: 35.90, r=128: 42.77
- transformer.h.6.mlp.c_fc.weight: r=0: 27.20, r=16: 29.22, r=64: 32.54, r=128: 37.07
- transformer.h.6.mlp.c_proj.weight: r=0: 27.14, r=16: 29.31, r=64: 32.64, r=128: 37.15
- transformer.h.7.attn.attention.q_proj.weight: r=0: 27.61, r=16: 30.37, r=64: 35.51, r=128: 42.33
- transformer.h.7.attn.attention.k_proj.weight: r=0: 27.72, r=16: 30.33, r=64: 35.58, r=128: 42.45
- transformer.h.7.attn.attention.v_proj.weight: r=0: 27.69, r=16: 30.81, r=64: 36.04, r=128: 42.88
- transformer.h.7.attn.attention.out_proj.weight: r=0: 27.68, r=16: 30.91, r=64: 36.16, r=128: 43.01
- transformer.h.7.mlp.c_fc.weight: r=0: 27.19, r=16: 29.18, r=64: 32.48, r=128: 36.98
- transformer.h.7.mlp.c_proj.weight: r=0: 27.20, r=16: 29.30, r=64: 32.63, r=128: 37.13

Attention gauge rewrite (exactly equivalent in exact arithmetic): 65536 of 19702528 params need not be stored (0.33%); measured fp32 drift: KL 3.00e-07, top-1 0.9998, greedy identical 20/20; worst block condition number 34. MLP neuron order is another 8.6 KiB of pure symmetry.

Compact storage round trip: saved WITHOUT the identity columns (78.72 MB vs 78.81 MB dense fp32), reloaded: weights bit-exact True, logits bit-exact True. Executed directly (identity part as a gather, never rebuilt): KL 3.00e-07, top-1 0.9998, greedy identical 20/20.

## Lossy ladder

| format | parts | MB total | bpw (compressed parts) | PPL | KL | top-1 agree | greedy identical | prefix agree |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | blocks | 66.23 | 16.00 | 4.144 | 0.0000 | 0.999 | 20/20 | 1.00 |
| fp16 | embed | 53.08 | 16.00 | 4.145 | 0.0000 | 1.000 | 20/20 | 1.00 |
| fp16 | all | 39.45 | 16.00 | 4.144 | 0.0000 | 1.000 | 20/20 | 1.00 |
| int8 | blocks | 59.97 | 8.05 | 4.146 | 0.0014 | 0.983 | 13/20 | 0.76 |
| int8 | embed | 40.31 | 8.06 | 4.149 | 0.0003 | 0.993 | 13/20 | 0.86 |
| int8 | all | 19.91 | 8.06 | 4.150 | 0.0017 | 0.983 | 13/20 | 0.77 |
| q4_0 | blocks | 57.18 | 4.50 | 4.964 | 0.1888 | 0.802 | 0/20 | 0.12 |
| q4_0 | embed | 34.58 | 4.50 | 4.371 | 0.0565 | 0.898 | 1/20 | 0.25 |
| q4_0 | all | 11.15 | 4.50 | 5.363 | 0.2659 | 0.774 | 0/20 | 0.09 |
| q3 | blocks | 56.40 | 3.50 | 12.451 | 1.1940 | 0.531 | 0/20 | 0.05 |
| q3 | embed | 32.98 | 3.50 | 5.208 | 0.2442 | 0.785 | 0/20 | 0.15 |
| q3 | all | 8.69 | 3.50 | 19.831 | 1.6632 | 0.440 | 0/20 | 0.02 |
| q2 | blocks | 55.61 | 2.50 | 2549.250 | 6.5501 | 0.058 | 0/20 | 0.00 |
| q2 | embed | 31.37 | 2.50 | 12.763 | 1.1943 | 0.514 | 0/20 | 0.04 |
| q2 | all | 6.23 | 2.50 | 7793.715 | 7.7478 | 0.027 | 0/20 | 0.00 |
| ternary | blocks | 55.02 | 1.75 | 836.296 | 5.3750 | 0.107 | 0/20 | 0.00 |
| ternary | embed | 30.16 | 1.75 | 16.134 | 1.4473 | 0.463 | 0/20 | 0.04 |
| ternary | all | 4.39 | 1.75 | 970.585 | 5.5512 | 0.076 | 0/20 | 0.00 |
| lb0.55 | blocks | 54.03 | 0.48 | 2639524.124 | 13.2606 | 0.031 | 0/20 | 0.00 |
| lb0.55 | embed | 28.16 | 0.50 | 1429.813 | 6.0024 | 0.052 | 0/20 | 0.00 |
| lb0.55 | all | 1.31 | 0.50 | 25516.552 | 8.7089 | 0.054 | 0/20 | 0.00 |
| hyb0.55+t | blocks | 55.40 | 2.23 | 306.556 | 4.2888 | 0.183 | 0/20 | 0.01 |
| trim+fp32 | all | 46.11 | 18.71 | 4.149 | 0.0028 | 0.999 | 20/20 | 1.00 |
| trim+int8 | all | 11.67 | 4.71 | 4.154 | 0.0045 | 0.982 | 13/20 | 0.77 |
| trim+q4_0 | all | 6.56 | 2.63 | 5.369 | 0.2686 | 0.774 | 0/20 | 0.09 |
| trim+q3 | all | 5.12 | 2.05 | 19.835 | 1.6647 | 0.440 | 0/20 | 0.02 |

<details><summary>fp16 / blocks</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings and the slide and the sandbox. They liked the park. They liked the park. They liked the park. They liked the park. They liked the park. They liked

> Anna and Ben are twins. They like to play with their toys in their room. But sometimes they fight over the toys. One day, they both want to play with the same car. It is a big red car with four wheels and a horn.  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>fp16 / embed</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings and the slide and the sandbox. They liked the park. They liked the park. They liked the park. They liked the park. They liked the park. They liked

> Anna and Ben are twins. They like to play with their toys in their room. But sometimes they fight over the toys. One day, they both want to play with the same car. It is a big red car with four wheels and a horn.  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>fp16 / all</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings and the slide and the sandbox. They liked the park. They liked the park. They liked the park. They liked the park. They liked the park. They liked

> Anna and Ben are twins. They like to play with their toys in their room. But sometimes they fight over the toys. One day, they both want to play with the same car. It is a big red car with four wheels and a horn.  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>int8 / blocks</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings, the slide, and the sandbox. They liked the park. They liked the park. They liked the park.  But when they got to the park, they

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the closet. It has a bow and a tag that says "To Anna and Ben, from Grandma and Grandpa".  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>int8 / embed</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings and the slide and the sandbox. They liked the park. They liked the park. They liked the park. They liked the park.  But when they got to

> Anna and Ben are twins. They like to play with their toys in their room. But today, they have a problem. Their room is very messy. There are toys everywhere.  "Mom, can we clean our room?" Anna asks.  "No

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>int8 / all</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings, the slide, and the sandbox. They liked the park. They liked the park. They liked the park.  But when they got to the park, they

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the closet. It has a bow and a tag that says "To Anna and Ben, from Grandma and Grandpa".  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>q4_0 / blocks</summary>

> Lily and Tom were going to the park with Mom. They saw a big slide and ran to it. Mom followed them and helped them climb up the ladder. She was very high and fast.  "Be careful, Lily and Tom. The slide is very high and fast. You might

> Anna and Ben are twins. They like to play in the park. They see a big slide. They want to go on the slide. They run to the slide.  But there is a problem. There is a problem. The slide is too high for them

> Lily and Ben were very happy. They had a big house, a big yard, and a big dog. They played and laughed in the big house all day. But then, Lily's mom came in and said, "Lily, you need to clean up your room

</details>

<details><summary>q4_0 / embed</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings, the slide, and the sandbox. They liked the slide. They liked the sandbox. They liked the swings, the sandbox, and the sandbox.  But when

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the closet. They wonder what is inside.  "Let's open it!" Anna says.  "OK!" Ben says.

> Lily and Ben were very happy. They thanked the man and ran to the swings. They swung high and low, and laughed and sang. They had a lot of fun.  But then, they saw a big dog. The dog was black and white, and had

</details>

<details><summary>q4_0 / all</summary>

> Lily and Tom were going to the park with Mom. They were very happy and excited. They saw a big slide and ran to it. Mom followed them and took them to the slide. She climbed up the ladder and sat on the slide. She told them to be careful and to hold on

> Anna and Ben are twins. They like to play in the park. They have a big slide, a swing, and a sandbox. They also have a dog named Spot. Spot is a friendly dog. He likes to play with them.  One day, Anna

> Lily and Ben were very happy. They had a big box of toys and a big box. They were having a lot of them. They were having a lot of fun.  "Look, Lily, I have a big box of toys!" Ben said, and he

</details>

<details><summary>q3 / blocks</summary>

> Lily and Tom were going to the park with Mom. They liked to play on the big things theyhehehelf. They liked to look at all at the pretty things.  One day, Mom said, "Let's go to the big wide world show." They went with them

> Anna and Ben are twins. They like to go to many things. They like to many people go places. They like to see many people go. They listen to their mom and dad and dad say they are welcome. They are happy. They like to go to see

> Lily and Ben were very happy. They wanted to see the big, pretty things in the big, pretty things. They were excited and all the people would come to look at them.  One day, they were very excited. They wanted to see everything. They went

</details>

<details><summary>q3 / embed</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked to play on the swings and the slide. They also liked to look at the big slide. It was very high and shiny.  "Look, Lily, there is a slide!" Tom said.

> Anna and Ben are twins. They like to play in the house. They have many toys and books and games. But they do not like to share.  One day, Mom and Dad tell them to behave. They have a big fight. They want to make

> Lily and Ben were very happy. They had a new friend. They decided to go to the park and play together. They had a lot of fun and laughed a lot. They were the best friends ever. 

</details>

<details><summary>q3 / all</summary>

> Lily and Tom were going to the park with Mom. They wanted to see all the toys. They wanted to see all the toys.  One day, Mom said, she would go to a time to a time with the boss boss boss. She did not talk to tell the boss.

> Anna and Ben are twins. They want to go to the big hall. They like to go to the hall. Mom and the big people will see you. She tells you will know to behave.  One lady starts the big people. She tells them to behave

> Lily and Ben were very happy. They wanted to see more and learn about the world. They were curious and fun. They wanted to see more and more things. They were curious and fun things. They were excited more space for the big and the gate. They were curious

</details>

<details><summary>q2 / blocks</summary>

> Lily and Tom were going to the park with Mom. too.Tal more haduits and more had," pitch pitch pitch pitch on. pitch pitch pitch pitch pitch and pitch pitch pitch and then. toessow,ut. for for, did toine, their that. and set. and

> Anna and Ben are twins.  pair of, with to today, with to also with to also with that for also also also also also also also also also also also also also also also also also also also also also also also also also also also also also also also

> Lily and Ben were very happy. , From with, friends, friends, friends, friends too too too too, a wide grow wide-as their wide than on their wide and their mighty wide-ardar up their wide-ard. their mighty. large.

</details>

<details><summary>q2 / embed</summary>

> Lily and Tom were going to the park with Mom. The park had a big playground with slides and swings and slides. Lily and Tom were waiting for their lunch. Mom called them to go home and they put on the stairs and goes to their bikes.  Lily and Tom rode their

> Anna and Ben are twins. They go to each other and share their toys. They have fun with their toys.  " says, "This is our theater. We share our toys and we share our toys and we share our toys. We share and we share

> Lily and Ben were very happy. They clapped their hands and thanked Ben's mommy.  "Mom said, they clapped their hands and said "Good job, Ben!" 

</details>

<details><summary>q2 / all</summary>

> Lily and Tom were going to the park with Mom. kilograms.cer.cercercercercercercercercercercercercercercer,cer, Cop, Cop, Cop, Samcher. pursue itumber by others others others, general in their . late, soccer sports

> Anna and Ben are twins. They both hungry and."."." them." them." them." them." pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair pair

> Lily and Ben were very happy. "ah,cercercercercercercercercercercercercercercercerchercher.anaanaanaanaanaanaanaana. aid of for for for one without for one without for one without for onebors

</details>

<details><summary>ternary / blocks</summary>

> Lily and Tom were going to the park with Mom. She was her baby bird that she had her baby bird. She was her baby bird. She had had had had had had had had had had had had had had had had had had had had had had had had had had had had had

> Anna and Ben are twins. She can her baby bird. She can her baby bird about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about

> Lily and Ben were very happy. She was time to her baby bird. She was from about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about about

</details>

<details><summary>ternary / embed</summary>

> Lily and Tom were going to the park with Mom. They had to play on the swings and to have a picnic. But they had to come back on the bus, because it had to a park to a park.  They got to the park and got to the park. They got

> Anna and Ben are twins. They like to play with their ball and ball. They are to be your friends and to be your friends. They always want to be your friends and to be your friends. They always want to make them happy. They are your friends.

> Lily and Ben were very happy. They had a new pet to play with. They were happy to have it. They hugged it and said:  They had to make it to a surprise. A surprise to a new family. A family of a family of the fullest

</details>

<details><summary>ternary / all</summary>

> Lily and Tom were going to the park with Mom. was the had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had had of of of of

> Anna and Ben are twins. She thinks pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink pink

> Lily and Ben were very happy. She was of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of of

</details>

<details><summary>lb0.55 / blocks</summary>

> Lily and Tom were going to the park with Mom.................................................

> Anna and Ben are twins.................................................

> Lily and Ben were very happy.................................................

</details>

<details><summary>lb0.55 / embed</summary>

> Lily and Tom were going to the park with Mom. an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an

> Anna and Ben are twins.,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,

> Lily and Ben were very happy. the an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an an

</details>

<details><summary>lb0.55 / all</summary>

> Lily and Tom were going to the park with Mom.,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,

> Anna and Ben are twins.,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,

> Lily and Ben were very happy.,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,

</details>

<details><summary>hyb0.55+t / blocks</summary>

> Lily and Tom were going to the park with Mom. She started started called called called called called called called it was called called called it was it she had a time. She thanked the face asked. She thanked of theth of thethththththth. She thanked to cry.

> Anna and Ben are twins. They both agreed, and should should should should should should should should should should be other other's. The next day the next day the next. The next day the next to the next. 

> Lily and Ben were very happy. She thanked thanked thanked thanked and went up one a new. She had a new of the next day she had a new she had more every day more more more more more more.   One day every day it another a different of

</details>

<details><summary>trim+fp32 / all</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings and the slide and the sandbox. They liked the park. They liked the park. They liked the park. They liked the park. They liked the park. They liked

> Anna and Ben are twins. They like to play with their toys in their room. But sometimes they fight over the toys. One day, they both want to play with the same car. It is a big red car with four wheels and a horn.  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>trim+int8 / all</summary>

> Lily and Tom were going to the park with Mom. They were very happy. They liked the park. They liked the swings, the slide, and the sandbox. They liked the park. They liked the park. They liked the park.  But when they got to the park, they

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the closet. It has a bow and a tag that says "To Anna and Ben, from Grandma and Grandpa".  "

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the dog and the man. They were very happy. 

</details>

<details><summary>trim+q4_0 / all</summary>

> Lily and Tom were going to the park with Mom. They were very happy and excited. They saw a big slide and ran to it. Mom followed them and took them to the slide. She climbed up the ladder and sat on the slide. She told them to be careful and to hold on

> Anna and Ben are twins. They like to play in the park. They have a big slide, a swing, and a sandbox. They also have a dog named Spot. Spot is a friendly dog. He likes to play with them.  One day, Anna

> Lily and Ben were very happy. They had a big box of toys and a big box. They were having a lot of them. They were having a lot of fun.  "Look, Lily, I have a big box of toys!" Ben said, and he

</details>

<details><summary>trim+q3 / all</summary>

> Lily and Tom were going to the park with Mom. They wanted to see all the toys. They wanted to see all the toys.  One day, Mom said, she would go to a time to a time with the boss boss boss. She did not talk to tell the boss.

> Anna and Ben are twins. They want to go to the big hall. They like to go to the hall. Mom and the big people will see you. She tells you will know to behave.  One lady starts the big people. She tells them to behave

> Lily and Ben were very happy. They wanted to see more and learn about the world. They were curious and fun. They wanted to see more and more things. They were curious and fun things. They were excited more space for the big and the gate. They were curious

</details>

## Structure probe (energy captured, real / shuffled; parameter budget 1/16 of dense)

| matrix | low-rank | Toeplitz | block-circ 32 | Kronecker | block dictionary | TT r16 | top-25% 16x16 blocks |
|---|---|---|---|---|---|---|---|
| transformer.wte.weight [50240, 256] | 0.381 / 0.066 | 0.003 / 0.004 | 0.036 / 0.032 | 0.328 / 0.109 | 0.280 / 0.066 | 0.240 / 0.009 | 0.359 / 0.286 |
| transformer.wpe.weight [2048, 256] | 0.665 / 0.094 | 0.003 / 0.004 | 0.022 / 0.031 | 0.652 / 0.110 | 0.630 / 0.095 | 0.649 / 0.094 | 0.636 / 0.314 |
| transformer.h.0.attn.attention.q_proj.weight [256, 256] | 0.388 / 0.114 | 0.007 / 0.008 | 0.033 / 0.031 | 0.193 / 0.116 | 0.188 / 0.114 | 0.406 / 0.339 | 0.479 / 0.296 |
| transformer.h.0.attn.attention.k_proj.weight [256, 256] | 0.415 / 0.112 | 0.008 / 0.007 | 0.032 / 0.031 | 0.174 / 0.114 | 0.157 / 0.113 | 0.390 / 0.337 | 0.409 / 0.287 |
| transformer.h.0.attn.attention.v_proj.weight [256, 256] | 0.136 / 0.112 | 0.008 / 0.009 | 0.030 / 0.031 | 0.122 / 0.114 | 0.122 / 0.112 | 0.341 / 0.335 | 0.341 / 0.279 |
| transformer.h.0.attn.attention.out_proj.weight [256, 256] | 0.178 / 0.114 | 0.008 / 0.008 | 0.032 / 0.032 | 0.122 / 0.114 | 0.121 / 0.114 | 0.343 / 0.338 | 0.363 / 0.284 |
| transformer.h.0.mlp.c_fc.weight [1024, 256] | 0.151 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.125 / 0.112 | 0.107 / 0.097 | 0.122 / 0.106 | 0.289 / 0.280 |
| transformer.h.0.mlp.c_proj.weight [256, 1024] | 0.106 / 0.097 | 0.005 / 0.005 | 0.031 / 0.031 | 0.113 / 0.114 | 0.097 / 0.098 | 0.107 / 0.106 | 0.279 / 0.278 |
| transformer.h.1.attn.attention.q_proj.weight [256, 256] | 0.292 / 0.113 | 0.008 / 0.008 | 0.032 / 0.033 | 0.133 / 0.114 | 0.131 / 0.112 | 0.349 / 0.338 | 0.377 / 0.287 |
| transformer.h.1.attn.attention.k_proj.weight [256, 256] | 0.363 / 0.114 | 0.008 / 0.009 | 0.032 / 0.032 | 0.155 / 0.114 | 0.146 / 0.114 | 0.369 / 0.339 | 0.386 / 0.285 |
| transformer.h.1.attn.attention.v_proj.weight [256, 256] | 0.151 / 0.114 | 0.007 / 0.008 | 0.031 / 0.032 | 0.122 / 0.114 | 0.121 / 0.112 | 0.342 / 0.335 | 0.339 / 0.283 |
| transformer.h.1.attn.attention.out_proj.weight [256, 256] | 0.170 / 0.112 | 0.007 / 0.008 | 0.032 / 0.031 | 0.119 / 0.113 | 0.119 / 0.112 | 0.343 / 0.338 | 0.353 / 0.280 |
| transformer.h.1.mlp.c_fc.weight [1024, 256] | 0.188 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.138 / 0.112 | 0.117 / 0.097 | 0.136 / 0.107 | 0.287 / 0.283 |
| transformer.h.1.mlp.c_proj.weight [256, 1024] | 0.110 / 0.097 | 0.005 / 0.005 | 0.031 / 0.031 | 0.113 / 0.113 | 0.097 / 0.097 | 0.106 / 0.106 | 0.281 / 0.279 |
| transformer.h.2.attn.attention.q_proj.weight [256, 256] | 0.283 / 0.113 | 0.007 / 0.008 | 0.030 / 0.032 | 0.127 / 0.114 | 0.125 / 0.113 | 0.346 / 0.336 | 0.358 / 0.283 |
| transformer.h.2.attn.attention.k_proj.weight [256, 256] | 0.401 / 0.116 | 0.007 / 0.008 | 0.031 / 0.032 | 0.171 / 0.115 | 0.150 / 0.112 | 0.389 / 0.339 | 0.402 / 0.302 |
| transformer.h.2.attn.attention.v_proj.weight [256, 256] | 0.146 / 0.113 | 0.007 / 0.008 | 0.031 / 0.032 | 0.119 / 0.113 | 0.119 / 0.110 | 0.339 / 0.335 | 0.318 / 0.281 |
| transformer.h.2.attn.attention.out_proj.weight [256, 256] | 0.153 / 0.114 | 0.008 / 0.008 | 0.031 / 0.030 | 0.116 / 0.112 | 0.116 / 0.112 | 0.339 / 0.333 | 0.321 / 0.281 |
| transformer.h.2.mlp.c_fc.weight [1024, 256] | 0.181 / 0.097 | 0.005 / 0.005 | 0.031 / 0.031 | 0.134 / 0.112 | 0.114 / 0.097 | 0.132 / 0.106 | 0.288 / 0.281 |
| transformer.h.2.mlp.c_proj.weight [256, 1024] | 0.114 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.113 / 0.113 | 0.097 / 0.097 | 0.106 / 0.107 | 0.282 / 0.279 |
| transformer.h.3.attn.attention.q_proj.weight [256, 256] | 0.263 / 0.111 | 0.007 / 0.007 | 0.032 / 0.030 | 0.125 / 0.115 | 0.122 / 0.113 | 0.344 / 0.338 | 0.353 / 0.280 |
| transformer.h.3.attn.attention.k_proj.weight [256, 256] | 0.362 / 0.115 | 0.007 / 0.008 | 0.031 / 0.031 | 0.151 / 0.114 | 0.140 / 0.114 | 0.370 / 0.339 | 0.378 / 0.296 |
| transformer.h.3.attn.attention.v_proj.weight [256, 256] | 0.162 / 0.111 | 0.008 / 0.008 | 0.030 / 0.032 | 0.116 / 0.114 | 0.115 / 0.113 | 0.338 / 0.338 | 0.304 / 0.279 |
| transformer.h.3.attn.attention.out_proj.weight [256, 256] | 0.172 / 0.112 | 0.008 / 0.008 | 0.032 / 0.033 | 0.118 / 0.112 | 0.117 / 0.112 | 0.338 / 0.336 | 0.317 / 0.281 |
| transformer.h.3.mlp.c_fc.weight [1024, 256] | 0.168 / 0.097 | 0.004 / 0.005 | 0.031 / 0.030 | 0.129 / 0.113 | 0.109 / 0.097 | 0.125 / 0.107 | 0.292 / 0.280 |
| transformer.h.3.mlp.c_proj.weight [256, 1024] | 0.113 / 0.098 | 0.005 / 0.005 | 0.031 / 0.031 | 0.113 / 0.113 | 0.097 / 0.098 | 0.108 / 0.107 | 0.283 / 0.279 |
| transformer.h.4.attn.attention.q_proj.weight [256, 256] | 0.285 / 0.114 | 0.007 / 0.008 | 0.031 / 0.032 | 0.122 / 0.114 | 0.121 / 0.112 | 0.342 / 0.338 | 0.326 / 0.281 |
| transformer.h.4.attn.attention.k_proj.weight [256, 256] | 0.418 / 0.113 | 0.007 / 0.008 | 0.031 / 0.031 | 0.158 / 0.114 | 0.137 / 0.114 | 0.368 / 0.337 | 0.398 / 0.289 |
| transformer.h.4.attn.attention.v_proj.weight [256, 256] | 0.162 / 0.111 | 0.008 / 0.007 | 0.031 / 0.031 | 0.117 / 0.113 | 0.116 / 0.111 | 0.338 / 0.335 | 0.314 / 0.282 |
| transformer.h.4.attn.attention.out_proj.weight [256, 256] | 0.151 / 0.116 | 0.009 / 0.008 | 0.032 / 0.033 | 0.115 / 0.113 | 0.115 / 0.111 | 0.336 / 0.332 | 0.297 / 0.283 |
| transformer.h.4.mlp.c_fc.weight [1024, 256] | 0.165 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.126 / 0.113 | 0.107 / 0.097 | 0.123 / 0.106 | 0.291 / 0.281 |
| transformer.h.4.mlp.c_proj.weight [256, 1024] | 0.114 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.114 / 0.113 | 0.097 / 0.097 | 0.107 / 0.106 | 0.282 / 0.280 |
| transformer.h.5.attn.attention.q_proj.weight [256, 256] | 0.320 / 0.115 | 0.008 / 0.008 | 0.033 / 0.030 | 0.128 / 0.114 | 0.124 / 0.114 | 0.344 / 0.339 | 0.358 / 0.281 |
| transformer.h.5.attn.attention.k_proj.weight [256, 256] | 0.458 / 0.112 | 0.009 / 0.008 | 0.031 / 0.032 | 0.171 / 0.114 | 0.146 / 0.113 | 0.373 / 0.338 | 0.395 / 0.288 |
| transformer.h.5.attn.attention.v_proj.weight [256, 256] | 0.148 / 0.111 | 0.008 / 0.009 | 0.031 / 0.031 | 0.117 / 0.112 | 0.116 / 0.111 | 0.340 / 0.333 | 0.318 / 0.283 |
| transformer.h.5.attn.attention.out_proj.weight [256, 256] | 0.163 / 0.112 | 0.009 / 0.008 | 0.032 / 0.031 | 0.118 / 0.115 | 0.118 / 0.113 | 0.340 / 0.337 | 0.313 / 0.280 |
| transformer.h.5.mlp.c_fc.weight [1024, 256] | 0.182 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.130 / 0.112 | 0.109 / 0.097 | 0.127 / 0.107 | 0.290 / 0.281 |
| transformer.h.5.mlp.c_proj.weight [256, 1024] | 0.118 / 0.098 | 0.005 / 0.005 | 0.032 / 0.031 | 0.113 / 0.112 | 0.097 / 0.097 | 0.106 / 0.106 | 0.282 / 0.280 |
| transformer.h.6.attn.attention.q_proj.weight [256, 256] | 0.285 / 0.112 | 0.007 / 0.009 | 0.031 / 0.032 | 0.123 / 0.113 | 0.120 / 0.113 | 0.345 / 0.337 | 0.345 / 0.281 |
| transformer.h.6.attn.attention.k_proj.weight [256, 256] | 0.391 / 0.113 | 0.008 / 0.007 | 0.031 / 0.031 | 0.147 / 0.113 | 0.127 / 0.113 | 0.353 / 0.333 | 0.351 / 0.283 |
| transformer.h.6.attn.attention.v_proj.weight [256, 256] | 0.149 / 0.113 | 0.008 / 0.009 | 0.031 / 0.032 | 0.116 / 0.114 | 0.114 / 0.114 | 0.340 / 0.337 | 0.318 / 0.282 |
| transformer.h.6.attn.attention.out_proj.weight [256, 256] | 0.159 / 0.115 | 0.008 / 0.008 | 0.030 / 0.032 | 0.119 / 0.114 | 0.119 / 0.113 | 0.342 / 0.336 | 0.321 / 0.281 |
| transformer.h.6.mlp.c_fc.weight [1024, 256] | 0.187 / 0.097 | 0.004 / 0.005 | 0.032 / 0.031 | 0.129 / 0.112 | 0.108 / 0.097 | 0.126 / 0.107 | 0.286 / 0.281 |
| transformer.h.6.mlp.c_proj.weight [256, 1024] | 0.122 / 0.096 | 0.005 / 0.005 | 0.031 / 0.031 | 0.114 / 0.112 | 0.099 / 0.097 | 0.107 / 0.106 | 0.283 / 0.279 |
| transformer.h.7.attn.attention.q_proj.weight [256, 256] | 0.283 / 0.112 | 0.007 / 0.007 | 0.031 / 0.031 | 0.118 / 0.112 | 0.115 / 0.111 | 0.338 / 0.333 | 0.323 / 0.282 |
| transformer.h.7.attn.attention.k_proj.weight [256, 256] | 0.370 / 0.113 | 0.008 / 0.008 | 0.032 / 0.031 | 0.140 / 0.115 | 0.127 / 0.113 | 0.353 / 0.335 | 0.335 / 0.284 |
| transformer.h.7.attn.attention.v_proj.weight [256, 256] | 0.141 / 0.113 | 0.009 / 0.008 | 0.032 / 0.030 | 0.129 / 0.115 | 0.129 / 0.113 | 0.345 / 0.335 | 0.392 / 0.286 |
| transformer.h.7.attn.attention.out_proj.weight [256, 256] | 0.131 / 0.113 | 0.008 / 0.008 | 0.032 / 0.032 | 0.139 / 0.114 | 0.138 / 0.112 | 0.348 / 0.337 | 0.443 / 0.284 |
| transformer.h.7.mlp.c_fc.weight [1024, 256] | 0.209 / 0.097 | 0.005 / 0.005 | 0.031 / 0.031 | 0.123 / 0.113 | 0.105 / 0.097 | 0.120 / 0.107 | 0.285 / 0.280 |
| transformer.h.7.mlp.c_proj.weight [256, 1024] | 0.134 / 0.097 | 0.005 / 0.005 | 0.032 / 0.031 | 0.114 / 0.113 | 0.097 / 0.097 | 0.107 / 0.106 | 0.283 / 0.279 |

## Sensitivity map (KL to reference when ONLY this matrix is compressed)

| matrix | fp16 | int8 | q6 | q5 | q4_0 | q3 | q2 | ternary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wte.weight | 0.0000 | 0.0002 | 0.0026 | 0.0111 | 0.0470 | 0.2333 | 1.1162 | 1.4765 |
| wpe.weight | 0.0000 | 0.0000 | 0.0002 | 0.0009 | 0.0032 | 0.0136 | 0.0824 | 0.1324 |
| h.0.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0018 | 0.0123 | 0.0183 |
| h.0.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0012 | 0.0046 | 0.0213 | 0.1302 | 0.1831 |
| h.0.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0006 | 0.0021 | 0.0101 | 0.0593 | 0.0671 |
| h.0.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0018 | 0.0086 | 0.0499 | 0.0602 |
| h.0.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0004 | 0.0019 | 0.0075 | 0.0410 | 0.2351 | 0.3578 |
| h.0.mlp.c_proj.weight | 0.0000 | 0.0001 | 0.0004 | 0.0017 | 0.0076 | 0.0396 | 0.2157 | 0.3817 |
| h.1.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0017 | 0.0090 | 0.0410 | 0.0789 |
| h.1.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0008 | 0.0048 | 0.0241 | 0.0514 |
| h.1.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0006 | 0.0021 | 0.0106 | 0.0752 | 0.0573 |
| h.1.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0005 | 0.0015 | 0.0086 | 0.0510 | 0.1055 |
| h.1.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0011 | 0.0041 | 0.0236 | 0.1504 | 0.1296 |
| h.1.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0011 | 0.0051 | 0.0232 | 0.1405 | 0.1475 |
| h.2.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0016 | 0.0096 | 0.0130 |
| h.2.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0005 | 0.0022 | 0.0103 | 0.0506 | 0.1043 |
| h.2.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0007 | 0.0028 | 0.0154 | 0.1000 | 0.0607 |
| h.2.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0003 | 0.0012 | 0.0062 | 0.0319 | 0.0388 |
| h.2.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0013 | 0.0048 | 0.0272 | 0.1546 | 0.1514 |
| h.2.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0010 | 0.0043 | 0.0227 | 0.1211 | 0.1236 |
| h.3.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0002 | 0.0010 | 0.0041 | 0.0255 | 0.0769 |
| h.3.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0009 | 0.0035 | 0.0209 | 0.0494 |
| h.3.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0006 | 0.0021 | 0.0149 | 0.0783 | 0.0644 |
| h.3.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0014 | 0.0076 | 0.0419 | 0.0678 |
| h.3.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0012 | 0.0047 | 0.0264 | 0.1719 | 0.1271 |
| h.3.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0012 | 0.0049 | 0.0259 | 0.1452 | 0.1263 |
| h.4.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0005 | 0.0025 | 0.0122 | 0.0324 |
| h.4.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0006 | 0.0021 | 0.0107 | 0.0515 | 0.0801 |
| h.4.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0009 | 0.0029 | 0.0188 | 0.1072 | 0.0698 |
| h.4.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0017 | 0.0084 | 0.0513 | 0.0564 |
| h.4.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0014 | 0.0060 | 0.0281 | 0.1688 | 0.1430 |
| h.4.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0011 | 0.0043 | 0.0264 | 0.1432 | 0.1394 |
| h.5.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0020 | 0.0142 | 0.0124 |
| h.5.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0007 | 0.0023 | 0.0132 | 0.0715 | 0.0994 |
| h.5.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0004 | 0.0012 | 0.0055 | 0.0246 | 0.1837 | 0.1098 |
| h.5.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0006 | 0.0021 | 0.0109 | 0.0534 | 0.0655 |
| h.5.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0004 | 0.0017 | 0.0063 | 0.0337 | 0.1998 | 0.1675 |
| h.5.mlp.c_proj.weight | 0.0000 | 0.0001 | 0.0003 | 0.0013 | 0.0050 | 0.0299 | 0.1665 | 0.1541 |
| h.6.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 0.0005 | 0.0025 | 0.0120 | 0.0149 |
| h.6.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0014 | 0.0065 | 0.0394 | 0.0645 |
| h.6.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0016 | 0.0048 | 0.0289 | 0.1912 | 0.0930 |
| h.6.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0005 | 0.0021 | 0.0109 | 0.0568 | 0.0607 |
| h.6.mlp.c_fc.weight | 0.0000 | 0.0001 | 0.0005 | 0.0020 | 0.0087 | 0.0395 | 0.2510 | 0.2129 |
| h.6.mlp.c_proj.weight | 0.0000 | 0.0001 | 0.0004 | 0.0016 | 0.0064 | 0.0321 | 0.1997 | 0.1771 |
| h.7.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0003 | 0.0009 | 0.0054 | 0.0253 | 0.0332 |
| h.7.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0016 | 0.0094 | 0.0512 | 0.1031 |
| h.7.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0005 | 0.0021 | 0.0073 | 0.0448 | 0.2822 | 0.1889 |
| h.7.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0009 | 0.0038 | 0.0173 | 0.0964 | 0.1146 |
| h.7.mlp.c_fc.weight | 0.0000 | 0.0001 | 0.0006 | 0.0025 | 0.0091 | 0.0489 | 0.2936 | 0.2657 |
| h.7.mlp.c_proj.weight | 0.0000 | 0.0001 | 0.0005 | 0.0021 | 0.0089 | 0.0443 | 0.2319 | 0.2341 |

## Budgeted mixed allocation vs uniform (full eval, complete models)

| budget | kind | MB | bpw | PPL | KL (measured) | KL (sum of single-matrix) | top-1 | greedy identical |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q2 | mixed | 6.23 | 2.50 | 35.203 | 2.2403 | 1.9196 | 0.350 | 0/20 |
| q2 | uniform | 6.23 | 2.50 | 7793.715 | 7.7478 | 6.2888 | 0.027 | 0/20 |
| q3 | mixed | 8.69 | 3.50 | 13.945 | 1.2784 | 1.1605 | 0.496 | 0/20 |
| q3 | uniform | 8.69 | 3.50 | 19.831 | 1.6632 | 1.1147 | 0.440 | 0/20 |
| q4_0 | mixed | 11.15 | 4.50 | 5.277 | 0.2591 | 0.2445 | 0.784 | 0/20 |
| q4_0 | uniform | 11.15 | 4.50 | 5.363 | 0.2659 | 0.2146 | 0.774 | 0/20 |
| q5 | mixed | 13.61 | 5.50 | 4.383 | 0.0605 | 0.0505 | 0.894 | 1/20 |
| q5 | uniform | 13.62 | 5.50 | 4.357 | 0.0637 | 0.0543 | 0.886 | 0/20 |
| 3.0 | mixed | 7.46 | 3.00 | 17.313 | 1.5169 | 1.5231 | 0.453 | 0/20 |
- budget q2 mixed choice: q4_0 x26, q3 x22, ternary x2; wte.weight=ternary, wpe.weight=q3
- budget q3 mixed choice: q5 x36, q4_0 x9, q6 x4, q2 x1; wte.weight=q2, wpe.weight=q4_0
- budget q4_0 mixed choice: q6 x39, q5 x8, int8 x2, q3 x1; wte.weight=q3, wpe.weight=q5
- budget q5 mixed choice: int8 x32, q6 x17, q4_0 x1; wte.weight=q4_0, wpe.weight=q6
- budget 3.0 mixed choice: q5 x34, q4_0 x10, q6 x5, ternary x1; wte.weight=ternary, wpe.weight=q4_0
