# Bonsai-9B sensitivity map

Each job adds Gaussian noise with relative Frobenius norm 0.5 to the named matrices (Bonsai's stored, Hadamard-folded ternary weights), reruns the model from that layer, and measures mean KL(reference || perturbed) and top-1 agreement over 2 x 96 tokens (one English story, one Python file). This is a ranking tool with a small evaluation set; the noise is format-agnostic and stands in for a below-ternary representation. It is not a measured format.

## Whole layers

| layer | kind | depth | KL | top-1 |
|---:|---|---|---:|---:|
| 0 | DeltaNet | early | 0.4013 | 0.750 |
| 1 | DeltaNet | early | 0.0438 | 0.906 |
| 2 | DeltaNet | early | 0.0439 | 0.943 |
| 3 | attention | early | 0.0897 | 0.896 |
| 4 | DeltaNet | early | 0.0273 | 0.906 |
| 5 | DeltaNet | early | 0.0273 | 0.911 |
| 6 | DeltaNet | early | 0.0445 | 0.901 |
| 7 | attention | early | 0.0298 | 0.927 |
| 8 | DeltaNet | early | 0.0198 | 0.969 |
| 9 | DeltaNet | early | 0.0171 | 0.927 |
| 10 | DeltaNet | middle | 0.0182 | 0.927 |
| 11 | attention | middle | 0.0262 | 0.938 |
| 12 | DeltaNet | middle | 0.0149 | 0.958 |
| 13 | DeltaNet | middle | 0.0172 | 0.927 |
| 14 | DeltaNet | middle | 0.0173 | 0.917 |
| 15 | attention | middle | 0.0188 | 0.958 |
| 16 | DeltaNet | middle | 0.0174 | 0.948 |
| 17 | DeltaNet | middle | 0.0168 | 0.927 |
| 18 | DeltaNet | middle | 0.0223 | 0.948 |
| 19 | attention | middle | 0.0307 | 0.896 |
| 20 | DeltaNet | middle | 0.0194 | 0.938 |
| 21 | DeltaNet | late | 0.0183 | 0.958 |
| 22 | DeltaNet | late | 0.0227 | 0.948 |
| 23 | attention | late | 0.0196 | 0.922 |
| 24 | DeltaNet | late | 0.0161 | 0.948 |
| 25 | DeltaNet | late | 0.0142 | 0.943 |
| 26 | DeltaNet | late | 0.0145 | 0.938 |
| 27 | attention | late | 0.0197 | 0.943 |
| 28 | DeltaNet | late | 0.0141 | 0.953 |
| 29 | DeltaNet | late | 0.0143 | 0.953 |
| 30 | DeltaNet | late | 0.0199 | 0.917 |
| 31 | attention | late | 0.0518 | 0.865 |

DeltaNet layers (excluding layer 0): median KL 0.0182 (n=23)

attention layers (excluding layer 0): median KL 0.0280 (n=8)
- early: median 0.0298
- middle: median 0.0182
- late: median 0.0183

## Roles by depth band (all matrices of that role in the band perturbed together)

| role | depth | layers | KL | KL per layer | top-1 |
|---|---|---:|---:|---:|---:|
| attn_gate | early | 8 | 0.0428 | 0.0053 | 0.911 |
| attn_gate | middle | 8 | 0.0090 | 0.0011 | 0.938 |
| attn_gate | late | 8 | 0.0094 | 0.0012 | 0.927 |
| attn_k | early | 2 | 0.0023 | 0.0011 | 0.984 |
| attn_k | middle | 3 | 0.0023 | 0.0008 | 0.984 |
| attn_k | late | 3 | 0.0024 | 0.0008 | 0.984 |
| attn_output | early | 2 | 0.0110 | 0.0055 | 0.948 |
| attn_output | middle | 3 | 0.0131 | 0.0044 | 0.943 |
| attn_output | late | 3 | 0.0116 | 0.0039 | 0.969 |
| attn_q | early | 2 | 0.0125 | 0.0062 | 0.953 |
| attn_q | middle | 3 | 0.0071 | 0.0024 | 0.953 |
| attn_q | late | 3 | 0.0064 | 0.0021 | 0.964 |
| attn_qkv | early | 8 | 0.0449 | 0.0056 | 0.885 |
| attn_qkv | middle | 8 | 0.0222 | 0.0028 | 0.943 |
| attn_qkv | late | 8 | 0.0117 | 0.0015 | 0.943 |
| attn_v | early | 2 | 0.0235 | 0.0118 | 0.953 |
| attn_v | middle | 3 | 0.0080 | 0.0027 | 0.948 |
| attn_v | late | 3 | 0.0069 | 0.0023 | 0.964 |
| ffn_down | early | 10 | 0.0743 | 0.0074 | 0.885 |
| ffn_down | middle | 11 | 0.0413 | 0.0038 | 0.901 |
| ffn_down | late | 11 | 0.0549 | 0.0050 | 0.885 |
| ffn_gate | early | 10 | 0.0357 | 0.0036 | 0.911 |
| ffn_gate | middle | 11 | 0.0312 | 0.0028 | 0.932 |
| ffn_gate | late | 11 | 0.0445 | 0.0040 | 0.891 |
| ffn_up | early | 10 | 0.0432 | 0.0043 | 0.911 |
| ffn_up | middle | 11 | 0.0450 | 0.0041 | 0.901 |
| ffn_up | late | 11 | 0.0496 | 0.0045 | 0.865 |
| ssm_out | early | 8 | 0.0369 | 0.0046 | 0.885 |
| ssm_out | middle | 8 | 0.0186 | 0.0023 | 0.953 |
| ssm_out | late | 8 | 0.0137 | 0.0017 | 0.964 |

## Every matrix (KL x 1000)

| layer | kind | attn_qkv | attn_gate | ssm_out | ffn_gate | ffn_up | ffn_down | attn_q | attn_k | attn_v | attn_output |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | DeltaNet | 2.4 | 12.2 | 11.0 | 2.0 | 2.9 | 5.1 |  |  |  |  |
| 1 | DeltaNet | 5.8 | 3.4 | 5.4 | 3.1 | 3.7 | 4.3 |  |  |  |  |
| 2 | DeltaNet | 5.7 | 2.9 | 3.7 | 2.6 | 3.3 | 11.1 |  |  |  |  |
| 3 | attention |  |  |  | 2.6 | 5.3 | 5.8 | 8.9 | 1.9 | 20.0 | 6.0 |
| 4 | DeltaNet | 3.2 | 2.4 | 2.7 | 3.8 | 4.5 | 5.3 |  |  |  |  |
| 5 | DeltaNet | 3.9 | 3.2 | 3.1 | 3.9 | 4.1 | 5.4 |  |  |  |  |
| 6 | DeltaNet | 6.9 | 3.1 | 4.2 | 5.5 | 6.8 | 9.9 |  |  |  |  |
| 7 | attention |  |  |  | 2.7 | 4.9 | 4.3 | 3.2 | 1.0 | 4.0 | 5.0 |
| 8 | DeltaNet | 2.1 | 1.7 | 2.0 | 2.7 | 3.8 | 4.5 |  |  |  |  |
| 9 | DeltaNet | 2.0 | 1.2 | 1.9 | 2.9 | 4.6 | 4.0 |  |  |  |  |
| 10 | DeltaNet | 2.4 | 1.4 | 2.4 | 3.0 | 4.6 | 4.0 |  |  |  |  |
| 11 | attention |  |  |  | 2.3 | 4.0 | 3.4 | 2.2 | 0.6 | 2.5 | 4.4 |
| 12 | DeltaNet | 2.7 | 1.2 | 1.8 | 2.4 | 2.9 | 3.5 |  |  |  |  |
| 13 | DeltaNet | 2.9 | 1.1 | 2.2 | 2.0 | 3.1 | 3.4 |  |  |  |  |
| 14 | DeltaNet | 3.0 | 1.2 | 3.1 | 2.0 | 2.8 | 3.1 |  |  |  |  |
| 15 | attention |  |  |  | 2.2 | 2.8 | 2.5 | 1.8 | 0.7 | 2.5 | 3.5 |
| 16 | DeltaNet | 3.0 | 1.1 | 2.1 | 2.0 | 3.0 | 3.0 |  |  |  |  |
| 17 | DeltaNet | 3.1 | 0.7 | 1.6 | 2.5 | 3.3 | 3.5 |  |  |  |  |
| 18 | DeltaNet | 3.0 | 1.0 | 3.2 | 3.3 | 4.2 | 5.3 |  |  |  |  |
| 19 | attention |  |  |  | 3.0 | 4.4 | 5.5 | 3.5 | 1.0 | 4.0 | 4.2 |
| 20 | DeltaNet | 2.6 | 1.4 | 1.8 | 2.7 | 4.0 | 4.5 |  |  |  |  |
| 21 | DeltaNet | 1.8 | 1.2 | 2.2 | 3.2 | 3.6 | 4.8 |  |  |  |  |
| 22 | DeltaNet | 1.9 | 1.2 | 2.2 | 4.1 | 4.6 | 7.1 |  |  |  |  |
| 23 | attention |  |  |  | 2.9 | 4.0 | 5.0 | 2.0 | 0.7 | 1.9 | 2.2 |
| 24 | DeltaNet | 1.6 | 1.2 | 1.8 | 2.7 | 3.3 | 4.1 |  |  |  |  |
| 25 | DeltaNet | 1.2 | 1.0 | 1.2 | 2.5 | 3.2 | 3.4 |  |  |  |  |
| 26 | DeltaNet | 0.8 | 0.7 | 1.4 | 3.5 | 2.9 | 3.3 |  |  |  |  |
| 27 | attention |  |  |  | 2.8 | 2.8 | 3.1 | 2.2 | 0.9 | 1.8 | 3.3 |
| 28 | DeltaNet | 1.4 | 0.6 | 1.6 | 2.9 | 2.9 | 3.3 |  |  |  |  |
| 29 | DeltaNet | 0.9 | 0.6 | 1.3 | 3.4 | 3.1 | 3.3 |  |  |  |  |
| 30 | DeltaNet | 1.9 | 0.9 | 1.8 | 4.2 | 5.2 | 4.3 |  |  |  |  |
| 31 | attention |  |  |  | 7.4 | 16.0 | 13.9 | 2.3 | 0.5 | 3.4 | 5.8 |

### Cheapest share of the weights to push below ternary (lowest KL per weight first)

| share of block weights | summed single-matrix KL | matrices |
|---:|---:|---:|
| 25% | 0.086 | 42 |
| 50% | 0.199 | 84 |
| 75% | 0.347 | 127 |
| 90% | 0.469 | 162 |

Summed single-matrix KL is only a proxy (TinyStories showed it underestimates the full-model KL when errors are large); any allocation must be validated as a complete model.

### Validated: the cheapest share perturbed together as one complete model

| share | matrices | weights (B) | summed single KL | measured KL | measured / summed | top-1 |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 42 | 1.73 | 0.086 | 0.097 | 1.12 | 0.854 |
| 50% | 84 | 3.47 | 0.199 | 0.292 | 1.47 | 0.755 |
| 75% | 127 | 5.22 | 0.347 | 0.595 | 1.72 | 0.599 |
| 90% | 162 | 6.24 | 0.469 | 1.115 | 2.38 | 0.505 |

