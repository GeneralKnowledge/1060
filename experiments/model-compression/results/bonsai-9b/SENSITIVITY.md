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

| layer | kind | attn_qkv | attn_gate | ssm_out | ffn_gate | ffn_up | ffn_down |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | DeltaNet | 2.4 | 12.2 | 11.0 | 2.0 | 2.9 | 5.1 |

### Cheapest share of the weights to push below ternary (lowest KL per weight first)

| share of block weights | summed single-matrix KL | matrices |
|---:|---:|---:|
| 25% | 0.005 | 2 |
| 50% | 0.007 | 3 |
| 75% | 0.012 | 4 |
| 90% | 0.023 | 5 |

Summed single-matrix KL is only a proxy (TinyStories showed it underestimates the full-model KL when errors are large); any allocation must be validated as a complete model.
