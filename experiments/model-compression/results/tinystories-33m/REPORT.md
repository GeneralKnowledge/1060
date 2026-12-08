# Compression ladder: /tmp/mc/runs/v2-33m

File pytorch_model.bin 290.9 MB, dtypes ['bool', 'float32'], 68.51M params stored, 68.51M unique.

The file also stores 16.8 MB of attention-mask buffers (see lossless: derivable from the config, so 0 bits needed).

Exact duplicate tensors (stored twice): [['transformer.h.0.attn.attention.bias', 'transformer.h.2.attn.attention.bias'], ['transformer.h.0.attn.attention.masked_bias', 'transformer.h.1.attn.attention.masked_bias', 'transformer.h.2.attn.attention.masked_bias', 'transformer.h.3.attn.attention.masked_bias'], ['transformer.h.1.attn.attention.bias', 'transformer.h.3.attn.attention.bias']]

Naming: the checkpoint's label counts roughly the non-vocabulary parameters (29.9M here: blocks + positions + norms); the vocabulary matrix (tied, stored once) adds 38.6M. 'Stored' = every array in the file except buffers; 'unique' = after removing exact duplicates.

| part | params | share |
|---|---:|---:|
| embed | 38.60M | 56.3% |
| mlp | 18.87M | 27.5% |
| attn | 9.44M | 13.8% |
| pos | 1.57M | 2.3% |
| small | 0.03M | 0.0% |

Reference (numpy fp32): PPL 3.566 on 16352 tokens; prefill 573 tok/s, decode 117 tok/s (CPU numpy).
Vocabulary: 1455 of 50257 tokens appear in the eval text; reference puts 3.02e-02 probability on the rest.
Training text sample: 18311 distinct tokens; the reference puts 3.70e-02 probability outside them, and 226 eval tokens fall outside.

## Lossless (bit-exact, round trips verified)

Whole model, unique tensors: 27.15 bits/param byte-shuffled + zstd, 29.68 plain (fp32 = 32).

Stored buffers: 8, 16.8 MB, all exactly regenerated from the config: True.

| tensor | part | exact fp16 | exact bf16 | unique values | dup rows | coded bits | H(exp) |
|---|---|---:|---:|---:|---:|---:|---:|
| transformer.wte.weight | embed | 0.000 | 0.000 | 31265752 | 0 | 27.11 | 2.71 |
| transformer.wpe.weight | pos | 0.000 | 0.000 | 1545789 | 0 | 27.09 | 2.64 |
| transformer.h.0.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 587465 | 0 | 27.29 | 2.57 |
| transformer.h.0.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 587465 | 0 | 27.24 | 2.57 |
| transformer.h.0.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 587513 | 0 | 27.30 | 2.58 |
| transformer.h.0.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 587547 | 0 | 27.29 | 2.56 |
| transformer.h.0.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 2322303 | 0 | 27.18 | 2.56 |
| transformer.h.0.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 2321588 | 0 | 27.15 | 2.56 |
| transformer.h.1.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 587580 | 0 | 27.29 | 2.59 |
| transformer.h.1.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 587532 | 0 | 27.28 | 2.57 |
| transformer.h.1.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 587505 | 0 | 27.27 | 2.58 |
| transformer.h.1.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 587541 | 0 | 27.30 | 2.56 |
| transformer.h.1.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 2322391 | 0 | 27.16 | 2.56 |
| transformer.h.1.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 2321788 | 0 | 27.17 | 2.55 |
| transformer.h.2.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 587429 | 0 | 27.30 | 2.57 |
| transformer.h.2.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 587598 | 0 | 27.29 | 2.57 |
| transformer.h.2.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 587524 | 0 | 27.26 | 2.56 |
| transformer.h.2.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 587427 | 0 | 27.32 | 2.55 |
| transformer.h.2.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 2321904 | 0 | 27.16 | 2.55 |
| transformer.h.2.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 2321853 | 0 | 27.17 | 2.55 |
| transformer.h.3.attn.attention.k_proj.weight | attn | 0.000 | 0.000 | 587519 | 0 | 27.29 | 2.57 |
| transformer.h.3.attn.attention.v_proj.weight | attn | 0.000 | 0.000 | 587449 | 0 | 27.26 | 2.58 |
| transformer.h.3.attn.attention.q_proj.weight | attn | 0.000 | 0.000 | 587504 | 0 | 27.31 | 2.55 |
| transformer.h.3.attn.attention.out_proj.weight | attn | 0.000 | 0.000 | 587506 | 0 | 27.24 | 2.57 |
| transformer.h.3.mlp.c_fc.weight | mlp | 0.000 | 0.000 | 2321932 | 0 | 27.16 | 2.55 |
| transformer.h.3.mlp.c_proj.weight | mlp | 0.000 | 0.000 | 2321860 | 0 | 27.16 | 2.56 |

Exact factorisation check (numerical rank at fp32 tolerance vs full rank):

| matrix | shape | full | numerical rank | rank for 90% / 99% / 99.9% energy |
|---|---|---:|---:|---|
| transformer.wte.weight | [50257, 768] | 768 | 768 | 595 / 737 / 759 |
| transformer.wpe.weight | [2048, 768] | 768 | 768 | 387 / 674 / 754 |
| transformer.h.0.attn.attention.q_proj.weight | [768, 768] | 768 | 767 | 337 / 539 / 638 |
| transformer.h.0.attn.attention.k_proj.weight | [768, 768] | 768 | 766 | 329 / 528 / 625 |
| transformer.h.0.attn.attention.v_proj.weight | [768, 768] | 768 | 768 | 379 / 576 / 672 |
| transformer.h.0.attn.attention.out_proj.weight | [768, 768] | 768 | 768 | 465 / 640 / 710 |
| transformer.h.0.mlp.c_fc.weight | [3072, 768] | 768 | 768 | 493 / 710 / 760 |
| transformer.h.0.mlp.c_proj.weight | [768, 3072] | 768 | 768 | 576 / 737 / 764 |
| transformer.h.1.attn.attention.q_proj.weight | [768, 768] | 768 | 768 | 356 / 569 / 674 |
| transformer.h.1.attn.attention.k_proj.weight | [768, 768] | 768 | 767 | 356 / 570 / 673 |
| transformer.h.1.attn.attention.v_proj.weight | [768, 768] | 768 | 768 | 365 / 575 / 678 |
| transformer.h.1.attn.attention.out_proj.weight | [768, 768] | 768 | 768 | 359 / 572 / 676 |
| transformer.h.1.mlp.c_fc.weight | [3072, 768] | 768 | 768 | 543 / 728 / 760 |
| transformer.h.1.mlp.c_proj.weight | [768, 3072] | 768 | 768 | 570 / 736 / 763 |
| transformer.h.2.attn.attention.q_proj.weight | [768, 768] | 768 | 767 | 349 / 565 / 672 |
| transformer.h.2.attn.attention.k_proj.weight | [768, 768] | 768 | 767 | 348 / 564 / 669 |
| transformer.h.2.attn.attention.v_proj.weight | [768, 768] | 768 | 768 | 368 / 577 / 679 |
| transformer.h.2.attn.attention.out_proj.weight | [768, 768] | 768 | 768 | 365 / 573 / 676 |
| transformer.h.2.mlp.c_fc.weight | [3072, 768] | 768 | 768 | 544 / 728 / 760 |
| transformer.h.2.mlp.c_proj.weight | [768, 3072] | 768 | 768 | 565 / 733 / 762 |
| transformer.h.3.attn.attention.q_proj.weight | [768, 768] | 768 | 767 | 336 / 557 / 668 |
| transformer.h.3.attn.attention.k_proj.weight | [768, 768] | 768 | 767 | 337 / 557 / 667 |
| transformer.h.3.attn.attention.v_proj.weight | [768, 768] | 768 | 768 | 356 / 571 / 675 |
| transformer.h.3.attn.attention.out_proj.weight | [768, 768] | 768 | 767 | 372 / 579 / 680 |
| transformer.h.3.mlp.c_fc.weight | [3072, 768] | 768 | 768 | 548 / 731 / 762 |
| transformer.h.3.mlp.c_proj.weight | [768, 3072] | 768 | 768 | 547 / 728 / 761 |

Low-rank predictor + exact residual (bits/param; rank 0 = coding W alone):

- transformer.wte.weight: r=0: 27.11, r=48: 28.63, r=192: 31.43, r=384: 35.19
- transformer.h.0.attn.attention.q_proj.weight: r=0: 27.30, r=48: 30.07, r=192: 35.35, r=384: 42.46
- transformer.h.0.attn.attention.k_proj.weight: r=0: 27.29, r=48: 29.97, r=192: 35.28, r=384: 42.38
- transformer.h.0.attn.attention.v_proj.weight: r=0: 27.24, r=48: 30.15, r=192: 35.51, r=384: 42.71
- transformer.h.0.attn.attention.out_proj.weight: r=0: 27.29, r=48: 30.20, r=192: 35.68, r=384: 43.05
- transformer.h.0.mlp.c_fc.weight: r=0: 27.18, r=48: 29.16, r=192: 32.47, r=384: 36.98
- transformer.h.0.mlp.c_proj.weight: r=0: 27.15, r=48: 29.38, r=192: 32.70, r=384: 37.24
- transformer.h.1.attn.attention.q_proj.weight: r=0: 27.27, r=48: 30.04, r=192: 35.38, r=384: 42.63
- transformer.h.1.attn.attention.k_proj.weight: r=0: 27.29, r=48: 30.06, r=192: 35.44, r=384: 42.67
- transformer.h.1.attn.attention.v_proj.weight: r=0: 27.28, r=48: 30.07, r=192: 35.42, r=384: 42.66
- transformer.h.1.attn.attention.out_proj.weight: r=0: 27.30, r=48: 30.05, r=192: 35.37, r=384: 42.63
- transformer.h.1.mlp.c_fc.weight: r=0: 27.16, r=48: 29.22, r=192: 32.55, r=384: 37.11
- transformer.h.1.mlp.c_proj.weight: r=0: 27.17, r=48: 29.36, r=192: 32.67, r=384: 37.21
- transformer.h.2.attn.attention.q_proj.weight: r=0: 27.26, r=48: 29.97, r=192: 35.33, r=384: 42.58
- transformer.h.2.attn.attention.k_proj.weight: r=0: 27.30, r=48: 29.98, r=192: 35.37, r=384: 42.61
- transformer.h.2.attn.attention.v_proj.weight: r=0: 27.29, r=48: 30.09, r=192: 35.41, r=384: 42.67
- transformer.h.2.attn.attention.out_proj.weight: r=0: 27.32, r=48: 30.08, r=192: 35.42, r=384: 42.65
- transformer.h.2.mlp.c_fc.weight: r=0: 27.16, r=48: 29.23, r=192: 32.55, r=384: 37.10
- transformer.h.2.mlp.c_proj.weight: r=0: 27.17, r=48: 29.36, r=192: 32.67, r=384: 37.19
- transformer.h.3.attn.attention.q_proj.weight: r=0: 27.31, r=48: 29.96, r=192: 35.26, r=384: 42.53
- transformer.h.3.attn.attention.k_proj.weight: r=0: 27.29, r=48: 29.94, r=192: 35.29, r=384: 42.57
- transformer.h.3.attn.attention.v_proj.weight: r=0: 27.26, r=48: 30.09, r=192: 35.39, r=384: 42.64
- transformer.h.3.attn.attention.out_proj.weight: r=0: 27.24, r=48: 30.14, r=192: 35.44, r=384: 42.70
- transformer.h.3.mlp.c_fc.weight: r=0: 27.16, r=48: 29.25, r=192: 32.58, r=384: 37.12
- transformer.h.3.mlp.c_proj.weight: r=0: 27.16, r=48: 29.33, r=192: 32.62, r=384: 37.14

Attention gauge rewrite (exactly equivalent in exact arithmetic): 294912 of 68514048 params need not be stored (0.43%); measured fp32 drift: KL 1.05e-06, top-1 0.9998, greedy identical 20/20; worst block condition number 25. MLP neuron order is another 15.2 KiB of pure symmetry.

Compact storage round trip: saved WITHOUT the identity columns (272.97 MB vs 274.06 MB dense fp32), reloaded: weights bit-exact True, logits bit-exact True. Executed directly (identity part as a gather, never rebuilt): KL 1.05e-06, top-1 0.9998, greedy identical 20/20.

## Lossy ladder

| format | parts | MB total | bpw (compressed parts) | PPL | KL | top-1 agree | greedy identical | prefix agree |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | blocks | 217.43 | 16.00 | 3.566 | 0.0000 | 1.000 | 20/20 | 1.00 |
| fp16 | embed | 196.86 | 16.00 | 3.566 | 0.0000 | 1.000 | 20/20 | 1.00 |
| fp16 | all | 137.09 | 16.00 | 3.566 | 0.0000 | 1.000 | 20/20 | 1.00 |

<details><summary>fp16 / blocks</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have a big box of toys with many things inside. They have dolls, cars, blocks, books, and more.  One day, they find a new toy in the

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben went to the park

</details>

<details><summary>fp16 / embed</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have a big box of toys with many things inside. They have dolls, cars, blocks, books, and more.  One day, they find a new toy in the

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben went to the park

</details>

<details><summary>fp16 / all</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have a big box of toys with many things inside. They have dolls, cars, blocks, books, and more.  One day, they find a new toy in the

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben went to the park

</details>


## Sensitivity map (KL to reference when ONLY this matrix is compressed)

| matrix | fp16 | int8 | q6 | q5 | q4_0 | q3 | q2 | ternary | lb0.55 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wte.weight | 0.0000 | 0.0001 | 0.0007 | 0.0030 | 0.0120 | 0.0618 | 0.3968 | 0.5570 | 5.4572 |
| wpe.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0016 | 0.0082 | 0.0528 | 0.1654 | 0.0638 |
| h.0.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0006 | 0.0029 | 0.0168 | 0.0553 | 2.5598 |
| h.0.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0002 | 0.0009 | 0.0045 | 0.0268 | 0.0790 | 1.3093 |
| h.0.attn.attention.v_proj.weight | 0.0000 | 0.0001 | 0.0004 | 0.0013 | 0.0053 | 0.0290 | 0.1548 | 0.2442 | 2.1308 |
| h.0.attn.attention.out_proj.weight | 0.0000 | 0.0001 | 0.0004 | 0.0015 | 0.0055 | 0.0278 | 0.1788 | 0.4683 | 5.9006 |
| h.0.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0002 | 0.0009 | 0.0036 | 0.0186 | 0.1096 | 0.1517 | 0.6112 |
| h.0.mlp.c_proj.weight | 0.0000 | 0.0001 | 0.0003 | 0.0012 | 0.0048 | 0.0213 | 0.1299 | 0.2742 | 1.5164 |
| h.1.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0002 | 0.0009 | 0.0050 | 0.0265 | 0.0466 | 0.2064 |
| h.1.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0009 | 0.0035 | 0.0225 | 0.1321 | 0.1280 |
| h.1.attn.attention.v_proj.weight | 0.0000 | 0.0001 | 0.0004 | 0.0018 | 0.0071 | 0.0335 | 0.2283 | 0.1184 | 0.2663 |
| h.1.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0004 | 0.0015 | 0.0084 | 0.0428 | 0.0531 | 0.2196 |
| h.1.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0012 | 0.0045 | 0.0278 | 0.1529 | 0.1418 | 0.5323 |
| h.1.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0008 | 0.0031 | 0.0154 | 0.0842 | 0.1080 | 0.3993 |
| h.2.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0002 | 0.0010 | 0.0042 | 0.0238 | 0.0288 | 0.1416 |
| h.2.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0002 | 0.0009 | 0.0042 | 0.0266 | 0.1332 | 0.1069 |
| h.2.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0014 | 0.0053 | 0.0273 | 0.1657 | 0.0926 | 0.2101 |
| h.2.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0003 | 0.0013 | 0.0067 | 0.0370 | 0.0497 | 0.2235 |
| h.2.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0011 | 0.0049 | 0.0244 | 0.1411 | 0.1274 | 0.3515 |
| h.2.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0007 | 0.0027 | 0.0141 | 0.0783 | 0.0910 | 0.3262 |
| h.3.attn.attention.q_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0008 | 0.0044 | 0.0234 | 0.0267 | 0.1417 |
| h.3.attn.attention.k_proj.weight | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0008 | 0.0039 | 0.0234 | 0.0993 | 0.1274 |
| h.3.attn.attention.v_proj.weight | 0.0000 | 0.0000 | 0.0003 | 0.0011 | 0.0042 | 0.0184 | 0.1058 | 0.0847 | 0.2499 |
| h.3.attn.attention.out_proj.weight | 0.0000 | 0.0000 | 0.0001 | 0.0003 | 0.0012 | 0.0064 | 0.0350 | 0.0477 | 0.2557 |
| h.3.mlp.c_fc.weight | 0.0000 | 0.0000 | 0.0003 | 0.0010 | 0.0043 | 0.0208 | 0.1224 | 0.1547 | 0.6963 |
| h.3.mlp.c_proj.weight | 0.0000 | 0.0000 | 0.0002 | 0.0007 | 0.0025 | 0.0125 | 0.0705 | 0.0894 | 0.2935 |

## Budgeted mixed allocation vs uniform (full eval, complete models)

| budget | kind | MB | bpw | PPL | KL (measured) | KL (sum of single-matrix) | top-1 | greedy identical |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q2 | mixed | 21.50 | 2.50 | 8.382 | 1.0016 | 0.8784 | 0.577 | 0/20 |
| q2 | uniform | 21.53 | 2.50 | 434.984 | 4.8982 | 2.4767 | 0.148 | 0/20 |
| 3.0 | mixed | 25.75 | 2.99 | 6.091 | 0.6797 | 0.6071 | 0.648 | 0/20 |
| q3 | mixed | 30.03 | 3.49 | 5.318 | 0.4630 | 0.4379 | 0.716 | 0/20 |
| q3 | uniform | 30.09 | 3.50 | 5.772 | 0.5217 | 0.4149 | 0.708 | 0/20 |
| 4.0 | mixed | 34.34 | 4.00 | 3.915 | 0.1183 | 0.1094 | 0.853 | 0/20 |
| q4_0 | mixed | 38.63 | 4.50 | 3.795 | 0.0755 | 0.0719 | 0.881 | 0/20 |
| q4_0 | uniform | 38.65 | 4.50 | 3.814 | 0.0871 | 0.0824 | 0.873 | 0/20 |
| q5 | mixed | 47.13 | 5.49 | 3.626 | 0.0156 | 0.0147 | 0.946 | 1/20 |
| q5 | uniform | 47.21 | 5.50 | 3.613 | 0.0219 | 0.0208 | 0.939 | 2/20 |
- budget q2 mixed choice: q3 x19, q4_0 x5, ternary x2; wte.weight=ternary, wpe.weight=q3
- budget 3.0 mixed choice: q4_0 x20, q5 x5, ternary x1; wte.weight=ternary, wpe.weight=q4_0
- budget q3 mixed choice: q4_0 x16, q6 x5, q5 x4, q2 x1; wte.weight=q2, wpe.weight=q4_0
- budget 4.0 mixed choice: q4_0 x20, q5 x3, q6 x2, q3 x1; wte.weight=q3, wpe.weight=q4_0
- budget q4_0 mixed choice: q5 x15, q6 x9, q3 x1, int8 x1; wte.weight=q3, wpe.weight=q5
- budget q5 mixed choice: q6 x16, int8 x9, q4_0 x1; wte.weight=q4_0, wpe.weight=q6
