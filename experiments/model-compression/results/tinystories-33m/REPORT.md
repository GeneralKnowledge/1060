# Compression ladder: /tmp/mc/runs/33m

File pytorch_model.bin 290.9 MB, dtypes ['bool', 'float32'], 68.51M params stored, 68.51M unique.

The file also stores 16.8 MB of attention-mask buffers (see lossless: derivable from the config, so 0 bits needed).

Exact duplicate tensors (stored twice): [['transformer.h.0.attn.attention.bias', 'transformer.h.2.attn.attention.bias'], ['transformer.h.0.attn.attention.masked_bias', 'transformer.h.1.attn.attention.masked_bias', 'transformer.h.2.attn.attention.masked_bias', 'transformer.h.3.attn.attention.masked_bias'], ['transformer.h.1.attn.attention.bias', 'transformer.h.3.attn.attention.bias']]

| part | params | share |
|---|---:|---:|
| embed | 38.60M | 56.3% |
| mlp | 18.87M | 27.5% |
| attn | 9.44M | 13.8% |
| pos | 1.57M | 2.3% |
| small | 0.03M | 0.0% |

Reference (numpy fp32): PPL 3.716 on 4088 tokens; prefill 522 tok/s, decode 111 tok/s (CPU numpy).
Vocabulary: 633 of 50257 tokens appear in the eval text; reference puts 5.04e-02 probability on the rest.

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

Attention gauge rewrite (exactly equivalent in exact arithmetic): 294912 of 85291268 params need not be stored (0.35%); measured fp32 drift: KL 3.20e-06, top-1 1.0000, greedy identical 10/10; worst block condition number 25. MLP neuron order is another 15.2 KiB of pure symmetry.

## Lossy ladder

| format | parts | MB total | bpw (compressed parts) | PPL | KL | top-1 agree | greedy identical | prefix agree |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | blocks | 217.43 | 16.00 | 3.716 | 0.0000 | 1.000 | 9/10 | 0.96 |
| fp16 | embed | 196.86 | 16.00 | 3.716 | 0.0000 | 1.000 | 10/10 | 1.00 |
| fp16 | all | 137.09 | 16.00 | 3.716 | 0.0000 | 1.000 | 9/10 | 0.96 |
| bf16 | blocks | 217.43 | 16.00 | 3.717 | 0.0000 | 0.998 | 8/10 | 0.86 |
| bf16 | embed | 196.86 | 16.00 | 3.716 | 0.0000 | 0.999 | 9/10 | 0.96 |
| bf16 | all | 137.09 | 16.00 | 3.718 | 0.0000 | 0.997 | 9/10 | 0.96 |
| int8 | blocks | 189.18 | 8.02 | 3.720 | 0.0007 | 0.990 | 6/10 | 0.68 |
| int8 | embed | 158.36 | 8.02 | 3.716 | 0.0001 | 0.996 | 8/10 | 0.87 |
| int8 | all | 68.77 | 8.02 | 3.720 | 0.0008 | 0.986 | 6/10 | 0.68 |
| q4_0 | blocks | 176.74 | 4.50 | 3.886 | 0.0669 | 0.888 | 0/10 | 0.12 |
| q4_0 | embed | 141.38 | 4.50 | 3.767 | 0.0121 | 0.949 | 1/10 | 0.36 |
| q4_0 | all | 38.65 | 4.50 | 3.954 | 0.0842 | 0.873 | 0/10 | 0.14 |
| ternary | blocks | 167.00 | 1.75 | 588.997 | 5.1317 | 0.125 | 0/10 | 0.01 |
| ternary | embed | 128.11 | 1.75 | 5.773 | 0.5910 | 0.682 | 0/10 | 0.03 |
| ternary | all | 15.11 | 1.75 | 784.550 | 5.4723 | 0.106 | 0/10 | 0.00 |
| lb0.7 | blocks | 163.21 | 0.68 | 1708.310 | 6.3005 | 0.042 | 0/10 | 0.00 |

<details><summary>fp16 / blocks</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>fp16 / embed</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>fp16 / all</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>bf16 / blocks</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>bf16 / embed</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>bf16 / all</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>int8 / blocks</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play outside with her friends. She put on her shoes and ran to the park.  At the park, Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to play too.

> One day, a little boy named Tim went for a walk. He saw a big, red ball in the park. Tim wanted to play with the ball, but it was too high for him to reach. He felt sad.  Then, a kind girl named Sue saw Tim. She asked,

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>int8 / embed</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play with her friends. She put on her shoes and ran outside.  Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to join them. She ran fast and caught the

> One day, a little boy named Tim went for a walk. He saw a big tree with a hole in it. Tim thought it was a secret place. He wanted to see what was inside. So, he went closer to the tree.  As Tim got closer, he heard a tiny voice

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>int8 / all</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play outside with her friends. She put on her shoes and ran to the park.  At the park, Lily saw her friends playing a game. They were trying to catch a ball. Lily wanted to play too.

> One day, a little boy named Tim went for a walk. He saw a big, red ball in the park. Tim wanted to play with the ball, but it was too high for him to reach. He felt sad.  Then, a kind girl named Sue saw Tim. She asked,

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food and build their home.  One day, a little girl named Lily came to the ants. She saw the ants working hard and wanted to help. She asked the ants,

</details>

<details><summary>q4_0 / blocks</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play outside. She put on her shoes and ran to the park.  At the park, Lily saw a big slide. She wanted to slide down it. She climbed up the steps and sat at the top. She

> One day, a little boy named Tim went for a walk. He saw a big, red ball in the park. Tim wanted to play with the ball, so he ran to it. He kicked the ball and it went very far away. Tim was happy and laughed.  A little girl named

> Once upon a time, there was a big line of ants. They were all walking in a line. The ants were very busy. They were going to the same place.  The ants were very busy. They were walking and walking. They were very busy.  Then, the ants saw

</details>

<details><summary>q4_0 / embed</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play outside with her friends. She put on her shoes and ran to the park.  At the park, Lily saw her friends playing with a ball. She wanted to join them, but she was shy. Her friends

> One day, a little boy named Tim went for a walk. He saw a big tree and wanted to climb it. He put his foot on the tree and started to climb. As he climbed higher, he saw a little bird. The bird was scared and flew away.  Tim kept climbing until

> Once upon a time, there was a big line of ants. They were all very busy. They worked together to carry food to their home. One day, a little girl came to the ants and said, "I want to carry food too!" The ants were happy to have a friend to help them

</details>

<details><summary>q4_0 / all</summary>

> One sunny day, a little girl named Lily felt excited. She wanted to play outside. She put on her shoes and went outside.  Lily saw her friend Tom. Tom was playing with a ball. Lily asked, "Can I play with you?" Tom said, "Yes, let

> One day, a little boy named Tim went for a walk. He saw a big tree and wanted to climb it. Tim was very happy when he got to the top. He looked around and saw a big, red ball.  Tim wanted to play with the ball, but he was too small

> Once upon a time, there was a big line of ants. They were all very busy. They wanted to find food, but they couldn't find any. They were very sad.  Then, a little ant named Andy came along. He saw the ants and wanted to help. He said,

</details>

<details><summary>ternary / blocks</summary>

> One sunny day, a little girl named Lily felt excited. She went her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her her

> One day, a little boy named Tim went for a walk.                                                

> Once upon a time, there was a big line of ants.  Until, the little one one one best best time one one one best best best one one one one one one one one one wet one one, and a for a and a yellow, yellow and yellow and yellow, and a yellow

</details>

<details><summary>ternary / embed</summary>

> One sunny day, a little girl named Lily felt excited. She was ready to play with the big dog. They ran and ran around the park. They played together until the sun went down. They were so happy. They played together until it was time to go home. They said goodbye with big

> One day, a little boy named Tim went for a walk. He was very excited. He was so excited to explore the world around him. He was so happy to explore and learn about the world around him. He was so happy that he was so lucky.   The end. 

> Once upon a time, there was a big line of ants. They were all so busy, so they had to work all day. They were so busy, that they didn't have time to play.   One day, the little ant had a surprise. He was so busy, he didn

</details>

<details><summary>ternary / all</summary>

> One sunny day, a little girl named Lily felt excited.  LL, too, too of   , too of , too too of , too too, too too too too too, too too too, too too too too too too too too too too, too too

> One day, a little boy named Tim went for a walk.   The, too too, too too, in his. They, too too. They, in in in in in in in in in two three three, on two, in his three, in his     

> Once upon a time, there was a big line of ants.    ButBut very very very, very very very very happy and in in the very yellow, very yellow, very very very yellow, very yellow, very very yellow, very yellow.        

</details>

<details><summary>lb0.7 / blocks</summary>

> One sunny day, a little girl named Lily felt excited.................................................

> One day, a little boy named Tim went for a walk.................................................

> Once upon a time, there was a big line of ants.................................................

</details>

