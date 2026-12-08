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

Reference (numpy fp32): PPL 3.566 on 16352 tokens; prefill 524 tok/s, decode 132 tok/s (CPU numpy).
Vocabulary: 1455 of 50257 tokens appear in the eval text; reference puts 3.02e-02 probability on the rest.
Training text sample: 18313 distinct tokens; the reference puts 1.19e-04 probability outside them, and 1 eval tokens fall outside.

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
| int8 | blocks | 189.18 | 8.02 | 3.570 | 0.0007 | 0.987 | 12/20 | 0.76 |
| int8 | embed | 158.36 | 8.02 | 3.566 | 0.0001 | 0.996 | 19/20 | 0.97 |
| int8 | all | 68.77 | 8.02 | 3.569 | 0.0009 | 0.986 | 12/20 | 0.77 |
| q4_0 | blocks | 176.74 | 4.50 | 3.752 | 0.0706 | 0.888 | 1/20 | 0.23 |
| q4_0 | embed | 141.38 | 4.50 | 3.612 | 0.0126 | 0.949 | 2/20 | 0.44 |
| q4_0 | all | 38.65 | 4.50 | 3.814 | 0.0871 | 0.873 | 0/20 | 0.19 |
| q3 | blocks | 173.20 | 3.50 | 5.195 | 0.4109 | 0.737 | 0/20 | 0.08 |
| q3 | embed | 136.55 | 3.50 | 3.771 | 0.0656 | 0.889 | 0/20 | 0.20 |
| q3 | all | 30.09 | 3.50 | 5.772 | 0.5217 | 0.708 | 0/20 | 0.06 |
| q2 | blocks | 169.66 | 2.50 | 119.896 | 3.6401 | 0.226 | 0/20 | 0.01 |
| q2 | embed | 131.73 | 2.50 | 5.056 | 0.4081 | 0.735 | 0/20 | 0.09 |
| q2 | all | 21.53 | 2.50 | 434.984 | 4.8982 | 0.148 | 0/20 | 0.00 |
| ternary | blocks | 167.00 | 1.75 | 665.828 | 5.3029 | 0.117 | 0/20 | 0.00 |
| ternary | embed | 128.11 | 1.75 | 5.647 | 0.5971 | 0.673 | 0/20 | 0.06 |
| ternary | all | 15.11 | 1.75 | 894.842 | 5.6422 | 0.095 | 0/20 | 0.00 |
| lb0.7 | blocks | 163.21 | 0.68 | 1975.066 | 6.4624 | 0.041 | 0/20 | 0.00 |
| lb0.55 | blocks | 162.75 | 0.55 | 10059.795 | 8.0939 | 0.013 | 0/20 | 0.00 |
| lb0.55 | embed | 122.22 | 0.53 | 569.638 | 5.3061 | 0.083 | 0/20 | 0.00 |
| lb0.55 | all | 4.73 | 0.54 | 2288.352 | 6.6837 | 0.042 | 0/20 | 0.00 |
| lb0.3 | blocks | 161.83 | 0.29 | 13061.684 | 8.3607 | 0.007 | 0/20 | 0.00 |
| hyb0.55+t | blocks | 168.94 | 2.30 | 83.678 | 3.2427 | 0.248 | 0/20 | 0.01 |
| trim+fp32 | all | 175.93 | 20.54 | 3.558 | 0.0043 | 0.998 | 20/20 | 1.00 |
| trim+int8 | all | 44.18 | 5.15 | 3.560 | 0.0051 | 0.985 | 12/20 | 0.77 |
| trim+q4_0 | all | 24.86 | 2.89 | 3.805 | 0.0907 | 0.873 | 0/20 | 0.19 |
| trim+q3 | all | 19.36 | 2.25 | 5.765 | 0.5237 | 0.708 | 0/20 | 0.06 |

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

<details><summary>int8 / blocks</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. But sometimes they fight over the same toy. One day, they both want to play with the red car.  "Give me the car!" Anna says.  "No

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben saw a big truck

</details>

<details><summary>int8 / embed</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have a big box of toys with many things inside. They have dolls, cars, blocks, books, and more.  One day, they find a new toy in the

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben went to the park

</details>

<details><summary>int8 / all</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have many toys, but their favorite is a big red car. The car can make sounds and move by itself. Anna and Ben take turns to drive the car around the room.

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben saw a big truck

</details>

<details><summary>q4_0 / blocks</summary>

> Lily and Tom were going to the park with Mom. They liked the park. They could play on the swings, slide and see the ducks. They were very happy.  But when they got to the park, they saw a big sign. The sign said "Park closed for repairs".

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the corner. They open the box and see many things inside. They see books, clothes, a hat, a scarf, and a pair

> Lily and Ben were very happy. They thanked the man and ran to the swings. They pushed each other and laughed. They had a lot of fun.  But then, they saw a big dog. The dog was barking and running towards them. Lily and Ben were

</details>

<details><summary>q4_0 / embed</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  When they got to the park, Mom gave them a basket. She said

> Anna and Ben are twins. They like to play with their toys in their room. But sometimes they fight over the same toy. One day, they both want to play with the red car.  "Give me the car!" Anna says.  "No

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, their mom said, "Lily

</details>

<details><summary>q4_0 / all</summary>

> Lily and Tom were going to the park with Mom. They liked the park. They could play on the swings, the slide and the seesaw. They were very happy.  But when they got to the park, they saw a big dog. The dog was brown and furry. It

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the corner. They open the box and see many colorful things inside. They see a ball, a doll, a car, a book,

> Lily and Ben were very happy. They thanked the man and ran to the swings. They pushed each other and laughed. They had a lot of fun.  But then, they saw a big dog. The dog was barking and running towards them. Lily and Ben were

</details>

<details><summary>q3 / blocks</summary>

> Lily and Tom were going to the park with Mom. It was very hot and they were very sweaty. They got in the car and put their things in the car. Mom drove them to the park. It was not so hot and not to be in the carcoco.  At

> Anna and Ben are twins. They like to play in the park. They have many toys: cars, dolls, balls, books. But their favorite place to play. They have a big slide, a swing, a sandbox, and a swing. They take turns to

> Lily and Ben were very happy. They had a big box of toys. They had many toys: dolls, cars, books, and books. They liked to play with them. But they also liked to look at the books. They had many books about different things. 

</details>

<details><summary>q3 / embed</summary>

> Lily and Tom were going to the park with Mom. They liked the park. They liked to play on the swings, the slide and the sandbox. They also liked to feed the ducks and the squirrels.  "Mom, can we feed the ducks?" Lily asked.  "

> Anna and Ben are twins. They like to play with their toys in the living room. They have a big box of toys with cars, dolls, blocks and books. They share their toys and have fun.  One day, Mom says, "It's time

> Lily and Ben were very happy. They thanked the man and ran to the swings. They had a lot of fun. They forgot about the time.  The man watched them and smiled. He was glad they were happy. He was glad they were friends. He was

</details>

<details><summary>q3 / all</summary>

> Lily and Tom were going to the park with Mom. It was very hot and sunny. It was a week that they liked to play in the water. It was summer a few days ago. It was hot, too, too, but not too hot. It was summer for the flowers and

> Anna and Ben are twins. They like to play and read. But they also like to sleep. But Mom and Dad say it is no, and they have to do it.  One day, Mom and Dad have to go to work. They have to go

> Lily and Ben were very happy. They thanked their mom and thanked their uncle. They ran to the park with their new toys. They played and laughed and laughed. They thanked their uncle for the best birthday ever. They thanked their uncle for the best birthday ever. They thanked

</details>

<details><summary>q2 / blocks</summary>

> Lily and Tom were going to the park with Mom. The next day, Lily, too too,. They had a big cold box, and someuff, and a lot of money that said, " for the new room and for the first things was a big, soft bed for the warm

> Anna and Ben are twins. " for the big red bird, " for the kind,,, " for the kind,,, and a new sc  for the soft, wigs and a big, cold, gave their land grow and cold the other one for

> Lily and Ben were very happy. " " for the bird, " for the bird's kind, " for the bird's kind, the little bird with the colorful feathers and a big bird the bird the little bird the bird the same thing gave the other friend the bird the

</details>

<details><summary>q2 / embed</summary>

> Lily and Tom were going to the park with Mom. They liked to play on the swings and slide and see the ducks. Mom said, "You can choose one thing to take at the park: the slide or the swings or the ball. Choose what you want to take."  L

> Anna and Ben are twins. They like to play together. They have a big toy that can shoot. They think it is a toy that can shoot.  One day, they are thirsty. They want to drink some water. They go to the kitchen. They

> Lily and Ben were very happy. They had made a new friend. They had a new friend. They had a new hope. 

</details>

<details><summary>q2 / all</summary>

> Lily and Tom were going to the park with Mom. ' the " the kite or saw the new friend had no new give! When two was the new friend, it the new friend fell the the the two the two the two the person- the two their friend, the " the new

> Anna and Ben are twins. the their " their stomach, for the ' ' ' ' ' " " " left a! " " " left left a ' " left left the " in your " " " " " " the " " " " " " " "

> Lily and Ben were very happy. " " for for the cat. the kus was the the the other cat wets the other can had the other will the mean papir sand that the ground the the ground the p p p prothe the the new boy

</details>

<details><summary>ternary / blocks</summary>

> Lily and Tom were going to the park with Mom. They said your I am Your Your Your Your Your Your Your Your Your Your Your Your Your Your Your's's's's's's's's's's's's's's's's's's's's and its's's's's's's

> Anna and Ben are twins.   her in heaven in left them every night- to three three.                                 

> Lily and Ben were very happy. The girl's girl had her her her her her her most her her her life life, her life, her life, healed her life, healed and had                 

</details>

<details><summary>ternary / embed</summary>

> Lily and Tom were going to the park with Mom. They loved the park. They liked to play on the swings, the slide and the sandbox. They also liked the park, but they had to be careful not to be scared. They had their bikes, helmets and their bells. They also

> Anna and Ben are twins. They like to play with their toy cars. They have a big box of cars and a small box of cars. They also have a box of cars that they can fit on their room. They have red cars, red cars, blue cars

> Lily and Ben were very happy. They were going to play with the big slide. They ran to the slide and the swings and the sandbox. They saw other children and made new friends. They had a lot of fun. They played together until it was time to go home

</details>

<details><summary>ternary / all</summary>

> Lily and Tom were going to the park with Mom. They did it it it three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three three

> Anna and Ben are twins. I was and painted very herringsrings. They did the very very very.            They was. They was. They said. They said. They said. They said. They said

> Lily and Ben were very happy. The little little said to he.   O little little was so. They said the so it too too his very the very very very very little.                

</details>

<details><summary>lb0.7 / blocks</summary>

> Lily and Tom were going to the park with Mom.................................................

> Anna and Ben are twins.................................................

> Lily and Ben were very happy.................................................

</details>

<details><summary>lb0.55 / blocks</summary>

> Lily and Tom were going to the park with Mom.................................................

> Anna and Ben are twins.................................................

> Lily and Ben were very happy.................................................

</details>

<details><summary>lb0.55 / embed</summary>

> Lily and Tom were going to the park with Mom.................................................

> Anna and Ben are twins.................................................

> Lily and Ben were very happy.................................................

</details>

<details><summary>lb0.55 / all</summary>

> Lily and Tom were going to the park with Mom.................................................

> Anna and Ben are twins.................................................

> Lily and Ben were very happy.................................................

</details>

<details><summary>lb0.3 / blocks</summary>

> Lily and Tom were going to the park with Mom.................................................

> Anna and Ben are twins.................................................

> Lily and Ben were very happy.................................................

</details>

<details><summary>hyb0.55+t / blocks</summary>

> Lily and Tom were going to the park with Mom.  �� in the park.  “But we“But I ? I ? I just . I just . I just ! I just� it� .

> Anna and Ben are twins. They were in a big room room room room.  . They did not.  .  .  .  .  .  "It was so pretty.   "It was so pretty

> Lily and Ben were very happy. They hugged the door door.  They never never never, the dead one ever again.   The end. Until.  .  .  .  .  .  .  .

</details>

<details><summary>trim+fp32 / all</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have a big box of toys with many things inside. They have dolls, cars, blocks, books, and more.  One day, they find a new toy in the

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben went to the park

</details>

<details><summary>trim+int8 / all</summary>

> Lily and Tom were going to the park with Mom. They liked the park. It had swings and slides and a big sandbox. They also liked the park. It had a big slide and a small sandbox.  But when they got to the park, they saw a lot of fog.

> Anna and Ben are twins. They like to play with their toys in their room. They have many toys, but their favorite is a big red car. The car can make sounds and move by itself. Anna and Ben take turns to drive the car around the room.

> Lily and Ben were very happy. They had a new friend. They named him Spot. They played with him every day. They gave him food and water. They taught him tricks. They loved him very much.  One day, Lily and Ben saw a big truck

</details>

<details><summary>trim+q4_0 / all</summary>

> Lily and Tom were going to the park with Mom. They liked the park. They could play on the swings, the slide and the seesaw. They were very happy.  But when they got to the park, they saw a big dog. The dog was brown and furry. It

> Anna and Ben are twins. They like to play with their toys in their room. One day, they find a big box in the corner. They open the box and see many colorful things inside. They see a ball, a doll, a car, a book,

> Lily and Ben were very happy. They thanked the man and ran to the swings. They pushed each other and laughed. They had a lot of fun.  But then, they saw a big dog. The dog was barking and running towards them. Lily and Ben were

</details>

<details><summary>trim+q3 / all</summary>

> Lily and Tom were going to the park with Mom. It was very hot and sunny. It was a week that they liked to play in the water. It was summer a few days ago. It was hot, too, too, but not too hot. It was summer for the flowers and

> Anna and Ben are twins. They like to play and read. But they also like to sleep. But Mom and Dad say it is no, and they have to do it.  One day, Mom and Dad have to go to work. They have to go

> Lily and Ben were very happy. They thanked their mom and thanked their uncle. They ran to the park with their new toys. They played and laughed and laughed. They thanked their uncle for the best birthday ever. They thanked their uncle for the best birthday ever. They thanked

</details>

## Structure probe (energy captured, real / shuffled; parameter budget 1/16 of dense)

| matrix | low-rank | Toeplitz | block-circ 32 | Kronecker | block dictionary | TT r16 | top-25% 16x16 blocks |
|---|---|---|---|---|---|---|---|
| transformer.wte.weight [50240, 768] | 0.277 / 0.075 | 0.001 / 0.001 | 0.030 / 0.031 | 0.219 / 0.111 | 0.167 / 0.063 | - | 0.363 / 0.288 |
| transformer.wpe.weight [2048, 768] | 0.574 / 0.105 | 0.002 / 0.002 | 0.030 / 0.031 | 0.439 / 0.111 | 0.445 / 0.081 | 0.458 / 0.035 | 0.549 / 0.300 |
| transformer.h.0.attn.attention.q_proj.weight [768, 768] | 0.156 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.117 / 0.112 | 0.093 / 0.091 | 0.058 / 0.051 | 0.327 / 0.281 |
| transformer.h.0.attn.attention.k_proj.weight [768, 768] | 0.235 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.117 / 0.113 | 0.093 / 0.091 | 0.057 / 0.052 | 0.324 / 0.280 |
| transformer.h.0.attn.attention.v_proj.weight [768, 768] | 0.128 / 0.112 | 0.003 / 0.003 | 0.031 / 0.031 | 0.113 / 0.113 | 0.091 / 0.091 | 0.053 / 0.052 | 0.296 / 0.280 |
| transformer.h.0.attn.attention.out_proj.weight [768, 768] | 0.105 / 0.112 | 0.003 / 0.003 | 0.030 / 0.031 | 0.114 / 0.113 | 0.092 / 0.091 | 0.054 / 0.051 | 0.298 / 0.281 |
| transformer.h.0.mlp.c_fc.weight [3072, 768] | 0.243 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.136 / 0.113 | 0.099 / 0.076 | 0.057 / 0.024 | 0.285 / 0.280 |
| transformer.h.0.mlp.c_proj.weight [768, 3072] | 0.124 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.113 / 0.112 | 0.077 / 0.077 | 0.024 / 0.024 | 0.286 / 0.281 |
| transformer.h.1.attn.attention.q_proj.weight [768, 768] | 0.177 / 0.112 | 0.002 / 0.003 | 0.031 / 0.031 | 0.118 / 0.113 | 0.093 / 0.091 | 0.056 / 0.052 | 0.333 / 0.280 |
| transformer.h.1.attn.attention.k_proj.weight [768, 768] | 0.226 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.133 / 0.113 | 0.104 / 0.092 | 0.067 / 0.052 | 0.365 / 0.298 |
| transformer.h.1.attn.attention.v_proj.weight [768, 768] | 0.159 / 0.112 | 0.003 / 0.003 | 0.031 / 0.031 | 0.115 / 0.113 | 0.092 / 0.091 | 0.055 / 0.051 | 0.312 / 0.280 |
| transformer.h.1.attn.attention.out_proj.weight [768, 768] | 0.174 / 0.113 | 0.003 / 0.003 | 0.031 / 0.032 | 0.115 / 0.113 | 0.092 / 0.091 | 0.056 / 0.052 | 0.303 / 0.283 |
| transformer.h.1.mlp.c_fc.weight [3072, 768] | 0.205 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.126 / 0.112 | 0.090 / 0.077 | 0.045 / 0.024 | 0.284 / 0.280 |
| transformer.h.1.mlp.c_proj.weight [768, 3072] | 0.132 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.113 / 0.112 | 0.077 / 0.077 | 0.024 / 0.024 | 0.283 / 0.280 |
| transformer.h.2.attn.attention.q_proj.weight [768, 768] | 0.189 / 0.112 | 0.003 / 0.003 | 0.031 / 0.031 | 0.114 / 0.113 | 0.091 / 0.091 | 0.054 / 0.052 | 0.306 / 0.279 |
| transformer.h.2.attn.attention.k_proj.weight [768, 768] | 0.255 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.131 / 0.113 | 0.104 / 0.091 | 0.072 / 0.052 | 0.347 / 0.299 |
| transformer.h.2.attn.attention.v_proj.weight [768, 768] | 0.147 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.114 / 0.112 | 0.091 / 0.091 | 0.053 / 0.052 | 0.301 / 0.281 |
| transformer.h.2.attn.attention.out_proj.weight [768, 768] | 0.147 / 0.113 | 0.003 / 0.002 | 0.031 / 0.032 | 0.115 / 0.112 | 0.092 / 0.091 | 0.054 / 0.052 | 0.307 / 0.280 |
| transformer.h.2.mlp.c_fc.weight [3072, 768] | 0.198 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.121 / 0.113 | 0.086 / 0.076 | 0.038 / 0.024 | 0.280 / 0.279 |
| transformer.h.2.mlp.c_proj.weight [768, 3072] | 0.126 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.112 / 0.112 | 0.077 / 0.077 | 0.024 / 0.024 | 0.280 / 0.279 |
| transformer.h.3.attn.attention.q_proj.weight [768, 768] | 0.203 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.114 / 0.113 | 0.091 / 0.091 | 0.054 / 0.052 | 0.308 / 0.279 |
| transformer.h.3.attn.attention.k_proj.weight [768, 768] | 0.263 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.126 / 0.113 | 0.101 / 0.091 | 0.068 / 0.052 | 0.334 / 0.296 |
| transformer.h.3.attn.attention.v_proj.weight [768, 768] | 0.163 / 0.113 | 0.003 / 0.003 | 0.031 / 0.031 | 0.118 / 0.113 | 0.093 / 0.091 | 0.058 / 0.052 | 0.343 / 0.281 |
| transformer.h.3.attn.attention.out_proj.weight [768, 768] | 0.140 / 0.113 | 0.003 / 0.003 | 0.032 / 0.032 | 0.117 / 0.113 | 0.094 / 0.091 | 0.057 / 0.052 | 0.334 / 0.281 |
| transformer.h.3.mlp.c_fc.weight [3072, 768] | 0.188 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.121 / 0.112 | 0.085 / 0.076 | 0.038 / 0.024 | 0.282 / 0.279 |
| transformer.h.3.mlp.c_proj.weight [768, 3072] | 0.157 / 0.102 | 0.002 / 0.002 | 0.031 / 0.031 | 0.113 / 0.112 | 0.079 / 0.077 | 0.026 / 0.024 | 0.287 / 0.282 |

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
