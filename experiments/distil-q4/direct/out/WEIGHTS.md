| layer | type | neuron best match, other expert: median / p99 (random 0.058) | neurons >= 0.5 | probe output cos, best partner median | router best partner (centred) median / max | per-expert r90 gate/up/down (of 512; random 390) | shared basis r=1024 energy gate/up/down (random 0.50; 51% params) | attn/DeltaNet r90 |
|---|---|---|---|---|---|---|---|---|
| 0 | DeltaNet | 0.148 / 0.378 | 0.05% | 0.077 | 0.341 / 0.84 | 368/370/380 | 0.64/0.64/0.65 | in_proj_qkv 1211/2048, in_proj_z 1049/2048, out_proj 1266/2048 |
| 2 | DeltaNet | 0.124 / 0.337 | 0.00% | 0.034 | 0.306 / 0.774 | 369/372/375 | 0.67/0.66/0.64 | in_proj_qkv 1255/2048, in_proj_z 1039/2048, out_proj 1276/2048 |
| 3 | attn | 0.102 / 0.288 | 0.00% | 0.026 | 0.309 / 0.725 | 373/376/377 | 0.64/0.63/0.63 | q_proj 1176/2048, k_proj 290/512, v_proj 351/512, o_proj 1232/2048 |
| 10 | DeltaNet | 0.111 / 0.237 | 0.05% | 0.062 | 0.336 / 0.702 | 370/376/367 | 0.64/0.64/0.68 | in_proj_qkv 1278/2048, in_proj_z 1101/2048, out_proj 1260/2048 |
| 19 | attn | 0.103 / 0.237 | 0.00% | 0.03 | 0.487 / 0.84 | 366/370/368 | 0.65/0.64/0.64 | q_proj 1213/2048, k_proj 266/512, v_proj 376/512, o_proj 1346/2048 |
| 20 | DeltaNet | 0.131 / 0.275 | 0.00% | 0.037 | 0.426 / 0.832 | 364/370/357 | 0.62/0.60/0.67 | in_proj_qkv 1312/2048, in_proj_z 1039/2048, out_proj 1246/2048 |
| 30 | DeltaNet | 0.087 / 0.313 | 0.05% | 0.006 | 0.342 / 0.726 | 376/380/381 | 0.58/0.58/0.59 | in_proj_qkv 1396/2048, in_proj_z 1107/2048, out_proj 1355/2048 |
| 39 | attn | 0.133 / 0.672 | 5.13% | 0.016 | 0.429 / 0.98 | 351/363/366 | 0.62/0.61/0.64 | q_proj 1160/2048, k_proj 252/512, v_proj 320/512, o_proj 1111/2048 |
