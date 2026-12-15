#!/usr/bin/env python3
"""Markdown table from expert_weights.py output.  python3 report.py out/weights.json > out/WEIGHTS.md"""
import json, sys
R = json.load(open(sys.argv[1]))
print("| layer | type | neuron best match, other expert: median / p99 (random 0.058) | neurons >= 0.5 | probe output cos, best partner median | router best partner (centred) median / max | per-expert r90 gate/up/down (of 512; random 390) | shared basis r=1024 energy gate/up/down (random 0.50; 51% params) | attn/DeltaNet r90 |")
print("|---|---|---|---|---|---|---|---|---|")
for d in R:
    n, b = d['neuron'], d['basis']; t = 'attn' if (d['layer'] + 1) % 4 == 0 else 'DeltaNet'
    att = ', '.join(f"{k.split('.')[-2]} {v['r90_95_99'][0]}/{v['full']}" for k, v in d['attn'].items() if 'shared' not in k)
    print(f"| {d['layer']} | {t} | {n['best_other_cos_pct']['50']} / {n['best_other_cos_pct']['99']} | {n['frac_other_ge']['0.5']*100:.2f}% | "
          f"{d['probe']['best_partner_cos_pct']['50']} | {d['router']['best_partner_cos_pct']['50']} / {d['router']['best_partner_cos_pct']['100']} | "
          f"{'/'.join(str(d['rank'][k]['median_r90_95_99'][0]) for k in ('gate','up','down'))} | "
          f"{b['gate_rows_in']['1024']:.2f}/{b['up_rows_in']['1024']:.2f}/{b['down_cols_out']['1024']:.2f} | {att} |")
