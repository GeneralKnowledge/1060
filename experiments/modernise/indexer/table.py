#!/usr/bin/env python3
"""Print the offline selector metrics from analyze.py result files as Markdown tables. Usage: table.py RES.json [...]"""
import json, sys
for f in sys.argv[1:]:
    for name, R in json.load(open(f)).items():
        S = R["summary"]
        print(f"\n### {name} ({R['prompt_tokens']} prompt tokens, {R['queries']} query positions x 8 layers)\n")
        print("| selector@budget | mass median | mass p5 | layer out err p95 | answer-query mass p5 | answer-query err p95 | fact kept, all attending heads | fact kept, per head |\n|---|---|---|---|---|---|---|---|")
        for k, s in S.items():
            g = lambda x: "-" if x is None else f"{x:.3f}"
            print(f"| {k} | {g(s['mass_median'])} | {g(s['mass_p5'])} | {g(s['err_layer_p95'])} | {g(s['ans_mass_p5'])} | {g(s['ans_err_layer_p95'])} | {g(s['fact_cov_attending'])} ({s['n_attending']}) | {g(s.get('fact_cov_head_frac'))} |")
