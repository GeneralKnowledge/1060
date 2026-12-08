"""Render REPORT.md from a ladder run directory."""
import json
import os


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def write(out):
    L = []
    s0 = _load(os.path.join(out, "stage0.json"))
    ll = _load(os.path.join(out, "lossless.json"))
    lossy = []
    p = os.path.join(out, "lossy.jsonl")
    if os.path.exists(p):
        lossy = [json.loads(x) for x in open(p)]
    L.append(f"# Compression ladder: {out}\n")
    if s0:
        tot = sum(s0["params_by_part"].values())
        L.append(f"File {s0['file']} {s0['file_bytes'] / 1e6:.1f} MB, dtypes {s0['dtypes']}, "
                 f"{s0['params_stored'] / 1e6:.2f}M params stored, {s0['params_unique'] / 1e6:.2f}M unique.\n")
        if s0.get("buffer_bytes_in_file"):
            L.append(f"The file also stores {s0['buffer_bytes_in_file'] / 1e6:.1f} MB of attention-mask buffers "
                     f"(see lossless: derivable from the config, so 0 bits needed).\n")
        if s0["duplicate_tensors"]:
            L.append(f"Exact duplicate tensors (stored twice): {s0['duplicate_tensors']}\n")
        nonemb = sum(v for k, v in s0["params_by_part"].items() if k not in ("embed",))
        L.append(f"Naming: the checkpoint's label counts roughly the non-vocabulary parameters "
                 f"({nonemb / 1e6:.1f}M here: blocks + positions + norms); the vocabulary matrix (tied, stored once) adds "
                 f"{s0['params_by_part'].get('embed', 0) / 1e6:.1f}M. 'Stored' = every array in the file except buffers; "
                 f"'unique' = after removing exact duplicates.\n")
        L.append("| part | params | share |\n|---|---:|---:|")
        for k, v in sorted(s0["params_by_part"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {k} | {v / 1e6:.2f}M | {100 * v / tot:.1f}% |")
        r = s0["reference"]
        L.append(f"\nReference (numpy fp32): PPL {r['ppl']:.3f} on {r['tokens']} tokens; "
                 f"prefill {r.get('prefill_tok_s', 0):.0f} tok/s, decode {r.get('decode_tok_s', 0):.0f} tok/s (CPU numpy).")
        u = s0["token_usage"]
        L.append(f"Vocabulary: {u['distinct_tokens_in_eval']} of {u['vocab']} tokens appear in the eval text; "
                 f"reference puts {u['ref_prob_mass_on_unseen_tokens']:.2e} probability on the rest.")
        if "distinct_tokens_in_training_text" in u:
            L.append(f"Training text sample: {u['distinct_tokens_in_training_text']} distinct tokens; the reference puts "
                     f"{u['ref_prob_mass_outside_training_vocab']:.2e} probability outside them, and "
                     f"{u['eval_tokens_outside_training_vocab']} eval tokens fall outside.\n")
    if ll:
        L.append("## Lossless (bit-exact, round trips verified)\n")
        L.append(f"Whole model, unique tensors: {ll['bits_per_param_shuffled']:.2f} bits/param "
                 f"byte-shuffled + {ll['coder']}, {ll['bits_per_param_plain']:.2f} plain (fp32 = 32).\n")
        if ll.get("buffers"):
            ok = all(b["derivable"] for b in ll["buffers"].values())
            L.append(f"Stored buffers: {len(ll['buffers'])}, {sum(b['bytes'] for b in ll['buffers'].values()) / 1e6:.1f} MB, "
                     f"all exactly regenerated from the config: {ok}.\n")
        L.append("| tensor | part | exact fp16 | exact bf16 | unique values | dup rows | coded bits | H(exp) |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for k, v in ll["tensors"].items():
            if v.get("duplicate_of_earlier"):
                L.append(f"| {k} | dup | | | | | 0 (duplicate) | |")
                continue
            if v["n"] < 10000:
                continue
            L.append(f"| {k} | {v['part']} | {v['exact_fp16']:.3f} | {v['exact_bf16']:.3f} | {v['unique_values']} | "
                     f"{v['duplicate_rows']} | {v['coded_shuffled_bits']:.2f} | {v['h_exp']:.2f} |")
        L.append("\nExact factorisation check (numerical rank at fp32 tolerance vs full rank):\n")
        L.append("| matrix | shape | full | numerical rank | rank for 90% / 99% / 99.9% energy |")
        L.append("|---|---|---:|---:|---|")
        for k, v in ll["spectrum"].items():
            L.append(f"| {k} | {v['shape']} | {v['full_rank']} | {v['numerical_rank_fp32']} | "
                     f"{v['rank_90']} / {v['rank_99']} / {v['rank_999']} |")
        L.append("\nLow-rank predictor + exact residual (bits/param; rank 0 = coding W alone):\n")
        for k, rows in ll["lowrank_predictor"].items():
            L.append(f"- {k}: " + ", ".join(f"r={r['rank']}: {r['total_bits']:.2f}" for r in rows))
        g = ll["gauge"]
        L.append(f"\nAttention gauge rewrite (exactly equivalent in exact arithmetic): "
                 f"{g['params_not_stored']} of {g['total_params']} params need not be stored "
                 f"({100 * g['params_not_stored'] / g['total_params']:.2f}%); measured fp32 drift: KL {g['kl']:.2e}, "
                 f"top-1 {g['top1_agree']:.4f}, greedy identical {g['greedy_identical']}; "
                 f"worst block condition number {g['max_block_cond']:.0f}. "
                 f"MLP neuron order is another {g['mlp_permutation_bits_total'] / 8 / 1024:.1f} KiB of pure symmetry.\n")
        if "compact_file_bytes" in g:
            de = g["direct_exec"]
            L.append(f"Compact storage round trip: saved WITHOUT the identity columns ({g['compact_file_bytes'] / 1e6:.2f} MB "
                     f"vs {g['dense_fp32_bytes'] / 1e6:.2f} MB dense fp32), reloaded: weights bit-exact {g['reload_bit_exact']}, "
                     f"logits bit-exact {g['reload_logits_bit_exact']}. Executed directly (identity part as a gather, never "
                     f"rebuilt): KL {de['kl']:.2e}, top-1 {de['top1_agree']:.4f}, greedy identical {de['greedy_identical']}.\n")
    if lossy:
        L.append("## Lossy ladder\n")
        L.append("| format | parts | MB total | bpw (compressed parts) | PPL | KL | top-1 agree | greedy identical | prefix agree |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in lossy:
            L.append(f"| {r['format']} | {r['parts']} | {r['total_bytes'] / 1e6:.2f} | {r['bpw_of_compressed_parts']:.2f} | "
                     f"{r['ppl']:.3f} | {r['kl']:.4f} | {r['top1_agree']:.3f} | {r['greedy_identical']} | "
                     f"{r['greedy_prefix_frac']:.2f} |")
        L.append("")
        for r in lossy:
            if r.get("stories"):
                L.append(f"<details><summary>{r['format']} / {r['parts']}</summary>\n")
                for s in r["stories"]:
                    L.append("> " + s.replace("\n", " ") + "\n")
                L.append("</details>\n")
    p = os.path.join(out, "structure.jsonl")
    if os.path.exists(p):
        L.append("## Structure probe (energy captured, real / shuffled; parameter budget 1/16 of dense)\n")
        L.append("| matrix | low-rank | Toeplitz | block-circ 32 | Kronecker | block dictionary | TT r16 | top-25% 16x16 blocks |")
        L.append("|---|---|---|---|---|---|---|---|")
        for line in open(p):
            r = json.loads(line)
            R, S = r["real"], r["shuffled"]

            def c(fam, i=None):
                if not R[fam]:
                    return "-"
                a = R[fam] if i is None else R[fam][i]
                b = S[fam] if i is None else S[fam][i]
                return f"{a['captured']:.3f} / {b['captured']:.3f}"
            L.append(f"| {r['name']} {r['shape']} | {c('lowrank', 1)} | {c('toeplitz')} | {c('bcirc', -1)} | "
                     f"{c('kron', 1)} | {c('blockdict16', 1)} | {c('tt', 1) if R['tt'] else '-'} | "
                     f"{R['sparse']['block16'][1]['captured']:.3f} / {S['sparse']['block16'][1]['captured']:.3f} |")
    p = os.path.join(out, "sensitivity.jsonl")
    if os.path.exists(p):
        sens = {}
        for line in open(p):
            x = json.loads(line)
            sens.setdefault(x["name"], {})[x["option"]] = x
        opts = sorted({o for v in sens.values() for o in v}, key=lambda o: -next(iter(
            v[o]["bpw"] for v in sens.values() if o in v)))
        L.append("\n## Sensitivity map (KL to reference when ONLY this matrix is compressed)\n")
        L.append("| matrix | " + " | ".join(opts) + " |")
        L.append("|---|" + "---:|" * len(opts))
        for k, v in sens.items():
            L.append(f"| {k.replace('transformer.', '')} | " +
                     " | ".join(f"{v[o]['kl']:.4f}" if o in v else "-" for o in opts) + " |")
    a = _load(os.path.join(out, "allocation.json"))
    if a:
        L.append("\n## Budgeted mixed allocation vs uniform (full eval, complete models)\n")
        L.append("| budget | kind | MB | bpw | PPL | KL (measured) | KL (sum of single-matrix) | top-1 | greedy identical |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for x in a:
            L.append(f"| {x['budget']} | {x['kind']} | {x['total_bytes'] / 1e6:.2f} | {x['bpw']:.2f} | {x['ppl']:.3f} | "
                     f"{x['kl']:.4f} | {x['predicted_kl_sum']:.4f} | {x['top1_agree']:.3f} | {x['greedy_identical']} |")
        for x in a:
            if x["kind"] == "mixed":
                from collections import Counter
                c = Counter(x["choice"].values())
                L.append(f"- budget {x['budget']} mixed choice: " + ", ".join(f"{o} x{n}" for o, n in c.most_common()) +
                         "; " + ", ".join(f"{k.replace('transformer.', '')}={o}" for k, o in x["choice"].items()
                                          if "wte" in k or "wpe" in k))
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")
