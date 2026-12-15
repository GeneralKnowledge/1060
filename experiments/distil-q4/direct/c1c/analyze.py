#!/usr/bin/env python3
"""C1c analysis of llama-moestat outputs (one .bin per domain).
  python3 analyze.py OUT_DIR [--aware-layers 3,20,30] > C1C.md      (writes OUT_DIR/c1c.json too)
Pruning proxy: the share of REAP mass (sum over tokens of gate x ||expert output||) carried by the removed experts.
That is the quantity REAP's error bound uses; it is a ranking proxy, not a quality measurement."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from read_stats import read

DOMS = ["maths", "code", "stem", "knowledge"]
KEEP = [192, 128, 64, 32]

def lost(mass, keep):            # share of mass outside the keep set
    return 1 - mass[list(keep)].sum() / mass.sum()

def sel(score, k): return set(np.argsort(-score)[:k].tolist())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--aware-layers", default="3,20,30")
    a = ap.parse_args(); O = Path(a.out)
    D = {g: read(O / f"{g}.bin") for g in DOMS if (O / f"{g}.bin").exists()}
    doms = list(D); NL = len(D[doms[0]][0])
    tot = [{k: sum(D[g][0][l][k] for g in doms) for k in ("cnt", "gsum", "reap", "fnorm", "co", "cocos", "lcos", "lrel", "lcnt")} for l in range(NL)]
    ntok = tot[0]["cnt"].sum() / 8
    R = {"tokens": ntok, "domains": {g: D[g][0][1]["cnt"].sum() / 8 for g in doms}, "layers": []}
    print(f"# C1c activation statistics, Qwen4-35B-A3B UD-IQ2_XXS, {ntok:.0f} dev tokens ({', '.join(f'{g} {R['domains'][g]:.0f}' for g in doms)})\n")
    print("Per layer. Effective experts = exp(entropy of routed gate mass). 'lost' = share of REAP mass on the removed experts when keeping k by each criterion (selected and measured on all domains). Cross-domain = REAP-mass lost on each domain when keeping the top-64 picked on the OTHER domains only.\n")
    print("| layer | eff. experts (of 256) | experts for 90% gate mass (union of per-domain sets) | lost @128 freq / REAP | lost @64 freq / REAP | lost @32 REAP | worst domain lost @64, held-out pick | co-selected output cos (mean / p95) | layer in-out cos |")
    print("|---|---|---|---|---|---|---|---|---|")
    for l in range(NL):
        t = tot[l]; cnt, gs, rp = t["cnt"], t["gsum"], t["reap"]
        p = gs / gs.sum(); eff = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
        k90 = int(np.searchsorted(np.cumsum(np.sort(p)[::-1]), 0.9) + 1)
        reap_score = np.where(cnt > 0, rp / np.maximum(cnt, 1), 0)
        row = {"layer": l, "eff": eff, "k90": k90}
        for k in KEEP:
            row[f"lost_freq_{k}"] = float(lost(rp, sel(cnt, k)))
            row[f"lost_reap_{k}"] = float(lost(rp, sel(reap_score, k)))
            row[f"lost_reapmass_{k}"] = float(lost(rp, sel(rp, k)))   # oracle for this proxy
        worst = 0
        for g in doms:
            other = sum(D[h][0][l]["reap"] for h in doms if h != g); ocnt = sum(D[h][0][l]["cnt"] for h in doms if h != g)
            ks = sel(np.where(ocnt > 0, other / np.maximum(ocnt, 1), 0), 64)
            row[f"heldout64_{g}"] = float(lost(D[g][0][l]["reap"], ks)); worst = max(worst, row[f"heldout64_{g}"])
        u = set()
        for g in doms:
            pg = D[g][0][l]["gsum"]; o = np.argsort(-pg); c = np.cumsum(pg[o]) / pg.sum()
            u |= set(o[:int(np.searchsorted(c, 0.9) + 1)].tolist())
        row["union90"] = len(u)
        co, cc = t["co"], t["cocos"]; m = co >= 5; cosv = cc[m] / co[m]
        row["co_cos_mean"] = float(cosv.mean()) if m.any() else float("nan")
        row["co_cos_p95"] = float(np.percentile(cosv, 95)) if m.any() else float("nan")
        row["lcos"] = float(t["lcos"] / t["lcnt"]) if t["lcnt"] else float("nan")
        row["lrel"] = float(t["lrel"] / t["lcnt"]) if t["lcnt"] else float("nan")
        ok = 0 < l < NL - 1
        R["layers"].append(row)
        print(f"| {l} | {eff:.0f} | {k90} ({row['union90']}) | {row['lost_freq_128']:.3f} / {row['lost_reap_128']:.3f} | {row['lost_freq_64']:.3f} / {row['lost_reap_64']:.3f} | "
              f"{row['lost_reap_32']:.3f} | {worst:.3f} | {row['co_cos_mean']:.3f} / {row['co_cos_p95']:.3f} | {row['lcos']:.3f}{'' if ok else ' (n/a)'} |")
    # layer-drop candidates
    cand = sorted([r for r in R["layers"] if 0 < r["layer"] < NL - 1], key=lambda r: -r["lcos"])[:6]
    print("\nLayer-drop candidates (highest input/output cosine of the residual stream mean, smallest relative update):")
    for r in cand: print(f"- layer {r['layer']}: cos {r['lcos']:.3f}, relative update {r['lrel']:.3f}")
    # summary over layers
    print("\nmean over layers: experts for 90%% gate mass %.0f, union over domains %.0f, effective experts %.0f" % (
        np.mean([r["k90"] for r in R["layers"]]), np.mean([r["union90"] for r in R["layers"]]), np.mean([r["eff"] for r in R["layers"]])))
    for k in KEEP:
        f = np.mean([r[f"lost_freq_{k}"] for r in R["layers"]]); q = np.mean([r[f"lost_reap_{k}"] for r in R["layers"]])
        print(f"\nkeep {k}: mean REAP-mass lost, frequency pick {f:.3f}, REAP pick {q:.3f}", end="")
    print()
    json.dump(R, open(O / "c1c.json", "w"), indent=1)

    # activation-aware ranks from the FFN-input second moment (needs the BF16 weights: streams the layer again)
    if a.aware_layers:
        import expert_weights as ew
        wm = json.loads(ew.get(ew.REPO + "model.safetensors.index.json"))["weight_map"]
        cov = {}
        for g in doms:
            for li, c in D[g][1].items(): cov[li] = cov.get(li, 0) + c
        print("\nActivation-aware spectra (FFN input second moment C from all domains; rank for 90/95/99% of ||W C^1/2||, i.e. of the expected output energy, vs plain weight energy):\n")
        print("| layer | expert gate: aware r90/95/99 | plain | expert up: aware | plain | shared input basis r=512 / 1024, aware energy (plain) |")
        print("|---|---|---|---|---|---|")
        aw = {}
        for li in map(int, a.aware_layers.split(",")):
            if li not in cov: continue
            C = cov[li] / sum(D[g][0][li]["cnt"].sum() / 8 for g in doms)
            w, V = np.linalg.eigh(C); w = np.clip(w, 0, None); S = (V * np.sqrt(w)) @ V.T   # C^1/2
            gu = ew.load(wm, ew.P % li + "mlp.experts.gate_up_proj"); I = gu.shape[1] // 2
            rng = np.random.default_rng(li); ex = rng.choice(gu.shape[0], 16, replace=False)
            res = {}
            for nm, sl in (("gate", slice(0, I)), ("up", slice(I, 2 * I))):
                aware = [ew.energy_ranks(gu[e, sl] @ S)[0] for e in ex]; plain = [ew.energy_ranks(gu[e, sl])[0] for e in ex]
                res[nm] = ([int(np.median([x[i] for x in aware])) for i in range(3)], [int(np.median([x[i] for x in plain])) for i in range(3)])
            rows = gu[:, :I, :].reshape(-1, gu.shape[2])
            ba = ew.shared_basis(rows @ S, [512, 1024]); bp = ew.shared_basis(rows, [512, 1024])
            aw[li] = {"gate": res["gate"], "up": res["up"], "basis_aware": ba, "basis_plain": bp}
            print(f"| {li} | {'/'.join(map(str, res['gate'][0]))} | {'/'.join(map(str, res['gate'][1]))} | {'/'.join(map(str, res['up'][0]))} | {'/'.join(map(str, res['up'][1]))} | "
                  f"{ba[512]:.2f} / {ba[1024]:.2f} ({bp[512]:.2f} / {bp[1024]:.2f}) |")
            # how concentrated the inputs are
            ev = np.sort(w)[::-1]; ce = np.cumsum(ev) / ev.sum()
            aw[li]["input_r90"] = int(np.searchsorted(ce, 0.9) + 1)
        print("\nFFN-input effective dimension (eigenvalues of C holding 90% of input energy): " +
              ", ".join(f"layer {li}: {v['input_r90']}/2048" for li, v in aw.items()))
        R["aware"] = aw; json.dump(R, open(O / "c1c.json", "w"), indent=1, default=lambda x: x if not isinstance(x, np.integer) else int(x))

if __name__ == "__main__":
    main()
