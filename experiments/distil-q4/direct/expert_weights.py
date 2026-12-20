#!/usr/bin/env python3
"""C1 weight-only redundancy probe for Qwen4-35B-A3B (no GPU, no activations, no training).

Reads one layer's MoE tensors from the Hugging Face BF16 safetensors with HTTP range reads
(~1.6 GB per layer, nothing written to disk) and measures, per layer:

  neuron  - DERN-style segments: each expert neuron = [gate row | up row | down column] (3 x 2048).
            For a sample of neurons, best cosine to a neuron of ANOTHER expert (and same expert).
            High values = neuron-level duplication that DERN-style recombination can exploit.
  probe   - expert-level functional similarity on random probe inputs x ~ N(0, I) (rms 1, the
            scale an RMS-normed input has). Output cosine between experts, averaged over probes.
            A PROXY: real layer inputs are not isotropic (activation-based version needs hidden states).
  rank    - per-expert SVD of gate/up/down: rank needed for 90/95/99% Frobenius energy.
  basis   - shared-basis potential (MoBE/SLBF family): energy of all experts' gate / up rows
            (in the 2048 input space) and down columns (2048 output space) captured by a shared
            rank-r basis, plus the stored-parameter fraction that implies.
  router  - cosine between router rows (near-duplicate routing directions).
  attn    - SVD energy ranks of the layer's DeltaNet / attention projections (low-rank C3 check).

python3 expert_weights.py --layers 0,3,13,20,30,39 --out out/weights.json
"""
import argparse, json, struct, sys, time, urllib.request
import numpy as np

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
P = "model.language_model.layers.%d."
_hdr = {}

def get(url, rng=None, tries=5):
    for t in range(tries):
        try:
            r = urllib.request.Request(url, headers={'Range': rng} if rng else {})
            return urllib.request.urlopen(r, timeout=120).read()
        except Exception as e:
            if t == tries - 1: raise
            time.sleep(2 ** t)

def header(f):
    if f not in _hdr:
        n = struct.unpack('<Q', get(REPO + f, 'bytes=0-7'))[0]
        _hdr[f] = (8 + n, json.loads(get(REPO + f, f'bytes=8-{7+n}')))
    return _hdr[f]

def load(wm, name, chunk=256 << 20):
    f = wm[name]; base, h = header(f); m = h[name]
    a, b = m['data_offsets']; buf = bytearray()
    for s in range(a, b, chunk):
        buf += get(REPO + f, f'bytes={base+s}-{base+min(b, s+chunk)-1}')
    assert m['dtype'] in ('BF16', 'F32'), m['dtype']
    if m['dtype'] == 'F32': return np.frombuffer(bytes(buf), np.float32).reshape(m['shape'])
    u = np.frombuffer(bytes(buf), np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(m['shape'])

def energy_ranks(W, qs=(0.9, 0.95, 0.99)):
    s = np.linalg.svd(W.astype(np.float32), compute_uv=False); e = np.cumsum(s**2) / np.sum(s**2)
    return [int(np.searchsorted(e, q) + 1) for q in qs], int(min(W.shape))

def shared_basis(rows, ranks):
    """rows: (N, d). Energy captured by best shared rank-r subspace of R^d."""
    G = rows.T.astype(np.float64) @ rows.astype(np.float64)
    ev = np.sort(np.linalg.eigvalsh(G))[::-1]; ev = np.clip(ev, 0, None); c = np.cumsum(ev) / ev.sum()
    return {int(r): round(float(c[r-1]), 4) for r in ranks}

def layer(wm, L, a):
    t0 = time.time(); r = {'layer': L}
    gu = load(wm, P % L + 'mlp.experts.gate_up_proj')        # (E, 2I, H): rows 0..I-1 gate, I.. up
    dn = load(wm, P % L + 'mlp.experts.down_proj')           # (E, H, I)
    rt = load(wm, P % L + 'mlp.gate.weight')                 # (E, H)
    E, I2, H = gu.shape; I = I2 // 2
    r['load_s'] = round(time.time() - t0, 1)
    g, u = gu[:, :I, :], gu[:, I:, :]
    # neuron segments. A SwiGLU neuron is unchanged by flipping the sign of (up row, down column)
    # together, so similarity = (cos_gate + |cos_up + cos_down|) / 3 over per-part normalised vectors.
    def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
    sg = nrm(g).reshape(E * I, H).astype(np.float32)
    sud = np.concatenate([nrm(u), nrm(np.transpose(dn, (0, 2, 1)))], -1).reshape(E * I, 2 * H).astype(np.float32)
    rng = np.random.default_rng(L); q = rng.choice(E * I, a.neurons, replace=False)
    S = (sg[q] @ sg.T + np.abs(sud[q] @ sud.T)) / 3          # (nq, E*I)
    own = q // I
    S[np.arange(len(q)), q] = -2                             # drop self
    Sx = S.reshape(len(q), E, I)
    same = Sx[np.arange(len(q)), own].max(1)
    Sx[np.arange(len(q)), own] = -2
    other = Sx.max((1, 2))
    # control: same statistic against Gaussian neurons of the same count and shape
    ctl = []
    for c0 in range(0, E * I, 16384):
        Zg = nrm(rng.standard_normal((min(16384, E * I - c0), H)).astype(np.float32))
        Zud = np.concatenate([nrm(rng.standard_normal((len(Zg), H)).astype(np.float32))] * 1 +
                             [nrm(rng.standard_normal((len(Zg), H)).astype(np.float32))], -1)
        ctl.append(((sg[q[:256]] @ Zg.T + np.abs(sud[q[:256]] @ Zud.T)) / 3).max(1))
    ctl = np.max(ctl, 0)
    r['neuron'] = {'n': len(q),
        'best_other_cos_pct': {p: round(float(np.percentile(other, p)), 3) for p in (5, 25, 50, 75, 95, 99)},
        'random_control_median': round(float(np.median(ctl)), 3),
        'best_same_cos_median': round(float(np.median(same)), 3),
        'frac_other_ge': {t: round(float((other >= t).mean()), 4) for t in (0.2, 0.3, 0.5, 0.7)}}
    del S, Sx, sg, sud
    # probe-based expert output similarity (proxy)
    X = rng.standard_normal((a.probes, H)).astype(np.float32)
    outs = np.empty((E, a.probes, H), np.float32)
    for e in range(E):
        hg = X @ g[e].T; hu = X @ u[e].T
        outs[e] = ((hg / (1 + np.exp(-hg))) * hu) @ dn[e].T
    on = outs / (np.linalg.norm(outs, axis=-1, keepdims=True) + 1e-12)
    C = np.einsum('aph,bph->ab', on, on) / a.probes        # mean per-probe output cosine
    np.fill_diagonal(C, np.nan)
    best = np.nanmax(C, 1)
    r['probe'] = {'probes': a.probes, 'pair_cos_mean': round(float(np.nanmean(C)), 4),
        'best_partner_cos_pct': {p: round(float(np.percentile(best, p)), 3) for p in (5, 50, 95)},
        'out_norm_cv': round(float(np.std(np.linalg.norm(outs, axis=-1).mean(1)) / np.mean(np.linalg.norm(outs, axis=-1).mean(1))), 3)}
    del outs, on
    # per-expert ranks on a sample
    sx = rng.choice(E, a.rank_experts, replace=False); rk = {'gate': [], 'up': [], 'down': []}
    for e in sx:
        rk['gate'].append(energy_ranks(g[e])[0]); rk['up'].append(energy_ranks(u[e])[0]); rk['down'].append(energy_ranks(dn[e])[0])
    r['rank'] = {k: {'max': I, 'median_r90_95_99': [int(np.median([x[i] for x in v])) for i in range(3)]} for k, v in rk.items()}
    # shared basis
    ranks = [256, 512, 1024, 1536]
    r['basis'] = {'gate_rows_in': shared_basis(g.reshape(-1, H), ranks),
                  'up_rows_in': shared_basis(u.reshape(-1, H), ranks),
                  'down_cols_out': shared_basis(np.transpose(dn, (0, 2, 1)).reshape(-1, H), ranks),
                  'param_frac_at_r': {int(rr): round((E * I * rr + rr * H) / (E * I * H), 3) for rr in ranks}}
    # router rows
    rc = rt - rt.mean(0)   # softmax ignores a shift shared by all logits
    rn = rc / np.linalg.norm(rc, axis=1, keepdims=True); R = rn @ rn.T; np.fill_diagonal(R, np.nan)
    r['router'] = {'note': 'rows centred','best_partner_cos_pct': {p: round(float(np.percentile(np.nanmax(R, 1), p)), 3) for p in (50, 95, 100)}}
    # attention / DeltaNet projections
    att = {}
    for n in ['linear_attn.in_proj_qkv.weight', 'linear_attn.in_proj_z.weight', 'linear_attn.out_proj.weight',
              'self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.o_proj.weight',
              'mlp.shared_expert.gate_proj.weight', 'mlp.shared_expert.down_proj.weight']:
        if P % L + n in wm:
            rr, full = energy_ranks(load(wm, P % L + n)); att[n] = {'r90_95_99': rr, 'full': full}
    r['attn'] = att
    r['secs'] = round(time.time() - t0, 1)
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='0,3,13,20,30,39')
    ap.add_argument('--neurons', type=int, default=2048)
    ap.add_argument('--probes', type=int, default=256)
    ap.add_argument('--rank-experts', type=int, default=16)
    ap.add_argument('--out', default='out/weights.json')
    a = ap.parse_args()
    wm = json.loads(get(REPO + 'model.safetensors.index.json'))['weight_map']
    res = []
    for L in map(int, a.layers.split(',')):
        res.append(layer(wm, L, a)); print(json.dumps(res[-1]), flush=True)
        import os; os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
