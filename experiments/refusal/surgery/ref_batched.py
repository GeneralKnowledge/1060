"""Batched fp32 reference forward for Ternary-Bonsai-2 (Qwen3.5 hybrid) GGUFs, layer-major over many
prompts, with hooks on every matmul. Same maths as experiments/llmasm/bonsai/ref_qwen35.py (which is
validated against llama.cpp); check_batched.py compares the two on a short prompt.

  m = Ref(path); out = m.forward(list_of_token_id_lists, hooks)
hooks(name, X_unrot, Y) -> Y'   called for every weight matmul with its unrotated input rows X [T, K]
                                and output Y [T, D]; return a replacement Y (or None to keep Y).
override: {tensor name: W_fold [D, K] float32} replaces a weight (for re-ternarised variants).
"""
import numpy as np

from ternary import PTQ1_0, Q2_0, Fold, nbytes, q2_decode, read_gguf


def rmsnorm(x, w, eps):
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps) * w).astype(np.float32)


def l2norm(x, eps):
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt(np.sum(x64 * x64, axis=-1, keepdims=True) + eps)).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rope(v, pos, theta, n_rot):
    """v [T, heads, HD], pos [T]"""
    out = v.copy()
    half = n_rot // 2
    i = np.arange(half)
    freq = theta ** (-2.0 * i / n_rot)
    ang = pos[:, None] * freq[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = v[..., :half], v[..., half:n_rot]
    out[..., :half] = a * c - b * s
    out[..., half:n_rot] = b * c + a * s
    return out


class Ref:
    def __init__(self, path):
        self.buf, self.meta, self.t = read_gguf(path)
        g = self.meta.get
        arch = g("general.architecture")
        p = arch + "."
        self.L = g(p + "block_count")
        self.D = g(p + "embedding_length")
        self.H = g(p + "attention.head_count")
        self.KV = g(p + "attention.head_count_kv")
        self.HD = g(p + "attention.key_length")
        self.eps = float(g(p + "attention.layer_norm_rms_epsilon"))
        self.theta = float(g(p + "rope.freq_base"))
        self.n_rot = g(p + "rope.dimension_count", self.HD)
        self.d_conv = g(p + "ssm.conv_kernel")
        self.d_inner = g(p + "ssm.inner_size")
        self.d_state = g(p + "ssm.state_size")
        self.n_vh = g(p + "ssm.time_step_rank")
        self.n_kh = g(p + "ssm.group_count")
        interval = g(p + "full_attention_interval", 4)
        self.recurrent = [(i + 1) % interval != 0 for i in range(self.L)]
        self.fold = Fold(self.meta, self.n_vh, self.n_kh)
        self.inverse = set(g("prism.hadamard.inverse_weight_names", []) or [])
        if g("prism.hadamard.tied_output", False):
            self.fold.folded.add("token_embd.weight")
        self.out_name = "output.weight" if "output.weight" in self.t else "token_embd.weight"
        self.override = {}
        self._cache = {}

    def has(self, name):
        return name in self.t

    def get(self, name, rows=None):
        if name in self.override and rows is None:
            return self.override[name]
        ne, typ, off = self.t[name]
        K = ne[0]
        n_rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        r0, r1 = rows if rows else (0, n_rows)
        if typ == 0:
            a = np.frombuffer(self.buf, np.float32, (r1 - r0) * K, off + r0 * K * 4)
        elif typ == 1:
            a = np.frombuffer(self.buf, np.float16, (r1 - r0) * K, off + r0 * K * 2).astype(np.float32)
        elif typ == Q2_0:
            raw = bytes(self.buf[off + r0 * (K // 64) * 18: off + r1 * (K // 64) * 18])
            tr, d = q2_decode(raw, r1 - r0, K)
            a = (tr.reshape(r1 - r0, K // 64, 64).astype(np.float32) * d.astype(np.float32)[..., None])
        else:
            raise SystemExit(f"{name}: type {typ} not supported here (use the Q2_0 pack)")
        a = np.asarray(a, np.float32)
        return a.reshape(-1) if len(ne) == 1 else a.reshape(r1 - r0, K)

    def fold_x(self, name, X):
        """rows of X (unrotated input) -> the input the folded weight expects"""
        if name not in self.fold.folded:
            return X
        return self.fold.fold_rows(name, X).astype(np.float32)

    def mm(self, name, X):
        W = self.get(name)
        Y = self.fold_x(name, X) @ W.T
        if self.hooks is not None:
            Y2 = self.hooks(name, X, Y)
            if Y2 is not None:
                Y = Y2
        return Y

    # ---------------------------------------------------------------- mixers, per prompt slices

    def linear_attn(self, l, X, spans):
        hk, nk, nv = self.d_state, self.n_kh, self.n_vh
        hv = self.d_inner // nv
        kd = hk * nk
        pre = f"blk.{l}."
        if self.has(pre + "attn_qkv.weight"):
            qkv = self.mm(pre + "attn_qkv.weight", X)
            z = self.mm(pre + "attn_gate.weight", X)
        else:
            qkvz = self.mm(pre + "attn_qkv_gate.weight", X)
            qkv, z = qkvz[:, :2 * kd + self.d_inner], qkvz[:, 2 * kd + self.d_inner:]
        if self.has(pre + "ssm_beta.weight"):
            beta = self.mm(pre + "ssm_beta.weight", X)
            alpha = self.mm(pre + "ssm_alpha.weight", X)
        else:
            ba = self.mm(pre + "ssm_beta_alpha.weight", X)
            beta, alpha = ba[:, :nv], ba[:, nv:]
        beta = 1.0 / (1.0 + np.exp(-beta))
        gate = softplus(alpha + self.get(pre + "ssm_dt.bias")) * self.get(pre + "ssm_a")
        cw = self.get(pre + "ssm_conv1d.weight")                      # [C, d_conv]
        norm_w = self.get(pre + "ssm_norm.weight")
        out = np.zeros((X.shape[0], nv, hv), np.float32)
        scale = 1.0 / np.sqrt(hv)
        kidx = np.arange(nv) % nk
        for a, b in spans:
            T = b - a
            seq = np.concatenate([np.zeros((self.d_conv - 1, qkv.shape[1]), np.float32), qkv[a:b]], 0)
            conv = np.zeros((T, qkv.shape[1]), np.float32)
            for j in range(self.d_conv):
                conv += seq[j:j + T] * cw[:, j]
            conv = silu(conv)
            q = l2norm(conv[:, :kd].reshape(T, nk, hk), self.eps)
            k = l2norm(conv[:, kd:2 * kd].reshape(T, nk, hk), self.eps)
            v = conv[:, 2 * kd:].reshape(T, nv, hv)
            S = np.zeros((nv, hk, hv), np.float32)
            for t in range(T):
                kt, qt = k[t][kidx], q[t][kidx]                      # [nv, hk]
                S *= np.exp(gate[a + t])[:, None, None]
                delta = (v[t] - np.einsum("hi,hij->hj", kt, S)) * beta[a + t][:, None]
                S += kt[:, :, None] * delta[:, None, :]
                out[a + t] = np.einsum("hi,hij->hj", qt, S) * scale
        o = rmsnorm(out, norm_w, self.eps) * silu(z.reshape(-1, nv, hv))
        return self.mm(pre + "ssm_out.weight", o.reshape(X.shape[0], -1))

    def full_attn(self, l, X, spans):
        H, KV, HD = self.H, self.KV, self.HD
        pre = f"blk.{l}."
        qg = self.mm(pre + "attn_q.weight", X).reshape(-1, H, 2 * HD)
        q, gate = qg[:, :, :HD], qg[:, :, HD:]
        k = self.mm(pre + "attn_k.weight", X).reshape(-1, KV, HD)
        v = self.mm(pre + "attn_v.weight", X).reshape(-1, KV, HD)
        qn, kn = self.get(pre + "attn_q_norm.weight"), self.get(pre + "attn_k_norm.weight")
        out = np.zeros((X.shape[0], H, HD), np.float32)
        grp = H // KV
        for a, b in spans:
            T = b - a
            pos = np.arange(T, dtype=np.float64)
            qq = rope(rmsnorm(q[a:b], qn, self.eps), pos, self.theta, self.n_rot)
            kk = rope(rmsnorm(k[a:b], kn, self.eps), pos, self.theta, self.n_rot)
            vv = v[a:b]
            kk_h = np.repeat(kk, grp, axis=1)                          # [T, H, HD]
            vv_h = np.repeat(vv, grp, axis=1)
            s = np.einsum("thd,shd->hts", qq, kk_h) / np.sqrt(HD)
            s = s + np.triu(np.full((T, T), -np.inf, np.float32), 1)[None]
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            out[a:b] = np.einsum("hts,shd->thd", p, vv_h)
        out = out * (1.0 / (1.0 + np.exp(-gate)))
        return self.mm(pre + "attn_output.weight", out.reshape(X.shape[0], -1))

    def forward(self, prompts, hooks=None, keep_layers=(), last_logits=True):
        """prompts: list of token-id lists. Returns dict with 'resid' {layer: [n_prompts, D] last-token
        residual after that layer} for layers in keep_layers (and 'final'), and last-token logits."""
        self.hooks = hooks
        spans, a = [], 0
        for p in prompts:
            spans.append((a, a + len(p)))
            a += len(p)
        ids = np.concatenate([np.array(p) for p in prompts])
        emb_rows = [self.get("token_embd.weight", rows=(int(i), int(i) + 1))[0] for i in ids]
        X = np.stack(emb_rows).astype(np.float32)
        if "token_embd.weight" in self.inverse:
            X = self.fold.fwht(X).astype(np.float32)
            if X.shape[1] in self.fold.signs:
                X = (X * self.fold.signs[X.shape[1]]).astype(np.float32)
        last = np.array([b - 1 for _, b in spans])
        res = {"resid": {}}
        for l in range(self.L):
            h = rmsnorm(X, self.get(f"blk.{l}.attn_norm.weight"), self.eps)
            X = X + (self.linear_attn(l, h, spans) if self.recurrent[l] else self.full_attn(l, h, spans))
            h = rmsnorm(X, self.get(f"blk.{l}.post_attention_norm.weight"), self.eps)
            g = self.mm(f"blk.{l}.ffn_gate.weight", h)
            u = self.mm(f"blk.{l}.ffn_up.weight", h)
            X = X + self.mm(f"blk.{l}.ffn_down.weight", silu(g) * u)
            if l in keep_layers:
                res["resid"][l] = X[last].copy()
        res["final"] = X[last].copy()
        if last_logits:
            h = rmsnorm(X[last], self.get("output_norm.weight"), self.eps)
            hf = self.fold_x(self.out_name, h)
            V = self.t[self.out_name][0][1]
            logits = np.zeros((len(last), V), np.float32)
            for r0 in range(0, V, 16384):
                r1 = min(V, r0 + 16384)
                logits[:, r0:r1] = hf @ self.get(self.out_name, rows=(r0, r1)).T
            res["logits"] = logits
        self.hooks = None
        return res
