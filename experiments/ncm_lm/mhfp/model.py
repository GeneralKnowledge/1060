"""Trunk and auxiliary heads for MHFP-0. Losses follow spec section 4 exactly."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import AuxConfig, ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_tables(ctx: int, head_dim: int, base: float, device=None):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(ctx, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: B,H,T,hd
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.shape[-2]
    c, s = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.ln1 = RMSNorm(cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.proj = nn.Linear(cfg.d, cfg.d, bias=False)
        self.ln2 = RMSNorm(cfg.d)
        self.w_gate = nn.Linear(cfg.d, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        hd = D // self.n_head
        q, k, v = (t.view(B, T, self.n_head, hd).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        h = self.ln2(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class MHFPModel(nn.Module):
    def __init__(self, mcfg: ModelConfig, acfg: AuxConfig):
        super().__init__()
        self.mcfg, self.acfg = mcfg, acfg
        self.emb = nn.Embedding(mcfg.vocab, mcfg.d)  # tied with the unembedding
        self.blocks = nn.ModuleList(Block(mcfg) for _ in range(mcfg.n_layer))
        self.ln_f = RMSNorm(mcfg.d)
        cos, sin = rope_tables(mcfg.ctx, mcfg.d // mcfg.n_head, mcfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if acfg.mtp:
            self.mtp_blocks = nn.ModuleList(Block(mcfg) for _ in acfg.mtp_offsets)
        if acfg.lat:
            self.lat_norm = RMSNorm(mcfg.d)
            self.lat_pred = nn.ModuleList(
                nn.Sequential(nn.Linear(mcfg.d, 2 * mcfg.d, bias=False), nn.GELU(),
                              nn.Linear(2 * mcfg.d, mcfg.d, bias=False))
                for _ in acfg.lat_horizons)
        if acfg.bow:
            self.bow_norm = RMSNorm(mcfg.d)
            self.bow_proj = nn.Linear(mcfg.d, mcfg.d, bias=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith(("proj.weight", "w_down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * mcfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def trunk(self, x):
        """Residual stream after the last block, before the final RMSNorm (h_t in the spec)."""
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, self.cos, self.sin)
        return h

    def unembed(self, z):
        return z @ self.emb.weight.t()

    def ntp_logits(self, h):
        return self.unembed(self.ln_f(h))


# ---------------------------------------------------------------- masks and targets

def validity(doc, j: int):
    """M_j(t): t+j inside the window and in the same document as t. doc: (B,T) int. Returns (B,T) bool."""
    B, T = doc.shape
    m = torch.zeros(B, T, dtype=torch.bool, device=doc.device)
    if j < T:
        m[:, : T - j] = doc[:, j:] == doc[:, : T - j]
    return m


def shift_left(x, j: int, fill=0):
    """y[:, t] = x[:, t+j] (padded with fill past the end)."""
    if j == 0:
        return x
    pad_shape = list(x.shape)
    pad_shape[1] = j
    return torch.cat([x[:, j:], x.new_full(pad_shape, fill)], dim=1)


def ln0(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


def compute_losses(model: MHFPModel, x, doc, gen: torch.Generator | None = None,
                   partner=None, ema_h=None):
    """Returns dict of scalar losses (fp32) and the total.

    x, doc: (B,T). Shuffled control (A2s): partner = {"idx": (B,) long, "pool_x", "pool_doc"} where idx
    indexes the concatenation [batch; pool]; the partner's tokens, document ids and hidden states (same
    forward pass for batch rows, a no-grad pass for pool rows) replace the true future (spec section 4).
    ema_h: optional target-network hidden states (EMA variant); otherwise online stop-grad targets.
    """
    a = model.acfg
    h = model.trunk(x)
    B, T, _ = h.shape
    partner_h = partner_x = partner_doc = None
    if partner is not None:
        idx = partner["idx"]
        all_x, all_doc, all_h = x, doc, h.detach()
        if partner.get("pool_x") is not None and len(partner["pool_x"]):
            with torch.no_grad():
                pool_h = model.trunk(partner["pool_x"])
            all_x = torch.cat([x, partner["pool_x"]])
            all_doc = torch.cat([doc, partner["pool_doc"]])
            all_h = torch.cat([all_h, pool_h])
        partner_x, partner_doc, partner_h = all_x[idx], all_doc[idx], all_h[idx]
    out, fr = {}, {}
    logits = model.ntp_logits(h[:, :-1]).float()
    out["ntp"] = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
    total = out["ntp"]

    def sample_mask():
        r = torch.rand(B, T, generator=gen, device="cpu").to(h.device)
        return r < a.rho

    if a.mtp:
        S = sample_mask()
        losses = []
        for blk, j in zip(model.mtp_blocks, a.mtp_offsets):
            z = blk(h, model.cos, model.sin)
            m = S & validity(doc, j)
            tgt = shift_left(x, j)
            lg = model.unembed(model.ln_f(z[m])).float()
            losses.append(F.cross_entropy(lg, tgt[m]) if m.any() else lg.sum() * 0)
            fr.setdefault("frac_mtp", []).append(m.float().mean().item())
        out["mtp"] = torch.stack(losses).mean()
        total = total + a.lam_mtp * out["mtp"]

    tx = partner_x if partner_x is not None else x
    tdoc = partner_doc if partner_doc is not None else doc
    if a.lat:
        src_h = partner_h if partner_h is not None else (ema_h if ema_h is not None else h)
        hn = model.lat_norm(h)
        losses = []
        for pred, k in zip(model.lat_pred, a.lat_horizons):
            m = validity(tdoc, k)
            y = ln0(shift_left(src_h.detach(), k))
            p = pred(hn).float()
            cos = F.cosine_similarity(p[m], y[m], dim=-1)
            losses.append((1 - cos).mean() if m.any() else p.sum() * 0)
            fr.setdefault("frac_lat", []).append(m.float().mean().item())
        out["lat"] = torch.stack(losses).mean()
        total = total + a.lam_lat * out["lat"]

    if a.bow:
        S = sample_mask()
        W = a.bow_window
        valid = torch.stack([validity(tdoc, j) for j in range(1, W + 1)], dim=-1)  # B,T,W
        n = valid.sum(-1)
        m = S & (n >= a.bow_min_valid)
        fr["frac_bow"] = [m.float().mean().item()]
        tg = torch.stack([shift_left(tx, j) for j in range(1, W + 1)], dim=-1)  # B,T,W
        if m.any():
            lp = F.log_softmax(model.unembed(model.bow_proj(model.bow_norm(h[m]))).float(), dim=-1)
            g = lp.gather(1, tg[m]) * valid[m]
            out["bow"] = (-(g.sum(-1) / n[m])).mean()
        else:
            out["bow"] = h.sum() * 0
        total = total + a.lam_bow * out["bow"]

    out["total"] = total
    out["_h"] = h
    out["_frac"] = {k: sum(v) / len(v) for k, v in fr.items()}  # share of (B,T) positions used, per loss
    return out
