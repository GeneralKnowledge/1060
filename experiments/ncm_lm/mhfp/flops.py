"""Analytic training-FLOP accounting (spec section 5). Matmul = 2mnk forward, training = 3x forward."""
from __future__ import annotations

from .config import AuxConfig, ModelConfig


def block_params(m: ModelConfig) -> int:
    return 4 * m.d * m.d + 3 * m.d * m.d_ff


def params(m: ModelConfig) -> dict:
    trunk = m.n_layer * block_params(m)
    emb = m.vocab * m.d
    return {"trunk": trunk, "embedding": emb, "total": trunk + emb}


def attn_fwd_per_token(m: ModelConfig, causal: bool = True) -> float:
    nk = (m.ctx + 1) / 2 if causal else m.ctx
    return 4 * m.d * nk


def train_flops_per_token(m: ModelConfig, a: AuxConfig, causal: bool = True) -> dict:
    p = params(m)
    att = attn_fwd_per_token(m, causal)
    c = {
        "trunk_matmul": 3 * 2 * p["trunk"],
        "output_projection": 3 * 2 * p["embedding"],
        "attention": 3 * m.n_layer * att,
    }
    if a.mtp:
        per_head = 3 * (2 * block_params(m) + att) + 3 * 2 * p["embedding"] * a.rho
        c["mtp"] = len(a.mtp_offsets) * per_head
    if a.lat:
        c["latent"] = len(a.lat_horizons) * 3 * 2 * (2 * m.d * 2 * m.d)
    if a.bow:
        c["bow"] = 3 * (2 * m.d * m.d + 2 * p["embedding"]) * a.rho
    if a.ema_target:
        c["ema_target_forward"] = 2 * p["total"] + m.n_layer * att
    c["total"] = sum(v for k, v in c.items())
    return c


def tokens_for_budget(budget: float, m: ModelConfig, a: AuxConfig) -> int:
    return int(budget // train_flops_per_token(m, a)["total"])
