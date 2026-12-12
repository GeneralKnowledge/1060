"""Run configuration for MHFP-0 (spec: /mnt/project-files/ncm-lm/05-mhfp0-spec.md, v1.1 frozen)."""
from __future__ import annotations

import dataclasses
import hashlib
import json

ARMS = ("A0", "A1", "A2", "A3", "A2s")


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    vocab: int = 32000
    d: int = 512
    n_layer: int = 8
    n_head: int = 8
    d_ff: int = 1408
    ctx: int = 1024
    rope_base: float = 10000.0


@dataclasses.dataclass(frozen=True)
class AuxConfig:
    mtp: bool = False
    mtp_offsets: tuple[int, ...] = (2, 3, 4)
    lat: bool = False
    lat_horizons: tuple[int, ...] = (4, 16)
    bow: bool = False
    bow_window: int = 16
    bow_min_valid: int = 8
    rho: float = 0.25  # position subsample for MTP and BoW unembeddings
    shuffled: bool = False  # A2s: targets from a document-disjoint partner window
    lam_mtp: float = 1.0
    lam_lat: float = 1.0
    lam_bow: float = 1.0
    ema_target: bool = False  # smoke-only variant (spec section 4)
    ema_tau: float = 0.998


def aux_for_arm(arm: str, lam_mtp: float = 1.0, lam_lat: float = 1.0, lam_bow: float = 1.0) -> AuxConfig:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    mtp = arm in ("A1", "A3")
    fut = arm in ("A2", "A3", "A2s")
    return AuxConfig(mtp=mtp, lat=fut, bow=fut, shuffled=(arm == "A2s"),
                     lam_mtp=lam_mtp, lam_lat=lam_lat, lam_bow=lam_bow)


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    arm: str = "A0"
    seed: int = 0
    flop_budget: float = 5.55e16  # C per arm (spec section 5)
    batch_windows: int = 256
    micro_batch: int = 16
    peak_lr: float = 1.5e-3
    min_lr_frac: float = 0.1
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    data_order_seed: int = 1234


def config_hash(*cfgs) -> str:
    blob = json.dumps([dataclasses.asdict(c) for c in cfgs], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
