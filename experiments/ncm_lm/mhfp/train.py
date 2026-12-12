"""MHFP-0 training loop with full-state checkpoints and bit-exact resume (spec sections 2, 5, 8).

P0 scope: this module is exercised only by CPU tests on synthetic data. It does no downloads and has no
data loader for real corpora; the Kaggle runner (later, needs approval) feeds it a WindowStream.

Run modes (spec section 3):
  equal-FLOP  : steps from the arm's own FLOPs/token and the budget C (primary).
  A0-tok(X)   : A0 with X's token count (fewer FLOPs).
  A0-rep(X)   : A0 limited to X's windows, repeated in the same order until FLOPs equal X's.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import random
import time

import numpy as np
import torch

from .config import AuxConfig, ModelConfig, TrainConfig, aux_for_arm, config_hash
from .data import WindowStream, choose_partners
from .flops import train_flops_per_token
from .model import MHFPModel, compute_losses

CKPT_VERSION = 1


@dataclasses.dataclass
class Plan:
    """What a run will consume. tokens_per_step = batch_windows * ctx."""
    mode: str
    steps: int
    flops_per_token: float
    unique_windows: int | None  # A0-rep only: windows before repetition

    def as_dict(self):
        return dataclasses.asdict(self)


def plan_run(tcfg: TrainConfig, mcfg: ModelConfig, acfg: AuxConfig, mode: str = "equal-FLOP",
             ref_acfg: AuxConfig | None = None) -> Plan:
    tps = tcfg.batch_windows * mcfg.ctx
    fpt = train_flops_per_token(mcfg, acfg)["total"]
    if mode == "equal-FLOP":
        return Plan(mode, max(1, int(tcfg.flop_budget // (fpt * tps))), fpt, None)
    if ref_acfg is None:
        raise ValueError(f"{mode} needs the reference arm's AuxConfig")
    ref_steps = max(1, int(tcfg.flop_budget // (train_flops_per_token(mcfg, ref_acfg)["total"] * tps)))
    if mode == "A0-tok":
        return Plan(mode, ref_steps, fpt, None)
    if mode == "A0-rep":
        return Plan(mode, max(1, int(tcfg.flop_budget // (fpt * tps))), fpt, ref_steps * tcfg.batch_windows)
    raise ValueError(f"unknown mode {mode!r}")


def lr_at(step: int, total: int, tcfg: TrainConfig) -> float:
    warm = max(1, round(tcfg.warmup_frac * total))
    if step < warm:
        return tcfg.peak_lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    lo = tcfg.peak_lr * tcfg.min_lr_frac
    return lo + 0.5 * (tcfg.peak_lr - lo) * (1 + math.cos(math.pi * min(1.0, prog)))


def make_optimizer(model: torch.nn.Module, tcfg: TrainConfig):
    """AdamW, weight decay on matrices only (embedding and Linear weights), none on norms."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": tcfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=tcfg.peak_lr, betas=tcfg.betas, eps=1e-8, foreach=False)


class Trainer:
    """One run of one arm. All state needed for bit-exact resume lives in state_dict()."""

    def __init__(self, mcfg: ModelConfig, tcfg: TrainConfig, stream: WindowStream, plan: Plan,
                 acfg: AuxConfig | None = None, pool: tuple[torch.Tensor, torch.Tensor] | None = None,
                 device: str = "cpu", ckpt_path: str | None = None, ckpt_minutes: float = 20.0):
        self.mcfg, self.tcfg, self.plan = mcfg, tcfg, plan
        self.acfg = acfg if acfg is not None else aux_for_arm(tcfg.arm)
        self.stream, self.pool, self.device = stream, pool, device
        if plan.unique_windows is not None:
            stream.limit = min(len(stream), plan.unique_windows)
        if self.acfg.shuffled and pool is None:
            raise ValueError("A2s needs a control pool (spec section 4)")
        torch.manual_seed(tcfg.seed)
        self.model = MHFPModel(mcfg, self.acfg).to(device)
        self.ema = None
        if self.acfg.ema_target:
            self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.opt = make_optimizer(self.model, tcfg)
        self.amp = device.startswith("cuda")  # fp16 AMP on T4; fp32 on CPU
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.mask_gen = torch.Generator().manual_seed(tcfg.seed + 1)
        self.partner_rng = np.random.default_rng(tcfg.seed + 2)
        self.step = 0
        self.acct = {"tokens": 0, "flops_counted": 0.0, "time_step": 0.0, "time_ckpt": 0.0,
                     "pool_rows": 0, "frac_sum": {}, "frac_n": 0, "skipped_steps": 0}
        self.history: list[dict] = []
        self.ckpt_path, self.ckpt_minutes = ckpt_path, ckpt_minutes
        self._last_ckpt = time.monotonic()
        self.hash = config_hash(mcfg, self.acfg, tcfg)

    # ------------------------------------------------------------------ one optimiser step
    def train_step(self) -> dict:
        t0 = time.monotonic()
        lr = lr_at(self.step, self.plan.steps, self.tcfg)
        for g in self.opt.param_groups:
            g["lr"] = lr
        n_micro = self.tcfg.batch_windows // self.tcfg.micro_batch
        if n_micro * self.tcfg.micro_batch != self.tcfg.batch_windows:
            raise ValueError("batch_windows must be a multiple of micro_batch")
        self.opt.zero_grad(set_to_none=True)
        sums: dict[str, float] = {}
        for _ in range(n_micro):
            x, doc = self.stream.next_batch(self.tcfg.micro_batch)
            x, doc = x.to(self.device), doc.to(self.device)
            partner = None
            if self.acfg.shuffled:
                pool_x, pool_doc = self.pool
                idx, n_pool = choose_partners(doc.cpu(), pool_doc, self.partner_rng)
                used = sorted({int(i) - len(x) for i in idx if int(i) >= len(x)})
                remap = {p: k for k, p in enumerate(used)}
                idx = torch.tensor([int(i) if int(i) < len(x) else len(x) + remap[int(i) - len(x)]
                                    for i in idx])
                partner = {"idx": idx.to(self.device),
                           "pool_x": pool_x[used].to(self.device) if used else None,
                           "pool_doc": pool_doc[used].to(self.device) if used else None}
                self.acct["pool_rows"] += n_pool
            ema_h = None
            if self.ema is not None:
                with torch.no_grad():
                    ema_h = self.ema.trunk(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                out = compute_losses(self.model, x, doc, gen=self.mask_gen, partner=partner, ema_h=ema_h)
            self.scaler.scale(out["total"] / n_micro).backward()
            for k, v in out.items():
                if not k.startswith("_"):
                    sums[k] = sums.get(k, 0.0) + float(v.detach()) / n_micro
            for k, v in out["_frac"].items():
                self.acct["frac_sum"][k] = self.acct["frac_sum"].get(k, 0.0) + v
            self.acct["frac_n"] += 1
        if not all(math.isfinite(v) for v in sums.values()):
            raise FloatingPointError(f"non-finite loss at step {self.step}: {sums}")
        self.scaler.unscale_(self.opt)
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)
        scale_before = self.scaler.get_scale() if self.amp else 1.0
        self.scaler.step(self.opt)
        self.scaler.update()
        if self.amp and self.scaler.get_scale() < scale_before:
            self.acct["skipped_steps"] += 1
        if self.ema is not None:
            with torch.no_grad():
                for pe, pm in zip(self.ema.parameters(), self.model.parameters()):
                    pe.mul_(self.acfg.ema_tau).add_(pm, alpha=1 - self.acfg.ema_tau)
        tokens = self.tcfg.batch_windows * self.mcfg.ctx
        self.acct["tokens"] += tokens
        self.acct["flops_counted"] += tokens * self.plan.flops_per_token
        self.acct["time_step"] += time.monotonic() - t0
        rec = {"step": self.step, "lr": lr, "grad_norm": float(gnorm), **sums}
        self.history.append(rec)
        self.step += 1
        return rec

    def run(self, max_steps: int | None = None, ckpt_every_steps: int | None = None):
        """Train until the plan's step count (or max_steps more steps). Checkpoints on the timer,
        every ckpt_every_steps if given, and at the end."""
        stop = self.plan.steps if max_steps is None else min(self.plan.steps, self.step + max_steps)
        while self.step < stop:
            self.train_step()
            due_time = time.monotonic() - self._last_ckpt > 60 * self.ckpt_minutes
            due_step = ckpt_every_steps is not None and self.step % ckpt_every_steps == 0
            if self.ckpt_path and (due_time or due_step):
                self.save(self.ckpt_path)
        if self.ckpt_path:
            self.save(self.ckpt_path)
        return self.history

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> dict:
        return {
            "version": CKPT_VERSION, "config_hash": self.hash, "plan": self.plan.as_dict(),
            "step": self.step, "cursor": self.stream.cursor, "stream_limit": self.stream.limit,
            "model": self.model.state_dict(), "ema": self.ema.state_dict() if self.ema else None,
            "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
            "mask_gen": self.mask_gen.get_state(), "partner_rng": self.partner_rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "py_rng": random.getstate(), "np_rng": np.random.get_state(),
            "acct": copy.deepcopy(self.acct), "history": list(self.history),
        }

    def load_state_dict(self, sd: dict):
        if sd["version"] != CKPT_VERSION:
            raise ValueError("checkpoint version mismatch")
        if sd["config_hash"] != self.hash:
            raise ValueError("checkpoint was written by a different configuration")
        self.step, self.stream.cursor, self.stream.limit = sd["step"], sd["cursor"], sd["stream_limit"]
        self.model.load_state_dict(sd["model"])
        if self.ema is not None:
            self.ema.load_state_dict(sd["ema"])
        self.opt.load_state_dict(sd["opt"])
        self.scaler.load_state_dict(sd["scaler"])
        self.mask_gen.set_state(sd["mask_gen"])
        self.partner_rng.bit_generator.state = sd["partner_rng"]
        torch.set_rng_state(sd["torch_rng"])
        if sd["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(sd["cuda_rng"])
        random.setstate(sd["py_rng"])
        np.random.set_state(sd["np_rng"])
        self.acct, self.history = sd["acct"], list(sd["history"])

    def save(self, path: str):
        t0 = time.monotonic()
        tmp = path + ".tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)  # atomic: a crash mid-write never leaves a half checkpoint
        self._last_ckpt = time.monotonic()
        self.acct["time_ckpt"] += self._last_ckpt - t0

    def load(self, path: str):
        self.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))

    def report(self) -> dict:
        n = max(1, self.acct["frac_n"])
        return {"arm": self.tcfg.arm, "config_hash": self.hash, "plan": self.plan.as_dict(), "step": self.step,
                "tokens": self.acct["tokens"], "flops_counted": self.acct["flops_counted"],
                "flops_vs_budget": self.acct["flops_counted"] / self.tcfg.flop_budget,
                "time_step_s": self.acct["time_step"], "time_ckpt_s": self.acct["time_ckpt"],
                "pool_rows": self.acct["pool_rows"], "skipped_steps": self.acct["skipped_steps"],
                "mask_fractions": {k: v / n for k, v in self.acct["frac_sum"].items()}}
