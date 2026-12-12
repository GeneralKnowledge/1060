"""P0 CPU tests for MHFP-0 (spec 05-mhfp0-spec.md v1.1). Synthetic data only; no downloads, no GPU.

Run: python -m pytest experiments/ncm_lm/tests -q   (from the 1060 repo root)
"""
from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mhfp.config import ARMS, AuxConfig, ModelConfig, TrainConfig, aux_for_arm
from mhfp.data import WindowStream, choose_partners, dedup_documents, pack, synthetic_corpus
from mhfp.flops import params, train_flops_per_token
from mhfp.model import MHFPModel, compute_losses, validity
from mhfp.train import Trainer, lr_at, plan_run

TINY = ModelConfig(vocab=256, d=64, n_layer=2, n_head=4, d_ff=176, ctx=64)
EOS = 1


def tiny_stream(ctx=TINY.ctx, n_docs=300, seed=0):
    toks, ids = synthetic_corpus(n_docs, TINY.vocab, EOS, seed=seed, min_len=5, max_len=120)
    return WindowStream(toks, ids, ctx)


def tiny_pool(n=32, seed=99):
    toks, ids = synthetic_corpus(400, TINY.vocab, EOS, seed=seed, min_len=5, max_len=120)
    ids = ids + 10_000_000  # pool documents are disjoint from training documents
    s = WindowStream(toks, ids, TINY.ctx, order_seed=7)
    return s.next_batch(n)


# ------------------------------------------------------------------ spec numbers

def test_parameter_counts_match_spec():
    m = ModelConfig()
    p = params(m)
    assert round(p["trunk"] / 1e6, 2) == 25.69
    assert round(p["embedding"] / 1e6, 2) == 16.38
    assert round(p["total"] / 1e6, 2) == 42.07
    model = MHFPModel(m, aux_for_arm("A0"))
    norms = sum(x.numel() for n, x in model.named_parameters() if x.ndim == 1)
    assert sum(x.numel() for x in model.parameters()) - norms == p["total"]


@pytest.mark.parametrize("arm,expected", [("A0", 277.6), ("A1", 418.6), ("A2", 315.2), ("A3", 456.2),
                                          ("A2s", 315.2)])
def test_analytic_flops_match_spec_table(arm, expected):
    f = train_flops_per_token(ModelConfig(), aux_for_arm(arm))["total"]
    assert round(f / 1e6, 1) == expected


def test_full_attention_variant_matches_spec():
    f = train_flops_per_token(ModelConfig(), aux_for_arm("A0"), causal=False)["total"]
    assert round(f / 1e6, 1) == 302.8


@pytest.mark.parametrize("arm", ["A0", "A1", "A2", "A3"])
def test_analytic_flops_match_flop_counter(arm):
    """torch FlopCounterMode (forward + backward, full-attention SDPA count) within 5% of the analytic
    figure. rho = 1 and one document per window so masks drop only the last few positions."""
    from torch.utils.flop_counter import FlopCounterMode
    m = ModelConfig(vocab=2048, d=128, n_layer=2, n_head=4, d_ff=352, ctx=256)
    a = dataclasses.replace(aux_for_arm(arm), rho=1.0)
    torch.manual_seed(0)
    model = MHFPModel(m, a)
    B = 2
    x = torch.randint(2, m.vocab, (B, m.ctx))
    doc = torch.zeros(B, m.ctx, dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        out = compute_losses(model, x, doc, gen=torch.Generator().manual_seed(0))
        out["total"].backward()
    measured = fc.get_total_flops() / (B * m.ctx)
    analytic = train_flops_per_token(m, a, causal=False)["total"]
    assert abs(measured / analytic - 1) < 0.05, (measured, analytic)


def test_plan_modes():
    t = TrainConfig()
    m = ModelConfig()
    a0, a2 = aux_for_arm("A0"), aux_for_arm("A2")
    eq = plan_run(t, m, a2)
    tok = plan_run(t, m, a0, "A0-tok", ref_acfg=a2)
    rep = plan_run(t, m, a0, "A0-rep", ref_acfg=a2)
    assert tok.steps == eq.steps  # same tokens as X
    assert rep.unique_windows == eq.steps * t.batch_windows
    assert rep.steps > eq.steps  # extra steps spend X's FLOP surplus on repeated data
    tps = t.batch_windows * m.ctx
    for p in (eq, rep):
        assert p.steps * tps * p.flops_per_token <= t.flop_budget
        assert (p.steps + 1) * tps * p.flops_per_token > t.flop_budget


def test_lr_schedule():
    t = TrainConfig()
    assert lr_at(0, 1000, t) < t.peak_lr
    assert lr_at(19, 1000, t) == pytest.approx(t.peak_lr)
    assert lr_at(999, 1000, t) == pytest.approx(t.peak_lr * t.min_lr_frac, rel=1e-3)


# ------------------------------------------------------------------ causality and masks

@pytest.mark.parametrize("arm", ARMS)
def test_trunk_and_heads_are_causal(arm):
    torch.manual_seed(0)
    model = MHFPModel(TINY, aux_for_arm(arm)).eval()
    x = torch.randint(2, TINY.vocab, (2, TINY.ctx))
    p = 37
    x2 = x.clone()
    x2[:, p] = (x2[:, p] + 5) % TINY.vocab
    with torch.no_grad():
        h1, h2 = model.trunk(x), model.trunk(x2)
        l1, l2 = model.ntp_logits(h1), model.ntp_logits(h2)
        assert torch.equal(h1[:, :p], h2[:, :p])
        assert torch.equal(l1[:, :p], l2[:, :p])
        assert not torch.allclose(h1[:, p:], h2[:, p:])
        if model.acfg.mtp:
            for blk in model.mtp_blocks:
                assert torch.equal(blk(h1, model.cos, model.sin)[:, :p], blk(h2, model.cos, model.sin)[:, :p])
        if model.acfg.lat:
            for pred in model.lat_pred:
                assert torch.equal(pred(model.lat_norm(h1))[:, :p], pred(model.lat_norm(h2))[:, :p])
        if model.acfg.bow:
            f = lambda h: model.unembed(model.bow_proj(model.bow_norm(h)))
            assert torch.equal(f(h1)[:, :p], f(h2)[:, :p])


def test_validity_masks_at_document_boundaries():
    doc = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2]])
    assert validity(doc, 1).tolist() == [[True, True, False, True, False, True, True, False]]
    assert validity(doc, 2).tolist() == [[True, False, False, False, False, True, False, False]]
    assert not validity(doc, 8).any()


def test_pack_assigns_eos_to_its_document():
    toks, ids = pack([[5, 6], [7]], eos=1)
    assert toks.tolist() == [5, 6, 1, 7, 1]
    assert ids.tolist() == [0, 0, 0, 1, 1]


def test_dedup():
    kept, n = dedup_documents(["a  b", "a b", "c"])
    assert kept == ["a  b", "c"] and n == 1


def test_bow_min_valid_rule():
    """BoW is computed only where at least 8 of the 16 future positions are in the same document."""
    a = dataclasses.replace(aux_for_arm("A2"), rho=1.0)
    torch.manual_seed(0)
    model = MHFPModel(TINY, a)
    T = TINY.ctx
    x = torch.randint(2, TINY.vocab, (1, T))
    doc = torch.zeros(1, T, dtype=torch.long)
    doc[:, 30:] = 1
    out = compute_losses(model, x, doc, gen=torch.Generator().manual_seed(0))
    # positions with n_t >= 8: t in [0, 21] (doc 0: 29 - t >= 8) and [30, 55] (doc 1: 63 - t >= 8)
    assert out["_frac"]["frac_bow"] == pytest.approx((22 + 26) / T)
    # a window of 7-token documents never qualifies
    doc7 = (torch.arange(T) // 7).unsqueeze(0)
    out7 = compute_losses(model, x, doc7, gen=torch.Generator().manual_seed(0))
    assert out7["_frac"]["frac_bow"] == 0.0 and out7["bow"].item() == 0.0


def test_bow_loss_equals_soft_label_ce():
    """Gathered-log-prob form equals the CE against the uniform-over-valid-futures target q."""
    a = dataclasses.replace(aux_for_arm("A2"), rho=1.0, lam_lat=0.0)
    torch.manual_seed(1)
    model = MHFPModel(TINY, a)
    x = torch.randint(2, TINY.vocab, (1, TINY.ctx))
    doc = torch.zeros(1, TINY.ctx, dtype=torch.long)
    out = compute_losses(model, x, doc, gen=torch.Generator().manual_seed(0))
    h = out["_h"][0]
    lp = torch.log_softmax(model.unembed(model.bow_proj(model.bow_norm(h))), -1)
    losses = []
    for t in range(TINY.ctx - 8):  # n_t >= 8
        fut = x[0, t + 1: min(t + 17, TINY.ctx)]
        q = torch.zeros(TINY.vocab)
        q.index_add_(0, fut, torch.full((len(fut),), 1.0 / len(fut)))
        losses.append(-(q * lp[t]).sum())
    assert out["bow"].item() == pytest.approx(torch.stack(losses).mean().item(), rel=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_losses_finite_and_backprop(arm):
    torch.manual_seed(0)
    model = MHFPModel(TINY, aux_for_arm(arm))
    s = tiny_stream()
    x, doc = s.next_batch(4)
    partner = None
    if arm == "A2s":
        px, pd = tiny_pool(8)
        idx, _ = choose_partners(doc, pd, np.random.default_rng(0))
        partner = {"idx": idx, "pool_x": px, "pool_doc": pd}
    out = compute_losses(model, x, doc, gen=torch.Generator().manual_seed(0), partner=partner)
    for k, v in out.items():
        if not k.startswith("_"):
            assert torch.isfinite(v), k
    out["total"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert out["ntp"].item() == pytest.approx(np.log(TINY.vocab), rel=0.1)  # near-uniform at init


def test_latent_targets_are_stop_gradient():
    """Cut the predictor's input path; if targets are stop-grad, the latent loss sends no gradient to the trunk."""
    a = dataclasses.replace(aux_for_arm("A2"), lam_bow=0.0)
    torch.manual_seed(0)
    model = MHFPModel(TINY, a)

    class Detach(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, h):
            return self.inner(h.detach())

    x = torch.randint(2, TINY.vocab, (1, TINY.ctx))
    doc = torch.zeros(1, TINY.ctx, dtype=torch.long)
    out = compute_losses(model, x, doc, gen=torch.Generator().manual_seed(0))
    trunk = list(model.blocks.parameters())
    g = torch.autograd.grad(out["lat"], trunk, allow_unused=True)
    assert any(t is not None and t.abs().sum() > 0 for t in g)  # predictor path carries gradient
    model.lat_norm = Detach(model.lat_norm)
    out = compute_losses(model, x, doc, gen=torch.Generator().manual_seed(0))
    g = torch.autograd.grad(out["lat"], trunk, allow_unused=True)
    assert all(t is None or t.abs().sum() == 0 for t in g)  # target path carries none


# ------------------------------------------------------------------ A2s shuffled control

def test_a2s_partners_are_document_disjoint():
    s = tiny_stream()
    _, pd = tiny_pool(64)
    rng = np.random.default_rng(0)
    for _ in range(20):
        _, doc = s.next_batch(8)
        idx, _ = choose_partners(doc, pd, rng)
        all_doc = torch.cat([doc, pd])
        for b in range(len(doc)):
            assert int(idx[b]) != b
            assert not (set(doc[b].tolist()) & set(all_doc[idx[b]].tolist()))


def test_a2s_pool_fallback_when_one_document_dominates():
    """Every batch row shares one long document, so no derangement works; all rows go to the pool."""
    T = TINY.ctx
    doc = torch.full((4, T), 5, dtype=torch.long)
    doc[:, T // 2:] = torch.arange(4).unsqueeze(1) + 100
    _, pd = tiny_pool(16)
    idx, n_pool = choose_partners(doc, pd, np.random.default_rng(0))
    assert n_pool == 4 and all(int(i) >= 4 for i in idx)
    with pytest.raises(RuntimeError):
        choose_partners(doc, None, np.random.default_rng(0))
    with pytest.raises(RuntimeError):
        choose_partners(doc, doc.clone(), np.random.default_rng(0))


def test_a2s_trainer_runs_with_pool():
    """A2s trains end to end through the partner remapping (disjointness itself is checked above)."""
    s = tiny_stream()
    px, pd = tiny_pool(32)
    t = TrainConfig(arm="A2s", batch_windows=8, micro_batch=4, flop_budget=1e12)
    plan = plan_run(t, TINY, aux_for_arm("A2s"))
    tr = Trainer(TINY, t, s, plan, pool=(px, pd))
    for _ in range(3):
        tr.train_step()
    assert tr.step == 3


# ------------------------------------------------------------------ training and resume

def _trainer(arm, tmp_path=None, pool=True):
    t = TrainConfig(arm=arm, batch_windows=8, micro_batch=4, flop_budget=1e12, peak_lr=3e-3)
    plan = plan_run(t, TINY, aux_for_arm(arm))
    plan = dataclasses.replace(plan, steps=6)
    return Trainer(TINY, t, tiny_stream(), plan, pool=tiny_pool(32) if arm == "A2s" else None,
                   ckpt_path=str(tmp_path / f"{arm}.pt") if tmp_path else None)


@pytest.mark.parametrize("arm", ["A0", "A3", "A2s"])
def test_resume_is_bit_exact(arm, tmp_path):
    torch.use_deterministic_algorithms(True)
    try:
        ref = _trainer(arm)
        ref.run()
        a = _trainer(arm, tmp_path)
        a.run(max_steps=3)
        b = _trainer(arm)  # fresh process state
        torch.manual_seed(12345)  # disturb global RNG; resume must restore it
        b.load(str(tmp_path / f"{arm}.pt"))
        assert b.step == 3 and b.stream.cursor == 3 * 8
        b.run()
        for (n, p), (_, q) in zip(ref.model.named_parameters(), b.model.named_parameters()):
            assert torch.equal(p, q), n
        assert [r["total"] for r in ref.history] == [r["total"] for r in b.history]
        assert ref.acct["tokens"] == b.acct["tokens"]
    finally:
        torch.use_deterministic_algorithms(False)


def test_resume_rejects_other_config(tmp_path):
    a = _trainer("A0", tmp_path)
    a.run(max_steps=1)
    b = _trainer("A2")
    with pytest.raises(ValueError):
        b.load(str(tmp_path / "A0.pt"))


def test_short_run_learns_and_reports(tmp_path):
    """Repeating structure is learnable: NTP loss falls on a corpus of copies of a few documents."""
    rng = np.random.default_rng(0)
    base = [rng.integers(2, 40, size=60).tolist() for _ in range(4)]
    toks, ids = pack([base[i % 4] for i in range(200)], EOS)
    s = WindowStream(toks, ids, TINY.ctx)
    t = TrainConfig(arm="A2", batch_windows=8, micro_batch=8, flop_budget=1e12, peak_lr=3e-3)
    plan = dataclasses.replace(plan_run(t, TINY, aux_for_arm("A2")), steps=40)
    tr = Trainer(TINY, t, s, plan, ckpt_path=str(tmp_path / "r.pt"))
    hist = tr.run()
    assert hist[-1]["ntp"] < hist[0]["ntp"] - 1.0
    rep = tr.report()
    assert rep["tokens"] == 40 * 8 * TINY.ctx
    assert rep["flops_counted"] == pytest.approx(rep["tokens"] * plan.flops_per_token)
    assert 0 < rep["mask_fractions"]["frac_bow"] <= 1
    assert os.path.exists(tmp_path / "r.pt")


def test_a0_rep_repeats_same_windows():
    s = tiny_stream()
    t = TrainConfig(arm="A0", batch_windows=4, micro_batch=4, flop_budget=1e12)
    plan = dataclasses.replace(plan_run(t, TINY, aux_for_arm("A0")), mode="A0-rep", steps=4, unique_windows=8)
    tr = Trainer(TINY, t, s, plan)
    seen = []
    orig = s.next_batch

    def spy(n):
        x, d = orig(n)
        seen.append(x)
        return x, d
    s.next_batch = spy
    tr.run()
    assert torch.equal(seen[0], seen[2]) and torch.equal(seen[1], seen[3])
    assert not torch.equal(seen[0], seen[1])


def test_ema_variant_runs():
    t = TrainConfig(arm="A2", batch_windows=4, micro_batch=4, flop_budget=1e12)
    a = dataclasses.replace(aux_for_arm("A2"), ema_target=True)
    plan = dataclasses.replace(plan_run(t, TINY, a), steps=2)
    tr = Trainer(TINY, t, tiny_stream(), plan, acfg=a)
    tr.run()
    assert not torch.equal(tr.ema.emb.weight, tr.model.emb.weight)
    assert train_flops_per_token(ModelConfig(), a)["total"] > train_flops_per_token(ModelConfig(), aux_for_arm("A2"))["total"]


def test_aux_config_arms():
    assert aux_for_arm("A0") == AuxConfig()
    assert aux_for_arm("A1").mtp and not aux_for_arm("A1").lat
    assert aux_for_arm("A3").mtp and aux_for_arm("A3").bow
    assert aux_for_arm("A2s").shuffled
    with pytest.raises(ValueError):
        aux_for_arm("A4")
