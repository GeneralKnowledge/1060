"""Step 2: NCM-style hierarchical draft head vs plain DFlash-style head.

Both heads draft a block of B future tokens in parallel from the verifier's
context features (three hidden layers over the last W positions, used as
cross-attention memory, i.e. KV injection) plus the anchor token (the token
the verifier just emitted). Everything is greedy, so acceptance is exact:
a draft token is accepted while it equals the verifier's greedy token.

  plain   DFlash-lite: B mask queries -> L layers -> project -> target LM head
          (frozen, tied embedding, draft vocab = tokens seen in training).
  ncm     A multiscale residual VQ "concept tokenizer" over B-token blocks
          (levels of 1, 2, 4, 8, ... codes, NCM-style), then the same kind of
          backbone predicts codes level by level, coarse to fine, all codes of
          a level in parallel; the tokenizer's decoder turns the finished code
          stack into tokens, which the verifier checks.
  oracle  tokenizer round trip of the true block (upper bound for ncm).

Reports per head: acceptance per position, mean accepted drafts and tokens
per verifier pass (1 + accepted) at draft lengths 1..B, draft latency (CPU,
batch 1), parameters, fp16 bytes, and training time.

Usage: python ncm_draft.py --data data.pt --out results.json [--steps 1500]
"""
import argparse, json, math, time
import torch, torch.nn as nn, torch.nn.functional as F

EOS = 151645


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, path, B, W, test_frac, seed, min_count, dv):
        d = torch.load(path, weights_only=False)
        recs = d["records"]
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(recs), generator=g).tolist()
        ntest = max(1, int(len(recs) * test_frac))
        self.embed, self.norm = d["embed"], d["norm"]
        feats, ids, greedy, anchors = [], [], [], {"train": [], "test": []}
        off = 0
        for rank, ri in enumerate(perm):
            r = recs[ri]
            n = len(r["ids"])
            split = "test" if rank < ntest else "train"
            # anchor t: features <= t, anchor token ids[t+1], targets ids[t+2 .. t+1+B]
            for t in range(r["plen"] - 1, n - B - 1):
                anchors[split].append(off + t)
            feats.append(r["feats"]); ids.append(r["ids"]); greedy.append(r["greedy"])
            off += n
        self.feats = torch.cat(feats)               # [N, 3*H] fp16
        self.ids = torch.cat(ids)
        self.greedy = torch.cat(greedy)
        # each position knows where its sequence starts (for context clamping)
        starts, off = [], 0
        for x in ids:
            starts.append(torch.full((len(x),), off)); off += len(x)
        self.start = torch.cat(starts)
        self.anchors = {k: torch.tensor(v) for k, v in anchors.items()}
        self.B, self.W = B, W
        # draft vocab: tokens seen as targets in training (count >= min_count)
        tr = self.anchors["train"]
        tgt = self.ids[(tr[:, None] + 2 + torch.arange(B)).flatten()]
        cnt = torch.bincount(tgt, minlength=self.embed.shape[0])
        # draft vocab = first `dv` token ids (BPE ids ~ frequency order; our engine trims the same way, DV=32768)
        # plus every token seen as a training target
        cnt[:dv] += min_count
        vocab = torch.nonzero(cnt >= min_count).flatten()
        self.vocab = vocab
        self.v2d = torch.full((self.embed.shape[0],), -1, dtype=torch.long)
        self.v2d[vocab] = torch.arange(len(vocab))
        te = self.anchors["test"]
        tt = self.ids[(te[:, None] + 2 + torch.arange(B)).flatten()]
        self.test_oov = float((self.v2d[tt] < 0).float().mean())
        self.gen_seconds = d.get("gen_seconds")

    def batch(self, idx):
        """idx: anchor positions [b]. Returns ctx feats [b,W,F], ctx mask, anchor ids, target ids [b,B],
        draft-vocab targets, and greedy-valid mask [b,B] (verifier greedy == text, so acceptance is exact)."""
        B, W = self.B, self.W
        pos = idx[:, None] - (W - 1) + torch.arange(W)              # [b,W]
        valid = pos >= self.start[idx][:, None]
        pos = pos.clamp(min=0)
        ctx = self.feats[pos].float() * valid[..., None]
        anchor = self.ids[idx + 1]
        tpos = idx[:, None] + 2 + torch.arange(B)
        tgt = self.ids[tpos]
        ok = self.greedy[tpos - 1] == tgt
        return ctx, ~valid, anchor, tgt, self.v2d[tgt], ok


# ---------------------------------------------------------------- modules
class RMS(nn.Module):
    def __init__(self, w):
        super().__init__(); self.register_buffer("w", w.clone())

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class TiedHead(nn.Module):
    """d -> hidden -> target final norm -> frozen tied LM head rows of the draft vocab."""
    def __init__(self, d, embed, norm, vocab):
        super().__init__()
        self.proj = nn.Linear(d, embed.shape[1], bias=False)
        self.norm = RMS(norm)
        self.register_buffer("E", embed[vocab].clone())

    def forward(self, h):
        return self.norm(self.proj(h)) @ self.E.T


class Backbone(nn.Module):
    """B query positions attend to each other (bidirectional) and to W context-feature tokens."""
    def __init__(self, fdim, hdim, d, L, ff, B, W, heads=4):
        super().__init__()
        self.ctx_norm = nn.LayerNorm(fdim)
        self.ctx_proj = nn.Linear(fdim, d)
        self.mem_pos = nn.Parameter(torch.randn(W, d) * 0.02)
        self.anchor_proj = nn.Linear(hdim, d)
        self.qpos = nn.Parameter(torch.randn(B, d) * 0.02)
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(d, heads, ff, 0.0, batch_first=True, norm_first=True)
                                     for _ in range(L)])
        self.out_norm = nn.LayerNorm(d)

    def memory(self, ctx):
        return self.ctx_proj(self.ctx_norm(ctx)) + self.mem_pos

    def forward(self, mem, mem_pad, anchor_emb, extra=None):
        q = self.qpos + self.anchor_proj(anchor_emb)[:, None]
        if extra is not None:
            q = q + extra
        for l in self.layers:
            q = l(q, mem, memory_key_padding_mask=mem_pad)
        return self.out_norm(q)


class Plain(nn.Module):
    def __init__(self, a, data):
        super().__init__()
        fdim, hdim = data.feats.shape[1], data.embed.shape[1]
        self.bb = Backbone(fdim, hdim, a.d, a.plain_layers, a.plain_ff, a.B, a.W)
        self.head = TiedHead(a.d, data.embed, data.norm, data.vocab)
        self.register_buffer("emb", data.embed.clone(), persistent=False)

    def logits(self, ctx, pad, anchor):
        return self.head(self.bb(self.bb.memory(ctx), pad, self.emb[anchor]))

    def draft(self, ctx, pad, anchor):
        return self.logits(ctx, pad, anchor).argmax(-1)          # draft-vocab ids


class ConceptTokenizer(nn.Module):
    """NCM-style multiscale residual VQ over a block of B tokens.
    Level k has lens[k] codes; each quantizes the (avg-pooled) residual left by earlier levels."""
    def __init__(self, a, data):
        super().__init__()
        c, B, h = a.c, a.B, data.embed.shape[1]
        self.lens, self.B, self.c = a.lens, B, c
        self.register_buffer("emb", data.embed.clone(), persistent=False)
        self.enc_in = nn.Linear(h, c)
        self.enc_pos = nn.Parameter(torch.randn(B, c) * 0.02)
        self.enc = nn.TransformerEncoderLayer(c, 4, 4 * c, 0.0, batch_first=True, norm_first=True)
        self.enc_out = nn.Linear(c, c)
        self.z_norm = nn.LayerNorm(c, elementwise_affine=False)   # keeps latents at unit scale (stable VQ)
        self.books = nn.Parameter(torch.randn(len(a.lens), a.K, c) * 0.1)
        self.dec_pos = nn.Parameter(torch.randn(B, c) * 0.02)
        self.dec = nn.TransformerEncoderLayer(c, 4, 4 * c, 0.0, batch_first=True, norm_first=True)
        self.dec_out = TiedHead(c, data.embed, data.norm, data.vocab)
        self.usage = torch.zeros(len(a.lens), a.K)

    def up(self, q, k):            # [b, lens[k], c] -> [b, B, c]
        return q.repeat_interleave(self.B // self.lens[k], dim=1)

    def down(self, r, k):          # [b, B, c] -> [b, lens[k], c]
        return F.avg_pool1d(r.transpose(1, 2), self.B // self.lens[k]).transpose(1, 2)

    def encode(self, tokens):
        x = self.enc_in(self.emb[tokens]) + self.enc_pos
        return self.z_norm(self.enc_out(self.enc(x)))

    def quantize(self, z):
        r, zhat, codes, vq = z, torch.zeros_like(z), [], 0.0
        for k in range(len(self.lens)):
            rd = self.down(r, k)
            book = self.books[k]
            dist = (rd.pow(2).sum(-1, keepdim=True) - 2 * rd @ book.T + book.pow(2).sum(-1))
            idx = dist.argmin(-1)
            q = book[idx]
            vq = vq + F.mse_loss(q, rd.detach()) + 0.25 * F.mse_loss(rd, q.detach())
            qst = rd + (q - rd).detach()
            zhat = zhat + self.up(qst, k)
            r = r - self.up(q.detach(), k)
            codes.append(idx)
            if self.training:
                self.usage[k] += torch.bincount(idx.flatten(), minlength=book.shape[0]).float().cpu()
        return zhat, codes, vq

    def embed_codes(self, codes, upto=None):
        """Cumulative reconstruction from the first `upto` levels."""
        upto = len(codes) if upto is None else upto
        b = codes[0].shape[0]
        z = torch.zeros(b, self.B, self.c)
        for k in range(upto):
            z = z + self.up(self.books[k][codes[k]], k)
        return z

    def decode(self, zhat):
        return self.dec_out(self.dec(zhat + self.dec_pos))

    @torch.no_grad()
    def reset_dead(self, z):
        """Re-seed unused codes from random encoder residual vectors (standard VQ trick)."""
        flat = z.reshape(-1, z.shape[-1])
        n = 0
        for k in range(len(self.lens)):
            dead = torch.nonzero(self.usage[k] == 0).flatten()
            if len(dead):
                pick = flat[torch.randint(len(flat), (len(dead),))] / math.sqrt(k + 1)
                self.books.data[k, dead] = pick + 0.01 * torch.randn_like(pick)
                n += len(dead)
        self.usage.zero_()
        return n


class NCMHead(nn.Module):
    """Predicts code levels coarse to fine; all codes of a level in parallel."""
    def __init__(self, a, data, tokz):
        super().__init__()
        fdim, hdim = data.feats.shape[1], data.embed.shape[1]
        self.tokz = tokz
        self.nl = len(a.lens)
        self.bb = Backbone(fdim, hdim, a.d, a.ncm_layers, a.ncm_ff, a.B, a.W)
        self.rec_proj = nn.Linear(a.c, a.d)
        self.level_emb = nn.Parameter(torch.randn(self.nl, a.d) * 0.02)
        self.code_proj = nn.Linear(a.d, a.c)
        self.code_bias = nn.Parameter(torch.zeros(self.nl, a.K))
        self.temp = nn.Parameter(torch.zeros(()))
        self.register_buffer("emb", data.embed.clone(), persistent=False)

    def level_logits(self, h, k):
        x = self.code_proj(self.tokz.down(h, k))                  # [b, lens[k], c]
        book = self.tokz.books[k].detach()
        # logits = -squared distance to each code (what the tokenizer's argmin uses), learned temperature
        return -(x.pow(2).sum(-1, keepdim=True) - 2 * x @ book.T + book.pow(2).sum(-1)) * self.temp.exp() + self.code_bias[k]

    def train_logits(self, ctx, pad, anchor, codes, corrupt):
        """Teacher-forced: all levels in one batched call (levels stacked along batch)."""
        b = ctx.shape[0]
        mem = self.bb.memory(ctx)
        cond = [c.clone() for c in codes]
        if corrupt > 0:
            for k in range(self.nl):
                m = torch.rand(cond[k].shape) < corrupt
                cond[k][m] = torch.randint(self.tokz.books.shape[1], (int(m.sum()),))
        extras = []
        z = torch.zeros(b, self.tokz.B, self.tokz.c)
        for k in range(self.nl):
            extras.append(self.rec_proj(z) + self.level_emb[k])
            z = z + self.tokz.up(self.tokz.books[k][cond[k]].detach(), k)
        L = self.nl
        h = self.bb(mem.repeat(L, 1, 1), pad.repeat(L, 1), self.emb[anchor].repeat(L, 1), torch.cat(extras))
        hs = h.split(b)
        return [self.level_logits(hs[k], k) for k in range(L)]

    def draft(self, ctx, pad, anchor, levels=None):
        b = ctx.shape[0]
        mem = self.bb.memory(ctx)
        ae = self.emb[anchor]
        z = torch.zeros(b, self.tokz.B, self.tokz.c)
        for k in range(self.nl if levels is None else levels):
            h = self.bb(mem, pad, ae, self.rec_proj(z) + self.level_emb[k])
            idx = self.level_logits(h, k).argmax(-1)
            z = z + self.tokz.up(self.tokz.books[k][idx], k)
        return self.tokz.decode(z).argmax(-1)


class Hybrid(nn.Module):
    """Option B, the softer use of NCM: a plain DFlash-style token head, guided by the block's coarse concept
    codes (the first `m` tokenizer levels).
      cond: pass 1 predicts the coarse codes (all coarse levels at once), pass 2 drafts tokens through the LM head
            conditioned on the predicted coarse reconstruction. Trained teacher-forced (true codes, corrupted).
      aux:  one pass; coarse-code prediction is only an auxiliary training loss (no inference cost)."""
    def __init__(self, a, data, tokz, mode):
        super().__init__()
        fdim, hdim = data.feats.shape[1], data.embed.shape[1]
        self.tokz, self.mode, self.m = tokz, mode, a.hybrid_levels
        self.bb = Backbone(fdim, hdim, a.d, a.plain_layers, a.plain_ff, a.B, a.W)
        self.head = TiedHead(a.d, data.embed, data.norm, data.vocab)
        self.code_proj = nn.Linear(a.d, a.c)
        self.code_bias = nn.Parameter(torch.zeros(self.m, a.K))
        self.temp = nn.Parameter(torch.zeros(()))
        if mode == "cond":
            self.rec_proj = nn.Linear(a.c, a.d)
            self.pass_emb = nn.Parameter(torch.randn(2, a.d) * 0.02)
        self.register_buffer("emb", data.embed.clone(), persistent=False)

    level_logits = NCMHead.level_logits

    def coarse_z(self, codes):
        z = torch.zeros(codes[0].shape[0], self.tokz.B, self.tokz.c)
        for k in range(self.m):
            z = z + self.tokz.up(self.tokz.books[k][codes[k]].detach(), k)
        return z

    def train_out(self, ctx, pad, anc, codes, corrupt):
        b = ctx.shape[0]
        mem, ae = self.bb.memory(ctx), self.emb[anc]
        if self.mode == "aux":
            h = self.bb(mem, pad, ae)
            return self.head(h), [self.level_logits(h, k) for k in range(self.m)]
        cond = [c.clone() for c in codes[: self.m]]
        for k in range(self.m):
            msk = torch.rand(cond[k].shape) < corrupt
            cond[k][msk] = torch.randint(self.tokz.books.shape[1], (int(msk.sum()),))
        ex = torch.cat([self.pass_emb[0].expand(b, self.tokz.B, -1),
                        self.rec_proj(self.coarse_z(cond)) + self.pass_emb[1]])
        h = self.bb(mem.repeat(2, 1, 1), pad.repeat(2, 1), ae.repeat(2, 1), ex)
        h1, h2 = h.split(b)
        return self.head(h2), [self.level_logits(h1, k) for k in range(self.m)]

    def draft(self, ctx, pad, anc):
        mem, ae = self.bb.memory(ctx), self.emb[anc]
        if self.mode == "aux":
            return self.head(self.bb(mem, pad, ae)).argmax(-1)
        h1 = self.bb(mem, pad, ae, self.pass_emb[0])
        codes = [self.level_logits(h1, k).argmax(-1) for k in range(self.m)]
        h2 = self.bb(mem, pad, ae, self.rec_proj(self.coarse_z(codes)) + self.pass_emb[1])
        return self.head(h2).argmax(-1)


def train_hybrid(m, data, a):
    params = [p for n, p in m.named_parameters() if not n.startswith("tokz.")]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    w = wts(a.B, a.gamma)
    tr = data.anchors["train"]
    t0 = time.time()
    for s in range(a.steps):
        lr_sched(opt, s, a)
        idx = tr[torch.randint(len(tr), (a.bs,))]
        ctx, pad, anc, tgt, dt, ok = data.batch(idx)
        codes = codes_of(m.tokz, data, idx)
        lg, clg = m.train_out(ctx, pad, anc, codes, a.corrupt)
        tl = (F.cross_entropy(lg.flatten(0, 1), dt.flatten(), ignore_index=-1, reduction="none")
              .view(a.bs, a.B) * w).mean()
        cl = sum(F.cross_entropy(x.flatten(0, 1), c.flatten()) for x, c in zip(clg, codes)) / m.m
        loss = tl + a.code_w * cl
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if s % 200 == 0 or s == a.steps - 1:
            print(f"[hybrid {m.mode}] step {s} token {tl.item():.3f} code {cl.item():.3f} {time.time() - t0:.0f}s",
                  flush=True)
    return time.time() - t0


# ---------------------------------------------------------------- train / eval
def wts(B, gamma):
    w = torch.tensor([gamma ** i for i in range(B)])
    return w / w.sum() * B


def train_plain(m, data, a):
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    w = wts(a.B, a.gamma)
    tr = data.anchors["train"]
    t0 = time.time()
    for s in range(a.steps):
        lr_sched(opt, s, a)
        ctx, pad, anc, tgt, dt, ok = data.batch(tr[torch.randint(len(tr), (a.bs,))])
        lg = m.logits(ctx, pad, anc)
        loss = (F.cross_entropy(lg.flatten(0, 1), dt.flatten(), ignore_index=-1, reduction="none")
                .view(a.bs, a.B) * w).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if s % 200 == 0 or s == a.steps - 1:
            print(f"[plain {m.tag}] step {s} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    return time.time() - t0


def lr_sched(opt, s, a):
    warm = 100
    lr = a.lr * min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    for g in opt.param_groups:
        g["lr"] = lr


def train_tokenizer(tz, data, a):
    opt = torch.optim.AdamW(tz.parameters(), lr=a.lr, weight_decay=0.0)
    tr = data.anchors["train"]
    t0 = time.time()
    nl = len(a.lens)
    for s in range(a.tok_steps):
        lr_sched(opt, s, argparse.Namespace(lr=a.lr, steps=a.tok_steps))
        idx = tr[torch.randint(len(tr), (a.bs,))]
        tgt = data.ids[idx[:, None] + 2 + torch.arange(a.B)]
        z = tz.encode(tgt)
        _, codes, vq = tz.quantize(z)
        # nested dropout (NCM): half the batch keeps only the first k levels, so coarse levels carry meaning
        cut = torch.randint(1, nl + 1, (a.bs,))
        cut[torch.rand(a.bs) < 0.5] = nl
        # per-level straight-through reconstruction, so the cutoff can be applied
        parts, rr = [], z
        for k in range(nl):
            rd = tz.down(rr, k)
            q = tz.books[k][codes[k]]
            parts.append(tz.up(rd + (q - rd).detach(), k))
            rr = rr - tz.up(q.detach(), k)
        stack = torch.stack(parts, 1)                                   # [b, nl, B, c]
        keep = (torch.arange(nl)[None] < cut[:, None]).float()[..., None, None]
        zin = (stack * keep).sum(1)
        lg = tz.decode(zin)
        rec = F.cross_entropy(lg.flatten(0, 1), data.v2d[tgt].flatten(), ignore_index=-1)
        loss = rec + vq
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(tz.parameters(), 1.0); opt.step()
        if s % 100 == 99 and s < a.tok_steps * 0.8:
            n = tz.reset_dead(z.detach())
        if s % 200 == 0 or s == a.tok_steps - 1:
            print(f"[tokenizer] step {s} rec {rec.item():.3f} vq {float(vq):.3f} acc {float((lg.argmax(-1) == data.v2d[tgt]).float().mean()):.3f} {time.time() - t0:.0f}s", flush=True)
    return time.time() - t0


@torch.no_grad()
def codes_of(tz, data, idx):
    tgt = data.ids[idx[:, None] + 2 + torch.arange(data.B)]
    _, codes, _ = tz.quantize(tz.encode(tgt))
    return codes


def train_ncm(m, data, a):
    params = [p for n, p in m.named_parameters() if not n.startswith("tokz.")]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    tr = data.anchors["train"]
    m.tokz.eval()
    lw = torch.tensor(a.level_w) if a.level_w else torch.ones(len(a.lens))
    t0 = time.time()
    for s in range(a.steps):
        lr_sched(opt, s, a)
        idx = tr[torch.randint(len(tr), (a.bs,))]
        ctx, pad, anc, tgt, dt, ok = data.batch(idx)
        codes = codes_of(m.tokz, data, idx)
        lgs = m.train_logits(ctx, pad, anc, codes, a.corrupt)
        losses = [F.cross_entropy(lg.flatten(0, 1), c.flatten()) for lg, c in zip(lgs, codes)]
        loss = sum(l * w for l, w in zip(losses, lw)) / lw.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if s % 200 == 0 or s == a.steps - 1:
            print(f"[ncm] step {s} loss {loss.item():.3f} per-level " +
                  " ".join(f"{l.item():.2f}" for l in losses) + f" {time.time() - t0:.0f}s", flush=True)
    return time.time() - t0


@torch.no_grad()
def evaluate(draft_fn, data, a, n=None):
    """Greedy acceptance: accepted = leading draft tokens equal to the text, counted only while the
    verifier's teacher-forced greedy token equals the text (it almost always does)."""
    te = data.anchors["test"]
    if n:
        te = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(1))[:n]]
    acc_len = {k: [] for k in range(1, a.B + 1)}
    pos_hit = torch.zeros(a.B); pos_n = torch.zeros(a.B)
    for i in range(0, len(te), 512):
        idx = te[i : i + 512]
        ctx, pad, anc, tgt, dt, ok = data.batch(idx)
        d = draft_fn(ctx, pad, anc, tgt)                       # draft-vocab ids [b,B]
        hit = (d == dt) & (dt >= 0) & ok
        pos_hit += hit.float().sum(0); pos_n += len(idx)
        run = hit.long().cumprod(1)
        for k in range(1, a.B + 1):
            acc_len[k].append(run[:, :k].sum(1).float())
    res = {f"tau@{k}": round(1 + float(torch.cat(v).mean()), 4) for k, v in acc_len.items()}
    res["mean_accepted@B"] = round(float(torch.cat(acc_len[a.B]).mean()), 4)
    res["pos_acc"] = [round(float(x), 4) for x in pos_hit / pos_n]
    res["first_draft_acc"] = res["pos_acc"][0]
    res["n_anchors"] = len(te)
    return res


def count(mods):
    seen, n = set(), 0
    for m in mods:
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p)); n += p.numel()
    return n


@torch.no_grad()
def latency(fn, data, reps=30):
    torch.set_num_threads(1)
    idx = data.anchors["test"][:1]
    ctx, pad, anc, tgt, dt, ok = data.batch(idx)
    for _ in range(3):
        fn(ctx, pad, anc, tgt)
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(ctx, pad, anc, tgt); ts.append(time.perf_counter() - t)
    torch.set_num_threads(a_threads)
    ts.sort()
    return round(ts[len(ts) // 2] * 1e3, 3)


def main():
    global a_threads
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--c", type=int, default=128)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--lens", default="1,2,4,8,8")
    ap.add_argument("--ncm-layers", type=int, default=2)
    ap.add_argument("--ncm-ff", type=int, default=1024)
    ap.add_argument("--plain-layers", type=int, default=2)
    ap.add_argument("--plain-ff", type=int, default=1024)
    ap.add_argument("--match", action="store_true", help="also train a plain head with ff widened to NCM's parameter count")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--tok-steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--corrupt", type=float, default=0.1)
    ap.add_argument("--level-w", default="")
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--dv", type=int, default=32768)
    ap.add_argument("--eval-n", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="plain,ncm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hybrid-levels", type=int, default=2, help="coarse tokenizer levels the hybrid head uses")
    ap.add_argument("--code-w", type=float, default=0.3)
    ap.add_argument("--save-tok", default="")
    ap.add_argument("--load-tok", default="")
    a = ap.parse_args()
    a.lens = [int(x) for x in a.lens.split(",")]
    a.level_w = [float(x) for x in a.level_w.split(",")] if a.level_w else None
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads); a_threads = a.threads
    data = Data(a.data, a.B, a.W, 0.15, a.seed, a.min_count, a.dv)
    print(f"[data] train anchors {len(data.anchors['train'])}, test anchors {len(data.anchors['test'])}, "
          f"draft vocab {len(data.vocab)}, test OOV {data.test_oov:.4f}", flush=True)
    out = dict(args=vars(a), data=dict(train=len(data.anchors["train"]), test=len(data.anchors["test"]),
                                        vocab=len(data.vocab), test_oov=data.test_oov, gen_seconds=data.gen_seconds),
               heads={})
    only = a.only.split(",")
    variants = []

    if any(x in only for x in ("ncm", "hybrid_cond", "hybrid_aux")):
        tz = ConceptTokenizer(a, data)
        if a.load_tok:
            tz.load_state_dict(torch.load(a.load_tok)); tt = 0.0
        else:
            tt = train_tokenizer(tz, data, a)
            if a.save_tok:
                torch.save(tz.state_dict(), a.save_tok)
        tz.eval()
        # oracle: tokenizer round trip of the true block
        def oracle(ctx, pad, anc, tgt):
            _, codes, _ = tz.quantize(tz.encode(tgt))
            return tz.decode(tz.embed_codes(codes)).argmax(-1)
        r = evaluate(oracle, data, a, a.eval_n)
        r["note"] = "tokenizer round trip of the true block (upper bound for ncm)"
        out["heads"]["oracle_roundtrip"] = r
        print("[oracle]", json.dumps(r), flush=True)
        for upto in range(1, len(a.lens)):
            def partial(ctx, pad, anc, tgt, u=upto):
                _, codes, _ = tz.quantize(tz.encode(tgt))
                return tz.decode(tz.embed_codes(codes, u)).argmax(-1)
            out["heads"][f"oracle_levels{upto}"] = {k: v for k, v in evaluate(partial, data, a, a.eval_n).items()
                                                    if k in ("tau@8", "first_draft_acc", "pos_acc")}
    for mode in ("cond", "aux"):
        if f"hybrid_{mode}" not in only:
            continue
        m = Hybrid(a, data, tz, mode)
        th = train_hybrid(m, data, a)
        m.eval()
        r = evaluate(lambda c, p, an, t: m.draft(c, p, an), data, a, a.eval_n)
        mods = [m.bb, m.head.proj, m.code_proj] + ([m.rec_proj] if mode == "cond" else [])
        pc = count(mods) + (m.pass_emb.numel() + m.code_bias.numel() + m.temp.numel()
                            + tz.books[: m.m].numel() if mode == "cond" else 0)
        if mode == "aux":
            pc = count([m.bb, m.head.proj])     # code head is training-only
        r.update(params_draft_time=pc, fp16_mb=round(pc * 2 / 2**20, 2), train_seconds=round(th, 1),
                 tokenizer_train_seconds=round(tt, 1), passes_per_draft=2 if mode == "cond" else 1,
                 latency_ms_cpu1=latency(lambda c, p, an, t: m.draft(c, p, an), data))
        out["heads"][f"hybrid_{mode}"] = r
        print(f"[hybrid_{mode}]", json.dumps(r), flush=True)

    if "ncm" in only:
        m = NCMHead(a, data, tz)
        tn = train_ncm(m, data, a)
        m.eval()
        r = evaluate(lambda c, p, an, t: m.draft(c, p, an), data, a, a.eval_n)
        infer_params = count([m.bb, m.rec_proj, m.code_proj]) + m.level_emb.numel() + m.code_bias.numel() \
            + tz.books.numel() + count([tz.dec]) + tz.dec_pos.numel() + tz.dec_out.proj.weight.numel()
        r.update(params_draft_time=infer_params, fp16_mb=round(infer_params * 2 / 2**20, 2),
                 params_tokenizer_encoder=count([tz.enc, tz.enc_in, tz.enc_out]) + tz.enc_pos.numel(),
                 train_seconds=round(tn, 1), tokenizer_train_seconds=round(tt, 1),
                 passes_per_draft=len(a.lens),
                 latency_ms_cpu1=latency(lambda c, p, an, t: m.draft(c, p, an), data))
        out["heads"]["ncm"] = r
        print("[ncm]", json.dumps(r), flush=True)
        ncm_params = infer_params

    if "plain" in only:
        cfgs = [("plain_same_backbone", a.plain_layers, a.plain_ff)]
        if a.match and "ncm" in only:
            # widen ff until total params match the NCM head's draft-time params
            base = Plain(a, data); base.tag = "probe"
            per_ff = sum(l.linear1.weight.numel() + l.linear1.bias.numel() + l.linear2.weight.numel()
                         for l in base.bb.layers) / a.plain_ff
            pc = count([base.bb, base.head.proj])
            ff = int(a.plain_ff + (ncm_params - pc) / per_ff)
            cfgs.append(("plain_matched", a.plain_layers, ff))
        for tag, L, ff in cfgs:
            aa = argparse.Namespace(**{**vars(a), "plain_layers": L, "plain_ff": ff})
            m = Plain(aa, data); m.tag = tag
            tp = train_plain(m, data, a)
            m.eval()
            r = evaluate(lambda c, p, an, t: m.draft(c, p, an), data, a, a.eval_n)
            pc = count([m.bb, m.head.proj])
            r.update(params_draft_time=pc, fp16_mb=round(pc * 2 / 2**20, 2), ff=ff, train_seconds=round(tp, 1),
                     passes_per_draft=1, latency_ms_cpu1=latency(lambda c, p, an, t: m.draft(c, p, an), data))
            out["heads"][tag] = r
            print(f"[{tag}]", json.dumps(r), flush=True)

    json.dump(out, open(a.out, "w"), indent=1)
    print("[done]", a.out)


if __name__ == "__main__":
    main()
