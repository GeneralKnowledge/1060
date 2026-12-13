"""Pass-level timing model of the 9B agent engine on the GTX 1060, for the EAS simulation.

NOT a measurement. Pass costs are the laptop table the scheduler thread uses (serve_selftest/fake_sched.py):
decode mat-vec 1..4 columns 17.5 / 20.8 / 26.6 / 35.8 ms, GEMM 8 columns 45.1 ms, 16 columns 72.4 ms; batched
prefill ~3.4 ms per prompt token alone, ~3.0 ms per prompt column fused into a decode pass (16 columns per pass).

Engine facts modelled:
- S agent slots. A slot holds one conversation's recurrent state (DeltaNet + conv, ~50 MB) and K/V. A job whose
  context key matches a slot's resident key prefills only its new tokens; otherwise it rebuilds the whole context.
- Pausing is free: a paused job keeps its slot, state and K/V and simply does not join passes.
- Evicting a slot loses its state; a later job on that key pays the rebuild.

Two scheduler modes:
- "fifo": jobs take free slots in arrival order; every running job joins every pass; the oldest prefill goes first.
  This is today's request manager (serve.py / agent bench FIFO).
- "eas": jobs carry a priority (lower = more urgent) and the scheduler (a) admits by effective priority,
  (b) pauses background decoders while an interactive job is prefilling, (c) gives prefill columns to the most urgent
  prefilling job, (d) evicts the least valuable background slot when an interactive job finds no free slot,
  (e) drops jobs whose cancel() turns true before or while they run. This is what step 3 of the scheduler thread
  ("priority": "background", pausing, HRRN) would provide; here it is simulated.
"""
import itertools
import math

DEC = {1: 17.5, 2: 20.8, 3: 26.6, 4: 35.8, 5: 38.0, 6: 40.2, 7: 42.6, 8: 45.1}
PF_ALONE_MS = 3.4      # per prompt token, prefill-only pass
PF_FUSED_MS = 3.0      # per prompt column added to a decode pass
PASS_COLS = 16
PF_CHUNK_ALONE = 64    # prompt tokens per prefill-only pass
COLD_S = 600.0         # "age" policy: a conversation state idle this long may be evicted by background work
BG_EVICT_MS = 500.0    # "cost" policy: background may evict a state whose expected rebuild cost is below this
# host-RAM state tier (proposed; scheduler thread's estimate for the laptop's PCIe, ~6-10 GB/s via pinned buffers):
SPILL_MS_FIXED = 7.0       # ~50 MB conv + DeltaNet state of one 9B slot
SPILL_MS_PER_TOK = 0.0045  # + its K/V, 32 KiB per token
STATE_MB = 50.0
KV_MB_PER_TOK = 32.0 / 1024
HOST_TIER_MB = 2560.0      # host RAM the laptop (8 GB total) can give parked states
INTERACTIVE = 2        # priority values < INTERACTIVE are "interactive"; >= are background


def dec_ms(w):
    if w <= 0:
        return 0.0
    return DEC[w] if w in DEC else 45.1 + (w - 8) * (72.4 - 45.1) / 8


_ids = itertools.count()


class Job:
    """One scheduler request. Fields mirror the request EAS hands the engine (see activity.py to_request())."""

    def __init__(self, t, key, ctx, new, out, prio=1, deadline=None, cancel=None, done=None, kind="", pausable=True,
                 keep=True):
        self.id = next(_ids)
        self.t_arr = t
        self.key = key            # conversation / activity key -> slot affinity (resident state)
        self.ctx = ctx            # tokens of context already in the conversation before this job
        self.new = new            # new prompt tokens this job adds
        self.out = out            # tokens to generate
        self.prio = prio          # 0 urgent .. 4 opportunistic
        self.deadline = deadline  # absolute seconds, for urgency; None = no deadline
        self.cancel = cancel      # callable(now) -> True to drop
        self.done = done          # callable(job, now)
        self.kind = kind
        self.pausable = pausable
        self.keep = keep          # False: one-shot state (research, consolidation), first to be evicted afterwards
        self.slot = None
        self.pf_left = None       # set on admission (new, or ctx+new on rebuild)
        self.gen = 0
        self.t_first = None
        self.t_done = None
        self.rebuilt = False
        self.gpu_ms = 0.0         # share of pass time attributed to this job

    @property
    def interactive(self):
        return self.prio < INTERACTIVE

    def eff_prio(self, now):
        # Lower is more urgent. Deadline pressure can lift a background job; waiting slowly ages everything (HRRN-ish).
        p = float(self.prio)
        if self.deadline is not None:
            slack = self.deadline - now
            if slack < 0:
                p -= 1.0
            elif slack < 30:
                p -= 0.5
        p -= min(1.0, (now - self.t_arr) / 600.0)
        return p


class GPU:
    def __init__(self, mode="eas", slots=8, pause_bg="decode", evict="cost", spill=False, host_mb=HOST_TIER_MB,
                 bg_max_wait=None, bg_wait_weight=0.0):
        self.mode = mode
        # serve.py --agent-bg-wait-weight W (qzjcry b35c706): background may displace a warm state once its expected
        # rebuild cost <= BG_EVICT_MS + W x ms waited (prices the wait it imposes). 0 = off
        self.bg_wait_weight = bg_wait_weight
        # starvation bound (serve.py --agent-bg-max-wait-s, 60 s): background that waited this long may displace a
        # warm state anyway. None = off (the round-1/2 benchmark ran without it)
        self.bg_max_wait = bg_max_wait
        # evict: which resident state a request may displace. "lru": any idle state (least recently used, one-shot
        # first); "age": background may not displace a conversation used in the last COLD_S; "cost": expected
        # rebuild cost = rebuild ms x P(the conversation is still alive), P from its own reuse rhythm.
        self.evict = evict
        # spill (proposed host-RAM state tier): True/"bg" = an evicted running background request keeps its progress
        # in host RAM; "all" = also every evicted conversation state worth keeping (LRU, within host_mb), restored
        # instead of rebuilt when the conversation returns
        self.spill = spill
        self.host = {}                   # key -> tokens of a spilled conversation state (insertion order = LRU)
        self.host_mb = host_mb
        self.key_gap = {}                # key -> EWMA of seconds between uses
        self.key_last = {}
        # when background decoders are left out of passes: "prefill" = while an interactive job prefills,
        # "decode" = while any interactive job is running (prefill or decode)
        self.pause_bg = pause_bg
        self.S = slots
        self.slot_key = [None] * slots
        self.slot_len = [0] * slots
        self.slot_job = [None] * slots
        self.slot_used = [0.0] * slots
        self.slot_cost = [0] * slots     # tokens it would take to rebuild the resident state (0 = not worth keeping)
        self.wait = []
        self.busy_ms = 0.0
        self.passes = 0
        self.stats = dict(rebuild_tok=0, prefill_tok=0, decode_tok=0, evictions=0, cancelled=0, cancel_wasted_ms=0.0,
                          paused_passes=0, jobs=0, bg_evicted=0, bg_lost_tok=0, spill_ms=0.0,
                          warm_evicted=0, restored=0, restored_tok=0)
        self.ms_by_kind = {}

    # ---- submission / admission -------------------------------------------------------------------------------
    def submit(self, job):
        self.stats["jobs"] += 1
        self.wait.append(job)

    def running(self):
        return [j for j in self.slot_job if j is not None]

    def next_wake(self, now):
        """The next time an idle GPU must look again without a new arrival: a waiting background request reaching the
        starvation bound. None if nothing waits on time."""
        if self.bg_wait_weight > 0 and any(not j.interactive for j in self.wait) and None in self.slot_job:
            return now + 0.25           # the displacement threshold grows with waiting: look again soon
        if self.bg_max_wait is None:
            return None
        ts = [j.t_arr + self.bg_max_wait for j in self.wait if not j.interactive and j.t_arr + self.bg_max_wait > now]
        return min(ts) if ts else None

    def has_work(self):
        return bool(self.wait) or any(j is not None for j in self.slot_job)

    def _cancel_check(self, now):
        for j in list(self.wait):
            if j.cancel and j.cancel(now):
                self.wait.remove(j)
                self.stats["cancelled"] += 1
        for s, j in enumerate(self.slot_job):
            if j is not None and j.cancel and j.cancel(now):
                self.slot_job[s] = None
                self.stats["cancelled"] += 1
                self.stats["cancel_wasted_ms"] += j.gpu_ms

    # ---- state value --------------------------------------------------------------------------------------------
    def alive_p(self, s, now):
        """Probability the conversation in slot s is still going (will be used again soon)."""
        k = self.slot_key[s]
        if k is None or self.slot_cost[s] == 0:
            return 0.0
        if self.slot_job[s] is not None:
            return 1.0
        g = self.key_gap.get(k, 120.0)
        return math.exp(-(now - self.slot_used[s]) / max(120.0, 3.0 * g))

    def expected_cost_ms(self, s, now):
        return self.slot_cost[s] * PF_ALONE_MS * self.alive_p(s, now)

    def state_class(self, s, now):
        if self.slot_job[s] is not None:
            return "active"
        if self.slot_key[s] is None or self.slot_cost[s] == 0:
            return "empty"
        return "warm" if self.alive_p(s, now) >= 0.2 else "cold"

    def state_census(self, now):
        c = dict(active=0, warm=0, cold=0, empty=0)
        for s in range(self.S):
            c[self.state_class(s, now)] += 1
        return c

    def _pick_slot(self, job, now):
        free = [s for s in range(self.S) if self.slot_job[s] is None]
        if not free:
            return None
        for s in free:
            if self.slot_key[s] == job.key:
                return s
        if self.evict == "lru":
            return min(free, key=lambda s: (self.slot_cost[s] > 0, self.slot_used[s]))
        aged = self.bg_max_wait is not None and now - job.t_arr >= self.bg_max_wait
        if self.mode == "eas" and not job.interactive and not aged:
            # state-aware admission: background work may not evict a state worth keeping, whichever slot it lands on
            # (also when its own conversation is resident in a busy slot and it would start from that snapshot)
            if self.evict == "age":
                free = [s for s in free if self.slot_cost[s] == 0 or self.slot_key[s] is None
                        or now - self.slot_used[s] > COLD_S]
            else:
                lim = BG_EVICT_MS + self.bg_wait_weight * 1000.0 * max(0.0, now - job.t_arr)
                free = [s for s in free if self.expected_cost_ms(s, now) <= lim]
            if not free:
                return None
        if self.evict == "age":
            return min(free, key=lambda s: (self.slot_cost[s], self.slot_used[s]))
        return min(free, key=lambda s: (self.expected_cost_ms(s, now), self.slot_used[s]))

    def _admit(self, job, s, now):
        k = job.key
        if k in self.key_last and now > self.key_last[k]:
            g = now - self.key_last[k]
            self.key_gap[k] = 0.7 * self.key_gap.get(k, g) + 0.3 * g
        self.key_last[k] = now
        if self.slot_key[s] is not None and self.slot_key[s] != k and self.state_class(s, now) == "warm":
            self.stats["warm_evicted"] += 1
        if getattr(job, "spilled", None) is not None:
            # restore a spilled background request: no recompute, progress kept
            ms = SPILL_MS_FIXED + SPILL_MS_PER_TOK * job.spilled
            self.busy_ms += ms
            self.stats["spill_ms"] += ms
            job.spilled = None
            job.pf_left = 0
            self._spill_out(s, now)
            if self.slot_key[s] is not None:
                self.stats["evictions"] += 1
            self.slot_key[s] = k
            self.slot_len[s] = job.ctx + job.new + job.gen
            job.slot = s
            self.slot_job[s] = job
            self.slot_cost[s] = 0
            return
        if self.slot_key[s] == job.key:
            job.pf_left = job.new
        elif job.key in self.slot_key:
            # same conversation resident in a busy slot: start from its state snapshot (copy, ~50 MB, ~2 ms),
            # as the engine's prefix snapshots / FOLLOW allow. Generous to behaviours with parallel replies.
            self._spill_out(s, now)
            if self.slot_key[s] is not None:
                self.stats["evictions"] += 1
            job.pf_left = job.new
            self.slot_key[s] = job.key
            self.slot_len[s] = 0
            self.busy_ms += 2.0
        elif self.spill == "all" and k in self.host:
            # restore the conversation's state from host RAM instead of rebuilding it
            tok = self.host.pop(k)
            self._spill_out(s, now)
            ms = SPILL_MS_FIXED + SPILL_MS_PER_TOK * tok
            self.busy_ms += ms
            self.stats["spill_ms"] += ms
            self.stats["restored"] += 1
            self.stats["restored_tok"] += tok
            job.pf_left = job.new
            self.slot_key[s] = k
            self.slot_len[s] = tok
        else:
            self._spill_out(s, now)
            if self.slot_key[s] is not None:
                self.stats["evictions"] += 1
            job.pf_left = job.ctx + job.new
            job.rebuilt = job.ctx > 0
            self.stats["rebuild_tok"] += job.ctx
            self.slot_key[s] = job.key
            self.slot_len[s] = 0
        job.slot = s
        self.slot_job[s] = job
        self.slot_cost[s] = (job.ctx + job.new) if job.keep else 0

    def _admission(self, now):
        if self.mode == "fifo":
            order = sorted(self.wait, key=lambda j: j.t_arr)
        else:
            order = sorted(self.wait, key=lambda j: (j.eff_prio(now), j.t_arr))
        for j in order:
            s = self._pick_slot(j, now)
            if s is None and self.mode == "eas" and j.interactive:
                # interactive job, no free slot: evict the least valuable background job (its state is lost)
                bg = [x for x in self.running() if not x.interactive and x.pausable]
                if bg:
                    v = max(bg, key=lambda x: (x.prio, -x.t_arr))
                    self.slot_job[v.slot] = None
                    self.slot_key[v.slot] = None
                    self.stats["evictions"] += 1
                    self.stats["bg_evicted"] += 1
                    v.slot = None
                    v.evicted = getattr(v, "evicted", 0) + 1
                    if self.spill in (True, "bg", "all") and v.pf_left == 0:
                        ms = SPILL_MS_FIXED + SPILL_MS_PER_TOK * (v.ctx + v.new + v.gen)
                        self.busy_ms += ms
                        self.stats["spill_ms"] += ms
                        v.spilled = v.ctx + v.new + v.gen
                    else:
                        self.stats["bg_lost_tok"] += v.gen + (v.ctx + v.new - (v.pf_left or 0))
                        v.pf_left = None
                        v.gen = 0      # recompute from scratch (progress lost with the state)
                    self.wait.append(v)
                    s = self._pick_slot(j, now)
            if s is None:
                if self.mode == "fifo":
                    break              # strict FIFO: no overtaking
                continue
            self.wait.remove(j)
            self._admit(j, s, now)

    # ---- one pass ------------------------------------------------------------------------------------------------
    def step(self, now, until=None):
        """Run one pass starting at `now` (or several identical decode-only passes, never past `until`, the next
        outside event); return the elapsed seconds (0 if nothing to do)."""
        self._cancel_check(now)
        self._admission(now)
        run = self.running()
        if not run:
            return 0.0
        prefilling = [j for j in run if j.pf_left > 0]
        decoding = [j for j in run if j.pf_left == 0]
        if self.mode == "eas":
            inter_pf = any(j.interactive for j in prefilling)
            if self.pause_bg == "decode":
                inter_pf = inter_pf or any(j.interactive for j in decoding)
            if inter_pf:
                paused = [j for j in decoding if not j.interactive and j.pausable]
                if paused:
                    self.stats["paused_passes"] += 1
                    for j in paused:
                        if getattr(j, "_was_paused", False) is False:
                            j.pauses = getattr(j, "pauses", 0) + 1
                        j._was_paused = True
                decoding = [j for j in decoding if j.interactive or not j.pausable]
            for j in decoding:
                j._was_paused = False
            pf = min(prefilling, key=lambda j: (j.eff_prio(now), j.t_arr)) if prefilling else None
        else:
            pf = min(prefilling, key=lambda j: j.t_arr) if prefilling else None
        w = len(decoding)
        ms = dec_ms(w)
        p = 0
        if pf is not None:
            if w == 0:
                p = min(pf.pf_left, PF_CHUNK_ALONE)
                ms += PF_ALONE_MS * p
            elif w < PASS_COLS:
                p = min(pf.pf_left, PASS_COLS - w)
                ms += PF_FUSED_MS * p
        dt = ms / 1000.0
        k = 1
        if pf is None and not self.wait and until is not None and decoding and now + dt < until:
            k = max(1, min(min(j.out - j.gen for j in decoding), int((until - now) / dt)))
        if k > 1:
            return self._repeat(now, decoding, ms, k)
        # attribute pass time
        parts = [(j, 1) for j in decoding] + ([(pf, p)] if pf is not None and p else [])
        tot = sum(n for _, n in parts) or 1
        for j, n in parts:
            j.gpu_ms += ms * n / tot
            self.ms_by_kind[j.kind] = self.ms_by_kind.get(j.kind, 0.0) + ms * n / tot
        end = now + dt
        if pf is not None and p:
            pf.pf_left -= p
            self.slot_len[pf.slot] += p
            self.stats["prefill_tok"] += p
        for j in decoding:
            j.gen += 1
            self.slot_len[j.slot] += 1
            self.stats["decode_tok"] += 1
            if j.t_first is None:
                j.t_first = end
            if j.gen >= j.out:
                j.t_done = end
                self._release(j, end)
                if j.done:
                    j.done(j, end)
        self.busy_ms += ms
        self.passes += 1
        return dt

    def _repeat(self, now, decoding, ms, k):
        for j in decoding:
            j.gpu_ms += ms * k / len(decoding)
            self.ms_by_kind[j.kind] = self.ms_by_kind.get(j.kind, 0.0) + ms * k / len(decoding)
        end = now + k * ms / 1000.0
        for j in decoding:
            j.gen += k
            self.slot_len[j.slot] += k
            self.stats["decode_tok"] += k
            if j.t_first is None:
                j.t_first = now + ms / 1000.0
            if j.gen >= j.out:
                j.t_done = end
                self._release(j, end)
                if j.done:
                    j.done(j, end)
        self.busy_ms += ms * k
        self.passes += k
        return k * ms / 1000.0

    def _release(self, j, end):
        s = j.slot
        self.slot_job[s] = None
        self.slot_used[s] = end
        # older idle copies of the same conversation are now stale: nothing worth keeping in them
        for o in range(self.S):
            if o != s and self.slot_key[o] == j.key and self.slot_job[o] is None:
                self.slot_cost[o] = 0
                self.slot_key[o] = None

    def _spill_out(self, s, now):
        """Before a slot is reused: with spill="all", save a state worth keeping to host RAM (LRU)."""
        k = self.slot_key[s]
        if self.spill != "all" or k is None or self.slot_cost[s] == 0:
            return
        if k in self.slot_key[:s] + self.slot_key[s + 1:]:
            return                                   # another copy stays resident
        ms = SPILL_MS_FIXED + SPILL_MS_PER_TOK * self.slot_cost[s]
        self.busy_ms += ms
        self.stats["spill_ms"] += ms
        self.host.pop(k, None)
        self.host[k] = self.slot_cost[s]
        mb = lambda tok: STATE_MB + KV_MB_PER_TOK * tok
        while self.host and sum(mb(t) for t in self.host.values()) > self.host_mb:
            self.host.pop(next(iter(self.host)))
            self.stats["host_dropped"] = self.stats.get("host_dropped", 0) + 1
