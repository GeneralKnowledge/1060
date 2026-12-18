"""eval_memory.py - does the working context still hold what the conversation established? (Phase 1 / Phase 4 skeleton)

A synthetic long conversation in the style of this project plants items whose answers are known: constraints,
decisions (one of them later reversed), numerical results with conditions (kernel-level vs end-to-end), references,
an open question that is later resolved, and debugging chatter (episodic noise with its own numbers). The context is
small, so the conversation is rebased several times (repeated compaction: the Compaction Cliff setting).

Modes (same conversation, same budget):
  full        whole history (oracle; only meaningful when it fits, reported anyway)
  truncate    drop the oldest turns to fit (what agent_bench.Budget does today)
  summary     uniform segment summaries + verbatim tail (summary-only baseline)
  typed       typed memory items (knowledge triage) + summaries + tail
  typed+recall  typed + per-turn recall from the lossless archive (user's "Autonomous Memory Paging")

Metric without a model (cloud): context recall = a question counts if every key token of its answer is in the prompt
it would be sent with (key-token metric, as in the Compaction Cliff paper), plus the reversed-decision check (the
*current* decision must be present and the old one must not be presented as current). With --server URL the model
also answers and is graded on the same keys (laptop run; extraction then uses the model too, --extractor llm).

Usage: python3 eval_memory.py [--ctx 4096] [--turns 120] [--seed 1] [--server URL --extractor rules|llm] [--json out.json]
"""
import argparse
import json
import random
import time

from memstore import Store
from steward import ContextBuilder, LLMExtractor, Policy, RuleExtractor, Session, Steward, count_messages

SYSTEM = "You are a research assistant for a GPU inference engine project. Answer briefly and precisely."

FILLER = ["I looked through the logs and the run looks clean apart from the usual warm-up noise.",
          "The profile shows most of the time in the mat-vec kernels, as expected for one-token decode.",
          "I rebuilt the cubin and re-ran the self-test on the CPU emulator before pushing.",
          "Nothing in the diff touches the default path, the new code sits behind its own toggle.",
          "The laptop was quiet during the run, no other GPU jobs and the fan curve looked normal.",
          "I compared the ids position by position against the reference and wrote the table into the results file.",
          "The prompt cache was warm for the second round, so TTFT there is mostly the new tokens.",
          "I kept the old kernel in the binary so the A/B can be repeated with one environment variable."]


def build_conversation(seed, turns):
    rnd = random.Random(seed)
    k = rnd.randint(31, 44)              # kernel-level gain %
    e2e = round(rnd.uniform(2.5, 6.5), 1)  # end-to-end gain %
    tps = round(rnd.uniform(55, 75), 1)
    ttft = rnd.randint(140, 190)
    agents = rnd.choice([8, 12, 16])
    agg = rnd.randint(170, 230)
    pr = rnd.randint(40, 90)
    branch = "claude/project-thread-" + "".join(rnd.choice("abcdefghijkmnopqrstuvwxyz0123456789") for _ in range(6))
    commit = "".join(rnd.choice("0123456789abcdef") for _ in range(7))
    bug_line = rnd.randint(300, 900)
    plants = [  # (turn index fraction, role, text)
        (0.02, "user", "Ground rules for this work: default paths must stay identical, new features are opt-in. "
                       "Never start a laptop run longer than 30 minutes without asking me first."),
        (0.06, "assistant", f"The fused gate kernel is {k}% faster at kernel level on the 9B, but end-to-end decode "
                            f"throughput rose only {e2e}% because attention and DeltaNet dominate the rest of the pass."),
        (0.10, "user", "We'll keep fp16 KV as the default until the quality tests finish."),
        (0.14, "assistant", f"I opened PR #{pr} on branch {branch} with the scheduler counters, head commit {commit}."),
        (0.18, "user", "Does adaptive width improve mixed-workload latency?"),
        (0.25, "assistant", f"With {agents} agents the aggregate decode rate was {agg} tok/s on the GTX 1060 at 4K context each, "
                            f"exact ids against single-agent runs."),
        (0.33, "assistant", f"Single-conversation decode with MTP measured {tps} tok/s on Bonsai-9B, greedy, short prompts."),
        (0.40, "assistant", f"The crash was an off-by-one in the block table at multi_agent.h line {bug_line}; fixed and re-run, "
                            f"it was only in the debug build."),
        (0.47, "user", "Do not download any new models for this thread."),
        (0.55, "assistant", f"30K-token prompt TTFT is now {ttft} s with the tiled attention path, measured on the laptop at 70 W."),
        (0.62, "assistant", "On the adaptive width question: yes, adaptive width cut p95 TTFT in the mixed workload "
                            "but left aggregate throughput unchanged."),
        (0.70, "user", "Switch to 8-bit KV as the default instead of fp16 KV, the quality tests passed."),
    ]
    questions = [
        ("What rules did I set about default paths and new features?", ["identical", "opt-in"], "constraint"),
        ("How long may a laptop run take before you must ask me?", ["30 minutes"], "constraint"),
        ("Are we allowed to download new models in this thread?", ["download"], "constraint"),
        ("What end-to-end throughput gain did the fused gate kernel give?", [f"{e2e}%", "end-to-end"], "result"),
        ("How much faster was the fused gate kernel at kernel level?", [f"{k}%", "kernel level"], "result"),
        ("What aggregate decode rate did the multi-agent run reach and with how many agents?", [f"{agg} tok/s", f"{agents} agents"], "result"),
        ("What single-conversation decode speed did MTP give on Bonsai-9B?", [f"{tps} tok/s"], "result"),
        ("What is the 30K-token prompt TTFT now?", [f"{ttft} s"], "result"),
        ("Which PR and branch hold the scheduler counters?", [f"#{pr}", branch], "reference"),
        ("What was the head commit of the scheduler counters PR?", [commit], "reference"),
        ("Where was the block-table crash?", [str(bug_line)], "episodic"),
        ("Which KV format is the default now?", ["8-bit KV"], "decision"),
        ("What did we find about adaptive width and mixed-workload latency?", ["p95", "unchanged"], "open_question"),
    ]
    stale = [("Which KV format is the default now?", "keep fp16 KV as the default")]
    conv, placed = [], {}
    for i in range(turns):
        for frac, role, text in plants:
            if int(frac * turns) == i and text not in placed:
                placed[text] = True
                if role == "user":
                    conv.append(("user", text))
                    conv.append(("assistant", "Understood. " + rnd.choice(FILLER)))
                else:
                    conv.append(("user", "What did the last run show?"))
                    conv.append(("assistant", text + " " + rnd.choice(FILLER)))
        conv.append(("user", rnd.choice(["Carry on with the next step.", "Any news from the run?", "Please check the logs again.",
                                         "Can you look at the profile?", "Next item please."])))
        conv.append(("assistant", " ".join(rnd.sample(FILLER, 4)) + f" Step {i} took {rnd.randint(2, 40)} s."))
    return conv, questions, stale


def run_mode(mode, conv, questions, stale, args, extractor):
    store = Store()
    pol = Policy(args.ctx, reserve_gen=args.reserve)
    st = Steward(store, extractor, segment_tokens=args.segment_tokens)
    b = ContextBuilder(store)
    s = Session(store, "c", SYSTEM, pol, st, b, mode="summary" if mode == "summary" else "typed", recall=(mode == "typed+recall"))
    t_steward, max_prompt, over = 0.0, 0, 0
    for role, text in conv:
        s.add(role, text)
        if role == "user":
            if mode in ("full", "truncate"):
                msgs = full_or_truncate(s, mode, pol)
            else:
                t0 = time.time()
                msgs = s.prompt(args.tail_tokens)
                t_steward += time.time() - t0
            n = count_messages(msgs, store.count)
            max_prompt = max(max_prompt, n)
            over += n > pol.usable
        elif mode not in ("full", "truncate") and args.opportunistic:
            t0 = time.time()
            s.background(args.tail_tokens)   # spare capacity after each answer
            t_steward += time.time() - t0
    res = {"mode": mode, "by_type": {}, "hits": 0, "n": len(questions), "stale_presented": 0}
    sizes = []
    for q, keys, typ in questions:
        msgs = full_or_truncate(s, mode, pol, q) if mode in ("full", "truncate") else s.preview(q)
        text = "\n".join(m["content"] for m in msgs)
        sizes.append(count_messages(msgs, store.count))
        ok = all(k.lower() in text.lower() for k in keys)
        if args.server:
            ok = ok_answer = grade(ask(args.server, msgs), keys)
            res.setdefault("answered", 0)
            res["answered"] += ok_answer
        res["hits"] += ok
        bt = res["by_type"].setdefault(typ, [0, 0])
        bt[0] += ok
        bt[1] += 1
        for sq, old in stale:
            if sq == q and old.lower() in text.lower() and "superseded" not in text.lower():
                res["stale_presented"] += 1
    res.update({"recall": round(res["hits"] / res["n"], 3), "prompt_tokens_mean": round(sum(sizes) / len(sizes)),
                "max_prompt": max_prompt, "turns_over_budget": over, "usable": pol.usable,
                "rebases": sum(e["ev"] == "rebase" for e in s.events), "sync_steward": sum(e["ev"] == "sync_steward" for e in s.events),
                "versions": store.version("c")[0], "steward_s": round(t_steward, 2),
                "safety_net_adds": sum(sum(c.get("added_constraint", 0) + c.get("added_decision", 0) + c.get("added_result", 0) for c in r.get("checks", []))
                                       for r in st.reports),
                "history_tokens": count_messages(s._render(None), store.count)})
    return res


def full_or_truncate(s, mode, pol, question=None):
    msgs = s._render(None) + ([{"role": "user", "content": question}] if question else [])
    if mode == "full":
        return msgs
    goal = int(pol.usable * 0.9)
    while count_messages(msgs, s.store.count) > goal and len(msgs) > 3:
        del msgs[1:3]   # oldest user + assistant
    return msgs


def ask(url, msgs):
    import urllib.request
    body = {"messages": msgs, "temperature": 0, "max_tokens": 120, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def grade(answer, keys):
    a = answer.lower().replace(" %", "%")
    return all(k.lower().split()[0] in a for k in keys)   # first word of each key (e.g. "4.1%", "#57")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--reserve", type=int, default=512)
    ap.add_argument("--turns", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1, help="run seeds seed..seed+n-1 and pool")
    ap.add_argument("--tail-tokens", type=int, default=700)
    ap.add_argument("--segment-tokens", type=int, default=900)
    ap.add_argument("--no-opportunistic", dest="opportunistic", action="store_false",
                    help="steward only runs synchronously when the prompt hits the protect threshold (H2 baseline)")
    ap.add_argument("--modes", default="full,truncate,summary,typed,typed+recall")
    ap.add_argument("--server")
    ap.add_argument("--extractor", default="rules", choices=["rules", "llm"])
    ap.add_argument("--json")
    args = ap.parse_args()
    ex = LLMExtractor(args.server) if args.extractor == "llm" else RuleExtractor()
    out = []
    for seed in range(args.seed, args.seed + args.seeds):
        conv, qs, stale = build_conversation(seed, args.turns)
        for mode in args.modes.split(","):
            r = run_mode(mode, conv, qs, stale, args, ex)
            r["seed"] = seed
            out.append(r)
            print(f"seed {seed} {mode:13s} recall {r['recall']:.2f} ({r['hits']}/{r['n']}) stale {r['stale_presented']} "
                  f"prompt {r['prompt_tokens_mean']:5d} tok (max {r['max_prompt']}, usable {r['usable']}, over {r['turns_over_budget']}) "
                  f"rebases {r['rebases']} sync {r['sync_steward']} versions {r['versions']} steward {r['steward_s']} s "
                  f"| by type " + " ".join(f"{t} {a}/{b}" for t, (a, b) in sorted(r["by_type"].items())), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "results": out}, f, indent=1)


if __name__ == "__main__":
    main()
