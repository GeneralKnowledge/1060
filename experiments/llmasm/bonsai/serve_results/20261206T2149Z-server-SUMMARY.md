# Server run part 2 (server vs llama-server) 20261206T2149Z-server, commit 8cfd296 (post-#24 defaults), GTX 1060 Max-Q laptop

This summary was reconstructed from the run's SUMMARY as relayed from the laptop. The full log stays on the laptop at
`serve_runs/20261206T2149Z-server/run.log`. Part 1 (engine checks) is in `20261206T2130Z-engine-SUMMARY.md`.

**RESULT: FAIL.** 15 checks passed and 1 failed.

## The failed check

The check was "interleaved conversations: 4/5 replies identical to a cold run". The mismatch:
- Conversation B, turn 3 differed from a cold run.
- The prompt was 366 tokens, of which 268 were reused.

The likely cause is that reusing 268 tokens (not a multiple of the 16-token prefill pass) shifts the pass boundaries of the rest of the prompt. That makes a slightly different summation order from a cold run. Before #24 (run 20261206T1822Z) this check was 5/5.

It is not yet classified as a near-tie or a genuine difference. serve_check section H (`--only-align`) reproduces reuse at unaligned offsets and classifies it.

## Everything else passed

- Tokenizer 10/10, template 8/8.
- Streaming equals non-streaming.
- JSON schema 3/3.
- Client disconnect, greedy and sampled.
- Multi-turn reuse.
- Seeded sampling.
- Needles at 4K, 8K, 15K and 30K (both engines).
- Needle at 45K with ctx 49152 (ours): a 44,223-token prompt in 254 s (423 s before #24), then generation at 33.7 tok/s.
- Greedy chat 2 diverges from llama.cpp at character 430. This is information only (known numerical drift).
- Agent harness (roman numerals): ran cleanly against serve.py. The hidden tests failed, as before; that is model quality.

## Speed vs llama-server (same Q2_0 model)

| Request | TTFT ours | TTFT llama | Before #24 (ours) |
|---|---|---|---|
| 4K needle | 14.3 s | 22.1 s | 15.7 s |
| 8K needle | 31.0 s | 46.7 s | 36.8 s |
| 15K needle | 63.0 s | 92.2 s | 82.5 s |
| 30K needle | **147.8 s** | 204.1 s | 224.4 s |

- Generation: ours 40–85 tok/s, llama 23–29 tok/s.
- With #24, the server now beats llama-server on time to first token at every tested length, including 30K, where it was slower before.
