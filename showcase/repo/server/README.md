# The server

The server is `engine/bonsai/serve.py` (Python standard library; `jinja2` is used for the GGUF's chat template if
installed) in front of the engine process `engine/bonsai/bonsai_serve`. It lives next to the engine because it
starts the engine binary and the kernel cubin from its own directory. `server/serve.sh` is a shortcut.

```bash
make                                             # builds engine/bonsai/bonsai_serve
server/serve.sh --model models/Ternary-Bonsai-2-9B-Q2_0.gguf \
                --mtp models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf --port 8099
```

It listens on 127.0.0.1 by default and has no authentication: put it behind something else before exposing it.

## API

- `POST /v1/chat/completions`, streaming or not: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`,
  `max_tokens`, `response_format` (`json_schema` or `json_object`, enforced while decoding),
  `chat_template_kwargs.enable_thinking` (reasoning is returned separately as `reasoning_content`).
- `GET /v1/models`, `GET /health`.
- llama-server style helpers: `POST /tokenize`, `/detokenize`, `/apply-template`.

A request reuses the longest token prefix the engine still has cached, so a chat's next turn only processes the new
tokens.

## Modes

| | how | what for |
|---|---|---|
| single (default) | one conversation at a time, MTP if `--mtp` is given | lowest latency |
| `--agents N` (1-16) | N conversations decoded together on one copy of the weights (no MTP) | several users or agents |
| `--mode interactive` | the autotuned agent layout that keeps each conversation readable (on the 1060: 8 x 8.7K, 22 tok/s each) | chat with several clients |
| `--mode throughput` | the autotuned layout with the most total tok/s (on the 1060: 16 x 16K paged, 221 tok/s total) | batch jobs |

`--mode` needs an autotune profile. Without one, use `--agents N --agent-ctx C`.

## Autotune

```bash
MODEL=models/Ternary-Bonsai-2-9B-Q2_0.gguf MTP=models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf \
    engine/bonsai/run_autotune.sh            # ~15 min; QUICK=0 for the full search (~45-60 min)
```

The profile goes to `~/.local/share/bonsai/profiles/<gpu>_drv<driver>_<model>_...json`, and `serve.py --profile auto`
(the default) loads the one matching this GPU, driver and model files. It warns when the engine has changed since
the profile was made. Environment variables (`BONSAI_*`, `NVP_*`) override the profile. See
`engine/bonsai/AUTOTUNE.md`.

## Main switches

Defaults are what was measured fastest with identical output; each switch reverts or enables one thing.

| Variable | Default | Meaning |
|---|---|---|
| `BONSAI_ND_ADAPT` | 1 (with MTP) | pick 1 or 2 drafts per pass from acceptance; `=0` uses fixed `--nd` |
| `BONSAI_MTP_Q4` | 1 | MTP layer requantised to 4-bit at load; `=0` keeps 8-bit |
| `BONSAI_PF_SCALE` | 64 (9B) / 32 (27B) | prompt activation scale group; `=32` is the lossless setting for the 9B |
| `BONSAI_PF_ATT`, `BONSAI_PF_DELTA` | 3, 4 | prompt attention and DeltaNet kernels; `=2` restores the older identical ones |
| `BONSAI_AGENT_PAGED` | 0 | shared K/V pool in agent mode (set by `--mode throughput` when the profile picked it) |
| `BONSAI_AGENT_FUSE` | 1 | read a newcomer's prompt in the same passes as running agents' decode; `=0` separate passes (exact, used by interactive mode) |
| `BONSAI_DRAFT_VOCAB` | off | draft only from token ids below N (faster on English, much slower on other languages) |

## Tests

- `make selftest`: CPU only. A synthetic GGUF and a protocol emulator stand in for the GPU engine (tokenizer, greedy,
  streaming, stop, JSON schema, thinking, template, agents, continuation).
- `engine/bonsai/run_serve.sh`: on the GPU. Engine checks against `bonsai_pascal`, prompt reuse, checkpoints, needles
  in long prompts, speed against llama-server.
