# Modular multimodal assistant (Experiment B)

Small perception and speech specialists around our Bonsai engine server, instead of one large omni model.
Milestone 1: show a picture, ask a spoken question, keep the conversation, answer out loud through Kokoro,
and remember things between turns (and between conversations).

```
 microphone ──> Whisper base.en (CPU, int8) ──┐
 camera/picture ─> SmolVLM-500M (one-shot,    ├─> text ─> Bonsai-9B on the GPU ──> sentences ─> Kokoro-82M (CPU) ─> speaker
                   CPU, or GPU via the gate)  │     ^     (serve.py, resident,        (spoken while the 9B
 memory.json (facts) ─ recalled by overlap ───┘     │      MTP, ctx 8K)                is still generating)
 history.json (last ~6000 chars of turns) ──────────┘
 after each turn: the 9B extracts facts to keep (JSON schema) -> memory.json
```

The language model only ever sees text. A picture becomes a short description ("[Picture 3: ...]") the moment
it arrives, and that description stays in the history and, if notable, in long-term memory. This is the
"input compression" idea: the 9B never pays for image tokens, and nothing visual has to stay on the GPU.

## Files

| File | What |
|---|---|
| `assistant.py` | The session: history, memory recall, perception calls, streaming reply to Kokoro. `turn`, `repl`, `script` commands |
| `perception.py` | `Hearing` (faster-whisper), `Vision` (llama-mtmd-cli one-shot), `Voice` (kokoro-onnx), sentence splitter |
| `gpu_gate.py` | Lock + free-VRAM check that lets a perception job borrow the GPU only when the 9B leaves room |
| `memory.py` | Long-term facts: JSON-schema extraction after each turn, word-overlap recall, explicit "remember that" kept verbatim |
| `web.py` | Browser page (hold to talk, camera snapshot or picture file, reply audio) for the headless laptop, via SSH tunnel |
| `make_fixtures.py` | Test picture (house, car, "BUS 42" sign) + 4 spoken questions made by Kokoro in another voice |
| `check_run.py` | Per turn: plumbing checks (speech recognised, picture described, explicit memory saved, fact recalled into the prompt; these decide pass/fail) and model checks (reply content, facts the 9B extracted), + timings |
| `probe9b.py` | Same greedy 200-token request 3 times: reply hash and median tok/s (stage B before/after) |
| `run_mm.sh` | The laptop run (~10-15 min): setup, 9B resident, scripted conversation, GPU-vision coexistence check |

## Where each part runs, and why

**Kokoro runs on the CPU.** There is no Kokoro service anywhere in the 1060 or ixOS repos or on the laptop that
we know of, so the prototype brings its own: `kokoro-onnx` 0.6.1 with the int8 Kokoro-82M v1.0 model (88 MB +
27 MB voices, Apache-2.0). Verified in the cloud container (4 vCPU, no GPU): loads in 0.6 s, 5.3 s of speech in
4.0 s while another build was running (real-time factor 0.75; ~0.3-0.5 on an idle 4-core). The laptop's 6-core
i7-8750H should be at least as fast. Speech is made sentence by sentence while the 9B is still writing, so the
first sentence is heard before the reply is finished.

**Whisper runs on the CPU** (faster-whisper base.en, int8, ~145 MB). In the cloud a 2-5 s question took
0.6-1.9 s and transcribed Kokoro's voice word for word (small.en is ~2x slower, same result on this test).
A watcher thread frees it after 2 minutes without speech.

**Vision runs as a one-shot process per picture, on the GPU by default** (gate permitting) (llama.cpp `llama-mtmd-cli`, SmolVLM-500M Q8_0 + mmproj,
545 MB, Apache-2.0). Nothing stays loaded between pictures. On the CPU a picture takes ~6-8 s (cloud). On the
GPU it should take well under a second, but only if a CUDA process can share the GPU with our no-CUDA engine:
that is the open question `run_mm.sh` stage B answers.

**The 9B stays on the GPU the whole time.** Unloading it to make room for perception would cost a reload each
turn (the weights come off a 5400 rpm HDD or page cache), which is far worse than running a 0.5B vision model
on the CPU.

## VRAM budget (GTX 1060, 6144 MiB)

From the server measurements (llmasm-serve notes): fixed ~3.3 GB (weights, MTP head, buffers) + ~38 MB per 1K
tokens of fp16 KV. Estimates until the laptop run measures them:

| Item | Context 8K (assistant default) | Context 32K (server default) |
|---|---|---|
| Bonsai-9B Q2_0 + MTP, fp16 KV | ~3.6 GB | ~4.5 GB |
| Left for borrowing | ~2.4 GB | ~1.6 GB |
| SmolVLM-500M on GPU (weights 0.55 GB + CUDA context ~0.25 GB + compute) | ~0.9 GB | ~0.9 GB |
| Whisper small on GPU (if ever moved there) | ~0.6 GB | ~0.6 GB |
| Kokoro (stays on CPU) | 0 | 0 |

Rules the gate enforces (`gpu_gate.py`):
1. One GPU job at a time. The assistant's LLM requests and any GPU perception job take the same lock, so a vision
   model never runs kernels while the 9B is generating (no time-slicing between them, no surprise slowdowns).
2. A perception job may use the GPU only if `nvidia-smi` shows its need + 300 MiB free; otherwise it runs on
   the CPU and the reason is reported. (nvidia-smi does not list our engine's process, but it does count its memory.)
3. The job's process exits when done, returning all of its VRAM, including the CUDA context.

8K context is plenty for a spoken conversation, because pictures and old turns are text summaries and the history
is capped at ~6000 characters; long-term facts live in memory.json, not in the context.

RAM is the tighter budget on the laptop (7.6 GiB): serve.py + engine host side, Kokoro (~0.3 GB), Whisper
(~0.3 GB) and the vision process (~0.7 GB while it runs). `run_mm.sh` records the peak and swap use.

## Results so far

**Cloud self-test (no GPU, Qwen3-0.6B on llama-server standing in for the 9B):** the 4-turn script passes:
turn 1 describes the picture (house, car, "BUS 42") from a spoken question; turn 2 stores the user's name and
bicycle; turn 3 answers "42" from the conversation history; turn 4 starts a new conversation and still knows
the name from long-term memory. Turn latency was 3-5 s for speech-only turns and ~14 s with a picture (vision on
CPU ~6-8 s is the largest part). The 0.6B stand-in is a weak fact extractor (it dropped the name once, and copied
an example from the prompt, since removed), which is why an explicit "please remember that" is also kept
verbatim. The microphone/camera page was loaded in headless Chromium and answered a typed question; the
microphone and camera themselves were not tested (no devices in the cloud).

**Playback in the browser is streamed (milestone 2, step 1).** `/api/turn` answers with one JSON event per line:
what was heard, what was seen, text as it is generated, and each spoken sentence as a WAV the moment Kokoro
finishes it. The page plays the sentences back to back (Web Audio), so the first sentence is heard while the
9B is still writing; pressing talk stops playback. Long-term memory is updated after the reply is out. The page
measures `playback_start_s` (end of input to audible sound) and logs it to `playback.jsonl`. Cloud test in
headless Chromium (0.6B stand-in, CPU): a typed question went from 6.5-7.3 s (one WAV at the end) to 1.3 s;
a three-sentence answer started playing at 4.2 s while the turn took 7.9 s; with a picture (CPU vision 3.0 s)
playback started at 4.1 s. Not yet tried with a real microphone and speakers. In `assistant.py script` runs,
`first_audio_s` is when the first sentence finished synthesising.

**Laptop, 2026-12-12 (a1028c8, 9B at ctx 8K):** overall PASS.
- 9B up in 29.9 s, 3430 MiB VRAM. Peaks during the conversation: VRAM 3654 MiB, RAM 2472 of 7782 MiB, swap 150 MiB.
- A (vision on CPU): plumbing PASS, 9B checks 3/4. Turns 2-4: first sentence of speech ready 2.3-3.0 s after
  the question. Turn 1 was cold: Whisper 37.3 s (first download and load) and CPU vision 18.4 s (model read off
  the HDD), so its first audio came at 57.7 s. Turn 3 missed "42": the CPU description never mentioned the sign.
  8 facts kept (7 extracted by the 9B, 1 explicit).
- B (vision on the GPU beside the 9B): PASS. 1.7-2.3 s per picture (CPU 6.0 s warm), and it mentioned the sign;
  VRAM peak 4448 MiB. The 9B was untouched: 70.2 tok/s median before and after, identical greedy text, VRAM back
  to 3430 MiB, both GPU runs really on the GPU.
- Nothing listens on port 9000, so the bundled CPU Kokoro is the one in use.
- Changes after the run: vision defaults to the GPU through the gate (falls back to CPU), Whisper loads at
  startup instead of on the first question.

**Earlier plan for this run:** `run_mm.sh` gives: 9B VRAM at ctx 8K; the same 4 turns with the 9B (plumbing and
the 9B's own fact extraction reported separately); RAM, swap and VRAM peaks with all CPU specialists active;
a read-only look for an existing Kokoro service on port 9000; and stage B, vision on the GPU beside the resident
9B: vision time and VRAM peak, and the 9B's greedy text (must be identical), median tok/s (must not drop more
than 5%) and VRAM (must not grow) before and after. Stage B fails if vision never actually got the GPU. The exit
status is non-zero whenever the summary says FAIL.

## Running it

```bash
# laptop, the test (~10-15 min; first time downloads ~0.8 GB into ~/mm-models and makes ~/mm-venv)
experiments/multimodal/run_mm.sh            # GPU_VISION=0 skips stage B, MM_CTX=8192 by default
# laptop, to talk to it: start the 9B (serve.py ... --ctx 8192 --port 8099), then
~/mm-venv/bin/python experiments/multimodal/web.py --port 8091   # with the MM_* paths printed by run_mm.sh
# your computer
ssh -N -L 8091:127.0.0.1:8091 red@192.168.1.169   # then open http://localhost:8091
```

## Next steps (milestone 2, after the laptop numbers)

- **Streamed playback:** done (see Results).
- **Continuous video:** the page sends a frame every 1-2 s; the laptop keeps only frames that changed
  (cheap pixel difference) and describes those, so the 9B gets a running log of scene changes, not frames.
  Needs vision on the GPU (stage B) to keep up; on the CPU one picture per ~7 s is the ceiling.
- **Interruption:** voice activity detection in the browser; when the user starts talking, stop playback and
  drop the HTTP stream. serve.py already turns a client disconnect into a STOP of the generation, so the 9B
  stops within one decode step.
- **Sound events** (door, alarm, music): a small audio classifier beside Whisper, only if a use case needs it.

## Experiment C: what MiniCPM-o 4.5 and Realtime-Venus offer (references, nothing downloaded)

- **MiniCPM-o 4.5** (OpenBMB, 9B, Apache-2.0): Qwen3-8B backbone, SigLIP2 vision encoder, Whisper-medium audio
  encoder, CosyVoice2-style speech decoder. Full duplex by time-division multiplexing: input and output streams
  are cut into small time slices on one timeline and the model decides about once a second whether to speak or
  keep listening. Official GGUFs exist and are split by component: LLM Q4_0 4.55 GB / Q4_K_M 4.79 GB, vision
  F16 1.04 GB, audio F16 0.63 GB, TTS F16 1.10 GB, token2wav ~0.88 GB. Their stated needs: 11 GB GPU at int4,
  12 GB on small NVIDIA GPUs via llama.cpp-omni. All components together (~8.4 GB at Q4) do not fit the 1060's
  6 GB; the LLM alone at Q4_0 does, with encoders and speech on the CPU, but the laptop's 7.6 GiB RAM makes that
  tight. Components can be loaded separately (init_vision / init_audio / init_tts flags), but their projectors
  are trained for Qwen3-8B's embedding space, so they cannot feed Bonsai directly.
- **Realtime-Venus** (inclusionAI, 9B, Apache-2.0): built on the MiniCPM-o 4.5 architecture with the same
  components (Qwen3-8B, SigLIP2, Whisper-Medium, S3 speech tokens + streaming flow-matching decoder). Adds
  telling acknowledgements and background speech apart from real interruptions, long-video memory, and
  "asynchronous delegation": the model hands a task to a separate harness and keeps talking, and the result comes
  back into the same conversation. Published only as BF16 safetensors (~18 GB); the duplex demo needs an A100.
- **What we take from them now:** their structure (separate encoders, a speak-or-listen decision on a ~1 s tick,
  delegation that does not block the conversation) maps onto this prototype: the tick and interruption go in
  milestone 2, and delegation fits the planner/worker agents from the 27B/9B work. Trying MiniCPM-o itself on
  the 1060 means a ~6.5 GB download and llama.cpp-omni (stock CUDA, not our engine); worth a quick test only if
  we want a measured baseline to compare against.
