# AI Laboratory Live: the lab's broadcast studio

A broadcast graphics system that turns real lab activity (Workbench runs, chess games between ChessBot
personalities, DreamForge paintings, commits, GPU readings) into a programme people can watch: one clear focal
point, supporting numbers around it, a feed and a ticker, and a proper standby screen.

**Status (2026-12-19): always-on channel, cloud-built; test phase = a website on the laptop's tailnet.** The
person chose an autonomous 24/7 channel (10:50Z): a programme director keeps it on air with segments built only from
real material (live chess, result cards quoted from the repo, earlier paintings and broadcasts shown as ARCHIVE or
REPLAY), live lab work always takes over, and a small Bonsai on the CPU adds commentary labelled as AI opinion.
`tools/onair.sh start` runs it in tmux, bound to the laptop's Tailscale address only, and can also turn the
studio into an HLS video for the phone (`/watch`) once the encoder cost is measured. No Twitch output, no
stream key.

## Always on

`server.py --director` runs the rotation in `director.py` (default: chess 12 min, results 3, DreamForge 5,
engineering 1.5, replay 10; `--programme-file` replaces it), with a short standby intermission that lists what
comes next, labelled planned. Each segment asks a source to show something that exists, and is skipped when the
source has nothing (no Stockfish, no recordings, no paintings): the director never fills time with invented work.

| Segment | Material | Badge |
|---|---|---|
| chess | ChessBot personalities playing now; a game in progress finishes before the slot ends | LIVE |
| results | cards from `results/catalogue.json`, each quoting a results file at a fixed rev; `tools/check_results.py` checks every quote and number at start and drops a card that fails | ARCHIVE + date |
| dreamforge | an earlier painting replayed from its own `ops.json` (paintings already in the folder are never shown as live) | ARCHIVE + date |
| engineering | the latest commits | ARCHIVE |
| replay | an earlier recording from `--replay-dir` | REPLAY |

Live work wins: when the Workbench runs, a new painting arrives or a commit lands, the director stops pinning and
the studio follows it until it goes quiet.

**Commentary** (`--commentary-url`, a llama-server with a small Bonsai on the CPU, the person's choice): one
sentence every `--commentary-every` seconds about the feed items it was given, shown in a caption bar labelled
"BONSAI COMMENTARY · AI-generated opinion". A line is dropped when it has a number that is not in those items, an
outcome word (checkmate, wins, verified, faster, ...) that they don't use, more than 34 words, or calls archive or
replay material live. Commentary never counts as activity.

**On the laptop** (test phase, tailnet only):

```bash
tools/onair.sh start      # tmux session "broadcast": studio on <tailscale ip>:8095 (BBW keeps 8078), ChessBot if
                          # stockfish is installed, commentary if llama-server + a Bonsai-1.7B GGUF are found
tools/onair.sh status     # which parts are on, which are off and why, source health, the addresses
tools/onair.sh stop
HLS=1 tools/onair.sh start   # also the video stream for the phone: http://<tailscale ip>:8095/watch
```

The server binds the Tailscale address (100.64.0.0/10) or loopback and refuses anything else; no Funnel, no
public address. Recordings go to `~/broadcast-data/rec/` and feed later replay segments.

**Video stream** (`tools/stream_hls.py`): headless Chromium's screencast (DevTools protocol over a pipe) → FFmpeg
(`h264_nvenc` on the GPU's encoder block, or `libx264` on the CPU) → 2-second HLS segments, served at `/hls/` (the
playlist and segment names only) and played by `/watch` (Safari and iPhone play HLS natively). Cloud check: x264
720p30 kept up (360 frames in 12 s, 6 segments). Measure before turning it on: `PHASES=on720,hls720-nvenc,hls720-x264
tools/run_measure.sh` (~20 min) pairs each with an "off" phase next to the 9B.

## The rule: real events only

The studio has no data of its own. It draws the hub's state, and the hub's state is built only from events that
source adapters publish after reading something that really happened. Every event carries a `ref` saying where:

| Source | Reads | `ref` example |
|---|---|---|
| `workbench` | the Workbench journal through its read-only API (`experiments/workbench/api.py`) | `workbench:run_ab12#57` |
| `chess` | ChessBot `/move` replies (the personality's move and reason) and `/analyze` (Stockfish's own view) | `chess:g1a2b3c4#14` |
| `dreamforge` | the `ops.json` DreamForge's studio writes (the renderer's real operation list) | `dreamforge:boat/ops.json#op812` |
| `git` | new commits in a checkout: subject, short sha, file and line counts only | `git:<sha>` |
| `system` | `nvidia-smi`, CPU package temperature, load | `system:nvidia-smi+loadavg` |
| `programme` | `programme.json`, plans written by a person, shown as *planned* | `programme:programme.json@<mtime>` |
| `results` (via `POST /api/events`) | an experiment script publishing its own result | whatever the script names |

What the hub enforces (`hub.py`, tested in `tests/`):

- an event without a ref, or with an unknown source or kind, is refused; the ref must name the event's own source
  (`chess:` for a chess event);
- events that arrive over HTTP (`POST /api/events`) may only be `results`, `programme` or `operator`: nothing from
  outside the process can pose as the Workbench, ChessBot, DreamForge, git or the sensors, and feed items say
  `via: http`. (Refs are checked for shape and source, not looked up: a results script is trusted to name its run);
- every text field goes through redaction (tokens, keys, emails, IP addresses, home paths) before it is accepted;
- a metric keeps the ref and time of its reading and is **dropped** once older than its max age, never shown stale;
- the studio is on air only while a source is active; telemetry and programme entries never count as activity, so
  after `--idle` seconds (default 120) without activity it goes to **standby**, which says plainly that nothing is
  running;
- the focus panel follows the source that is actually active and holds 20 s so two busy sources don't flicker;
- panels and headlines carry `source_at` (when it happened), `live` and `age_s`: a panel whose source is not active
  is shown dimmed as "Last seen … · not live", also when a person pins it, and panels older than 6 h are dropped;
  a metric tile older than 10 s says how old it is;
- a recording played back with `--replay` shows **REPLAY** (violet) instead of LIVE.

Pacing is not invented activity, but it is said on screen: chess moves are spaced by `--move-gap`, and DreamForge
paintings are a playback of the renderer's operations at `--ops-per-s` (the renderer itself paints in ~4 s).

## Architecture

```
Workbench journal API ─┐
ChessBot (Stockfish) ──┤                     ┌── studio (HTML/CSS/JS, 1920x1080) ── browser / OBS Browser Source
DreamForge ops.json ───┼─ sources ─► hub ────┤        (only reads /api/stream)
git, sensors, plans ───┤  (events)  (state)  └── /control (operator: scene + focus buttons, source health)
POST /api/events ──────┘                     
                                            later: headless browser ─► FFmpeg (NVENC) ─► Twitch   [needs a go]
```

Standard library only for the hub and server; the chess source needs `python-chess`. One process:
`server.py` (hub + sources + HTTP).

**Local only.** The server binds a loopback address and refuses any other; requests must carry a loopback Host
header (no DNS rebinding from a web page); `POST /api/control` and `POST /api/events` need the token from
`~/.config/lab-broadcast/token` (created 0600) in `X-Broadcast-Token`. There is no login: never expose it on a
network or behind a reverse proxy; use an SSH tunnel to watch from another machine. The compositor is separate from StreamRelay on purpose:
StreamRelay is a resilient mobile live-streaming pipeline (playout, holding screen, Twitch/YouTube at its M5); this
is a graphics programme. When we go to air, StreamRelay's ideas carry over (continuous playout with a holding screen
when the input stops); its code does not need to.

## Scenes

**Laboratory Live** (`lab`): top bar (identity, focus tabs with a dot on every source that is active, LIVE/REPLAY
badge, clock), the focal panel (headline card with kicker, title, subtitle, real progress and its source ref, then
the focus panel), metric tiles and the activity feed on the right, and a ticker of results along the bottom.

Focus panels inside the scene:

| Focus | Panel | Tiles |
|---|---|---|
| `ai` | the Workbench task tree: state, verification level, attempts per task; latest findings | tok/s (measured from the journal's timed model calls), tasks queued, workers |
| `chess` | board with last move, eval bar (Stockfish, White's view), the personality's reason, "Stockfish agrees" or "Stockfish preferred X", move list, standings of games on air | engine eval |
| `dreamforge` | the painting drawn operation by operation from `ops.json`, the 7 phases, the current brush, the palette | (system) |
| `engineering` | latest commits with file and line counts | (system) |

GPU, VRAM, power and CPU tiles appear whenever `--system` can read them.

**Standby**: animated identity, clock and date, "Nothing is running right now", **Coming up** (planned items from
`programme.json`, labelled planned), **Last on air** (recent results with how long ago) and lab systems.

**Switching**: automatic by default. A person can pin a scene or a focus from `/control`, with
`POST /api/control {"scene": "lab|standby|auto", "focus": "ai|chess|dreamforge|engineering|auto"}`, or with keys
1-4 / A / S / L in a studio opened as `/?operator&token=...`.

## Run it

```bash
sudo apt install fonts-inter fonts-jetbrains-mono      # the studio's typefaces (fallbacks exist)
pip install chess                                      # only for the chess source

# ChessBot (GeneralKnowledge/ChessBot, unchanged): Stockfish 16 + FastAPI
uvicorn app.main:app --port 8000                        # in the ChessBot checkout

python3 server.py --chessbot http://127.0.0.1:8000 --chess-standings ~/broadcast/standings.json \
    --workbench http://127.0.0.1:8091 --dreamforge ~/dreamforge-out --git ~/1060 --system \
    --programme ~/broadcast/programme.json --record ~/broadcast/$(date +%F).jsonl
# studio:   http://127.0.0.1:8095/          operator: http://127.0.0.1:8095/control?token=$(cat ~/.config/lab-broadcast/token)
# from another machine: ssh -N -L 8095:127.0.0.1:8095 <laptop>
```

`programme.json`: `{"items": [{"title": "Grit vs Rebellion, best of 5", "when": "20:00", "note": "chess"}]}`.

Experiment scripts can publish their own results:

```bash
curl -s localhost:8095/api/events -H 'content-type: application/json' \
  -H "X-Broadcast-Token: $(cat ~/.config/lab-broadcast/token)" -d '{"source": "results", "kind": "result",
  "level": "result", "text": "9B MTP: 92.6 tok/s, identical output", "ref": "results:run_table.sh@2026-12-19",
  "at": 1766130000}'
```

Preview without OBS: `node tools/preview.js http://127.0.0.1:8095 out/ --focus chess,dreamforge,ai,standby`
(Playwright screenshots; `--video 30` records a clip).

Tests: `python3 -m unittest discover -s tests` (41 tests; `WORKBENCH_DIR=../workbench` also runs the Workbench
adapter against a real journal and API, from the Workbench branch).

## Output: getting it to Twitch (not done; each step needs a go)

1. **Measure first** (laptop, needs a go): `tools/run_measure.sh` (~15 min) starts the 9B (serve.py), then runs
   `tools/measure_cost.py`: interleaved phases off / studio 1080p / off / studio 720p, twice, the same greedy
   200-token request back to back in each; studio phases run the server with DreamForge playback (sample painting
   in `samples/`), git and sensors, a headless Chromium, and scene/focus switching every 15 s. Sampled every second:
   9B tok/s, total CPU, the browser tree's CPU and memory, the broadcast server's CPU, GPU load, VRAM, GPU power,
   CPU and GPU temperature. Thermal guard at CPU 95 °C / GPU 88 °C. Cloud dry run against a stand-in server: the
   headless browser took ~1.1 cores at 1080p and ~0.65 at 720p (software rendering), ~1.2 GB RAM.
2. **Encode** (laptop, needs a go): `tools/stream_hls.py`, measured with the hls phases above (NVENC is a separate
   block from the CUDA cores, but it shares memory bandwidth and power with the 9B), then the HLS website test.
3. **Stream** (needs the person's Twitch key, never stored in the repo): FFmpeg to Twitch RTMP, or OBS with this
   page as a Browser Source, with a holding screen when the studio stops (StreamRelay's playout idea).

## Chess: what survived in ChessBot and what comes next

Audit of GeneralKnowledge/ChessBot (2026-12-19, main at e91a112, tests 8/8 with Stockfish 16): a stateless
FastAPI service with `/health`, `/move` (move, reason tag, eval, principal line) and `/analyze` (Stockfish MultiPV,
no personality); personalities best, skill, elo, bad, rebellion and grit (with Grit's reason tags); Docker deploy;
an Elo probe. Not in the repository: human vs AI, AI vs AI games, move history or replay, the React board, Bonsai's
explanations, tournaments. The service is used here unchanged; `sources/chess_match.py` is only the game loop.

Next, in order: Bonsai's explanation of each move in its own panel, labelled as Bonsai's reading, next to the
engine's line, with a marker when they disagree; Bonsai as a player (a move picked by the model, checked legal);
tournaments and a persistent leaderboard; viewer challenges through a moderated queue.

## Files

`events.py` (schema, validation, redaction) · `hub.py` (state rules) · `server.py` (HTTP, SSE, operator control) ·
`director.py` (always-on rotation) · `sources/` (workbench, chess_match, dreamforge, git_activity, system,
programme, replay, results, commentary) · `results/catalogue.json` · `studio/` (index.html, studio.css, studio.js,
control.html, watch.html) · `tools/` (onair.sh, stream_hls.py, measure_cost.py + run_measure.sh,
check_results.py, preview.js) · `tests/test_broadcast.py`
