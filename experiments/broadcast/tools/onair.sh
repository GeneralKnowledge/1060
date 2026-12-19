#!/usr/bin/env bash
# The always-on channel as a website on the laptop's tailnet address (test phase). No Twitch, no Funnel.
#
#   tools/onair.sh start     start everything in tmux session "broadcast" (detached), print the addresses
#   tools/onair.sh status    what is running, source health, the addresses
#   tools/onair.sh stop      stop the session (and with it every process this script started)
#
# What runs (each in its own tmux window, all niced so the 9B keeps priority):
#   studio      server.py bound to this machine's Tailscale IPv4 only (100.x), PORT 8095 (BBW keeps 8078),
#               --allow-host for the MagicDNS name, --director (always-on rotation), results cards, git, sensors,
#               the DreamForge sample painting (plus DREAMFORGE_DIR if set), recordings for replay segments.
#   chessbot    ChessBot (GeneralKnowledge/ChessBot) on 127.0.0.1:CHESS_PORT, if stockfish is installed.
#   commentary  a small Bonsai on the CPU (llama-server, 2 threads, no GPU) on 127.0.0.1:8199, if a llama-server
#               binary and a Bonsai-1.7B GGUF are found (or LLAMA_SERVER / COMMENTARY_MODEL are set).
#   video       only with HLS=1 (after the encoder cost measurement): tools/stream_hls.py -> /watch on the phone.
# Anything missing is switched off and named in the status, never faked.
#
# Env: PORT (8095), CHESS_PORT (8187), CHESSBOT_DIR (~/ChessBot), DATA (~/broadcast-data), DREAMFORGE_DIR,
#      WORKBENCH (Workbench API URL), PROGRAMME (rotation JSON, see director.py), LLAMA_SERVER, COMMENTARY_MODEL, COMMENTARY_EVERY (60), HLS (0),
#      HLS_ENCODER (nvenc; the person chose x264 on 2026-12-19 after the cost measurement), HLS_SIZE (1280x720), HLS_FPS (30), BROWSER, BIND_IP (testing only: 127.0.0.1).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
# settings that should survive restarts (e.g. HLS=1, HLS_ENCODER=x264) live in ~/broadcast-data/onair.env
[ -f "${DATA:-$HOME/broadcast-data}/onair.env" ] && . "${DATA:-$HOME/broadcast-data}/onair.env"
PORT="${PORT:-8095}"; CHESS_PORT="${CHESS_PORT:-8187}"; CPORT=8199
DATA="${DATA:-$HOME/broadcast-data}"; CHESSBOT_DIR="${CHESSBOT_DIR:-$HOME/ChessBot}"
S=broadcast
[ "$(id -u)" = 0 ] && { echo "run as the normal user, not root"; exit 2; }
command -v tmux >/dev/null || { echo "tmux is not installed"; exit 2; }

ts_ip() { [ -n "${BIND_IP:-}" ] && { echo "$BIND_IP"; return; }; tailscale ip -4 2>/dev/null | head -1; }
ts_name() { tailscale status --json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))' 2>/dev/null; }

addresses() {
  local ip name; ip=$(ts_ip); name=$(ts_name)
  echo "studio (tailnet only):  http://$ip:$PORT/${name:+   or http://$name:$PORT/}"
  echo "operator page:          http://$ip:$PORT/control?token=\$(cat ~/.config/lab-broadcast/token)"
  if [ "${HLS:-0}" = 1 ] || [ -d "$DATA/hls" ]; then echo "video for the phone:    http://$ip:$PORT/watch"; fi
}

status() {
  tmux has-session -t $S 2>/dev/null || { echo "not running"; return 1; }
  echo "tmux session $S windows: $(tmux list-windows -t $S -F '#W' | paste -sd' ' -)"
  [ -f "$DATA/onair.notes" ] && cat "$DATA/onair.notes"
  local ip; ip=$(ts_ip)
  curl -s -m 3 -H "Host: $ip:$PORT" "http://$ip:$PORT/api/health" | python3 -c '
import json, sys
for n, s in json.load(sys.stdin)["sources"].items():
    print("  %-11s %-5s  %s" % (n, "alive" if s["alive"] else "DEAD", s["error"] or "ok"))' 2>/dev/null \
    || echo "  studio server not answering (tmux attach -t $S, window studio; log $DATA/logs/studio.log)"
  addresses
}

case "${1:-}" in
  stop) tmux kill-session -t $S 2>/dev/null && echo "stopped" || echo "not running"; exit 0 ;;
  status) status; exit $? ;;
  start) ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac

tmux has-session -t $S 2>/dev/null && { echo "already running (tools/onair.sh stop first)"; status; exit 0; }
IP=$(ts_ip)
[[ "$IP" == 100.* || "$IP" == 127.* ]] || { echo "FAIL: no Tailscale IPv4 address (is tailscale up?)"; exit 2; }
NAME=$(ts_name)
mkdir -p "$DATA/rec" "$DATA/dreamforge/demo-painting" "$DATA/logs"
: > "$DATA/onair.notes"
note() { echo "  $*" | tee -a "$DATA/onair.notes"; }

# results cards quote files at a fixed rev of the engine branch: make sure it is in this clone
REV=$(python3 -c "import json; print(json.load(open('$HERE/results/catalogue.json'))['rev'])")
git -C "$REPO" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$REPO" fetch -q origin claude/project-thread-gkdu7e
python3 "$HERE/tools/check_results.py" --repo "$REPO" | tail -1

[ -f "$DATA/dreamforge/demo-painting/ops.json" ] || \
  python3 -c "import gzip,shutil,sys; shutil.copyfileobj(gzip.open(sys.argv[1]), open(sys.argv[2],'wb'))" \
    "$HERE/samples/dreamforge-demo/ops.json.gz" "$DATA/dreamforge/demo-painting/ops.json"
# the archive card says when a painting was made (file time): give the sample its real date, not today's copy time
touch -d "$(git -C "$HERE" log -1 --format=%cI -- samples/dreamforge-demo/ops.json.gz)" "$DATA/dreamforge/demo-painting/ops.json"

PY=python3
tmux new-session -d -s $S -n shell -c "$HERE"

# --- chess: ChessBot + python-chess (the studio's chess source needs python-chess too, so it shares the venv)
CHESS_ARGS=()
SF=$(command -v stockfish || ls /usr/games/stockfish 2>/dev/null)
if [ -z "$SF" ]; then
  note "chess: OFF (stockfish is not installed; the user can run: sudo apt install stockfish)"
else
  [ -d "$CHESSBOT_DIR/.git" ] || git clone -q https://github.com/GeneralKnowledge/ChessBot "$CHESSBOT_DIR"
  [ -x "$CHESSBOT_DIR/.venv/bin/python" ] || python3 -m venv "$CHESSBOT_DIR/.venv"
  "$CHESSBOT_DIR/.venv/bin/pip" install -q -r "$CHESSBOT_DIR/requirements.txt" >"$DATA/logs/chessbot-pip.log" 2>&1
  if "$CHESSBOT_DIR/.venv/bin/python" -c "import chess, fastapi, uvicorn" 2>/dev/null; then
    tmux new-window -d -t $S -n chessbot -c "$CHESSBOT_DIR" \
      "STOCKFISH_PATH=$SF nice -n 15 .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port $CHESS_PORT 2>&1 | tee $DATA/logs/chessbot.log"
    PY="$CHESSBOT_DIR/.venv/bin/python"
    CHESS_ARGS=(--chessbot "http://127.0.0.1:$CHESS_PORT" --chess-standings "$DATA/chess-standings.json")
    note "chess: on (ChessBot $(git -C "$CHESSBOT_DIR" rev-parse --short HEAD), $SF)"
  else
    note "chess: OFF (ChessBot install failed, see $DATA/logs/chessbot-pip.log)"
  fi
fi

# --- commentary: a small Bonsai on the CPU, GPU hidden from it
COMM_ARGS=()
LS="${LLAMA_SERVER:-}"
if [ -z "$LS" ]; then
  LS=$(ls -t "$HOME"/1060/backends/builds/*/bin/llama-server "$HOME"/*/build/bin/llama-server \
             "$HOME"/1060*/backends/builds/*/bin/llama-server 2>/dev/null | head -1)
fi
CM="${COMMENTARY_MODEL:-}"
if [ -z "$CM" ]; then
  CM=$(find "$HOME/1060/models" "$HOME/models" "$HOME/cpu-track" "$HOME/1060-cpu" -maxdepth 3 -iname '*bonsai*1.7b*.gguf' \
         ! -iname '*mtp*' 2>/dev/null | head -1)
fi
if [ -x "$LS" ] && [ -f "$CM" ]; then
  tmux new-window -d -t $S -n commentary \
    "CUDA_VISIBLE_DEVICES= nice -n 15 $LS -m $CM -t 2 -c 4096 -ngl 0 --jinja --host 127.0.0.1 --port $CPORT --alias bonsai-small 2>&1 | tail -n 200 > $DATA/logs/commentary.log"
  COMM_ARGS=(--commentary-url "http://127.0.0.1:$CPORT" --commentary-every "${COMMENTARY_EVERY:-60}")
  note "commentary: on ($(basename "$CM") on CPU, 2 threads, $LS)"
else
  note "commentary: OFF (llama-server '${LS:-none}' or Bonsai-1.7B GGUF '${CM:-none}' not found; set LLAMA_SERVER / COMMENTARY_MODEL)"
fi

DF_ARGS=(--dreamforge "$DATA/dreamforge")          # the director replays these as ARCHIVE
[ -n "${DREAMFORGE_DIR:-}" ] && note "dreamforge: watching $DREAMFORGE_DIR (new paintings live, earlier ones as archive)"
[ -n "${DREAMFORGE_DIR:-}" ] && DF_ARGS=(--dreamforge "$DREAMFORGE_DIR")
HLS_ARGS=()
[ "${HLS:-0}" = 1 ] && HLS_ARGS=(--hls-dir "$DATA/hls")

sleep 3     # let ChessBot bind before the studio's first health check
tmux new-window -d -t $S -n studio -c "$HERE" \
  "nice -n 10 $PY server.py --host $IP --port $PORT ${NAME:+--allow-host $NAME} --director --system \
   --git $REPO --results $HERE/results/catalogue.json --results-repo $REPO ${DF_ARGS[*]} ${CHESS_ARGS[*]} ${COMM_ARGS[*]} \
   ${WORKBENCH:+--workbench $WORKBENCH} ${PROGRAMME:+--programme-file $PROGRAMME} ${HLS_ARGS[*]} --record $DATA/rec/\$(date -u +%Y%m%d).jsonl --replay-dir $DATA/rec \
   2>&1 | tee -a $DATA/logs/studio.log"

if [ "${HLS:-0}" = 1 ]; then
  command -v ffmpeg >/dev/null || { note "video: OFF (ffmpeg not installed)"; HLS=0; }
fi
if [ "${HLS:-0}" = 1 ]; then
  sleep 3
  tmux new-window -d -t $S -n video -c "$HERE" \
    "nice -n 10 python3 tools/stream_hls.py --url http://$IP:$PORT/ --out $DATA/hls --encoder ${HLS_ENCODER:-nvenc} \
     --size ${HLS_SIZE:-1280x720} --fps ${HLS_FPS:-30} ${BROWSER:+--browser $BROWSER} 2>&1 | tee -a $DATA/logs/video.log"
  note "video: on (${HLS_ENCODER:-nvenc} ${HLS_SIZE:-1280x720}@${HLS_FPS:-30})"
else
  note "video: off (HLS=1 turns it on, after the encoder cost measurement)"
fi
for i in $(seq 1 30); do
  curl -s -m 2 -o /dev/null -H "Host: $IP:$PORT" "http://$IP:$PORT/api/health" && break; sleep 1; done
echo "== on air (test phase, tailnet only)"
status
