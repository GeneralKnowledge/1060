#!/usr/bin/env bash
# Show the Chess Evolution Lab results page on your own devices over Tailscale.
#
#   tmux new -d -s chesslab 'experiments/chesslab/serve_tailscale.sh'
#
# Binds ONLY to this machine's Tailscale address (never 0.0.0.0); no Funnel or Serve,
# so nothing is public. Page: http://<tailscale-ip>:8079/
# Every 5 minutes it fetches the results branch and refreshes the page files only
# (a static HTML page; no chess runs on this machine).
set -euo pipefail
cd "$(dirname "$0")"
PORT=${PORT:-8079}
BRANCH=${BRANCH:-claude/project-thread-r7kwmj}
IP=$(tailscale ip -4 2>/dev/null | head -1 || true)
case "$IP" in 100.*) ;; *) echo "RESULT: FAIL no Tailscale address (is tailscale up?)"; exit 1 ;; esac
mkdir -p serve
refresh() {
  git fetch -q origin "$BRANCH" 2>/dev/null && \
    git -C "$(git rev-parse --show-toplevel)" archive FETCH_HEAD experiments/chesslab/site | tar -x -C serve --strip-components=3 2>/dev/null || true
}
refresh
[ -f serve/index.html ] || { echo "RESULT: FAIL no page yet on $BRANCH"; exit 1; }
python3 -m http.server "$PORT" --bind "$IP" --directory serve > serve.log 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null' EXIT INT TERM
echo "RESULT: OK http://$IP:$PORT/"
while kill -0 $pid 2>/dev/null; do sleep 300; refresh; done
