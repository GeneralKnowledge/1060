#!/usr/bin/env bash
# Show the BBW website (and the API) on your own devices over Tailscale.
#
#   ./serve_tailscale.sh              # build the site, then serve until Ctrl-C
#   BUILD=0 ./serve_tailscale.sh      # serve the last build
#   API=0 ./serve_tailscale.sh        # site only
#
# Binds ONLY to this machine's Tailscale address (never 0.0.0.0), so only devices on
# your tailnet can open it. It does not use Tailscale Funnel or Serve: nothing is public.
# Site:  http://<tailscale-ip>:8078/        API: http://<tailscale-ip>:8077/api/v1/docs
# The site shows whatever the newsroom last exported to web/content/api (the demo until a
# real run has been published there).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
SITE_PORT=${SITE_PORT:-8078}
API_PORT=${API_PORT:-8077}

IP=$(tailscale ip -4 2>/dev/null | head -1 || true)
if [ -z "$IP" ]; then
  echo "RESULT: FAIL no Tailscale address (is tailscale up?)"; exit 1
fi
case "$IP" in 100.*) ;; *) echo "RESULT: FAIL $IP is not a Tailscale address"; exit 1 ;; esac

if [ "${BUILD:-1}" = 1 ]; then
  (cd web && { [ -d node_modules ] || npm ci --no-audit --no-fund; } && npm run build) > runs/serve_build.log 2>&1 \
    || { echo "RESULT: FAIL website build (tail runs/serve_build.log)"; tail -20 runs/serve_build.log; exit 1; }
fi
[ -f web/out/index.html ] || { echo "RESULT: FAIL no build in web/out"; exit 1; }

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

python3 -m http.server "$SITE_PORT" --bind "$IP" --directory web/out > runs/serve_site.log 2>&1 &
pids+=($!)
if [ "${API:-1}" = 1 ]; then
  if python3 -c "import fastapi, uvicorn" 2>/dev/null; then
    # Reads only the public exports. Dev sign-in stays off; contributions need Sign in with Apple.
    python3 -m apiserver serve --host "$IP" --port "$API_PORT" > runs/serve_api.log 2>&1 &
    pids+=($!)
    echo "API:  http://$IP:$API_PORT/api/v1/docs"
  else
    echo "API:  not started (pip install fastapi uvicorn pyjwt[crypto])"
  fi
fi
sleep 1
curl -fsS -o /dev/null "http://$IP:$SITE_PORT/" && echo "Site: http://$IP:$SITE_PORT/" \
  || { echo "RESULT: FAIL site did not answer"; exit 1; }
echo "RESULT: SERVING (only on the tailnet; Ctrl-C or kill to stop)"
wait
