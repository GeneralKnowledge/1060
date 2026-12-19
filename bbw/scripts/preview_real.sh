#!/usr/bin/env bash
# Put the newsroom's latest exported stories on the PRIVATE Tailscale preview site.
#
#   scripts/preview_real.sh          # copy site/api -> web/content/api and rebuild web/out
#   scripts/preview_real.sh demo     # put the demo content back and rebuild
#
# The running serve_tailscale.sh (tmux bbwsite) serves web/out, so the new build shows up on
# reload. Real stories must NEVER be committed (the repo is public): this script refuses to run
# if web/content has staged changes, and `git checkout web/content` restores the demo.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! git diff --cached --quiet -- web/content; then echo "RESULT: FAIL web/content has staged changes"; exit 1; fi
if [ "${1:-}" = demo ]; then
  git checkout -- web/content
else
  [ -f site/api/articles.json ] || { echo "RESULT: FAIL no newsroom export in site/api (run bbw analyse first)"; exit 1; }
  rm -rf web/content/api/articles
  cp -r site/api/. web/content/api/
fi
(cd web && npm run build) > runs/preview_build.log 2>&1 || { echo "RESULT: FAIL build (runs/preview_build.log)"; tail -20 runs/preview_build.log; exit 1; }
python3 - <<'PY'
import json
a = json.load(open("web/content/api/articles.json"))
items = a.get("items", a) if isinstance(a, dict) else a
for x in items[:20]:
    print(x.get("id"), x.get("status") or x.get("audit_status"), (x.get("bbw_headline") or x.get("headline") or "")[:80])
PY
echo "RESULT: OK preview rebuilt; reload the Tailscale site"
