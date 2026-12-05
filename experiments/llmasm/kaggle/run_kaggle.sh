#!/bin/bash
# Push a packed llm.asm experiment to Kaggle as a private GPU script, wait, fetch output.
#   ./run_kaggle.sh probe            # step K1: can the container talk to RM directly?
# Needs the kaggle CLI with ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY).
# ACC overrides the accelerator (default NvidiaTeslaT4; P100 is retired on Kaggle).
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-probe}
ACC=${ACC:-NvidiaTeslaT4}
USER_=${KAGGLE_USERNAME:-$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])' 2>/dev/null || true)}
[ -n "$USER_" ] || USER_=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.config/kaggle/kaggle.json")))["username"])')
SLUG="llmasm-$WHAT"
STAGE=$(mktemp -d)
case "$WHAT" in
  probe) python3 pack.py "$STAGE/run.py" probe_entry.sh rmprobe.c ;;
  *) echo "unknown experiment $WHAT"; exit 2 ;;
esac
cat > "$STAGE/kernel-metadata.json" <<J
{ "id": "$USER_/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
  "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": false,
  "machine_shape": "$ACC", "dataset_sources": [], "competition_sources": [], "kernel_sources": [] }
J
if kaggle kernels push --help 2>&1 | grep -q -- --accelerator; then
  kaggle kernels push -p "$STAGE" --accelerator "$ACC"
else
  kaggle kernels push -p "$STAGE"
fi
echo "pushed $USER_/$SLUG on $ACC; waiting up to 30 min"
for i in $(seq 1 90); do
  st=$(kaggle kernels status "$USER_/$SLUG" 2>&1 | tail -1); echo "  $st"
  case "$st" in *COMPLETE*|*ERROR*|*CANCEL*|*complete*|*error*|*cancel*) break ;; esac
  sleep 20
done
OUT=out/$SLUG; rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output "$USER_/$SLUG" -p "$OUT" >/dev/null 2>&1 || true
echo "=== output in $PWD/$OUT"; ls "$OUT"
cat "$OUT"/probe.log 2>/dev/null || cat "$OUT"/*.log 2>/dev/null | tail -120
