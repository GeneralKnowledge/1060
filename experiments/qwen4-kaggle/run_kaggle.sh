#!/bin/bash
# Push the Qwen4-35B-A3B run (entry.sh) to Kaggle as a private 2x T4 GPU script, wait, fetch REPORT.md.
#   ./run_kaggle.sh            # one queued run, about 2-3 h on the GPUs once it starts
# Kaggle login as for experiments/llmasm/kaggle/run_kaggle.sh (~/.kaggle/access_token + ~/band/kaggle/user,
# or kaggle.json, or KAGGLE_USERNAME/KAGGLE_KEY). The kernel downloads llama.cpp and the GGUFs itself.
set -euo pipefail
cd "$(dirname "$0")"
ACC=${ACC:-NvidiaTeslaT4}   # gives 2x T4 (as in the llm.asm v5-v7 bundles)
SLUG=${SLUG:-qwen4-35b-a3b}
WAIT_MIN=${WAIT_MIN:-420}
USER_=${KAGGLE_USERNAME:-}
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -f ~/.kaggle/access_token ]; then
  KAGGLE_API_TOKEN=$(tr -d ' \n' < ~/.kaggle/access_token); export KAGGLE_API_TOKEN
fi
[ -z "$USER_" ] && [ -f ~/band/kaggle/user ] && USER_=$(tr -d ' \n' < ~/band/kaggle/user)
for f in ~/.kaggle/kaggle.json ~/.config/kaggle/kaggle.json; do
  [ -z "$USER_" ] && [ -f "$f" ] && USER_=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("username",""))' "$f")
done
[ -n "$USER_" ] || { echo "could not find your Kaggle username; rerun as KAGGLE_USERNAME=<name> $0"; exit 1; }
echo "kaggle user: $USER_"
STAGE=$(mktemp -d)
{ echo "commit=$(git rev-parse HEAD)"; echo "dirty=$(git status --porcelain . | grep -v '^??' | wc -l)"; echo "packed_utc=$(date -u +%FT%TZ)"; } > "$STAGE/GIT_INFO"
python3 pack.py "$STAGE/run.py" entry.sh bench.py report.py data/gsm8k-test-first50.jsonl=data/gsm8k-test-first50.jsonl \
  data/code-tasks-v0.jsonl=data/code-tasks-v0.jsonl data/math500-l45-int-first30.jsonl=data/math500-l45-int-first30.jsonl "GIT_INFO=$STAGE/GIT_INFO"
SZ=$(stat -c %s "$STAGE/run.py"); echo "packed script: $SZ bytes"
[ "$SZ" -lt 1000000 ] || { echo "FAILED: packed script over 1 MB"; exit 2; }
cat > "$STAGE/kernel-metadata.json" <<J
{ "id": "$USER_/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
  "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
  "machine_shape": "$ACC", "dataset_sources": [], "competition_sources": [], "kernel_sources": [] }
J
if kaggle kernels push --help 2>&1 | grep -q -- --accelerator; then
  PUSH_OUT=$(kaggle kernels push -p "$STAGE" --accelerator "$ACC" 2>&1) || true
else
  PUSH_OUT=$(kaggle kernels push -p "$STAGE" 2>&1) || true
fi
echo "$PUSH_OUT"
echo "$PUSH_OUT" | grep -q "successfully pushed" || { echo "FAILED: Kaggle did not accept the push (2 GPU sessions max?)"; exit 2; }
echo "pushed $USER_/$SLUG on $ACC; waiting up to $WAIT_MIN min"
done_=""
for i in $(seq 1 $((WAIT_MIN * 2))); do
  st=$(kaggle kernels status "$USER_/$SLUG" 2>&1 | tail -1); echo "  $(date -u +%H:%MZ) $st"
  case "$st" in *COMPLETE*|*complete*) done_=complete; break ;; *ERROR*|*CANCEL*|*error*|*cancel*) done_=failed; break ;; esac
  sleep 30
done
[ -n "$done_" ] || { echo "TIMEOUT after $WAIT_MIN min. Later: kaggle kernels output $USER_/$SLUG -p $PWD/out/$SLUG"; exit 3; }
OUT=out/$SLUG; rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output "$USER_/$SLUG" -p "$OUT" || { echo "FAILED: could not download output"; exit 4; }
echo "=== run $done_; output in $PWD/$OUT"
if [ -s "$OUT/qwen4/REPORT.md" ]; then cat "$OUT/qwen4/REPORT.md"; else echo "no REPORT.md; run.log tail:"; tail -80 "$OUT/qwen4/run.log" 2>/dev/null || cat "$OUT"/*.log | tail -80; fi
