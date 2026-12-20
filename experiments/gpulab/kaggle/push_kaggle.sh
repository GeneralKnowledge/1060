#!/bin/bash
# Push the gpulab T4 benchmark to Kaggle as a private script on 2x T4, wait, fetch the output.
#   bash experiments/gpulab/kaggle/push_kaggle.sh          (from any clone of the 1060 repo)
#   RUN_SCRIPT=run_t4_poker.sh SLUG=gpulab-t4-poker bash .../push_kaggle.sh   (poker-only rerun, ~20-30 min)
# Pins the current heads of the four branches it needs (or GPULAB_SHA / CHESSLAB_SHA / NVT_SHA /
# POKERLAB_SHA from the environment); the Kaggle run fetches exactly those commits from GitHub.
# Runs as its own Kaggle session (slug gpulab-t4), so it can run beside another session (limit 2).
# Needs the kaggle CLI logged in (same as experiments/llmasm/kaggle/run_kaggle.sh), ~45-60 min.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-https://github.com/GeneralKnowledge/1060.git}
ACC=${ACC:-NvidiaTeslaT4}; WAIT_MIN=${WAIT_MIN:-120}; SLUG=${SLUG:-gpulab-t4}
pin() { local v=${!1:-}; [ -n "$v" ] || v=$(git ls-remote "$REPO" "refs/heads/claude/project-thread-$2" | cut -f1)
        [ -n "$v" ] || { echo "FAILED: no head for $2"; exit 2; }; echo "$v"; }
GPULAB_SHA=$(pin GPULAB_SHA 8a8s7b); CHESSLAB_SHA=$(pin CHESSLAB_SHA r7kwmj)
NVT_SHA=$(pin NVT_SHA lm0s5x); POKERLAB_SHA=$(pin POKERLAB_SHA jiim6c)
# Kaggle username/token, as run_kaggle.sh finds them
USER_=${KAGGLE_USERNAME:-}
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -f ~/.kaggle/access_token ]; then KAGGLE_API_TOKEN=$(tr -d ' \n' < ~/.kaggle/access_token); export KAGGLE_API_TOKEN; fi
[ -z "$USER_" ] && [ -f ~/band/kaggle/user ] && USER_=$(tr -d ' \n' < ~/band/kaggle/user)
for f in ~/.kaggle/kaggle.json ~/.config/kaggle/kaggle.json; do
  [ -z "$USER_" ] && [ -f "$f" ] && USER_=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("username",""))' "$f")
done
[ -n "$USER_" ] || USER_=$(kaggle config view 2>/dev/null | sed -n 's/^- username: *//p' | head -1)
[ -n "$USER_" ] && [ "$USER_" != "None" ] || { echo "could not find your Kaggle username; rerun as KAGGLE_USERNAME=<name> $0"; exit 1; }
STAGE=$(mktemp -d)
printf 'REPO=%s\nGPULAB_SHA=%s\nCHESSLAB_SHA=%s\nNVT_SHA=%s\nPOKERLAB_SHA=%s\nRUN_SCRIPT=%s\nPACKED_UTC=%s\n' \
  "$REPO" "$GPULAB_SHA" "$CHESSLAB_SHA" "$NVT_SHA" "$POKERLAB_SHA" "${RUN_SCRIPT:-run_t4.sh}" "$(date -u +%FT%TZ)" > "$STAGE/PINS"
cat "$STAGE/PINS"
python3 "$HERE/pack.py" "$STAGE/run.py" "$HERE/entry_t4.sh" "$STAGE/PINS"
SZ=$(stat -c %s "$STAGE/run.py"); echo "packed script: $SZ bytes"
cat > "$STAGE/kernel-metadata.json" <<J
{ "id": "$USER_/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
  "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
  "machine_shape": "$ACC", "dataset_sources": [], "competition_sources": [], "kernel_sources": [] }
J
if kaggle kernels push --help 2>&1 | grep -q -- --accelerator; then
  PUSH_OUT=$(kaggle kernels push -p "$STAGE" --accelerator "$ACC" 2>&1) || true
else PUSH_OUT=$(kaggle kernels push -p "$STAGE" 2>&1) || true; fi
echo "$PUSH_OUT"
echo "$PUSH_OUT" | grep -q "successfully pushed" || { echo "FAILED: Kaggle did not accept the push (2 GPU sessions already running?)"; exit 2; }
echo "pushed $USER_/$SLUG on $ACC; waiting up to $WAIT_MIN min"
done_=""
for i in $(seq 1 $((WAIT_MIN * 3))); do
  st=$(kaggle kernels status "$USER_/$SLUG" 2>&1 | tail -1); echo "  $st"
  case "$st" in *COMPLETE*|*complete*) done_=complete; break ;; *ERROR*|*CANCEL*|*error*|*cancel*) done_=failed; break ;; esac
  sleep 20
done
OUT=${OUTDIR:-$HOME/gpulab-kaggle/$SLUG-$(date -u +%Y%m%dT%H%M%SZ)}
if [ -z "$done_" ]; then echo "TIMEOUT after $WAIT_MIN min; later: kaggle kernels output $USER_/$SLUG -p $OUT"; exit 3; fi
mkdir -p "$OUT"; kaggle kernels output "$USER_/$SLUG" -p "$OUT" || { echo "FAILED: could not download output"; exit 4; }
echo "=== run $done_; output in $OUT"
R=$(find "$OUT" -name REPORT.md | head -1)
if [ -n "$R" ]; then cat "$R"; else echo "no REPORT.md; entry log tail:"; find "$OUT" -name entry.log -exec tail -120 {} \; ; fi
[ "$done_" = complete ]
