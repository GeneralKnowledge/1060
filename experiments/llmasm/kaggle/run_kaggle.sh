#!/bin/bash
# Push a packed llm.asm experiment to Kaggle as a private GPU script, wait, fetch output.
#   ./run_kaggle.sh probe            # step K1: can the container talk to RM directly?
#   ./run_kaggle.sh turing           # step K2: launch raw sm_75 kernels (smoke + ntid/nctaid discovery)
#   ./run_kaggle.sh bundle           # Qwen3 checks + Bonsai-9B (and MTP) vs llama.cpp on the T4, one queued run (~2 h on the GPU: Qwen3, Bonsai-9B, MTP, server, T4 tuning, Bonsai-27B)
#   ./run_kaggle.sh v6               # bundle v6: Turing tensor-core prefill GEMM (bit-identity, TTFT A/B, server vs llama-server) + v5 reruns (~2.5 h)
#   ./run_kaggle.sh v5               # research bundle v5: two lanes, per-experiment status, manifest, REPORT.md (~4 h on the GPU)
#   ./run_kaggle.sh qwen3            # step K3: Qwen3-0.6B decode vs llama.cpp on the T4 (needs internet: phone-verified account)
# Needs the kaggle CLI with ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY).
# ACC overrides the accelerator (default NvidiaTeslaT4; P100 is retired on Kaggle).
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-probe}
ACC=${ACC:-NvidiaTeslaT4}
# Kaggle username: env, kaggle.json (either location) or what the CLI reports (token logins)
USER_=${KAGGLE_USERNAME:-}
# newer token logins: token in ~/.kaggle/access_token, username kept in ~/band/kaggle/user
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -f ~/.kaggle/access_token ]; then
  KAGGLE_API_TOKEN=$(tr -d ' \n' < ~/.kaggle/access_token); export KAGGLE_API_TOKEN
fi
[ -z "$USER_" ] && [ -f ~/band/kaggle/user ] && USER_=$(tr -d ' \n' < ~/band/kaggle/user)
for f in ~/.kaggle/kaggle.json ~/.config/kaggle/kaggle.json; do
  [ -z "$USER_" ] && [ -f "$f" ] && USER_=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("username",""))' "$f")
done
[ -n "$USER_" ] || USER_=$(kaggle config view 2>/dev/null | sed -n 's/^- username: *//p' | head -1)
[ -n "$USER_" ] && [ "$USER_" != "None" ] || { echo "could not find your Kaggle username; rerun as KAGGLE_USERNAME=<name> $0 $*"; exit 1; }
echo "kaggle user: $USER_"
SLUG="llmasm-$WHAT"
NET=false; WAIT_MIN=30
STAGE=$(mktemp -d)
case "$WHAT" in
  probe) python3 pack.py "$STAGE/run.py" probe_entry.sh rmprobe.c ;;
  turing) python3 pack.py "$STAGE/run.py" turing_entry.sh tprobe.c smoke.ptx ids.ptx ;;
  qwen3) NET=true; WAIT_MIN=60
         python3 pack.py "$STAGE/run.py" qwen3_entry.sh nvt.h ../pascal/gguf_min.h ../pascal/qwen3_pascal.c ../pascal/detok.py ../pascal/ref_generate.py ../pascal/check_ref.py ../bonsai/compare_ids.py qwen3_kernels_sm75.cubin test_kernels_sm75.cubin ;;
  bundle) NET=true; WAIT_MIN=${WAIT_MIN_BUNDLE:-600}
         # the whole experiments/llmasm tree (tracked sources, minus sm_61 binaries and bulky data), paths kept
         FILES=$(cd .. && git ls-files pascal bonsai kaggle | grep -vE '\.(ptx|gguf)$|^bonsai/tweaks_data/|^(pascal|bonsai)/.*\.cubin$' | sed 's#.*#&=../&#')
         python3 pack.py "$STAGE/run.py" kaggle/bundle_entry.sh $FILES ;;
  v5|v6|v7) NET=true; WAIT_MIN=${WAIT_MIN_BUNDLE:-720}
         # research bundle v5 (kaggle/v5/bundle_v5.sh): same tree as "bundle", plus GIT_INFO for the manifest
         { echo "commit=$(git rev-parse HEAD)"; echo "branch=$(git rev-parse --abbrev-ref HEAD)"
           echo "dirty=$(cd .. && git status --porcelain pascal bonsai kaggle | grep -v '^??' | wc -l)"
           echo "packed_utc=$(date -u +%FT%TZ)"; echo "cubin_commit=$(git log -1 --format=%h -- bonsai_kernels_sm75.cubin)"; } > "$STAGE/GIT_INFO"
         FILES=$(cd .. && git ls-files pascal bonsai kaggle | grep -vE '\.(ptx|gguf)$|^bonsai/tweaks_data/|^(pascal|bonsai)/.*\.cubin$' | sed 's#.*#&=../&#')
         ENTRY=kaggle/v5/bundle_v5.sh; [ "$WHAT" = v7 ] || ENTRY=kaggle/v5/plan_$WHAT.sh   # bundle_v5.sh defaults to PLAN v7
         python3 pack.py "$STAGE/run.py" $ENTRY $FILES "kaggle/v5/GIT_INFO=$STAGE/GIT_INFO" ;;
  *) echo "unknown experiment $WHAT"; exit 2 ;;
esac
SZ=$(stat -c %s "$STAGE/run.py"); echo "packed script: $SZ bytes"
[ "$SZ" -lt 1000000 ] || { echo "FAILED: packed script is $SZ bytes; Kaggle refuses scripts over ~1 MB (400 Bad Request). Shrink the pack."; exit 2; }
cat > "$STAGE/kernel-metadata.json" <<J
{ "id": "$USER_/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
  "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": $NET,
  "machine_shape": "$ACC", "dataset_sources": [], "competition_sources": [], "kernel_sources": [] }
J
if kaggle kernels push --help 2>&1 | grep -q -- --accelerator; then
  PUSH_OUT=$(kaggle kernels push -p "$STAGE" --accelerator "$ACC" 2>&1) || true
else
  PUSH_OUT=$(kaggle kernels push -p "$STAGE" 2>&1) || true
fi
echo "$PUSH_OUT"
# the CLI exits 0 even when Kaggle refuses the push (e.g. "Maximum batch GPU session count of 2 reached")
if ! echo "$PUSH_OUT" | grep -q "successfully pushed"; then
  echo "FAILED: Kaggle did not accept the push (see above). Free a GPU session first: kaggle.com > Your Work > running notebooks."
  exit 2
fi
echo "pushed $USER_/$SLUG on $ACC; waiting up to $WAIT_MIN min"
done_=""
for i in $(seq 1 $((WAIT_MIN * 3))); do
  st=$(kaggle kernels status "$USER_/$SLUG" 2>&1 | tail -1); echo "  $st"
  case "$st" in *COMPLETE*|*complete*) done_=complete; break ;; *ERROR*|*CANCEL*|*error*|*cancel*) done_=failed; break ;; esac
  sleep 20
done
if [ -z "$done_" ]; then
  echo "TIMEOUT: no final state after $WAIT_MIN min (still queued or running on Kaggle)."
  echo "Fetch later: kaggle kernels status $USER_/$SLUG && kaggle kernels output $USER_/$SLUG -p $PWD/out/$SLUG"
  exit 3
fi
OUT=out/$SLUG; rm -rf "$OUT"; mkdir -p "$OUT"
if ! kaggle kernels output "$USER_/$SLUG" -p "$OUT"; then echo "FAILED: could not download the run's output"; exit 4; fi
echo "=== run $done_; output in $PWD/$OUT"; ls "$OUT"
LOG="$OUT/$WHAT.log"; case "$WHAT" in v5|v6|v7) LOG="$OUT/v5/REPORT.md";; esac
if [ ! -s "$LOG" ]; then
  echo "FAILED: $LOG missing or empty; Kaggle's own log follows if present"
  { cat "$OUT"/*.log 2>/dev/null | tail -120; } || true
  exit 5
fi
cat "$LOG"
[ "$done_" = complete ] || { echo "Kaggle reports the run failed"; exit 6; }
