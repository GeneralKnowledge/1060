#!/bin/bash
# Push a packed llm.asm experiment to Kaggle as a private GPU script, wait, fetch output.
#   ./run_kaggle.sh probe            # step K1: can the container talk to RM directly?
#   ./run_kaggle.sh turing           # step K2: launch raw sm_75 kernels (smoke + ntid/nctaid discovery)
#   ./run_kaggle.sh bundle           # Qwen3 checks + Bonsai-9B (and MTP) vs llama.cpp on the T4, one queued run (~2 h on the GPU: Qwen3, Bonsai-9B, MTP, server, T4 tuning, Bonsai-27B)
#   ./run_kaggle.sh v6               # bundle v6: Turing tensor-core prefill GEMM (bit-identity, TTFT A/B, server vs llama-server) + v5 reruns (~2.5 h)
#   ./run_kaggle.sh v11              # CCI gate (STA + variable-width tiles, split classes) on GPU 0, then G0 (Qwen4 distillation) on both T4s, ~9-10 h
#   ./run_kaggle.sh v8               # port check v8: today's engine ideas on Turing (both T4s, ~5-6 h); RESUME=out/llmasm-v8 reruns only what did not pass; ONLY='^(a|b)$' names experiments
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
NET=false; WAIT_MIN=30; DATASETS=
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
  v5|v6|v7|v8|v11) NET=true; WAIT_MIN=${WAIT_MIN_BUNDLE:-720}
         # research bundle v5 (kaggle/v5/bundle_v5.sh): same tree as "bundle", plus GIT_INFO for the manifest
         { echo "commit=$(git rev-parse HEAD)"; echo "branch=$(git rev-parse --abbrev-ref HEAD)"
           echo "dirty=$(cd .. && git status --porcelain pascal bonsai kaggle | grep -v '^??' | wc -l)"
           echo "packed_utc=$(date -u +%FT%TZ)"; echo "cubin_commit=$(git log -1 --format=%h -- bonsai_kernels_sm75.cubin)"; } > "$STAGE/GIT_INFO"
         FILES=$(cd .. && git ls-files pascal bonsai kaggle | grep -vE '\.(ptx|gguf)$|^bonsai/tweaks_data/|^(pascal|bonsai)/.*\.cubin$' | sed 's#.*#&=../&#')
         EXTRA_FILES=""
         if [ "$WHAT" = v8 ] || [ "$WHAT" = v11 ]; then
           # before anything goes to Kaggle: the Turing runtime's loader must accept the sm_75 cubins (CPU only)
           gcc -O1 -Wall -Wno-unused-function -DRUNTIME='"nvt.h"' -I. -o "$STAGE/load_check" load_check.c -lm \
             && "$STAGE/load_check" bonsai_kernels_sm75.cubin qwen3_kernels_sm75.cubin test_kernels_sm75.cubin | tail -4 \
             || { echo "FAILED: load_check refuses the sm_75 cubins; not pushing"; exit 2; }
           # v8 builds its sm_75 cubins on Kaggle (5.6 MB, over the 1 MB script limit) and repacks the 9B to PTQ1_0 there
           FILES=$(echo "$FILES" | tr ' ' '\n' | grep -vE '^kaggle/.*\.cubin=|^bonsai/ra_gate/|^bonsai/serve_results/|^bonsai/kvq_corpus/' | tr '\n' ' ')
           EXTRA_FILES="littlebit/ternary_repack.py=../../littlebit/ternary_repack.py littlebit/lbprep.py=../../littlebit/lbprep.py"
           if [ -n "${ONLY:-}" ]; then     # ONLY='^(a_qwen3|w_table)$': run just these (the rest are SKIPPED)
             echo "only: ONLY=$ONLY"; echo "$ONLY" > "$STAGE/ONLY"; EXTRA_FILES="$EXTRA_FILES kaggle/v5/ONLY=$STAGE/ONLY"
           elif [ -n "${RESUME:-}" ]; then   # rerun only the experiments that did not pass in the last output
             ONLY_=$(python3 -c 'import glob,json,sys; n=[json.load(open(f)) for f in glob.glob(sys.argv[1]+"/v5/gpu*/*/status.json")]; print("^(" + "|".join(sorted(x["name"] for x in n if x.get("status")!="PASS")) + ")$")' "$RESUME")
             echo "resume: ONLY=$ONLY_"; echo "$ONLY_" > "$STAGE/ONLY"; EXTRA_FILES="$EXTRA_FILES kaggle/v5/ONLY=$STAGE/ONLY"
           fi
         fi
         if [ "$WHAT" = v8 ]; then
           # the K/V-cache test texts (PG19 books, 0.84 MB of xz) would push the script over 1 MB: they go in a private
           # Kaggle dataset, created once and versioned when they change; the bundle finds them under /kaggle/input
           DS=$USER_/llmasm-kvq-corpus; DSD=$(mktemp -d); cp ../bonsai/kvq_corpus/*.txt.xz "$DSD/"
           printf '{ "title": "llmasm-kvq-corpus", "id": "%s", "licenses": [{"name": "CC0-1.0"}] }\n' "$DS" > "$DSD/dataset-metadata.json"
           SUM=$(cat "$DSD"/*.txt.xz | sha256sum | cut -c1-16)
           if kaggle datasets files "$DS" >/dev/null 2>&1; then
             [ "$(cat ~/.kaggle/llmasm-kvq-corpus.sum 2>/dev/null)" = "$SUM" ] || kaggle datasets version -p "$DSD" -m "corpus $SUM" -q
           else kaggle datasets create -p "$DSD" -q; fi
           echo "$SUM" > ~/.kaggle/llmasm-kvq-corpus.sum 2>/dev/null || true
           for i in $(seq 1 60); do st=$(kaggle datasets status "$DS" 2>&1 | tail -1); case "$st" in *ready*) break;; esac; sleep 10; done
           echo "dataset $DS: $st"; DATASETS="\"$DS\""
         fi
         if [ "$WHAT" = v11 ]; then   # + the Qwen4 distillation G0 run (experiments/distil-q4/g0), which runs after our lane
           [ -f ../../distil-q4/g0/g0_entry.sh ] || { echo "FAILED: experiments/distil-q4/g0/g0_entry.sh missing"; exit 2; }
           for f in $(cd ../../distil-q4/g0 && git ls-files | grep -vE '^(pack\.py|run_kaggle\.sh|README\.md|\.gitignore)$'); do
             EXTRA_FILES="$EXTRA_FILES distil-q4/g0/$f=../../distil-q4/g0/$f"; done
         fi
         ENTRY=kaggle/v5/bundle_v5.sh; [ "$WHAT" = v8 ] || ENTRY=kaggle/v5/plan_$WHAT.sh   # bundle_v5.sh defaults to PLAN v8
         python3 pack.py "$STAGE/run.py" $ENTRY $FILES $EXTRA_FILES "kaggle/v5/GIT_INFO=$STAGE/GIT_INFO" ;;
  *) echo "unknown experiment $WHAT"; exit 2 ;;
esac
SZ=$(stat -c %s "$STAGE/run.py"); echo "packed script: $SZ bytes"
[ "$SZ" -lt 1000000 ] || { echo "FAILED: packed script is $SZ bytes; Kaggle refuses scripts over ~1 MB (400 Bad Request). Shrink the pack."; exit 2; }
cat > "$STAGE/kernel-metadata.json" <<J
{ "id": "$USER_/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
  "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": $NET,
  "machine_shape": "$ACC", "dataset_sources": [${DATASETS:-}], "competition_sources": [], "kernel_sources": [] }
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
LOG="$OUT/$WHAT.log"; case "$WHAT" in v5|v6|v7|v8|v11) LOG="$OUT/v5/REPORT.md";; esac
if [ ! -s "$LOG" ]; then
  echo "FAILED: $LOG missing or empty; Kaggle's own log follows if present"
  { cat "$OUT"/*.log 2>/dev/null | tail -120; } || true
  exit 5
fi
cat "$LOG"
[ "$done_" = complete ] || { echo "Kaggle reports the run failed"; exit 6; }
