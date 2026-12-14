#!/bin/bash
# UIO bundle 1 (thread "Build model-agnostic inference optimisations"), ~50-65 min. One GPU job at a time.
#   spf    shared prefill on Bonsai-9B: CPU self-tests, build, spf_bench.py 16 agents (W1-W4 x solo/independent/follow/spf,
#          then follow/spf again with shared-tile attention)                               ~30-40 min
#   stage0 Qwen3-1.7B BF16 reference on stock llama.cpp (download 3.4 GB once)            ~15-25 min
# PARTS="spf stage0" (default both). Out: ~/uio-runs/<part>-<UTC>/ ; prints each part's summary.
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
PARTS=${PARTS:-"spf stage0"}
mkdir -p ~/uio-runs; RC=0
echo "== run_uio1.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) parts: $PARTS"
for part in $PARTS; do
  case $part in
  spf)
    OUT=~/uio-runs/spf-$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"
    ( set -o pipefail
      echo "== spf: CPU self-tests"
      "$HERE/spf_selftest/run.sh" | tail -3 || exit 11
      T=$(mktemp -d); python3 "$B/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
      timeout 300 python3 "$B/spf_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 10 --ctx 8192 --engine "python3 $B/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest spf_bench: /' || exit 12
      rm -rf "$T"
      [ -f "$MODEL" ] || { echo "missing $MODEL"; exit 13; }
      . "$B/gpu_wait.sh"; gpu_wait
      echo "== spf: build"
      gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || exit 14
      echo "== spf: spf_bench 16 agents x 4K"
      timeout 4200 python3 "$B/spf_bench.py" --model "$MODEL" --agents 16 --ctx 4096 --gen 64 --shatt ) > "$OUT/run.log" 2>&1
    r=$?; [ $r != 0 ] && RC=1
    echo "== spf (rc $r, log $OUT/run.log)"; sed -n '/^== summary/,$p' "$OUT/run.log"; grep -E "^  CHECK|^RESULT|FAIL" "$OUT/run.log" | tail -20 ;;
  stage0)
    OUT=~/uio-runs/stage0-$(date -u +%Y%m%dT%H%MZ) "$HERE/qwen3_17b/run_stage0.sh" > /dev/null 2>&1; r=$?; [ $r != 0 ] && RC=1
    d=$(ls -td ~/uio-runs/stage0-*/ | head -1)
    echo "== stage0 (rc $r, log ${d}run.log)"; sed -n '/^== 2\./,$p' "${d}run.log" | grep -vE "^\s*$" | head -80 ;;
  esac
done
echo "UIO1 DONE rc $RC"
exit $RC
