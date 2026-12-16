#!/bin/bash
# UIO bundle 2 (user review 2026-12-13 18:31Z), ~70-80 min. One GPU job at a time.
#   prefill  Track B: Qwen3-1.7B BF16 batched prefill (identity vs token by token, speed at 512 / 2000 tokens),
#            upload cold vs warm, stock llama.cpp pp/tg + llama-batched-bench 1/4/8   (qwen3_17b/run_prefill.sh) ~35-45 min
#   ladder   Track A: shared prefill on Bonsai-9B, agent ladder 1/2/4/8 (W1 flat + W4 no-overlap guard), then 16 agents
#            W5 staggered arrivals + W6 staggered nested (saved-entry lifetime / slot competition)      ~30-35 min
# PARTS="prefill ladder" (default both). Out: ~/uio-runs/<part>-<UTC>/ ; prints each part's summary.
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
PARTS=${PARTS:-"prefill ladder"}
mkdir -p ~/uio-runs; RC=0
echo "== run_uio2.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) parts: $PARTS"
for part in $PARTS; do
  case $part in
  prefill)
    OUT=~/uio-runs/prefill-$(date -u +%Y%m%dT%H%MZ) "$HERE/qwen3_17b/run_prefill.sh" > /dev/null 2>&1; r=$?; [ $r != 0 ] && RC=1
    d=$(ls -td ~/uio-runs/prefill-*/ | head -1)
    echo "== prefill (rc $r, log ${d}run.log)"; grep -vE "^\s*$" "${d}run.log" | head -120 ;;
  ladder)
    OUT=~/uio-runs/ladder-$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"
    ( set -o pipefail
      echo "== ladder: CPU self-tests"
      "$HERE/spf_selftest/run.sh" | tail -3 || exit 11
      [ -f "$MODEL" ] || { echo "missing $MODEL"; exit 13; }
      . "$B/gpu_wait.sh"; gpu_wait
      gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || exit 14
      for n in 1 2 4 8; do
        echo "== ladder: $n agents (W1 flat, W4 no overlap)"
        timeout 2400 python3 "$B/spf_bench.py" --model "$MODEL" --agents $n --ctx 4096 --gen 64 --parts "W1 W4" --refs "$OUT/refs.json" || exit 20
      done
      echo "== ladder: 16 agents (W5 staggered, W6 staggered nested)"
      timeout 3600 python3 "$B/spf_bench.py" --model "$MODEL" --agents 16 --ctx 4096 --gen 64 --parts "W5 W6" --refs "$OUT/refs.json" || exit 21
    ) > "$OUT/run.log" 2>&1
    r=$?; [ $r != 0 ] && RC=1
    echo "== ladder (rc $r, log $OUT/run.log)"
    awk '/^== ladder/ || /^  CHECK/ || /guard/ {print; next} /^== summary/ {s=1} s {print} /^RESULT/ {s=0}' "$OUT/run.log" | tail -80 ;;
  esac
done
echo "UIO2 DONE rc $RC"
exit $RC
