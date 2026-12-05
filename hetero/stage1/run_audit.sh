#!/bin/bash
# GPU performance audit of the PR 21 engine (bonsai_pascal) on one model. ~6-8 min, GPU must be free.
#  1. per-kernel GPU timeline of a decode token (BONSAI_PROFILE, run_profile.sh)
#  2. synchronisation variants of the token pushbuffer (BONSAI_PB_VARIANT, prof.h): decode tok/s and
#     whether the generated token ids still match the unpatched run
#  3. prefill / time to first token: 5- and 256-token prompts on the engine vs llama.cpp pp256
#  4. load time (weights upload, warm page cache)
# Writes hetero/results/stage1/<UTC>-audit/. No sudo, no settings changed.
#   MODEL=... (default Bonsai 9B Q2_0)  FORCE=1 ignore busy GPU
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
NAME=$(basename "$MODEL" .gguf)
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)-audit"; mkdir -p "$OUT"
# nvidia-smi misses the no-libcuda engines (they open /dev/nvidia0 directly), so also pgrep them
busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f '(^|/)(bonsai_pascal|q2_bench|qwen3_pascal|ptq1_bench[0-9]*|tprobe|test-backend-ops|llama-server|llama-bench|llama-cli|llama-perplexity|llama-completion)( |$)' >/dev/null; }
n=0; while busy && [ -z "${FORCE:-}" ]; do [ $n -ge 45 ] && { echo "GPU still busy after 45 min"; exit 1; }; echo "GPU busy, waiting 60 s"; pgrep -af '(^|/)(bonsai_pascal|q2_bench|qwen3_pascal|ptq1_bench[0-9]*|tprobe|test-backend-ops|llama-[a-z]+)( |$)' | head -3; sleep 60; n=$((n+1)); done
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
TOKS="760,6511,314,9338,369"
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5; }

echo "== 1. per-kernel profile"
MODELS="$MODEL" FORCE=1 "$HERE/run_profile.sh" | tail -40

echo "== 2. synchronisation variants (BONSAI_REPEAT=3, 64 tokens; tok/s of runs 2-3)"
run_variant() {  # $1 variant, $2 only-kernels
  local log="$OUT/variant-${1:-baseline}${2:+-$2}.log"
  BONSAI_PB_VARIANT="$1" BONSAI_PB_NOWFI_KERNELS="$2" BONSAI_REPEAT=3 timeout 300 \
    "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$TOKS" 64 1024 > "$log" 2>&1
  local rc=$?
  local tps=$(grep -oP 'run [23]: decode .*?\(\K[0-9.]+(?= tok/s)' "$log" | sort -n | tail -1)
  local ids=$(grep 'generated:' "$log" | sed 's/.*generated: //')
  local same=$(grep -o 'token ids [a-zA-Z ]*' "$log")
  echo "${1:-baseline}|${2:-all}|$rc|${tps:-?}|$ids|$same"
}
printf "%s\n" "variant|only after|exit|decode tok/s|ids|repeat check" > "$OUT/variants.psv"
BASE=$(run_variant "" ""); echo "$BASE" >> "$OUT/variants.psv"; BASE_IDS=$(echo "$BASE" | cut -d'|' -f5)
for V in noconstinv nodatainv noconstinv,nodatainv nowfi nowfi,noconstinv; do
  [ -n "$(xid)" ] && { echo "Xid seen, stopping variants"; xid; break; }
  R=$(run_variant "$V" ""); echo "$R" >> "$OUT/variants.psv"
done
# wait removal only after the small kernels whose consumer reads what the GEMV wrote anyway
R=$(run_variant nowfi "k_prep"); echo "$R" >> "$OUT/variants.psv"
python3 - "$OUT/variants.psv" "$BASE_IDS" <<'PY' | tee "$OUT/variants.md"
import sys
rows=[l.rstrip("\n").split("|") for l in open(sys.argv[1])][1:]
base=sys.argv[2]; b=rows[0][3]
print("| variant | waits removed after | exit | decode tok/s | vs baseline | same 64 ids as baseline |\n|---|---|---:|---:|---:|---|")
for v,only,rc,tps,ids,rep in rows:
    try: d=f"{float(tps)/float(b)-1:+.1%}"
    except ValueError: d="?"
    print(f"| {v} | {only} | {rc} | {tps} | {d} | {'yes' if ids==base and ids else 'NO'} |")
PY
xid

echo "== 3. prefill / time to first token"
LONG=$(python3 -c "t='$TOKS'.split(','); print(','.join((t*60)[:256]))")
for P in "$TOKS" "$LONG"; do
  n=$(echo "$P" | tr ',' '\n' | wc -l)
  timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P" 8 1024 2>&1 | grep -E 'uploaded|run 1: prompt' | sed "s/^/[$n-token prompt] /" | tee -a "$OUT/prefill.txt"
done
BENCH=""; for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/llama-bench" ] && { BENCH="$d/llama-bench"; break; }; done
[ -n "$BENCH" ] && "$BENCH" -m "$MODEL" -ngl 99 -p 5,256 -n 0 -r 3 -o md 2>/dev/null | tee -a "$OUT/prefill.txt"
xid
echo "results in $OUT"
