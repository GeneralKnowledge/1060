#!/usr/bin/env bash
# Newer small models, quality screen (thread "Audit newer small models for the 1060"): MiniCPM5-2B and Granite 4.2 3B
# (official Q4_K_M GGUFs, stock llama.cpp b12021 llama-server) against Bonsai-2-9B Q2_0 on our engine (arm K0), on the
# same frozen capability items, prompts, token caps and concurrency (8 requests at a time, 4096 tokens each, greedy,
# thinking off). Default tasks: gsm8k, mbppplus, ifeval, zebra, core tier (460 items).
# Estimated ~60-75 min: downloads 3.8 GB, K0 ~15 min, each candidate ~15-25 min.
#
#   experiments/capability/run_newmodels.sh
#   CANDIDATES=minicpm5 TASKS=gsm8k SKIP_K0=1 experiments/capability/run_newmodels.sh     # a smaller check
#
# Env: CANDIDATES (minicpm5 granite), TASKS, TIER (core), NP (8), SLOT_CTX (4096), MODELS_DIR (~/1060/models/candidates),
# LLAMA_SERVER (path; default: the stock b12021 build under ~/1060/backends/builds), SKIP_K0=1, RUN (resume).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BON="$ROOT/experiments/llmasm/bonsai"
TS=$(date -u +%Y%m%dT%H%M%SZ)
export RUN="${RUN:-nm-$TS}"
OUT="$HERE/runs/$RUN"; PRIV="$HOME/capability-private/$RUN"
CACHE="${CACHE:-$HOME/capability-cache}"; PY="$CACHE/venv/bin/python"
CANDIDATES="${CANDIDATES:-minicpm5 granite}"
TASKS="${TASKS:-gsm8k,mbppplus,ifeval,zebra}"; TIER="${TIER:-core}"; NP="${NP:-8}"; SLOT_CTX="${SLOT_CTX:-4096}"
MODELS_DIR="${MODELS_DIR:-$HOME/1060/models/candidates}"
PORT="${PORT:-8198}"; URL="http://127.0.0.1:$PORT"
mkdir -p "$OUT" "$PRIV" "$MODELS_DIR"
FAILS=0

# ---- control arm K0 on our engine (also sets up the venv and the frozen items)
if [ -z "${SKIP_K0:-}" ]; then
  echo "##### K0 control (run_capability.sh, tasks $TASKS)"
  ARMS=K0 TIER="$TIER" AGENTS="$NP" AGENT_CTX="$SLOT_CTX" LIMIT_TASKS="$TASKS" PRIVATE="$PRIV" \
    "$HERE/run_capability.sh" > "$OUT/k0_bundle.log" 2>&1 || FAILS=$((FAILS + 1))
  grep -E "RESULT|arm K0:" "$OUT/k0_bundle.log" | tail -3
fi
exec > >(tee -a "$OUT/newmodels.log") 2>&1
echo "== run_newmodels.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) candidates '$CANDIDATES' tasks $TASKS"
[ -x "$PY" ] && [ -d "$CACHE/items" ] || { echo "RESULT: FAIL (no venv/items: run without SKIP_K0 once)"; exit 2; }
export CAP_IFEVAL_DIR="$CACHE/ifeval_code"

# ---- stock llama-server (b12021 = 7bd18083 supports minicpm5 and granite; checked in the source)
if [ -z "${LLAMA_SERVER:-}" ]; then
  for s in "$HOME"/1060/backends/builds/*/spec.json; do
    grep -q 7bd18083082126c08d375cefaa6a5aa1c170ecde "$s" 2>/dev/null && grep -q '"patches": \[\]' "$s" && \
      [ -x "$(dirname "$s")/build/bin/llama-server" ] && { LLAMA_SERVER="$(dirname "$s")/build/bin/llama-server"; break; }
  done
fi
[ -x "${LLAMA_SERVER:-}" ] || { echo "RESULT: FAIL (stock b12021 llama-server not found; set LLAMA_SERVER)"; exit 2; }
BIN="$(dirname "$LLAMA_SERVER")"
echo "llama-server: $LLAMA_SERVER ($("$LLAMA_SERVER" --version 2>&1 | grep -m1 -i version))"

# ---- candidates: name repo revision file size sha256
declare -A SPEC=(
  [minicpm5]="openbmb/MiniCPM5-2B-GGUF 8ad02b786ab81e33d465e1c80562640c55ab2877 MiniCPM5-2B-Q4_K_M.gguf 1561318368 ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd"
  [granite]="ibm-granite/granite-4.2-3b-GGUF c40945d71cd90f249a56985e8155551a9188dc30 granite-4.2-3b-Q4_K_M.gguf 2244011552 e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5"
)
fetch() {   # repo rev file size sha -> path
  local repo=$1 rev=$2 file=$3 size=$4 sha=$5 p="$MODELS_DIR/$3"
  if [ ! -f "$p" ] || [ "$(stat -c %s "$p")" != "$size" ]; then
    echo "downloading $repo/$file ($((size / 1048576)) MiB)" >&2
    curl -fL --retry 4 -C - -o "$p.part" "https://huggingface.co/$repo/resolve/$rev/$file" >&2 && mv "$p.part" "$p" || return 1
  fi
  [ "$(sha256sum "$p" | cut -d' ' -f1)" = "$sha" ] || { echo "sha256 mismatch for $p" >&2; return 1; }
  echo "$p"
}

source "$BON/gpu_wait.sh"
SP=; SMI=
stop() { [ -n "$SP" ] && { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }; SP=; [ -n "$SMI" ] && kill $SMI 2>/dev/null; SMI=; sleep 2; }
trap stop EXIT
for c in $CANDIDATES; do
  [ -n "${SPEC[$c]:-}" ] || { echo "unknown candidate $c"; FAILS=$((FAILS + 1)); continue; }
  read -r repo rev file size sha <<< "${SPEC[$c]}"
  M=$(fetch "$repo" "$rev" "$file" "$size" "$sha") || { echo "candidate $c: download failed"; FAILS=$((FAILS + 1)); continue; }
  arm="$c-q4km"
  gpu_wait
  echo "##### $arm: llama-bench tg128/pp512 $(date -u +%H:%M:%S)"
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o md 2>/dev/null | tail -3 | tee "$OUT/bench_$arm.md"
  echo "##### $arm: llama-server np $NP x $SLOT_CTX $(date -u +%H:%M:%S)"
  log="$PRIV/server_$arm.log"
  "$LLAMA_SERVER" -m "$M" -ngl 99 --flash-attn on -c $((NP * SLOT_CTX)) -np "$NP" --jinja --host 127.0.0.1 --port "$PORT" \
    > "$log" 2>&1 & SP=$!
  ok=
  for i in $(seq 1 300); do curl -sf "$URL/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ -z "$ok" ] && { echo "$arm: server did not start"; tail -20 "$log"; FAILS=$((FAILS + 1)); stop; continue; }
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 5000 \
    > "$OUT/gpu_$arm.csv" 2>/dev/null & SMI=$!
  "$PY" "$HERE/eval_capability.py" run --url "$URL" --arm "$arm" --items "$CACHE/items" --tier "$TIER" --tasks "$TASKS" \
    --private "$PRIV" --out "$OUT" --np "$NP" --note "llama-server b12021 $file -np $NP -c $((NP * SLOT_CTX)) fa on" || FAILS=$((FAILS + 1))
  echo "$arm peak VRAM MiB: $(cut -d, -f2 "$OUT/gpu_$arm.csv" | tr -dc '0-9\n' | sort -n | tail -1)  max temp: $(cut -d, -f5 "$OUT/gpu_$arm.csv" | sort -n | tail -1)"
  stop
done

echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "run: $OUT (replies: $PRIV)"
for f in "$OUT"/bench_*.md; do [ -f "$f" ] && { echo "$(basename "$f")"; cat "$f"; }; done
"$PY" "$HERE/eval_capability.py" summarize --out "$OUT" --ref K0 >/dev/null && cat "$OUT/SUMMARY.md"
"$PY" -I - "$OUT" <<'PYEOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
print("\nverified answers per minute (correct / generation wall time; 8 requests in flight):")
for g in sorted(out.glob("graded_*.jsonl")):
    arm = g.stem[len("graded_"):]
    rows = [json.loads(l) for l in open(g)]
    meta = json.loads((out / f"meta_{arm}.json").read_text())
    ok = sum(r["ok"] for r in rows); tok = sum(r["completion_tokens"] for r in rows); w = meta.get("gen_wall_s") or 0
    trunc = sum(r["finish"] == "length" for r in rows)
    print(f"  {arm:16s} {ok}/{len(rows)} correct, {tok / max(len(rows), 1):.0f} tok/answer, {trunc} truncated, "
          f"wall {w / 60:.1f} min, {ok / (w / 60) if w else 0:.1f} correct/min, {tok / w if w else 0:.0f} tok/s aggregate")
PYEOF
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS)") (out $OUT)"
