#!/bin/bash
# Server mode, one bundled run (~25 min; no sudo, no downloads). Writes serve_runs/<time>/run.log and prints a
# summary at the end. Steps:
#   0  CPU self-test of serve.py against a protocol emulator (no GPU)
#   1  engine checks (serve_check.py): ids vs the proven MTP engine (bonsai_pascal), host-sampled path = GPU
#      greedy, batched prefill (pipeline thread) = 4-column prompt passes on 2K tokens,
#      prompt reuse (checkpoint, live cache) = cold runs
#   2  llama-server (same Q2_0 model, --jinja, ctx 16K): tokenizer, template, 3 greedy chats, needles ~4K/8K/15K
#   3  serve.py (MTP, ctx 16K): the same requests + streaming, JSON schema, seeded sampling, multi-turn reuse
#   3b serve.py at LONG_CTX (48K): needle at ~45K tokens (ours only), GPU memory
#   4  compare (PASS/FAIL lines + speed table)
#   5  the coding-agent harness (roman numerals task, 5 min cap) pointed at serve.py   (AGENT=0 skips)
# Env: ENGINE_ONLY=1 (steps 0-1 only), MODEL, MTP, CTX (32768), NEEDLES ("4000 8000 15000 30000"),
#      LONG_CTX (49152; 0 skips 3b), LONG_NEEDLES ("45000"), AGENT (1), SKIP_LLAMA=1 (reuse the last llama json)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
CTX=${CTX:-32768}; NEEDLES=${NEEDLES:-"4000 8000 15000 30000"}; LONG_CTX=${LONG_CTX:-49152}; LONG_NEEDLES=${LONG_NEEDLES:-"45000"}; AGENT=${AGENT:-1}; PORT=${PORT:-8099}; LPORT=${LPORT:-8191}
OUT="$HERE/serve_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
wait_http() { for i in $(seq 1 ${2:-360}); do curl -sf "$1/health" >/dev/null && return 0; sleep 0.5; done; return 1; }
echo "== run_serve.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
python3 -c 'import jinja2; print("jinja2", jinja2.__version__)' 2>/dev/null || echo "jinja2 not installed: serve.py uses its built-in template"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "FAIL missing $f"; exit 1; }; done

echo; echo "== 0. CPU self-test of serve.py"
bash "$HERE/serve_selftest/run.sh" | sed 's/^/selftest: /; s/^selftest: FAIL/FAIL selftest:/'

. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "FAIL build bonsai_serve"; exit 1; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || { echo "FAIL build bonsai_pascal"; exit 1; }

echo; echo "== 1. engine checks"
TOKS=$(cd "$HERE" && python3 -c '
import sys, serve
tok = serve.Tokenizer(serve.gguf_meta(sys.argv[1]))
msgs = [{"role": "user", "content": "Here is a short story opening. Continue it for a few paragraphs, keeping the tone.\n\n"
         "The lighthouse keeper had not spoken to anyone in eleven days when the boat appeared. It came out of the fog "
         "without a sound, its sail patched with what looked like a theatre curtain, red velvet faded to the colour of "
         "old brick. A girl of perhaps twelve sat at the tiller, and beside her, wrapped in oilskins, a dog with one ear. "
         "She did not wave. She did not call out. She simply steered toward the rocks below the light as if she had been "
         "doing it all her life, and when the hull scraped the shingle she jumped down into the shallows and began to haul "
         "the boat up the beach by herself."}]
print(",".join(map(str, tok.encode(serve.render_fallback(msgs, enable_thinking=False)))))' "$MODEL")
echo "engine-check prompt: $(echo "$TOKS" | tr ',' '\n' | wc -l) tokens"
BONSAI_MTP="$MTP" BONSAI_ND=2 timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 64 1024 > "$OUT/ref_mtp.log" 2>&1
REF=$(grep generated: "$OUT/ref_mtp.log" | sed 's/.*generated: //')
[ -n "$REF" ] && echo "reference (bonsai_pascal MTP): $(grep -m1 'MTP decode' "$OUT/ref_mtp.log")" || { echo "FAIL reference run (bonsai_pascal MTP):"; tail -3 "$OUT/ref_mtp.log"; }
timeout 1200 python3 "$HERE/serve_check.py" --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --toks "$TOKS" ${REF:+--ref-ids "$REF"} 2>&1 | tee "$OUT/engine_check.log" | grep -vE '^  engine: \[nvp\]'
ENGINE_RC=${PIPESTATUS[0]}; [ "$ENGINE_RC" = 0 ] || grep -q '^FAIL' "$OUT/engine_check.log" || echo "FAIL engine checks exited with $ENGINE_RC"

if [ -n "$ENGINE_ONLY" ]; then echo "ENGINE_ONLY: steps 2-5 skipped"; AGENT=0
elif [ -z "$SKIP_LLAMA" ]; then
  echo; echo "== 2. llama-server reference (same model)"
  SRV=$(tool llama-server)
  if [ -n "$SRV" ]; then
    gpu_wait
    "$SRV" -m "$MODEL" -ngl 99 -np 1 -c "$CTX" --jinja --host 127.0.0.1 --port $LPORT > "$OUT/llama_server.log" 2>&1 & LP=$!
    if wait_http http://127.0.0.1:$LPORT 600; then
      (cd "$HERE" && timeout 1800 python3 serve_compare.py collect --url http://127.0.0.1:$LPORT --model "$MODEL" --out "$OUT/llama.json" --needles $NEEDLES)
    else echo "FAIL llama-server did not start:"; tail -5 "$OUT/llama_server.log"; fi
    [ -f "$OUT/llama.json" ] || echo "FAIL no llama-server results"
    kill $LP 2>/dev/null; wait $LP 2>/dev/null; sleep 3
  else echo "FAIL no llama-server found for the reference"; fi
else
  last=$(ls -t "$HERE"/serve_runs/*/llama.json 2>/dev/null | head -1); [ -n "$last" ] && cp "$last" "$OUT/llama.json" && echo "reusing $last"
fi

if [ -z "$ENGINE_ONLY" ]; then
echo; echo "== 3. serve.py (MTP, ctx $CTX)"
gpu_wait
python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --port $PORT > "$OUT/serve.log" 2>&1 & SP=$!
if wait_http http://127.0.0.1:$PORT 600; then
  grep -E 'buffers|weights uploaded|engine ready|template' "$OUT/serve.log" | sed 's/^/serve: /'
  (cd "$HERE" && timeout 2400 python3 serve_compare.py collect --url http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT/ours.json" --ours --needles $NEEDLES) ||
    echo "FAIL collecting from serve.py (exit $?)"
else echo "FAIL serve.py did not start:"; tail -15 "$OUT/serve.log"; fi
kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3
grep -E 'FAIL|Traceback|engine error' "$OUT/serve.log" | head -5 | sed 's/^/FAIL serve.log: /'
if [ "$LONG_CTX" != 0 ]; then
  echo; echo "== 3b. serve.py at ctx $LONG_CTX: needles $LONG_NEEDLES"
  gpu_wait
  python3 "$HERE/serve.py" --model "$MODEL" --mtp "$MTP" --ctx "$LONG_CTX" --port $PORT > "$OUT/serve_long.log" 2>&1 & SP=$!
  if wait_http http://127.0.0.1:$PORT 600; then
    grep -E 'buffers' "$OUT/serve_long.log" | sed 's/^/serve (long ctx): /'
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/INFO GPU memory used, total at ctx '"$LONG_CTX"': /'
    (cd "$HERE" && timeout 2400 python3 serve_compare.py collect --url http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT/ours_long.json" --ours \
       --only-needles --ctx-label "$LONG_CTX" --needles $LONG_NEEDLES) || echo "FAIL long-context needles (exit $?)"
  else echo "FAIL serve.py at ctx $LONG_CTX did not start:"; tail -15 "$OUT/serve_long.log"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3
  grep -E 'FAIL|Traceback|engine error' "$OUT/serve_long.log" | head -5 | sed 's/^/FAIL serve_long.log: /'
fi

echo; echo "== 4. compare"
COMPARE_RC=1
[ -f "$OUT/ours.json" ] && [ -f "$OUT/llama.json" ] && { (cd "$HERE" && python3 serve_compare.py compare "$OUT/llama.json" "$OUT/ours.json"); COMPARE_RC=$?; }
[ -f "$OUT/ours.json" ] || echo "FAIL no serve.py results to compare"
fi

if [ "$AGENT" = 1 ]; then
  echo; echo "== 5. coding-agent harness against serve.py (roman, 5 min cap)"
  AG="$OUT/agent_src"; mkdir -p "$AG"
  TOP=$(git -C "$HERE" rev-parse --show-toplevel)
  if git -C "$TOP" fetch -q origin claude/project-thread-fzpnnk 2>/dev/null && git -C "$TOP" archive FETCH_HEAD experiments/agent | tar -x -C "$AG"; then
    gpu_wait
    BONSAI_MODEL="$MODEL" BONSAI_MTP="$MTP" timeout 900 python3 "$AG/experiments/agent/agent_bench.py" --bin "$HERE/llama_compat" \
      --out "$OUT/agent" --models "$MTP" --tag serve-9b-mtp --tasks roman --max-task-s 300 --max-tokens 3000 --ctx "$CTX" 2>&1 | tail -6
    grep -q '"finished": "server error' "$OUT/agent/runs.jsonl" 2>/dev/null && echo "FAIL agent harness: server error (see $OUT/agent)"
    [ -f "$OUT/agent/runs.jsonl" ] || echo "FAIL agent harness produced no result"
  else echo "FAIL could not fetch the agent harness (branch claude/project-thread-fzpnnk)"; fi
fi

NF=$(grep -c '^FAIL' "$OUT/run.log"); NP=$(grep -c '^PASS' "$OUT/run.log")   # count before the summary repeats the lines
echo; echo "===== SUMMARY (paste back from here) ====="
grep -hE '^(PASS|FAIL|INFO)|^serve.*buffers|^prompt [0-9]+ tokens cold|^selftest: (ALL|SOME)|ENGINE CHECKS|SERVER COMPARE|^greedy:|^host-picked|^prompt [0-9]+ tokens|reference \(bonsai' "$OUT/run.log" | head -80
python3 - "$OUT/run.log" <<'EOF'
import re, sys
s = open(sys.argv[1]).read()
i = s.find("speed (tok/s)")
if i >= 0: print(s[i:s.find("SERVER COMPARE", i)].rstrip()[:2500])
EOF
grep -E 'hidden (PASS|FAIL)|gen_tok_s' "$OUT/run.log" | tail -2
echo "RESULT: $([ "$NF" = 0 ] && echo PASS || echo FAIL) ($NP checks passed, $NF failed)   full log: $OUT/run.log"
exit $([ "$NF" = 0 ] && echo 0 || echo 1)
