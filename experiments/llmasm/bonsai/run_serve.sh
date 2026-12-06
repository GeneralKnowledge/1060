#!/bin/bash
# Server mode, one bundled run (~25 min; no sudo, no downloads). Writes serve_runs/<time>/run.log and prints a
# summary at the end. Steps:
#   0  CPU self-test of serve.py against a protocol emulator (no GPU)
#   1  engine checks (serve_check.py): ids vs the proven MTP engine (bonsai_pascal), host-sampled path = GPU
#      greedy, batched prefill (pipeline thread) = 4-column prompt passes on 2K tokens,
#      prompt reuse (checkpoint, live cache) = cold runs
#   2  llama-server (same Q2_0 model, --jinja, ctx 16K): tokenizer, template, 3 greedy chats, needles ~4K/8K/15K
#   3  serve.py (MTP, ctx 16K): the same requests + streaming, JSON schema, seeded sampling, multi-turn reuse
#   3a replay of the serve.py engine trace when a cached reply differs from cold: exact / near-tie / genuine
#   3b serve.py at LONG_CTX (48K): needle at ~45K tokens (ours only), GPU memory
#   4  compare (PASS/FAIL lines + speed table)
#   5  the coding-agent harness (roman numerals task, 5 min cap) pointed at serve.py   (AGENT=0 skips)
#   6  fp32 arbiter (split_arbiter.py, CPU): for each non-exact engine-check split, the pick fp32 prefers (ARBITER=0 skips)
# Two halves (~25 min each, each with its own SUMMARY.txt): ENGINE_ONLY=1 = steps 0, 1, 6; SERVER_ONLY=1 = steps 0, 2-5
# Env: ENGINE_ONLY=1 (steps 0-1 only), MODEL, MTP, CTX (32768), NEEDLES ("4000 8000 15000 30000"),
#      LONG_CTX (49152; 0 skips 3b), LONG_NEEDLES ("45000"), AGENT (1), SKIP_LLAMA=1 (reuse the last llama json)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
CTX=${CTX:-32768}; NEEDLES=${NEEDLES:-"4000 8000 15000 30000"}; LONG_CTX=${LONG_CTX:-49152}; LONG_NEEDLES=${LONG_NEEDLES:-"45000"}; AGENT=${AGENT:-1}; PORT=${PORT:-8099}; LPORT=${LPORT:-8191}
OUT="$HERE/serve_runs/$(date -u +%Y%m%dT%H%MZ)${ENGINE_ONLY:+-engine}${SERVER_ONLY:+-server}"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
# Stage results: every stage records PASS / FAIL / SKIPPED from real exit statuses; the verdict and the exit code
# come from these records (the PASS/FAIL lines of the checks are counted only for information)
STAGES=(); stage() { STAGES+=("$1:$2${3:+ ($3)}"); echo "STAGE $1: $2${3:+ ($3)}"; }
rc_stage() { if [ "$2" = 0 ]; then stage "$1" PASS; else stage "$1" FAIL "exit $2${3:+, $3}"; fi; }
wait_http() { for i in $(seq 1 ${2:-360}); do curl -sf "$1/health" >/dev/null && return 0; sleep 0.5; done; return 1; }
echo "== run_serve.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
python3 -c 'import jinja2; print("jinja2", jinja2.__version__)' 2>/dev/null || echo "jinja2 not installed: serve.py uses its built-in template"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "FAIL missing $f"; echo "RESULT: FAIL (missing model file)"; exit 1; }; done

# a tuned profile (autotune thread, ~/.local/share/bonsai/profiles) must not change these results: off when serve.py has it
PROF_ARG=$(python3 "$HERE/serve.py" --help 2>/dev/null | grep -q -- '--profile' && echo "--profile off")
echo "serve.py profile option: ${PROF_ARG:-none (serve.py has no --profile)}"
echo; echo "== 0. CPU self-test of serve.py"
bash "$HERE/serve_selftest/run.sh" | sed 's/^/selftest: /; s/^selftest: FAIL/FAIL selftest:/'
rc_stage selftest "${PIPESTATUS[0]}"

. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm && gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm
BUILD_RC=$?; rc_stage build $BUILD_RC
if [ $BUILD_RC != 0 ]; then echo "RESULT: FAIL (build failed; stages: ${STAGES[*]})"; exit 1; fi

if [ -n "$SERVER_ONLY" ]; then echo "SERVER_ONLY: step 1 (engine checks) skipped"; stage reference SKIPPED SERVER_ONLY; stage engine-checks SKIPPED SERVER_ONLY
else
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
if [ -n "$REF" ]; then echo "reference (bonsai_pascal MTP): $(grep -m1 'MTP decode' "$OUT/ref_mtp.log")"; stage reference PASS
else echo "FAIL reference run (bonsai_pascal MTP):"; tail -3 "$OUT/ref_mtp.log"; stage reference FAIL "no ids from bonsai_pascal"; fi
timeout 2400 python3 "$HERE/serve_check.py" --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --toks "$TOKS" ${REF:+--ref-ids "$REF"} --splits-out "$OUT/splits.json" 2>&1 | tee "$OUT/engine_check.log" | grep -vE '^  engine: \[nvp\]'
ENGINE_RC=${PIPESTATUS[0]}; rc_stage engine-checks "$ENGINE_RC"
fi

if [ -n "$ENGINE_ONLY" ]; then echo "ENGINE_ONLY: steps 2-5 skipped"; AGENT=0; stage llama-reference SKIPPED ENGINE_ONLY
elif [ -z "$SKIP_LLAMA" ]; then
  echo; echo "== 2. llama-server reference (same model)"
  SRV=$(tool llama-server)
  if [ -n "$SRV" ]; then
    gpu_wait
    "$SRV" -m "$MODEL" -ngl 99 -np 1 -c "$CTX" --jinja --host 127.0.0.1 --port $LPORT > "$OUT/llama_server.log" 2>&1 & LP=$!
    if wait_http http://127.0.0.1:$LPORT 600; then
      (cd "$HERE" && timeout 1800 python3 serve_compare.py collect --url http://127.0.0.1:$LPORT --model "$MODEL" --out "$OUT/llama.json" --needles $NEEDLES)
      rc_stage llama-reference $? "collect from llama-server"
    else echo "FAIL llama-server did not start:"; tail -5 "$OUT/llama_server.log"; stage llama-reference FAIL "llama-server did not start"; fi
    kill $LP 2>/dev/null; wait $LP 2>/dev/null; sleep 3
  else echo "FAIL no llama-server found for the reference"; stage llama-reference FAIL "no llama-server binary"; fi
else
  last=$(ls -t "$HERE"/serve_runs/*/llama.json 2>/dev/null | head -1)
  if [ -n "$last" ] && cp "$last" "$OUT/llama.json"; then echo "reusing $last"; stage llama-reference SKIPPED "reused $last"
  else stage llama-reference FAIL "SKIP_LLAMA set but no earlier llama.json"; fi
fi

if [ -z "$ENGINE_ONLY" ]; then
echo; echo "== 3. serve.py (MTP, ctx $CTX)"
gpu_wait
BONSAI_SERVE_TRACE="$OUT/trace.txt" python3 "$HERE/serve.py" $PROF_ARG --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --port $PORT > "$OUT/serve.log" 2>&1 & SP=$!
if wait_http http://127.0.0.1:$PORT 600; then
  grep -E 'buffers|weights uploaded|engine ready|template' "$OUT/serve.log" | sed 's/^/serve: /'
  (cd "$HERE" && timeout 2400 python3 serve_compare.py collect --url http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT/ours.json" --ours --needles $NEEDLES)
  SERVE_RC=$?
else echo "FAIL serve.py did not start:"; tail -15 "$OUT/serve.log"; SERVE_RC=start; fi
kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3
NERR=$(grep -cE 'Traceback|engine error' "$OUT/serve.log"); grep -E 'Traceback|engine error' "$OUT/serve.log" | head -5 | sed 's/^/FAIL serve.log: /'
if [ "$SERVE_RC" = 0 ] && [ "$NERR" = 0 ]; then stage serve PASS; else stage serve FAIL "collect exit $SERVE_RC, $NERR errors in serve.log"; fi
# a cached reply that differs from its cold twin (interleaved conversations): replay the engine trace into a fresh
# engine and classify each such pair with the near-tie rule (user decision 2026-12-06); genuine differences fail
if [ -f "$OUT/ours.json" ] && python3 -c 'import json,sys; sys.exit(0 if any(not m["same_as_cold"] for m in json.load(open(sys.argv[1])).get("extra",{}).get("multi",[])) else 1)' "$OUT/ours.json"; then
  echo; echo "== 3a. replay of the serve.py engine trace: cached-vs-cold differences, exact / near-tie / genuine"
  gpu_wait
  (cd "$HERE" && timeout 3600 python3 replay_trace.py --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --trace "$OUT/trace.txt") 2>&1 | grep -vE '^  engine: \[nvp\]'
  rc_stage reuse-replay "${PIPESTATUS[0]}"
else stage reuse-replay SKIPPED "every cached reply = cold"; fi
if [ "$LONG_CTX" != 0 ]; then
  echo; echo "== 3b. serve.py at ctx $LONG_CTX: needles $LONG_NEEDLES"
  gpu_wait
  python3 "$HERE/serve.py" $PROF_ARG --model "$MODEL" --mtp "$MTP" --ctx "$LONG_CTX" --port $PORT > "$OUT/serve_long.log" 2>&1 & SP=$!
  if wait_http http://127.0.0.1:$PORT 600; then
    grep -E 'buffers' "$OUT/serve_long.log" | sed 's/^/serve (long ctx): /'
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/INFO GPU memory used, total at ctx '"$LONG_CTX"': /'
    (cd "$HERE" && timeout 2400 python3 serve_compare.py collect --url http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT/ours_long.json" --ours \
       --only-needles --ctx-label "$LONG_CTX" --needles $LONG_NEEDLES)
    rc_stage long-context $? "needle not found or request failed"
  else echo "FAIL serve.py at ctx $LONG_CTX did not start:"; tail -15 "$OUT/serve_long.log"; stage long-context FAIL "serve.py did not start"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3
  grep -E 'Traceback|engine error' "$OUT/serve_long.log" | head -5 | sed 's/^/FAIL serve_long.log: /'
else stage long-context SKIPPED "LONG_CTX=0"; fi

echo; echo "== 4. compare"
if [ -f "$OUT/ours.json" ] && [ -f "$OUT/llama.json" ]; then
  (cd "$HERE" && python3 serve_compare.py compare "$OUT/llama.json" "$OUT/ours.json"); rc_stage compare $?
else stage compare FAIL "missing $([ -f "$OUT/ours.json" ] || echo ours.json) $([ -f "$OUT/llama.json" ] || echo llama.json)"; fi
else stage serve SKIPPED ENGINE_ONLY; stage long-context SKIPPED ENGINE_ONLY; stage compare SKIPPED ENGINE_ONLY; fi

if [ "$AGENT" = 1 ]; then
  echo; echo "== 5. coding-agent harness against serve.py (roman, 5 min cap)"
  AG="$OUT/agent_src"; mkdir -p "$AG"
  TOP=$(git -C "$HERE" rev-parse --show-toplevel)
  if git -C "$TOP" fetch -q origin claude/project-thread-fzpnnk 2>/dev/null && git -C "$TOP" archive FETCH_HEAD experiments/agent | tar -x -C "$AG"; then
    gpu_wait
    BONSAI_SERVE_ARGS="$PROF_ARG" BONSAI_MODEL="$MODEL" BONSAI_MTP="$MTP" timeout 900 python3 "$AG/experiments/agent/agent_bench.py" --bin "$HERE/llama_compat" \
      --out "$OUT/agent" --models "$MTP" --tag serve-9b-mtp --tasks roman --max-task-s 300 --max-tokens 3000 --ctx "$CTX" 2>&1 | tail -6
    # the stage checks that the harness ran against serve.py without server errors; whether the model solves
    # the task is reported (hidden tests) but is model quality, not a server failure
    if [ ! -f "$OUT/agent/runs.jsonl" ]; then echo "FAIL agent harness produced no result"; stage agent FAIL "no runs.jsonl"
    elif grep -q '"finished": "server error' "$OUT/agent/runs.jsonl"; then echo "FAIL agent harness: server error (see $OUT/agent)"; stage agent FAIL "server error"
    else stage agent PASS; fi
  else echo "FAIL could not fetch the agent harness (branch claude/project-thread-fzpnnk)"; stage agent FAIL "harness fetch"; fi
else stage agent SKIPPED "AGENT=0"; fi

# 6: fp32 arbiter for every non-exact split of the engine checks (CPU, 2 BLAS threads, after all GPU timing work):
#    which pick fp32 prefers and which path's logits sit closer to fp32. Information only: verdicts unchanged.
if [ -s "$OUT/splits.json" ] && [ "${ARBITER:-1}" != 0 ]; then
  echo; echo "== 6. fp32 arbiter for the engine-check splits"
  (cd "$HERE" && timeout 3600 python3 split_arbiter.py --model "$MODEL" --splits "$OUT/splits.json") 2>&1 | grep -v 'layer [0-9]*/'
  rc_stage fp32-arbiter "${PIPESTATUS[0]}"
else stage fp32-arbiter SKIPPED "$([ "${ARBITER:-1}" = 0 ] && echo ARBITER=0 || echo 'no splits')"; fi

NF=$(grep -c '^FAIL' "$OUT/run.log"); NP=$(grep -c '^PASS' "$OUT/run.log")   # information only; counted before the summary repeats the lines
SF=$(printf '%s\n' "${STAGES[@]}" | grep -c ':FAIL')
# a FAIL line without a failed stage would mean a check that does not reach its stage's exit code: count it too
[ "$SF" = 0 ] && [ "$NF" != 0 ] && { ORPHAN="FAIL $NF FAIL lines but no failed stage: a check did not set its exit status"; SF=1; }
echo; echo "===== SUMMARY (paste back from here; also in $OUT/SUMMARY.txt) ====="
{
printf 'STAGE %s\n' "${STAGES[@]}"
grep -hE '^(PASS|FAIL|INFO)|^serve.*buffers|^prompt [0-9]+ tokens cold|^selftest: (ALL|SOME)|ENGINE CHECKS|SERVER COMPARE|^greedy:|^host-picked|^prompt [0-9]+ tokens|reference \(bonsai' "$OUT/run.log" | head -150
python3 - "$OUT/run.log" <<'EOF'
import re, sys
s = open(sys.argv[1]).read()
i = s.find("speed (tok/s)")
if i >= 0: print(s[i:s.find("SERVER COMPARE", i)].rstrip()[:2500])
EOF
grep -E 'hidden (PASS|FAIL)|gen_tok_s' "$OUT/run.log" | tail -2
[ -n "$ORPHAN" ] && echo "$ORPHAN"
echo "RESULT: $([ "$SF" = 0 ] && echo PASS || echo FAIL) (${#STAGES[@]} stages, $SF failed; $NP checks passed, $NF failed)   full log: $OUT/run.log"
} | tee "$OUT/SUMMARY.txt"
exit $([ "$SF" = 0 ] && echo 0 || echo 1)
