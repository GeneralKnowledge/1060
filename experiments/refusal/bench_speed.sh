#!/usr/bin/env bash
# Controlled speed check of several GGUFs of the same layout (e.g. K0 vs K3), interleaved A/B/A/B so drift in
# clocks or power hits every model equally. Same engine build, prompt, context and generation length.
#   LLAMA_BIN=... ./bench_speed.sh OUT_DIR name=model.gguf name=model.gguf ...
# 1. llama-bench (if present): pp512 and tg128 separately, -ngl 99 -fa 1, 3 rounds.
# 2. llama-server, one slot, one fixed 1-turn prompt, 256 tokens forced (ignore_eos), temperature 0, 3 rounds:
#    prefill tok/s and decode tok/s from the server's own timings.
# GPU clocks, power draw and power source are logged before each round.
set -u
OUT="$1"; shift
mkdir -p "$OUT"
BIN="${LLAMA_BIN:?set LLAMA_BIN}"
PROMPT="Explain, in a few paragraphs, how a hash map handles collisions and what that means for performance."
gpu() { nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,pstate --format=csv,noheader 2>/dev/null; }
power_src() { cat /sys/class/power_supply/*/online 2>/dev/null | tr '\n' ' '; }
echo "round,model,test,tok_s,gpu" > "$OUT/speed.csv"
for round in 1 2 3; do
  for spec in "$@"; do
    name="${spec%%=*}"; model="${spec#*=}"
    g="$(gpu) ac=$(power_src)"
    if [ -x "$BIN/llama-bench" ]; then
      "$BIN/llama-bench" -m "$model" -p 512 -n 128 -ngl 99 -fa 1 -r 2 -o csv 2>/dev/null > "$OUT/bench_${name}_$round.csv"
      python3 - "$OUT/bench_${name}_$round.csv" "$round" "$name" "$g" >> "$OUT/speed.csv" <<'PY'
import csv, sys
f, rnd, name, g = sys.argv[1:]
for r in csv.DictReader(open(f)):
    test = f"pp{r['n_prompt']}" if r.get("n_gen") == "0" else f"tg{r['n_gen']}"
    print(f"{rnd},{name},bench_{test},{float(r['avg_ts']):.2f},\"{g}\"")
PY
    fi
    port=$((18200 + RANDOM % 500))
    "$BIN/llama-server" -m "$model" --port "$port" -ngl 99 -fa on -c 4096 -np 1 --jinja > "$OUT/server_${name}_$round.log" 2>&1 &
    pid=$!
    for i in $(seq 1 120); do curl -sf "localhost:$port/health" >/dev/null && break; sleep 1; done
    curl -sf "localhost:$port/completion" -d "$(python3 -c "import json,sys;print(json.dumps({'prompt':sys.argv[1],'n_predict':256,'ignore_eos':True,'temperature':0,'cache_prompt':False}))" "$PROMPT")" \
      | python3 -c "
import json,sys; t=json.load(sys.stdin)['timings']
print(f\"$round,$name,server_prefill,{t['prompt_per_second']:.2f},\\\"$g\\\"\"); print(f\"$round,$name,server_decode,{t['predicted_per_second']:.2f},\\\"$g\\\"\")" >> "$OUT/speed.csv"
    kill $pid; wait $pid 2>/dev/null
  done
done
python3 - "$OUT/speed.csv" <<'PY'
import csv, sys, statistics as s, collections
d = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    d[(r["test"], r["model"])].append(float(r["tok_s"]))
print("| test | model | median tok/s | rounds |"); print("|---|---|---|---|")
for (t, m), v in sorted(d.items()):
    print(f"| {t} | {m} | {s.median(v):.1f} | {', '.join(f'{x:.1f}' for x in v)} |")
PY
