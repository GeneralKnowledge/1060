#!/bin/bash
# M0 of the Older Model Modernisation Study: Ternary Bonsai 2.5 27B (Qwen3.8-27B base) in our no-CUDA engine.
# Thread "Modernise Bonsai with Qwen4 ideas" (2026-12-15). One laptop bundle, no sudo, needs the GPU to itself.
#   fetch   (~10-20 min, once) Ternary-Bonsai-2.5-27B-PTQ1_0.gguf (5.93 GB) into ~/1060/models/bonsai25/ (its own
#           folder, so the *27B*PTQ1_0* globs of older scripts keep finding Bonsai 2), sha256 checked against the Hub;
#           then the 96 F32 ssm_alpha/ssm_beta tensors checked for exact BF16 values (the only header difference from Bonsai 2)
#   parity  (~25 min) parity25.py on 2.5, then on Bonsai 2 as the control: our engine vs the PrismML fork's
#           llama-server, 48 greedy tokens after 13 prose + 2 code prompts of 1 to 4,097 tokens -> exact/near-tie/genuine
#   layers  (~10 min) 2.5: every layer's output at the last prompt token vs the fp32 NumPy reference (run_27b.sh CHECK=1)
#   bench   (~75-90 min) capability benchmark v1, the first FIRST (15) core items of each of the 9 tasks, arms B2
#           (Bonsai 2 27B) and B25 (2.5): same items, prompts, greedy, thinking off, caps and stop rules; paired
#           per-item comparison (B2 = reference). Replies stay in ~/capability-private/<run>.
# STAGES="fetch parity layers bench" (default all). Output: ~/m0/out/<UTC>/run.log; the paste-back is at the end.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; BON="$ROOT/experiments/llmasm/bonsai"; CAP="$ROOT/experiments/capability"
REPO=prism-ml/Ternary-Bonsai-2.5-27B-GGUF; FILE=Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
B25=${B25:-$HOME/1060/models/bonsai25/$FILE}
B2=${B2:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i -F mtp | head -1)}
FORK=${FORK:-$(for d in $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin $HOME/1060/backends/builds/*/build/bin; do [ -x "$d/llama-server" ] && { echo "$d"; break; }; done)}
STAGES=${STAGES:-"fetch parity layers bench"}; FIRST=${FIRST:-15}
OUT=${OUT:-$HOME/m0/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_m0 $(git -C "$ROOT" rev-parse --short HEAD) stages '$STAGES'"; echo "B25: $B25"; echo "B2: $B2"; echo "fork: ${FORK:-NOT FOUND}"
nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader
START=$(date +%s); RES=()
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5 || true; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has fetch; then
  echo; echo "===== [$(ts)] fetch ====="
  mkdir -p "$(dirname "$B25")"
  WANT=$(curl -s "https://huggingface.co/api/models/$REPO/paths-info/main" -d "paths=$FILE" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["lfs"]["oid"])' 2>/dev/null)
  echo "hub sha256: ${WANT:-unknown}"
  for i in 1 2 3 4; do
    curl -fL -C - --retry 5 -o "$B25" "https://huggingface.co/$REPO/resolve/main/$FILE" && break; echo "download retry $i"; sleep $((i * 10))
  done
  GOT=$(sha256sum "$B25" | cut -d' ' -f1); echo "file sha256: $GOT"
  [ -n "$WANT" ] && [ "$GOT" = "$WANT" ] && { echo "sha256 OK"; RES+=("fetch: sha256 OK"); } || { echo "sha256 MISMATCH or unknown"; RES+=("fetch: sha256 MISMATCH/unknown"); }
  python3 - "$B25" <<'PY'
import struct, sys
import numpy as np
f = open(sys.argv[1], "rb")
def u32(): return struct.unpack("<I", f.read(4))[0]
def u64(): return struct.unpack("<Q", f.read(8))[0]
def s(): return f.read(u64()).decode("utf-8", "replace")
def val(t):
    fm = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if t in fm: return struct.unpack(fm[t], f.read(struct.calcsize(fm[t])))[0]
    if t == 8: return s()
    at = u32(); n = u64(); return [val(at) for _ in range(n)]
assert f.read(4) == b"GGUF"; u32(); nt = u64(); nk = u64(); kv = {}
for _ in range(nk): k = s(); kv[k] = val(u32())
ts = []
for _ in range(nt):
    n = s(); nd = u32(); dims = [u64() for _ in range(nd)]; t = u32(); off = u64(); ts.append((n, dims, t, off))
al = kv.get("general.alignment", 32); base = (f.tell() + al - 1) // al * al
bad = tot = nf = 0
for n, dims, t, off in ts:
    if t != 0 or not ("ssm_alpha" in n or "ssm_beta" in n): continue   # the 96 tensors that changed type (norms are F32 in both)
    nf += 1; cnt = int(np.prod(dims)); f.seek(base + off)
    x = np.frombuffer(f.read(cnt * 4), np.uint32); bad += int(((x & 0xFFFF) != 0).sum()); tot += cnt
print(f"F32 ssm_alpha/ssm_beta tensors: {nf}, values {tot}, not exactly BF16: {bad} -> {'BF16-EXACT' if bad == 0 else 'NOT BF16-EXACT'}")
PY
fi

if has parity; then
  echo; echo "===== [$(ts)] parity: our engine vs fork at 15 prompt lengths ====="
  gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || exit 1
  . "$BON/gpu_wait.sh"
  for arm in B25 B2; do
    M=${!arm}; [ -f "$M" ] || { echo "$arm: no model"; RES+=("parity $arm: no model"); continue; }
    echo "--- [$(ts)] $arm: $(basename "$M")"; gpu_wait
    mkdir -p "$OUT/parity_$arm"
    timeout 3600 python3 "$HERE/parity25.py" "$M" "$BON/bonsai_kernels.cubin" "$FORK" --json "$OUT/parity_$arm.json" --logdir "$OUT/parity_$arm"
    RES+=("parity $arm: $(grep -h '^PARITY' "$OUT/run.log" | tail -1)"); xid
  done
fi

if has layers; then
  echo; echo "===== [$(ts)] layers: 2.5 vs fp32 NumPy reference ====="
  . "$BON/gpu_wait.sh"; gpu_wait
  MODEL="$B25" CHECK=1 timeout 3600 bash "$BON/run_27b.sh" > "$OUT/layers.log" 2>&1; RC=$?
  grep -v "uploaded [0-9]*/" "$OUT/layers.log" | tail -25
  RES+=("layers B25: exit $RC (0 = every layer within tolerance and same argmax)"); xid
fi

if has bench; then
  echo; echo "===== [$(ts)] bench: capability v1 core, first $FIRST per task, B2 vs B25 ====="
  CACHE=${CACHE:-$HOME/capability-cache}; VENV="$CACHE/venv"; RUN=m0-$(date -u +%Y%m%dT%H%MZ)
  BOUT="$CAP/runs/$RUN"; PRIV="$HOME/capability-private/$RUN"; mkdir -p "$BOUT" "$PRIV" "$CACHE"
  [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV" || { echo "venv failed"; exit 2; }
  "$VENV/bin/pip" install -q pyarrow==22.0.0 sympy==1.14.0 nltk==3.9.2 langdetect==1.0.9 immutabledict==4.2.2 absl-py==2.3.1 numpy || exit 2
  "$VENV/bin/python" -c "import nltk; nltk.download('punkt_tab', quiet=True)" || true
  PY="$VENV/bin/python"
  "$PY" "$CAP/build_bench.py" --cache "$CACHE" || { echo "benchmark items differ or download failed"; exit 3; }
  export CAP_IFEVAL_DIR="$CACHE/ifeval_code"
  "$PY" "$CAP/selftest.py" --cache "$CACHE" | tail -3
  gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || exit 1
  . "$BON/gpu_wait.sh"; PORT=8198; URL=http://127.0.0.1:$PORT
  for arm in B2 B25; do
    M=${!arm}; gpu_wait
    echo "--- [$(ts)] arm $arm: $(basename "$M"), serve.py single slot, ctx 4096, profile off"
    python3 "$BON/serve.py" --model "$M" --ctx 4096 --profile off --port $PORT > "$PRIV/server_$arm.log" 2>&1 & SP=$!
    ok=; for i in $(seq 1 900); do curl -sf $URL/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ -n "$ok" ]; then
      "$PY" "$CAP/eval_capability.py" run --url $URL --arm $arm --items "$CACHE/items" --tier core --first "$FIRST" \
        --private "$PRIV" --out "$BOUT" --np 1 --note "27B serve.py single slot ctx 4096, first $FIRST/task"
    else echo "arm $arm: server did not start"; tail -20 "$PRIV/server_$arm.log"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; xid
  done
  "$PY" "$CAP/eval_capability.py" summarize --out "$BOUT" --ref B2 > /dev/null && cp "$BOUT/SUMMARY.md" "$OUT/bench_SUMMARY.md"
  RES+=("bench: $BOUT (replies $PRIV)")
fi

if has bench2; then
  # fair rerun of an earlier bench (BENCH_FROM=<run name>, e.g. m0-20261215T1203Z): replies cut at the cap are rerun at
  # CAP_MULT x the cap (greedy: replies that ended below the old cap would not change), every reply regraded with the
  # current grader (MBPP+ sandbox fix). Copies the old run; the original stays as it was.
  echo; echo "===== [$(ts)] bench2: $BENCH_FROM, capped replies at ${CAP_MULT:-2}x cap, regraded ====="
  CACHE=${CACHE:-$HOME/capability-cache}; PY="$CACHE/venv/bin/python"; export CAP_IFEVAL_DIR="$CACHE/ifeval_code"
  RUN=$BENCH_FROM-cap${CAP_MULT:-2}; BOUT="$CAP/runs/$RUN"; PRIV="$HOME/capability-private/$RUN"
  [ -d "$HOME/capability-private/$BENCH_FROM" ] || { echo "no earlier run $BENCH_FROM"; exit 4; }
  mkdir -p "$BOUT" "$PRIV"; cp -n "$HOME/capability-private/$BENCH_FROM"/gen_*.jsonl "$PRIV/"
  "$PY" "$CAP/selftest.py" --cache "$CACHE" | tail -3
  gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || exit 1
  . "$BON/gpu_wait.sh"; PORT=8198; URL=http://127.0.0.1:$PORT
  for arm in B2 B25; do
    M=${!arm}; gpu_wait
    echo "--- [$(ts)] arm $arm: $(basename "$M"), serve.py single slot, ctx ${CTX2:-4096}"
    python3 "$BON/serve.py" --model "$M" --ctx ${CTX2:-4096} --profile off --port $PORT > "$PRIV/server_$arm.log" 2>&1 & SP=$!
    ok=; for i in $(seq 1 900); do curl -sf $URL/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ -n "$ok" ]; then
      "$PY" "$CAP/eval_capability.py" run --url $URL --arm $arm --items "$CACHE/items" --tier core --first "$FIRST" \
        --private "$PRIV" --out "$BOUT" --np 1 --cap-mult ${CAP_MULT:-2} --ctx-limit ${CTX2:-4096} --redo-capped \
        --note "27B serve.py single slot ctx ${CTX2:-4096}, first $FIRST/task, capped replies of $BENCH_FROM rerun at ${CAP_MULT:-2}x"
    else echo "arm $arm: server did not start"; tail -20 "$PRIV/server_$arm.log"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; xid
  done
  "$PY" "$CAP/eval_capability.py" summarize --out "$BOUT" --ref B2 > /dev/null && cp "$BOUT/SUMMARY.md" "$OUT/bench_SUMMARY.md"
  RES+=("bench2: $BOUT (replies $PRIV)")
fi

echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "run_m0 $(git -C "$ROOT" rev-parse --short HEAD) out $OUT, $(( ($(date +%s) - START) / 60 )) min, max GPU temp seen in logs: see run.log"
grep -h -E '^hub sha256|^file sha256|^sha256|^F32 tensors' "$OUT/run.log" | head -5
for a in B25 B2; do [ -f "$OUT/parity_$a.json" ] && { echo "--- parity $a"; python3 - "$OUT/parity_$a.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("| prompt | tokens | result | first diff | our gap | fork gap | ours tok/s | fork tok/s |\n|---|---|---|---|---|---|---|---|")
for r in d["rows"]:
    if r["kind"] == "skipped": print(f"| {r['prompt']} | {r['len']} | skipped | | | | | |"); continue
    g = lambda x: "" if x is None else f"{x:.3f}"
    print(f"| {r['prompt']} | {r['len']} | {r['kind']} | {'' if r['first_diff'] is None else r['first_diff']} | {g(r['our_gap'])} | {g(r['fork_gap'])} | {r['ours_tps']} | {(r['fork_tps'] or 0):.2f} |")
PY
}; done
[ -f "$OUT/layers.log" ] && { echo "--- layers"; grep -E 'rel|layer|argmax|PASS|FAIL|max' "$OUT/layers.log" | grep -v "uploaded" | tail -12; }
[ -f "$OUT/bench_SUMMARY.md" ] && { echo "--- bench"; cat "$OUT/bench_SUMMARY.md"; }
printf '%s\n' "${RES[@]}"
