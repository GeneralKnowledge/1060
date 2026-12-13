#!/bin/bash
# UIO Track B: batched BF16 prefill for Qwen3-1.7B in our engine (QWEN3_PF=chunk), upload split, llama.cpp batched
# comparison. ~30-40 min.
#   I  identity: 3 reference prompts, PF 0 vs 16 vs 64: ids equal + vs the fp32 reference; logits hashes (every
#      generated position) PF 0 = PF 16 = PF 64 on prompt 0; 512-token prompt PF 0 = PF 128; 2000-token PF 0 = PF 256
#   S  speed: 512- and 2000-token prompts, prompt tok/s for PF 0 / 64 / 128 / 256 / 512 (+ decode at that depth)
#   U  upload: cold (file pages evicted with posix_fadvise DONTNEED, no root) vs warm: file read vs host->GPU copy
#   T  prefill GEMM schedules QWEN3_PFK 0-4 at 512 / 2000 tokens (speed, 2 rounds) + logits hashes (+ the 2000-token
#      PF 0 vs PF 256 hash, rerun after bundle 2's harness timeout)
#   R  reuse toggles one at a time (QWEN3_ROPE=1, =2, QWEN3_GUFUSE=1) vs baseline: hashes + speed, ~10 min
#   Q  QWEN3_PFK=5 SIMT SGEMM operating point (not bit-identical): ids vs fp32 reference (3 short + 512/2000), speed, ~8 min
#   P  per-operation profile of one prefill pass (512 and 2000 tokens, GEMM schedules 0-4), ~5 min
#   A  query-tiled GQA prefill attention QWEN3_ATTQ=Q (ATTN_DESIGN.md): PTX op-form gate (check_attn_ptx.py), hashes
#      for Q 1/2/4/8 (shared-memory scores where they fit, forced global scratch for Q 2/4) = baseline at 512 x32 and
#      = PF 0 at 2000 x16; per-op attention profile Q 0 (k_attn_b control) / 1 / 2 / 4 / 8 at 512 and 2000 (ms, logical
#      K/V references, logical GB/s, scratch bytes); prefill speed PFK 0 and 5 x Q 0-8, 2 rounds interleaved. ~30 min
#   L  stock llama.cpp, same file: llama-bench pp512 / pp2000 / tg128 (fa 1); llama-batched-bench 1/4/8 sequences,
#      private vs shared prompt (built from the stock tree's build dir if missing; skipped if that fails)
# Env: MODEL, PARTS ("I S U L"). Log: ~/uio-runs/prefill-<UTC>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/qwen3-1.7b/Qwen3-1.7B-BF16.gguf}
PARTS=${PARTS:-"I S U L"}
OUT=${OUT:-$HOME/uio-runs/prefill-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_prefill.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) parts: $PARTS"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL: run run_stage0.sh first)"; exit 1; }
. "$HERE/../../llmasm/bonsai/gpu_wait.sh" 2>/dev/null && gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/qwen3_bf16" "$HERE/qwen3_bf16.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
BIN="$HERE/qwen3_bf16"; CUBIN="$HERE/bf16_kernels.cubin"; REF="$HERE/ref_fp32.json"
ids() { python3 -c "import json;print(','.join(map(str,json.load(open('$REF'))['runs'][$1]['prompt_ids'])))"; }
lids() { python3 -c "import json;print(','.join(map(str,json.load(open('$HERE/prompts_long.json'))['prompts']['$1'])))"; }
evict() { python3 -c "import os,sys;fd=os.open(sys.argv[1],os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED);os.close(fd)" "$MODEL"; }
eng() { local pf=$1; shift; env QWEN3_FUSE=1 QWEN3_PF=$pf "$@"; }
FAILS=0
has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
hcheck() {   # label prompt-ids n_gen ctx pf...
  local lab=$1 pr=$2 ng=$3 ctx=$4; shift 4; local h0="" h
  for pf in "$@"; do
    h=$(eng $pf QWEN3_HASH=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$pr" $ng $ctx 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
    [ -z "$h0" ] && h0=${h:-none}
    echo "  $lab PF $pf: ${h:-none} $([ -n "$h" ] && [ "$h" = "$h0" ] && echo '= PF '$1 || echo DIFFERENT)"
    [ -n "$h" ] && [ "$h" = "$h0" ] || FAILS=$((FAILS+1))
  done; }

if has I; then
  echo "== I. identity (batched prefill must not change a single bit)"
  for i in 0 1 2; do
    for pf in 0 16 64; do
      o=$(eng $pf timeout 300 "$BIN" "$MODEL" "$CUBIN" "$(ids $i)" 128 2048 2>&1); g=$(echo "$o" | sed -n 's/.*generated: //p')
      [ -z "$g" ] && { echo "  p$i PF $pf: FAILED"; echo "$o" | tail -4; FAILS=$((FAILS+1)); continue; }
      echo "$g" > "$OUT/ids_p${i}_pf$pf.txt"
      echo "  p$i PF $pf: $(echo "$o" | grep -m1 '\] prompt ' | sed 's/^\[qwen3bf16\] //') | $(python3 "$HERE/compare_ref.py" "$REF" $i "$g")"
    done
    for pf in 16 64; do cmp -s "$OUT/ids_p${i}_pf0.txt" "$OUT/ids_p${i}_pf$pf.txt" && echo "  p$i: PF $pf ids = PF 0" || { echo "  p$i: PF $pf ids DIFFER"; FAILS=$((FAILS+1)); }; done
  done
  hcheck "p0 (23 tok) x64" "$(ids 0)" 64 2048 0 16 64
  hcheck "512-tok x32" "$(lids 512)" 32 2048 0 128
  hcheck "2000-tok x16" "$(lids 2000)" 16 4096 0 256
fi

if has S; then
  echo "== S. prefill speed (prompt tok/s includes the last token's per-token pass; decode 64 tokens at that depth)"
  for n in 512 2000; do
    ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
    for pf in 0 64 128 256 512; do
      o=$(eng $pf timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 64 $ctx 2>&1)
      p=$(echo "$o" | grep -m1 '\] prompt ' | sed 's/^\[qwen3bf16\] //'); d=$(echo "$o" | grep -m1 '\] decode ' | sed 's/^\[qwen3bf16\] //')
      [ -z "$p" ] && { echo "  $n PF $pf: FAILED"; echo "$o" | tail -3; FAILS=$((FAILS+1)); continue; }
      echo "  $n PF $pf: $p | $d"
      echo "$o" | sed -n 's/.*generated: //p' > "$OUT/sids_${n}_pf$pf.txt"
    done
    for pf in 64 128 256 512; do cmp -s "$OUT/sids_${n}_pf0.txt" "$OUT/sids_${n}_pf$pf.txt" || { echo "  $n PF $pf: ids DIFFER from PF 0"; FAILS=$((FAILS+1)); }; done
  done
fi

if has T; then
  echo "== T. prefill GEMM schedules (QWEN3_PFK 0-4), 2 rounds interleaved; hashes must equal PF 0's"
  for n in 512 2000; do
    ctx=$([ $n = 512 ] && echo 2048 || echo 4096); pf=$([ $n = 512 ] && echo 128 || echo 256)
    for round in 1 2; do for k in 0 1 2 3 4; do
      o=$(eng $pf QWEN3_PFK=$k timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 16 $ctx 2>&1)
      echo "  $n PFK $k r$round: $(echo "$o" | grep -m1 '\] prompt ' | sed 's/^\[qwen3bf16\] //')" | tee -a "$OUT/tile.txt"
    done; done
  done
  python3 - "$OUT/tile.txt" <<'PY'
import re,sys,collections
d=collections.defaultdict(list)
for l in open(sys.argv[1]):
    m=re.match(r"\s+(\d+) PFK (\d) r\d: prompt \d+ tokens: ([\d.]+) ms",l)
    if m: d[(m.group(1),m.group(2))].append(float(m.group(3)))
for (n,k),v in sorted(d.items()):
    b=min(d[(n,'0')]) if d.get((n,'0')) else None; t=min(v)
    print(f"  {n} PFK {k}: best {t:.1f} ms = {int(n)/t*1e3:.1f} tok/s" + (f"  ({b/t:.3f}x PFK 0)" if b else ""))
PY
  hcheck "2000-tok x16 (rerun, fixed wait)" "$(lids 2000)" 16 4096 0 256
  for k in 1 2 3 4; do
    h=$(eng 128 QWEN3_PFK=$k QWEN3_HASH=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids 512)" 32 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
    echo "  512-tok x32 PFK $k: ${h:-none} $([ "$h" = 258065d93d5f75b8 ] && echo '= PF 0 (bundle 2)' || echo DIFFERENT)"
    [ "$h" = 258065d93d5f75b8 ] || FAILS=$((FAILS+1))
  done
fi

if has P; then
  echo "== P. per-operation prefill profile (one pass, layer 0 shapes, 20 repeats each), GEMM schedules 0-4"
  for n in 512 2000; do
    ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
    for k in 0 1 2 3 4 5; do
      echo "  -- $n tokens, PFK $k"
      eng 512 QWEN3_PFK=$k QWEN3_PROF=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 4 $ctx 2>&1 | grep -E "prefill profile|^\[qwen3bf16\]   |\] prompt " | sed 's/^\[qwen3bf16\] /  /'
    done
  done
fi

if has Q; then
  echo "== Q. QWEN3_PFK=5 (SIMT SGEMM, sequential-k order): NOT bit-identical by design; judged vs the fp32 reference"
  LREF="$HERE/ref_long_fp32.json"
  for i in 0 1 2; do
    g=$(eng 64 QWEN3_PFK=5 timeout 300 "$BIN" "$MODEL" "$CUBIN" "$(ids $i)" 128 2048 2>&1 | sed -n 's/.*generated: //p')
    g0=$(eng 64 timeout 300 "$BIN" "$MODEL" "$CUBIN" "$(ids $i)" 128 2048 2>&1 | sed -n 's/.*generated: //p')
    echo "  p$i PFK 5 vs fp32: $(python3 "$HERE/compare_ref.py" "$REF" $i "$g") | vs exact path: $([ "$g" = "$g0" ] && echo same ids || echo different ids)"
  done
  for n in 512 2000; do
    ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
    for k in 0 5; do
      g=$(eng 512 QWEN3_PFK=$k timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 32 $ctx 2>&1 | sed -n 's/.*generated: //p')
      echo "  $n-tok x32 PFK $k vs fp32: $([ -f "$LREF" ] && python3 "$HERE/compare_ref.py" "$LREF" $n "$g" || echo 'no reference file')"
    done
  done
  echo "  -- speed, 2 rounds"
  for n in 512 2000; do
    ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
    for round in 1 2; do for k in 0 2 5; do
      echo "  $n PFK $k r$round: $(eng 512 QWEN3_PFK=$k timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 16 $ctx 2>&1 | grep -m1 '\] prompt ' | sed 's/^\[qwen3bf16\] //')"
    done; done
  done
fi

if has R; then
  echo "== R. reuse toggles, one at a time vs the frozen baseline (each must be bit-identical: decode + prefill hashes)"
  cfg() { case $1 in base) echo "QWEN3_ROPE=0";; rope1) echo "QWEN3_ROPE=1";; rope2) echo "QWEN3_ROPE=2";; gufuse) echo "QWEN3_GUFUSE=1";; esac; }
  for c in base rope1 rope2 gufuse; do
    hd=$(env QWEN3_FUSE=1 $(cfg $c) QWEN3_HASH=1 timeout 600 "$BIN" "$MODEL" "$CUBIN" "$(ids 0)" 64 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
    hp=$(eng 128 $(cfg $c) QWEN3_HASH=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids 512)" 32 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
    okd=$([ "$hd" = 83d1a8c2ee4240b0 ] && echo "= baseline" || echo DIFFERENT); okp=$([ "$hp" = 258065d93d5f75b8 ] && echo "= baseline" || echo DIFFERENT)
    echo "  $c: decode hash (p0 x64, token by token) ${hd:-none} $okd | prefill hash (512 x32, PF 128) ${hp:-none} $okp"
    [ "$okd" = "= baseline" ] && [ "$okp" = "= baseline" ] || FAILS=$((FAILS+1))
  done
  echo "  -- speed, identical workloads, 2 rounds interleaved: decode (3 prompts x 128, PF 64) and prefill (512 / 2000, PF 512)"
  for round in 1 2; do for c in base rope1 rope2 gufuse; do
    for i in 0 1 2; do echo "  $c r$round dec p$i: $(eng 64 $(cfg $c) timeout 300 "$BIN" "$MODEL" "$CUBIN" "$(ids $i)" 128 2048 2>&1 | grep -m1 '\] decode ' | sed 's/^\[qwen3bf16\] //')"; done
    for n in 512 2000; do ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
      echo "  $c r$round pf $n: $(eng 512 $(cfg $c) timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 8 $ctx 2>&1 | grep -m1 '\] prompt ' | sed 's/^\[qwen3bf16\] //')"; done
  done; done | tee "$OUT/reuse.txt"
  python3 - "$OUT/reuse.txt" <<'PY'
import re,sys,collections
d=collections.defaultdict(list)
for l in open(sys.argv[1]):
    m=re.match(r"\s+(\S+) r\d (dec p\d|pf \d+): .*?\(([\d.]+) tok/s",l)
    if m: d[(m.group(1),m.group(2).split()[0] if m.group(2).startswith('dec') else m.group(2))].append(float(m.group(3)))
for kind in ["dec","pf 512","pf 2000"]:
    b=d.get(("base",kind))
    for c in ["base","rope1","rope2","gufuse"]:
        v=d.get((c,kind))
        if v: print(f"  {kind:8s} {c:7s} mean {sum(v)/len(v):7.2f} tok/s" + (f"  {sum(v)/len(v)/(sum(b)/len(b)):.3f}x base" if b else ""))
PY
fi

if has U; then
  echo "== U. weight upload: cold (pages evicted) then warm, PF 64, prompt 0, 8 tokens"
  for mode in cold warm warm; do
    [ $mode = cold ] && evict
    o=$(eng 64 timeout 600 "$BIN" "$MODEL" "$CUBIN" "$(ids 0)" 8 2048 2>&1)
    echo "  $mode: $(echo "$o" | grep -m1 'upload split' | sed 's/^\[qwen3bf16\] //')"
  done
  free -m | sed 's/^/  /'
fi

if has A; then
  echo "== A. query-tiled GQA prefill attention (exact; Q = query tokens per CTA, 2 query heads each)"
  python3 "$HERE/check_attn_ptx.py" "$HERE/bf16_kernels.ptx" | sed 's/^/  /'; [ ${PIPESTATUS[0]} = 0 ] || FAILS=$((FAILS+1))
  python3 "$HERE/../../llmasm/bonsai/kernel_audit.py" "$CUBIN" --only 'k_attn_b$|attn_qt' | sed 's/^/  /'
  echo "  (kernel_audit assumes 256 threads; these kernels run 128, so CTAs/SM is up to 2x the column)"
  h2k=$(eng 256 QWEN3_HASH=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids 2000)" 16 4096 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
  echo "  2000 x16 PF 256 baseline (k_attn_b): ${h2k:-none}"
  for qq in 1 2 4 8 2g 4g; do
    q=${qq%g}; fs=$([ "$qq" != "$q" ] && echo g || echo s)
    h=$(eng 128 QWEN3_ATTQ=$q QWEN3_ATTQS=$fs QWEN3_HASH=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids 512)" 32 1024 2>&1 | tee "$OUT/attq_$qq.log" | sed -n 's/.*logits hash[^:]*: //p')
    k=$(grep -m1 "prefill attention k_attn" "$OUT/attq_$qq.log" | sed 's/.*attention \(k_attn_qt[^:]*\):.*/\1/')
    echo "  Q $qq ($k) 512 x32 PF128: ${h:-none} $([ "$h" = 258065d93d5f75b8 ] && echo '= baseline' || echo DIFFERENT)"
    [ "$h" = 258065d93d5f75b8 ] || FAILS=$((FAILS+1))
    case $qq in 1|2|4|8) h=$(eng 256 QWEN3_ATTQ=$q QWEN3_HASH=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids 2000)" 16 4096 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
      echo "  Q $qq 2000 x16 PF256: ${h:-none} $([ -n "$h" ] && [ "$h" = "$h2k" ] && echo '= k_attn_b' || echo DIFFERENT)"
      [ -n "$h" ] && [ "$h" = "$h2k" ] || FAILS=$((FAILS+1));; esac
  done
  echo "  -- profile (one 512-token pass, layer 0, PFK 0; 2000 = pass at positions 744-1255)"
  for n in 512 2000; do ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
    for q in 0 1 2 4 8; do
      o=$(eng 512 QWEN3_ATTQ=$q QWEN3_PROF=1 timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 4 $ctx 2>&1)
      echo "  $n Q $q: $(echo "$o" | grep -m1 '^\[qwen3bf16\]   attention  ' | sed 's/^\[qwen3bf16\] *//') | $(echo "$o" | grep -m1 'attention k_attn' | sed 's/^\[qwen3bf16\] *//') | $(echo "$o" | grep -m1 'layer total' | sed 's/^\[qwen3bf16\] *//')"
    done
  done
  echo "  -- prefill speed (PF 512), 2 rounds interleaved"
  for round in 1 2; do for pk in 0 5; do for q in 0 1 2 4 8; do for n in 512 2000; do ctx=$([ $n = 512 ] && echo 2048 || echo 4096)
    echo "  r$round PFK $pk Q $q pf $n: $(eng 512 QWEN3_PFK=$pk QWEN3_ATTQ=$q timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(lids $n)" 8 $ctx 2>&1 | grep -m1 '\] prompt ' | sed 's/^\[qwen3bf16\] //')"
  done; done; done; done | tee "$OUT/attq_speed.txt"
  python3 - "$OUT/attq_speed.txt" <<'PY'
import re, sys, collections
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.match(r"\s+r\d PFK (\d) Q (\d) pf (\d+): .*\(([\d.]+) tok/s", l)
    if m: d[(int(m.group(1)), int(m.group(3)), int(m.group(2)))].append(float(m.group(4)))
for pk in (0, 5):
    for n in (512, 2000):
        b = max(d.get((pk, n, 0), [0])) or float("nan")
        print(f"SUMMARY PFK {pk} pf {n}: " + ", ".join(f"Q{q} {max(d[(pk, n, q)]):.1f} ({max(d[(pk, n, q)]) / b:.3f}x)" for q in (0, 1, 2, 4, 8) if d.get((pk, n, q))))
PY
fi

if has L; then
  echo "== L. stock llama.cpp, same BF16 file"
  tool() {
    for d in ${LLAMA_BIN:-} $(ls -d $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin 2>/dev/null | grep -viE "prism|fork|k1|pascal"); do
      [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
  BENCH=$(tool llama-bench); BATCHED=$(tool llama-batched-bench)
  echo "  llama-bench: ${BENCH:-none}"
  if [ -z "$BATCHED" ] && [ -n "$BENCH" ]; then
    bd=$(cd "$(dirname "$BENCH")/.." && pwd)
    echo "  building llama-batched-bench in $bd"
    nice cmake --build "$bd" --target llama-batched-bench -j 4 > "$OUT/batched_build.log" 2>&1 && BATCHED=$(tool llama-batched-bench) || echo "  build failed: $(tail -2 "$OUT/batched_build.log")"
  fi
  if [ -n "$BENCH" ]; then
    "$BENCH" -m "$MODEL" -ngl 99 -fa 1 -p 512,2000 -n 128 -r 2 -o md 2>/dev/null | grep -E "pp|tg" | sed 's/^/  /'
  fi
  if [ -n "$BATCHED" ]; then
    for pps in "" "-pps"; do
      echo "  -- llama-batched-bench ${pps:-private prompts}, 512 prompt + 128 generated"
      "$BATCHED" -m "$MODEL" -ngl 99 -fa 1 -c 8192 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,4,8 $pps 2>&1 | grep -E "^\|" | sed 's/^/  /'
    done
  else echo "  (no llama-batched-bench)"; fi
fi
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) ($FAILS failures; out $OUT)"
