#!/bin/bash
# UIO inference-path audit: measurement bundle (no kernel changes; the cubins are the committed ones). ~35-45 min.
#   Q  Qwen3-1.7B BF16, our engine: decode per-op profile (QWEN3_PROF=2, layer-0 shapes + head, attention at
#      positions 0/511/1999/3999) and the prefill per-op profile (2000-token prompt, PF 128), for base (fused qkv),
#      plain qkv, gate/up+SwiGLU fused, RoPE table; base twice (noise). Probes: B1 DRAM copy GB/s, B2 L2-resident
#      copy GB/s, G1 launch gap of an empty kernel. Gate: decode hash p0 x64 with the profiler on = 83d1a8c2ee4240b0
#      (instrumentation runs after the tokens and must not touch them). ~10 min
#   S  Bonsai-9B single stream: per-kernel GPU time of the decode segments + one prefill pass at depth 2048 / 8000 /
#      16000 (prefill_profile.py, BONSAI_SV_PROFILE=1, PROF), plus TTFT at each depth. ~10 min
#   A  Bonsai-9B agents: run_prof.sh (APROF at widths 1-16, 16 agents x 4K, DeltaNet / attention / GEMM / prep per
#      agent, host ms per pass) + kernel_audit (registers / occupancy). ~10-12 min
#   H  host side of the serve path: tokenizer build, encode 2K/16K/32K cold + warm, streaming detokenise, sampled pick
#      (host_probe.py, CPU only). ~1-2 min
#   N  hardware counters: only if nvprof exists (CUDA <= 11 tools; ncu has no Pascal support): llama.cpp on the same
#      Qwen3 BF16 file, dram_read_bytes / l2 hit rate for tg 32 and pp 512. Our engine has no libcuda, so counters
#      cannot attach to it; its bytes come from timing x the probes above. Skipped (with a line) otherwise. nvprof
#      --metrics hung (traced/stopped, immune to SIGTERM) on driver 550 + Pascal on 2026-12-14: SIGKILL timeout, counters
#      from a killed sub-run count as missing.
# Env: PARTS ("Q S A H N"), QMODEL, BMODEL. Log: ~/uio-runs/audit-<UTC>/run.log, SUMMARY.md
HERE="$(cd "$(dirname "$0")" && pwd)"; Q3="$HERE/../qwen3_17b"; BON="$HERE/../../llmasm/bonsai"
QMODEL=${QMODEL:-$HOME/1060/models/qwen3-1.7b/Qwen3-1.7B-BF16.gguf}
BMODEL=${BMODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
PARTS=${PARTS:-"Q S A H N"}
OUT=${OUT:-$HOME/uio-runs/audit-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_audit.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) parts: $PARTS out $OUT"
has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
FAILS=0
. "$BON/gpu_wait.sh" 2>/dev/null && gpu_wait
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'

if has Q; then
  echo "== Q. Qwen3-1.7B BF16 per-op profiles + probes"
  [ -f "$QMODEL" ] || { echo "  missing $QMODEL"; FAILS=$((FAILS+1)); }
  gcc -O2 -Wall -Wno-unused-function -o "$Q3/qwen3_bf16" "$Q3/qwen3_bf16.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
  BIN="$Q3/qwen3_bf16"; CUBIN="$Q3/bf16_kernels.cubin"
  ids0=$(python3 -c "import json;print(','.join(map(str,json.load(open('$Q3/ref_fp32.json'))['runs'][0]['prompt_ids'])))")
  l2k=$(python3 -c "import json;print(','.join(map(str,json.load(open('$Q3/prompts_long.json'))['prompts']['2000'])))")
  h=$(env QWEN3_FUSE=1 QWEN3_HASH=1 QWEN3_PROF=2 QWEN3_PROF_POS=0 timeout 600 "$BIN" "$QMODEL" "$CUBIN" "$ids0" 64 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
  echo "  gate: decode hash p0 x64 with QWEN3_PROF=2: ${h:-none} $([ "$h" = 83d1a8c2ee4240b0 ] && echo '= baseline' || { echo DIFFERENT; })"
  [ "$h" = 83d1a8c2ee4240b0 ] || FAILS=$((FAILS+1))
  for c in base plain gufuse rope2 base2; do
    case $c in base|base2) e="QWEN3_FUSE=1";; plain) e="QWEN3_FUSE=0";; gufuse) e="QWEN3_FUSE=1 QWEN3_GUFUSE=1";; rope2) e="QWEN3_FUSE=1 QWEN3_ROPE=2";; esac
    echo "  -- $c ($e)"
    env $e QWEN3_PF=128 QWEN3_PROF=2 QWEN3_PROF_POS=0,511,1999,3999 timeout 900 "$BIN" "$QMODEL" "$CUBIN" "$l2k" 64 4096 > "$OUT/q_$c.log" 2>&1 || { echo "  $c FAILED"; tail -5 "$OUT/q_$c.log"; FAILS=$((FAILS+1)); }
    grep -E "\] (prompt|decode) |profile|^\[qwen3bf16\]   |probe" "$OUT/q_$c.log" | sed 's/^\[qwen3bf16\] /    /'
  done
fi

if has S; then
  echo "== S. Bonsai-9B single stream: per-kernel decode + prefill pass at depth"
  gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (bonsai build)"; exit 1; }
  timeout 1800 python3 "$BON/prefill_profile.py" --model "$BMODEL" --lens 2048,8000,16000 --ctx 32768 > "$OUT/s_prof.log" 2>&1 || FAILS=$((FAILS+1))
  grep -E "^\[serve\].*layers|\[prof\]|PROFILE SUMMARY|TTFT|FAIL" "$OUT/s_prof.log" | head -400
fi

if has A; then
  echo "== A. Bonsai-9B agents (run_prof.sh)"
  bash "$BON/run_prof.sh" > "$OUT/a_prof.log" 2>&1; rc=$?
  grep -vE "^\s*$" "$OUT/a_prof.log" | grep -E "==|SUMMARY|width|agents|us|ms|RESULT|regs|occ" | head -300
  [ $rc = 0 ] || FAILS=$((FAILS+1))
fi

if has H; then
  echo "== H. host side of the serve path"
  timeout 900 python3 "$HERE/host_probe.py" --model "$BMODEL" --lens 2000,16000,32000 || FAILS=$((FAILS+1))
fi

if has N; then
  echo "== N. hardware counters (nvprof on stock llama.cpp, if available)"
  NVP=$(command -v nvprof || ls /usr/local/cuda*/bin/nvprof 2>/dev/null | head -1)
  BENCH=""; for d in ${LLAMA_BIN:-} $(ls -d $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin 2>/dev/null | grep -viE "prism|fork|k1|pascal"); do
    [ -x "$d/llama-bench" ] && { BENCH="$d/llama-bench"; break; }; done
  if [ -z "$NVP" ] || [ -z "$BENCH" ]; then echo "  skipped: nvprof ${NVP:-missing}, llama-bench ${BENCH:-missing}"
  else
    for w in "-p 0 -n 32" "-p 512 -n 0"; do
      echo "  -- llama-bench $w (nvprof, aggregated over kernels)"
      timeout -s KILL 600 "$NVP" --profile-child-processes --print-gpu-summary --metrics dram_read_bytes,dram_write_bytes,l2_tex_hit_rate \
        "$BENCH" -m "$QMODEL" -ngl 99 -fa 1 -r 1 $w > "$OUT/n_$(echo $w | tr -d ' -').log" 2>&1
      grep -E "dram_read_bytes|dram_write_bytes|l2_tex_hit_rate|Error|error" "$OUT/n_$(echo $w | tr -d ' -').log" | sort | uniq -c | sort -rn | head -20
    done
  fi
fi

{ echo "# UIO audit bundle $(date -u +%FT%TZ)"; echo "git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null), parts $PARTS, FAILS=$FAILS"; echo; echo '```'
  grep -E "gate:|probe|layer total|per token|pos +[0-9]+ |\] (prompt|decode) |PROFILE SUMMARY|HOST|skipped|FAILED" "$OUT/run.log"; echo '```'; } > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) (FAILS=$FAILS) out $OUT"
