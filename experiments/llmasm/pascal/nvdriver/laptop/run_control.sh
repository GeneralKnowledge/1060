#!/bin/bash
# Stock-driver control for the nvdriver fork (no sudo, nothing installed, nothing persists).
# Run once on 550 now, again on stock 580 after the upgrade, later on nvdriver. ~15 min.
#   env        driver/kernel/package facts needed for the upgrade and the clock trace (read-only)
#   init       10 separate engine processes: init + kernel launches + checked results (qwen3 UNIT)
#   bandwidth  Q2_0 mat-vec GB/s on real 9B tensors (q2_bench)
#   decode     bench_bonsai.sh (ours vs llama.cpp, 3x3 interleaved) with clocks sampled every 0.5 s
#   prefill    9B prompt of 256 and 1024 tokens (TTFT), VRAM report
# Out: nvdriver/laptop/control_runs/<UTC>-<driver>/SUMMARY.txt (+ logs). Paste SUMMARY.txt back.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; LL="$HERE/../../.."   # experiments/llmasm
DRV=$(sed -n 's/.*Kernel Module *\(for [^ ]* \)\?\([0-9][0-9.]*\).*/\2/p' /proc/driver/nvidia/version 2>/dev/null | head -1)
OUT="$HERE/control_runs/$(date -u +%Y%m%dT%H%MZ)-${DRV:-nodriver}"; mkdir -p "$OUT"
S="$OUT/SUMMARY.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
# Driver guard stays conservative: nvp.h itself only trusts 550.163.01. The ONE extra version this
# script will run against is stock 580.178.04 (the user-approved upgrade; 580 layouts are
# model-tested only), and it says so in SUMMARY.txt. Anything else stops here.
case "$DRV" in
  550.163.01) GUARD="tested (no override)";;
  580.178.04) export NVP_ALLOW_UNTESTED_DRIVER=1; GUARD="UNTESTED on hardware: NVP_ALLOW_UNTESTED_DRIVER=1 set for 580.178.04 only (approved stock-580 control run)";;
  *) echo "driver '${DRV:-none}' is neither 550.163.01 nor 580.178.04: not running (no override)"; rmdir "$OUT" 2>/dev/null; exit 2;;
esac
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
say "== run_control.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) driver ${DRV:-none} NVP_ABI=${NVP_ABI:-auto}"
say "driver guard: $GUARD"

say; say "== env (read-only)"
{ uname -r; cat /proc/driver/nvidia/version 2>/dev/null | head -2
  lspci -nn -D -d 10de: ; echo "kernel MMIOTRACE: $(grep -h MMIOTRACE /boot/config-$(uname -r) 2>/dev/null | tr '\n' ' ')"
  echo "secure boot: $(mokutil --sb-state 2>&1 | head -1)"; echo "persistenced: $(systemctl is-active nvidia-persistenced 2>&1)"
  for d in /sys/bus/pci/devices/*; do [ "$(cat $d/vendor 2>/dev/null)" = 0x10de ] || continue; case "$(cat $d/class)" in 0x0300*|0x0302*) ;; *) continue;; esac
    echo "runtime PM $(basename $d): status=$(cat $d/power/runtime_status 2>/dev/null) control=$(cat $d/power/control 2>/dev/null) d3cold_allowed=$(cat $d/d3cold_allowed 2>/dev/null) power_state=$(cat $d/power_state 2>/dev/null)"; done
  echo "modules: $(lsmod | awk '/^nvidia/{printf "%s ", $1}')"
  echo "GPU users: $(ls -l /proc/[0-9]*/fd 2>/dev/null | grep -c '/dev/nvidia') open fds (own processes only)"
  echo "installed nvidia/cuda packages:"; dpkg-query -W -f='  ${Status} ${Package} ${Version}\n' '*nvidia*' 'libcuda*' '*cuda-toolkit*' 2>/dev/null | grep '^  install ok installed' | sed 's/install ok installed //'
  echo "candidates:"; apt-cache policy nvidia-driver-580 nvidia-headless-580 nvidia-utils-580 2>/dev/null | grep -E '^[a-z]|Candidate|Installed'
  nvidia-smi -q -d CLOCK,PERFORMANCE,POWER 2>/dev/null | grep -E 'Graphics|SM |Memory |Performance State|Power Limit|Max Clocks' | head -24
  nvidia-smi -q -d SUPPORTED_CLOCKS 2>/dev/null | grep -E 'Memory' | sort | uniq -c | head -8
} 2>&1 | tee -a "$S"

. "$LL/bonsai/gpu_wait.sh"; gpu_wait

say; say "== init: 10 separate engine processes (init + launches + checked results)"
pass=0
for i in $(seq 1 10); do
  UNIT=1 "$LL/pascal/run_qwen3.sh" > "$OUT/init_$i.log" 2>&1
  RC=$?; NU=$(grep -c '^\[unit\]' "$OUT/init_$i.log"); NB=$(grep '^\[unit\]' "$OUT/init_$i.log" | grep -vc ' 0 bad elements')
  if [ $RC = 0 ] && [ "$NU" -gt 0 ] && [ "$NB" = 0 ] && ! grep -qE 'FAIL|DIE|Xid|untested' "$OUT/init_$i.log"; then pass=$((pass+1)); else say "  init $i FAILED: $(grep -m2 -E 'FAIL|DIE|Xid|untested' "$OUT/init_$i.log")"; fi
done
say "  $pass/10 passed"

say; say "== bandwidth: Q2_0 mat-vec on real 9B tensors"
"$LL/bonsai/run_q2_bench.sh" > "$OUT/q2_bench.log" 2>&1; say "  exit $?"
grep -E 'GB/s' "$OUT/q2_bench.log" | head -12 | sed 's/^/  /' | tee -a "$S"

say; say "== decode: bench_bonsai.sh with clocks sampled"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used --format=csv,noheader,nounits -lms 500 > "$OUT/clocks.csv" 2>&1 & SMI=$!
"$LL/bonsai/bench_bonsai.sh" > "$OUT/decode.log" 2>&1; DRC=$?
kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
say "  exit $DRC"; grep -E 'no-CUDA engine :|llama.cpp CUDA :|speed-up|BENCH|uploaded in' "$OUT/decode.log" | tail -12 | sed 's/^/  /' | tee -a "$S"
python3 - "$OUT/clocks.csv" <<'PY' | tee -a "$S"
import sys, statistics as st
rows=[l.split(', ') for l in open(sys.argv[1]) if l.count(',')>=6]
busy=[r for r in rows if r[1].strip()=='P0' or float(r[4] or 0)>20]
def med(i, rs): 
    v=[float(r[i]) for r in rs if r[i].strip().replace('.','',1).isdigit()]; return (st.median(v), min(v), max(v)) if v else None
print(f"  clocks while busy ({len(busy)}/{len(rows)} samples): SM MHz med/min/max {med(2,busy)}, MEM MHz {med(3,busy)}, W {med(4,busy)}, C {med(5,busy)}, VRAM MiB max {med(6,rows)}")
print(f"  pstates seen: {sorted(set(r[1].strip() for r in rows))}")
PY

say; say "== prefill: 9B prompts of 256 and 1024 tokens"
gcc -O2 -Wall -Wno-unused-function -o "$LL/bonsai/bonsai_pascal" "$LL/bonsai/bonsai_pascal.c" -lm 2>>"$OUT/prefill.log"
for n in 256 1024; do
  TOKS=$(python3 -c "print(','.join(str(760+(i*37)%4000) for i in range($n)))")
  timeout 600 "$LL/bonsai/bonsai_pascal" "$MODEL" "$LL/bonsai/bonsai_kernels.cubin" "$TOKS" 8 2048 2>&1 | tr '\r' '\n' > "$OUT/prefill_$n.log"
  say "  $n tokens (exit $?): $(grep -m1 -E 'prompt [0-9]+ tokens' "$OUT/prefill_$n.log" | sed 's/.*run 1: //') | $(grep -m1 -iE 'vram' "$OUT/prefill_$n.log")"
done

say; say "== kernel messages during the run"
journalctl -k --since "-30min" --no-pager 2>/dev/null | grep -iE 'xid|nvrm|nvidia' | tail -8 | sed 's/^/  /' | tee -a "$S"
say "== done: $S"
