#!/bin/bash
# Step 2 (needs sudo, you run it over SSH, AFTER install_580.sh + reboot + run_control.sh on 580):
# record every register access the STOCK 580 driver makes while it takes our GTX 1060's memory clock
# from idle (P8, 405 MHz) to full speed (P0) under our 9B decode and back. This is the input for a
# GP106 memory-clock module in the nvdriver fork (same method upstream used for the GTX 1070 Ti/1080).
# Observation only: nvdriver is never loaded, nothing is written to the GPU beyond what the stock
# driver does itself, nothing persists. ~5 min.
#   ./capture_mclk_trace.sh            checks the preconditions, changes nothing
#   ./capture_mclk_trace.sh --yes      reloads the stock driver under the kernel's mmiotrace tracer
# While tracing, the kernel takes every CPU but one offline (they come back at the end) and SSH may
# feel slow. If anything hangs: sudo reboot (the trace is lost, nothing else is affected).
# Out: ~/mclk-trace/<UTC>/ (mmiotrace.txt.xz, clocks.csv, notes.txt). Paste notes.txt back; the
# coordinator will tell you how to get the .xz to the cloud (it may be tens of MB).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; LL="$HERE/../../.."
T=/sys/kernel/tracing
OUT="$HOME/mclk-trace/$(date -u +%Y%m%dT%H%MZ)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
ok=1
VER=$(sed -n 's/.*Kernel Module *\(for [^ ]* \)\?\([0-9][0-9.]*\).*/\2/p' /proc/driver/nvidia/version 2>/dev/null | head -1)
echo "stock driver loaded: ${VER:-none}"; case "$VER" in 580.178.04) ;; *) echo "  NEED exactly the stock 580.178.04 driver loaded (install_580.sh + reboot first); nothing else is allowed"; ok=0;; esac
lsmod | grep -q '^nvidia_rs' && { echo "  nvidia_rs is loaded: this must be the stock driver"; ok=0; }
grep -q '^CONFIG_MMIOTRACE=y' /boot/config-$(uname -r) 2>/dev/null && echo "kernel mmiotrace: yes" || { echo "  kernel $(uname -r) has no CONFIG_MMIOTRACE: cannot trace (needs another kernel; stop here)"; ok=0; }
pgrep -af 'bonsai|qwen3_pascal|llama-|run_night|run_control|nvtop' && { echo "  GPU jobs running (above): stop them first"; ok=0; }
echo "power: $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 | sed 's/1/on AC/;s/0/ON BATTERY/') (use the 130 W barrel charger)"
[ -f "$MODEL" ] || { echo "  missing $MODEL"; ok=0; }
[ $ok = 1 ] || { echo "preconditions not met"; exit 1; }
[ "${1:-}" = "--yes" ] || { echo; echo "preconditions OK. Re-run with --yes to record (asks for your sudo password once)."; exit 0; }

mkdir -p "$OUT"; N="$OUT/notes.txt"; note() { echo "$*" | tee -a "$N"; }
gcc -O2 -Wall -Wno-unused-function -o "$LL/bonsai/bonsai_pascal" "$LL/bonsai/bonsai_pascal.c" -lm || exit 1
sudo -v || exit 1
note "capture $(date -u +%FT%TZ) driver $VER kernel $(uname -r) git $(git -C "$HERE" rev-parse --short HEAD)"
note "$(lspci -nn -D -d 10de: | head -1)"
BDF=$(lspci -D -d 10de: | awk '/VGA|3D/{print $1; exit}')
pm() { note "runtime PM $1: status=$(cat /sys/bus/pci/devices/$BDF/power/runtime_status 2>/dev/null) control=$(cat /sys/bus/pci/devices/$BDF/power/control 2>/dev/null) power_state=$(cat /sys/bus/pci/devices/$BDF/power_state 2>/dev/null)"; }
pm "before unload"
# Warm vs cold: the trace shows which entry state the stock driver found (first read of 0x132000:
# 0x98010002 = P8 left by a driver, 0x18010000 = power-on/VBIOS state, as on GP104). A reload on an
# Optimus laptop may hit either if the GPU dropped to D3cold in between; the analysis checks it.
PERS=$(systemctl is-active nvidia-persistenced 2>/dev/null)
[ "$PERS" = active ] && sudo systemctl stop nvidia-persistenced
note "unloading the stock modules"
for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do lsmod | grep -q "^$m " && { sudo rmmod $m || { note "rmmod $m failed (something still uses the GPU)"; exit 1; }; }; done
mountpoint -q $T || sudo mount -t tracefs nodev $T
sudo sh -c "echo 262144 > $T/buffer_size_kb"
sudo sh -c "cat $T/trace_pipe > '$OUT/mmiotrace.txt'" & CAT=$!
sleep 1
sudo sh -c "echo mmiotrace > $T/current_tracer" || { note "could not start mmiotrace"; sudo kill $CAT; exit 1; }
mark() { sudo sh -c "echo '$1' > $T/trace_marker"; note "$(date -u +%T) MARK $1"; }
mark "FORGE load nvidia"; sudo modprobe nvidia && sudo modprobe nvidia_uvm
pm "after load"; mark "FORGE idle"; nvidia-smi --query-gpu=pstate,clocks.sm,clocks.mem --format=csv,noheader | tee -a "$N"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader -lms 250 > "$OUT/clocks.csv" & SMI=$!
sleep 5
mark "FORGE load start (9B decode)"
TOKS=760,6511,314,9338,369
note "driver guard: NVP_ALLOW_UNTESTED_DRIVER=1 for stock 580.178.04 only (approved trace run; 580 layouts untested on hardware)"
NVP_ALLOW_UNTESTED_DRIVER=1 timeout 600 "$LL/bonsai/bonsai_pascal" "$MODEL" "$LL/bonsai/bonsai_kernels.cubin" "$TOKS" 1500 2048 2>&1 | tr '\r' '\n' | grep -E 'decode|uploaded|FAIL|DIE' | tee -a "$N"
mark "FORGE load end"
sleep 40   # stock driver drops P0 -> P8 after ~10-30 s idle; keep the down-switch in the trace
mark "FORGE idle again"
kill $SMI 2>/dev/null
sudo sh -c "echo nop > $T/current_tracer"; sleep 1; sudo kill $CAT 2>/dev/null; wait $CAT 2>/dev/null
[ "$PERS" = active ] && sudo systemctl start nvidia-persistenced
note "CPUs online again: $(cat /sys/devices/system/cpu/online)"
note "trace lines: $(wc -l < "$OUT/mmiotrace.txt"), markers: $(grep -c 'MARK' "$OUT/mmiotrace.txt"), lost-event lines: $(grep -ci 'lost\|dropped' "$OUT/mmiotrace.txt")"
python3 - "$OUT/clocks.csv" <<'PY' | tee -a "$N"
import sys
rows=[l.strip().split(', ') for l in open(sys.argv[1]) if l.count(',')>=5]
seen=[]
for r in rows:
    k=(r[1], r[3])
    if not seen or seen[-1][1:]!=k: seen.append((r[0],)+k)
print("memory clock transitions (time, pstate, MHz):"); [print("  ", *s) for s in seen[:20]]
PY
xz -T0 -6 "$OUT/mmiotrace.txt" && note "trace: $OUT/mmiotrace.txt.xz ($(du -h "$OUT/mmiotrace.txt.xz" | cut -f1))"
note "done. Paste $N back."
