# sysmon.sh - sourced by the laptop bundles: free RAM, swap, battery %, AC online, GPU temp/power every 10 s,
# fsync'd so the last line survives a hard power-off (the 2026-12-07 01:00Z crash left no kernel log lines).
sysmon_line() {
  local bat ac
  bat=$(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null | head -1); ac=$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1)
  echo "$(date -u +%H:%M:%S) mem_avail_MiB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) swap_used_MiB=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) bat=${bat:-?}% ac=${ac:-?} gpu=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)"
}
sysmon_start() { ( while true; do sysmon_line >> "$1"; sync "$1" 2>/dev/null; sleep 10; done ) & SYSMON_PID=$!; }
sysmon_now() { echo "[sysmon] $(sysmon_line)"; }
sysmon_stop() { kill $SYSMON_PID 2>/dev/null; }
