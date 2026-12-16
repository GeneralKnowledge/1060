# sourced by the run/bench scripts: wait (up to GPU_WAIT_MAX s, default 900) until no other job uses the
# laptop GPU. nvidia-smi does not list our no-libcuda engines (they open /dev/nvidia0 directly), so
# also look for them and for llama.cpp tools by name. FORCE=1 skips the wait.
gpu_busy() {
  local apps others
  apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
  # match the process name (comm, max 15 chars), not the command line: a script called run_q2_bench.sh
  # (or this shell's own subshells) must not count as a GPU job
  others=$(pgrep -l '^(bonsai_pascal|bonsai_serve|q2_bench|qwen3_pascal|tprobe|ptq1_bench|ternary_lab|width_bench|llama-.*|test-backend-.*)$')
  [ -n "$apps$others" ] && { echo "$apps"; echo "$others"; return 0; }
  return 1
}
gpu_wait() {
  [ -n "${FORCE:-}" ] && return 0
  local waited=0 max=${GPU_WAIT_MAX:-900}
  while gpu_busy >/tmp/gpu_wait_$$.txt; do
    [ $waited = 0 ] && { echo "GPU busy, waiting (up to ${max}s):"; cat /tmp/gpu_wait_$$.txt; }
    [ $waited -ge $max ] && { echo "GPU still busy after ${max}s; giving up (FORCE=1 overrides)"; rm -f /tmp/gpu_wait_$$.txt; exit 1; }
    sleep 30; waited=$((waited + 30))
  done
  rm -f /tmp/gpu_wait_$$.txt
  [ $waited -gt 0 ] && echo "GPU free after ${waited}s"
  return 0
}
