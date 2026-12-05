# sourced by the run/bench scripts: wait (up to GPU_WAIT_MAX s, default 900) until no other job uses the
# laptop GPU. nvidia-smi does not list our no-libcuda engines (they open /dev/nvidia0 directly), so
# also look for them and for llama.cpp tools by name. FORCE=1 skips the wait.
gpu_busy() {
  local apps others
  apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
  others=$(pgrep -af 'bonsai_pascal|q2_bench|qwen3_pascal|tprobe|ptq1_bench|llama-server|llama-bench|llama-cli|llama-completion|test-backend-ops' | grep -v -e "^$$ " -e pgrep)
  [ -n "$apps$others" ] && { echo "$apps"; echo "$others"; return 0; }
  return 1
}
gpu_wait() {
  [ -n "$FORCE" ] && return 0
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
