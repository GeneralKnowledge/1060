#!/bin/bash
# Second overnight agent bundle (16-agent interactive server work), ~45-55 minutes: run_join.sh (chunked prefill /
# decode priority / fused), run_prof.sh (where a pass's time goes, 1-16 agents), run_prefix.sh (shared system
# prompt in flight), run_fuse.sh (fused passes vs alone, 8 agents, + paged). Each writes its own log; this prints
# every RESULT line at the end. Env: SKIP="join prof prefix fuse" (any of them).
HERE="$(cd "$(dirname "$0")" && pwd)"
R=()
for s in join prof prefix fuse; do
  case " ${SKIP:-} " in *" $s "*) continue;; esac
  echo "######## run_$s.sh"
  bash "$HERE/run_$s.sh" 2>&1 | tail -60
  R+=("run_$s.sh: ${PIPESTATUS[0]}")
done
echo "######## summary"; printf '%s\n' "${R[@]}"
for s in join prof prefix fuse; do l=$(ls -td "$HERE/${s}_runs"/*/ 2>/dev/null | head -1); [ -n "$l" ] && echo "$s: $(grep '^RESULT' "$l/run.log" | tail -1) ($l)"; done
