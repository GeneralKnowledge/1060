#!/bin/bash
# ONE laptop run for the scheduler work (2026-12-12), replacing three separate queue items. Measurements unchanged:
#   A  run_sched.sh        full arrival benchmark: single,fixed,default,wc x S1-S9, 8 slots x 8K (~32 min)
#   B  run_sched3.sh       step 3: serve self-tests, spill probe, default vs eas on S4,S5,S9 with AGEMM 1 9 (~15-20 min)
#   C  ../../eas/run_eas_replay.sh  EAS real-engine replay, busiest MINUTES=6 of the 4x hungry trace, default vs eas (~15 min)
#   D  run_sched4.sh       step 4 (adaptive concurrency): default vs width, eas vs easw, exactness (~15-20 min; not in the default PARTS)
# Parts run one after another (each waits for a free GPU and rebuilds); a failing part does not stop the next one.
# Env: MODEL; A_ENV / B_ENV / C_ENV = extra "VAR=value ..." for one part only (cloud tests); PARTS (default "A B C").
# Output: sched_runs/<time>-all/{A,B}/ + the EAS replay dir, and one SUMMARY.txt with a section per thread.
HERE="$(cd "$(dirname "$0")" && pwd)"; EAS="$HERE/../../eas"
ALL="$HERE/sched_runs/$(date -u +%Y%m%dT%H%MZ)-all"; mkdir -p "$ALL"
S="$ALL/SUMMARY.txt"
echo "== run_sched_all.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $ALL" | tee "$ALL/run.log"
declare -A RES
for p in ${PARTS:-A B C}; do
  t0=$(date +%s)
  case $p in
    A) env OUT="$ALL/A" ${A_ENV:-} bash "$HERE/run_sched.sh" > "$ALL/A.log" 2>&1; d="$ALL/A" ;;
    B) env OUT="$ALL/B" ${B_ENV:-} bash "$HERE/run_sched3.sh" > "$ALL/B.log" 2>&1; d="$ALL/B" ;;
    D) env OUT="$ALL/D" ${D_ENV:-} bash "$HERE/run_sched4.sh" > "$ALL/D.log" 2>&1; d="$ALL/D" ;;
    C) env MINUTES=${MINUTES:-6} ${C_ENV:-} bash "$EAS/run_eas_replay.sh" > "$ALL/C.log" 2>&1
       d=$(ls -td "$EAS"/replay_runs/*/ 2>/dev/null | head -1); d=${d%/}; ln -sfn "$d" "$ALL/C" ;;
  esac
  RES[$p]="$(grep -E '^RESULT' "$ALL/$p.log" | tail -1) [$(( ($(date +%s) - t0) / 60 )) min]"
  echo "part $p: ${RES[$p]}" | tee -a "$ALL/run.log"
done
{
  echo "######## run_sched_all $(date -u +%FT%TZ)  $ALL"
  for p in ${PARTS:-A B C}; do echo "part $p: ${RES[$p]}"; done
  if [[ " ${PARTS:-A B C} " == *" A "* ]]; then
    echo; echo "######## SCHEDULER THREAD - A: arrival benchmark (run_sched.sh)"
    grep -E "^(selftest|RESULT)" "$ALL/A.log"; cat "$ALL/A/SUMMARY.txt" 2>/dev/null || echo "(no SUMMARY)"
  fi
  if [[ " ${PARTS:-A B C} " == *" B "* ]]; then
    echo; echo "######## SCHEDULER THREAD - B: step 3 (run_sched3.sh)"
    grep -E "^(OK spill|selftest|RESULT)" "$ALL/B.log"; cat "$ALL/B/SUMMARY.txt" 2>/dev/null || echo "(no SUMMARY)"
  fi
  if [[ " ${PARTS:-A B C} " == *" D "* ]]; then
    echo; echo "######## SCHEDULER THREAD - D: step 4 adaptive concurrency (run_sched4.sh)"
    grep -E "^(selftest|RESULT)" "$ALL/D.log"; cat "$ALL/D/SUMMARY.txt" 2>/dev/null || echo "(no SUMMARY)"
  fi
  if [[ " ${PARTS:-A B C} " == *" C "* ]]; then
    echo; echo "######## EAS THREAD - C: real-engine replay (run_eas_replay.sh, MINUTES=${MINUTES:-6})"
    tail -3 "$ALL/C.log"; cat "$ALL/C/SUMMARY.txt" 2>/dev/null || echo "(no SUMMARY)"
  fi
} > "$S"
echo "RESULT: done (summary $S)" | tee -a "$ALL/run.log"
