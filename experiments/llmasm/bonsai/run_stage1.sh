#!/bin/bash
# run_stage1.sh - upstream-study Stage 1 laptop bundle (2026-12-13): M1 (MTP verify identity guard),
# P1 (execution-layout invariance), X1 (zero-copy weights probe). One run, ~45-60 min, GPU only, nothing installed.
# Each ticket's results are reported on their own (no combined headline).
#
#   cd ~/1060-stage1 && git fetch -q origin claude/project-thread-w13grz && git checkout -q --detach FETCH_HEAD && \
#     cd experiments/llmasm/bonsai && ./run_stage1.sh > /dev/null 2>&1; d=$(ls -td ~/stage1-runs/*/ | head -1); cat $d/SUMMARY.md
#
# PARTS="x1 m1 guard p1" (default all), OUT=~/stage1-runs/<utc>. Run 2 (M1 follow-up, ~25 min):
#   PARTS="x1 m1b guard p1r p1n" X1_IDENT_ONLY=1 GUARD27=0 ./run_stage1.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
M=$HOME/1060/models
Q2=${Q2:-$M/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP9=${MTP9:-$M/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
P9=${P9:-$(ls $M/*9B*PTQ1_0*repack*.gguf 2>/dev/null | head -1)}
B27=${B27:-$(ls $M/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
G27=${G27:-$M/Ternary-Bonsai-2-27B-PTQ1_0-MTPgraft-Q8_0.gguf}
BASE=${BASE:-6a460fd}   # branch point (gkdu7e) = engine before the identity guard
PARTS=${PARTS:-"x1 m1 guard p1"}
OUT=${OUT:-$HOME/stage1-runs/$(date -u +%Y%m%dT%H%MZ)}
mkdir -p "$OUT"
START=$(date +%s)
ts() { date -u +%H:%M:%SZ; }
log() { echo "[$(ts)] $*" | tee -a "$OUT/run.log"; }
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
has() { [[ " $PARTS " == *" $1 "* ]]; }

log "stage1 at $(git rev-parse --short HEAD) parts: $PARTS"
log "models: Q2=$Q2 MTP9=$MTP9 P9=${P9:-none} B27=${B27:-none} G27=$G27"
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm 2>&1 | tee -a "$OUT/run.log" || { log "build bonsai_serve FAILED"; exit 1; }
gcc -O2 -Wall -Wno-unused-function -o sysmem_probe sysmem_probe.c -lm 2>&1 | tee -a "$OUT/run.log" || { log "build sysmem_probe FAILED"; exit 1; }
if git show "$BASE:experiments/llmasm/bonsai/bonsai_serve.c" > .bonsai_serve_base.c 2>/dev/null; then
  gcc -O2 -Wall -Wno-unused-function -o bonsai_serve_base .bonsai_serve_base.c -lm 2>&1 | tail -3 | tee -a "$OUT/run.log"; rm -f .bonsai_serve_base.c
else log "base $BASE not available: guard A/B skipped"; PARTS=${PARTS/guard/}; fi

# ---------------- X1: zero-copy weights probe + M1 kernel unit identity ----------------
if has x1; then
  [ "${X1_IDENT_ONLY:-0}" = 1 ] && export NO_SYS=1
  if [ -n "${B27:-}" ]; then
    log "X1 27B (layers 0 = DeltaNet, 3 = attention), BASE_TOKS 17.8"
    LAYERS=0,3 BASE_TOKS=${BASE27:-17.8} timeout 1200 ./sysmem_probe "$B27" bonsai_kernels.cubin > "$OUT/x1_27b.log" 2>&1; log "X1 27B exit $?"
  fi
  if [ -n "${P9:-}" ]; then
    log "X1 9B PTQ1_0 (layers 0, 3), BASE_TOKS 58.6"
    LAYERS=0,3 BASE_TOKS=${BASE9:-58.6} timeout 900 ./sysmem_probe "$P9" bonsai_kernels.cubin > "$OUT/x1_9b.log" 2>&1; log "X1 9B exit $?"
  fi
fi

# ---------------- M1: plain vs MTP (same greedy settings), first divergent token + pass config ----------------
ident() {   # label model a_env b_env timeout [extra args]
  local lab=$1 mod=$2 ae=$3 be=$4 to=$5; shift 5
  log "M1 $lab"
  timeout "$to" python3 engine_identity.py --model "$mod" --label "$lab" --a-env "$ae" --b-env "$be" "$@" > "$OUT/m1_$lab.log" 2>&1
  log "M1 $lab exit $? : $(grep -E '^RESULT' "$OUT/m1_$lab.log" | tail -1)"
}
if has m1b; then   # follow-up (run 2): the M1 rows run 1 could not finish or that the c3 / c4 change touches
  [ -n "${B27:-}" ] && [ -f "$G27" ] && ident b27_mtp "$B27" "" "BONSAI_MTP=$G27" 2400 --quick --ctx 1536 --gen 96
  if [ -n "${P9:-}" ]; then
    ident p9_rs0 "$P9" "" "BONSAI_MTP=$MTP9,BONSAI_PTQ1_RS=0" 1500
    ident p9_c34 "$P9" "" "BONSAI_MTP=$MTP9,BONSAI_PTQ1_C34=1" 1200 --quick
  fi
fi
if has m1; then
  ident q2_adapt "$Q2" "" "BONSAI_MTP=$MTP9" 1500
  ident q2_nd1 "$Q2" "" "BONSAI_MTP=$MTP9,BONSAI_ND_ADAPT=0,BONSAI_ND=1" 1200 --quick
  ident q2_nd2 "$Q2" "" "BONSAI_MTP=$MTP9,BONSAI_ND_ADAPT=0,BONSAI_ND=2" 1200 --quick
  ident q2_kv32 "$Q2" "BONSAI_KV=32" "BONSAI_KV=32,BONSAI_MTP=$MTP9" 1200 --quick
  if [ -n "${P9:-}" ]; then
    ident p9_mtp "$P9" "" "BONSAI_MTP=$MTP9" 1500                                       # default: ring 5, ra3 (K % 4096 == 0)
    ident p9_rs0 "$P9" "" "BONSAI_MTP=$MTP9,BONSAI_PTQ1_RS=0" 1500                      # 3-column verify -> identity guard
    ident p9_c34 "$P9" "" "BONSAI_MTP=$MTP9,BONSAI_PTQ1_C34=1" 1200 --quick             # 3-column verify on k_ptq1c3
    ident p9_ring "$P9" "" "BONSAI_SV_RING=5" 1200 --quick --a-name one-slot --b-name ring                            # plain one-slot vs plain ring state
  fi
  if [ -n "${B27:-}" ] && [ -f "$G27" ]; then
    ident b27_mtp "$B27" "" "BONSAI_MTP=$G27" 2400 --quick --ctx 1536 --gen 96          # default 27B MTP (one slot, 2-column vc2); MTP fits ctx 1536 only
    # 27B ring + MTP (3-column verify) cannot start: k_attn_split handles at most 16 query heads x columns per KV head (run 1)
  fi
fi

# ---------------- M1 side effect: 27B default prompt passes, base binary vs guarded binary ----------------
if has guard && [ -n "${B27:-}" ]; then
  [ "${GUARD27:-1}" = 1 ] && log "GUARD A/B 27B plain"
  [ "${GUARD27:-1}" = 1 ] &&
  timeout 1800 python3 guard_ab.py --model "$B27" --old ./bonsai_serve_base --new ./bonsai_serve --label 27b > "$OUT/guard_27b.log" 2>&1 && log "GUARD 27B done"
  if [ -n "${P9:-}" ]; then
    log "GUARD A/B 9B PTQ1 RS=0 + MTP (the old g8w4 verify)"
    timeout 1200 python3 guard_ab.py --model "$P9" --old ./bonsai_serve_base --new ./bonsai_serve --label p9_rs0 --env "BONSAI_MTP=$MTP9,BONSAI_PTQ1_RS=0" > "$OUT/guard_p9rs0.log" 2>&1; log "GUARD p9 exit $?"
  fi
fi

# ---------------- P1: execution-layout invariance ----------------
if has p1r; then   # run 2: Q2_0 reclassified from the actual trajectories (run 1 re-prefilled the history at the split)
  log "P1r q2 default"; timeout 2400 python3 layout_probe.py --model "$Q2" --label q2 > "$OUT/p1_q2.log" 2>&1; log "P1r q2 exit $?"
  log "P1r q2 PF_SCALE=32"; timeout 1800 python3 layout_probe.py --model "$Q2" --label q2_s32 --env "BONSAI_PF_SCALE=32" --nprompts 3 > "$OUT/p1_q2s32.log" 2>&1; log "P1r q2_s32 exit $?"
fi
if has p1n; then   # P1 fix candidate (user 18:28Z): BONSAI_PF_NARROW=1, prompt passes < 16 tokens on the 16-column prompt kernels
  log "P1n q2 narrow"; timeout 2400 python3 layout_probe.py --model "$Q2" --label q2_narrow --env "BONSAI_PF_NARROW=1" > "$OUT/p1_q2narrow.log" 2>&1; log "P1n q2 exit $?"
  [ -n "${P9:-}" ] && { log "P1n p9 narrow"; timeout 1800 python3 layout_probe.py --model "$P9" --label p9_narrow --env "BONSAI_PF_NARROW=1" --nprompts 3 > "$OUT/p1_p9narrow.log" 2>&1; log "P1n p9 exit $?"; }
  log "P1n TTFT / ids: default vs narrow (same binary)"
  timeout 1200 python3 guard_ab.py --model "$Q2" --old ./bonsai_serve --new ./bonsai_serve --new-env "BONSAI_PF_NARROW=1" --label q2_narrow --rounds 3 > "$OUT/narrow_ttft_q2.log" 2>&1; log "P1n TTFT exit $?"
  timeout 1500 python3 guard_ab.py --model "$Q2" --old ./bonsai_serve --new ./bonsai_serve --env "BONSAI_MTP=$MTP9" --new-env "BONSAI_PF_NARROW=1" --label q2mtp_narrow --rounds 3 > "$OUT/narrow_ttft_q2mtp.log" 2>&1; log "P1n TTFT MTP exit $?"
fi
if has b1 || has s2; then   # Stage 2: B1 depth-0 arm (BONSAI_ND_DEPTH0) and K2 prompt-lookup drafts (BONSAI_K2), both opt-in
  # identity with the arm FORCED (margin -0.9: enters as soon as 4 samples exist; probe every 3rd pass) = many 1-column passes and transitions
  F="BONSAI_ND_DEPTH0=1,BONSAI_ND_D0_MARGIN=-0.9,BONSAI_ND_D0_MIN=4,BONSAI_ND_D0_PROBE=3"
  ident q2_d0forced "$Q2" "" "BONSAI_MTP=$MTP9,$F" 1500 --b-name depth0
  [ -n "${P9:-}" ] && ident p9_d0forced "$P9" "" "BONSAI_MTP=$MTP9,$F" 1500 --b-name depth0
  if has s2; then   # K2 identity with the shortest matches (3 tokens: lookup drafts as often as possible)
    ident q2_k2 "$Q2" "" "BONSAI_MTP=$MTP9,BONSAI_K2=1,BONSAI_K2_MIN=3" 1500 --b-name k2
    [ -n "${P9:-}" ] && ident p9_k2 "$P9" "" "BONSAI_MTP=$MTP9,BONSAI_K2=1,BONSAI_K2_MIN=3" 1500 --b-name k2
  fi
  CF=plain,adapt,depth0; CP=; has s2 && { CF=plain,adapt,depth0,k2; CP=--copy; }
  log "S2 A/B q2 ($CF)"; timeout 3000 python3 b1_bench.py --model "$Q2" --mtp "$MTP9" --label q2 --configs $CF $CP > "$OUT/b1_q2.log" 2>&1; log "S2 q2 exit $?"
  [ -n "${P9:-}" ] && { log "S2 A/B p9"; timeout 3000 python3 b1_bench.py --model "$P9" --mtp "$MTP9" --label p9 --configs $CF $CP > "$OUT/b1_p9.log" 2>&1; log "S2 p9 exit $?"; }
fi
if has fix1; then   # PTQ1_0 narrow widths multiples of 4: plain (one-slot) and MTP (ring) cut prompts the same way again
  [ -n "${P9:-}" ] && { log "FIX1 p9 code prompt plain vs adapt"; timeout 1200 python3 b1_bench.py --model "$P9" --mtp "$MTP9" --label p9fix --configs plain,adapt --only code,prose,json,rename --rounds 1 > "$OUT/b1_p9fix.log" 2>&1; log "FIX1 exit $?"; }
  [ -n "${P9:-}" ] && ident p9_mtp "$P9" "" "BONSAI_MTP=$MTP9" 1500
  [ -n "${B27:-}" ] && [ -f "$G27" ] && ident b27_mtp "$B27" "" "BONSAI_MTP=$G27" 2400 --quick --ctx 1024 --gen 96
  ident q2_adapt "$Q2" "" "BONSAI_MTP=$MTP9" 1500 --quick
fi
if has dflt; then   # narrow passes now DEFAULT (+2 MiB QMD margin since a24d0bd; 4-wide PTQ1 widths since 83304e0): every serving config still starts; auto context before / after
  st() {   # label narrow model ctx [env...]
    local lab=$1 nw=$2 mod=$3 ctx=$4; shift 4
    echo QUIT | env "$@" BONSAI_PF_NARROW=$nw timeout 900 ./bonsai_serve "$mod" bonsai_kernels.cubin "$ctx" > "$OUT/start_${lab}_n$nw.log" 2>&1
    echo "START $lab narrow=$nw ctx=$ctx rc=$? : $(grep -E '^READY' "$OUT/start_${lab}_n$nw.log" | head -1) | $(grep -oE 'QMD pool [0-9]+ KiB of [0-9]+' "$OUT/start_${lab}_n$nw.log" | head -1) | $(grep -E 'FAIL|out of GPU' "$OUT/start_${lab}_n$nw.log" | head -1)" | tee -a "$OUT/defaults.log"
  }
  st q2_65k 1 "$Q2" 65536; st q2_65k 0 "$Q2" 65536; st q2mtp_65k 1 "$Q2" 65536 BONSAI_MTP="$MTP9"; st q2mtp_65k 0 "$Q2" 65536 BONSAI_MTP="$MTP9"
  [ -n "${P9:-}" ] && { st p9_auto 1 "$P9" auto; st p9_auto 0 "$P9" auto; st p9mtp_auto 1 "$P9" auto BONSAI_MTP="$MTP9"; st p9mtp_auto 0 "$P9" auto BONSAI_MTP="$MTP9"; }
  [ -n "${B27:-}" ] && { st b27_auto 1 "$B27" auto; st b27_auto 0 "$B27" auto; [ -f "$G27" ] && st b27mtp_1024 1 "$B27" 1024 BONSAI_MTP="$G27"; }
fi
if has p1c; then   # classify the 9B PTQ1_0 narrow split (p1p run 1: 22-token prompt, token 28)
  [ -n "${P9:-}" ] && { log "P1c p9"; timeout 1200 python3 guard_ab.py --model "$P9" --old ./bonsai_serve --new ./bonsai_serve --new-env "BONSAI_PF_NARROW=1" --label p9_narrow --rounds 1 --classify > "$OUT/narrow_class_p9.log" 2>&1; log "P1c p9 exit $?"; }
fi
if has p1p; then   # user 19:26Z: narrow default after a PTQ1_0 check: speed + ids, default vs narrow (same binary)
  if [ -n "${P9:-}" ]; then
    log "P1p p9 plain"; timeout 1200 python3 guard_ab.py --model "$P9" --old ./bonsai_serve --new ./bonsai_serve --new-env "BONSAI_PF_NARROW=1" --label p9_narrow --rounds 3 > "$OUT/narrow_ttft_p9.log" 2>&1; log "P1p p9 exit $?"
    log "P1p p9 MTP"; timeout 1500 python3 guard_ab.py --model "$P9" --old ./bonsai_serve --new ./bonsai_serve --env "BONSAI_MTP=$MTP9" --new-env "BONSAI_PF_NARROW=1" --label p9mtp_narrow --rounds 3 > "$OUT/narrow_ttft_p9mtp.log" 2>&1; log "P1p p9 MTP exit $?"
  fi
  if [ -n "${B27:-}" ]; then
    log "P1p 27B plain"; timeout 2400 python3 guard_ab.py --model "$B27" --old ./bonsai_serve --new ./bonsai_serve --new-env "BONSAI_PF_NARROW=1" --label b27_narrow --rounds 2 > "$OUT/narrow_ttft_27b.log" 2>&1; log "P1p 27B exit $?"
    [ -f "$G27" ] && ident b27_mtp "$B27" "" "BONSAI_MTP=$G27" 2400 --quick --ctx 1024 --gen 96   # M1: 27B MTP vs plain (ctx 1536 was 3 MiB short)
  fi
fi
if has p1; then
  log "P1 q2 default (per-64 prompt scales)"
  timeout 2400 python3 layout_probe.py --model "$Q2" --label q2 --pf0 > "$OUT/p1_q2.log" 2>&1; log "P1 q2 exit $?"
  log "P1 q2 PF_SCALE=32"
  timeout 1800 python3 layout_probe.py --model "$Q2" --label q2_s32 --env "BONSAI_PF_SCALE=32" --nprompts 3 > "$OUT/p1_q2s32.log" 2>&1; log "P1 q2_s32 exit $?"
  if [ -n "${P9:-}" ]; then
    log "P1 p9"
    timeout 1800 python3 layout_probe.py --model "$P9" --label p9 --nprompts 3 > "$OUT/p1_p9.log" 2>&1; log "P1 p9 exit $?"
  fi
fi

# ---------------- SUMMARY ----------------
S=$OUT/SUMMARY.md
{
  echo "# Stage 1 (M1, P1, X1) at $(git rev-parse --short HEAD), $(date -u +%FT%H:%MZ), $(( ($(date +%s) - START) / 60 )) min"
  echo; echo "Results per ticket, not combined."
  echo; echo "## X1 zero-copy weights (sysmem vs VRAM, k_ptq1d_r8)"
  for f in "$OUT"/x1_*.log; do [ -f "$f" ] || continue; echo; echo "### $(basename "$f")"; echo '```'
    grep -E "^model|^LAYER|^  [0-9] x layer|x1 sysmem BAD|SYSMEM_PROBE" "$f"
    echo "-- per tensor (warm / cold / staged):"; grep -E "^blk|x1 sysmem" "$f" | head -40; echo '```'; done
  echo; echo "## M1 kernel unit identity (per column vs k_ptq1d_r8)"
  for f in "$OUT"/x1_*.log; do [ -f "$f" ] || continue; echo; echo "### $(basename "$f")"; echo '```'
    grep -E "^blk|ident " "$f" | grep -v "x1 sysmem" | head -80; echo '```'; done
  echo; echo "## M1 plain vs MTP (engine_identity)"
  for f in "$OUT"/m1_*.log; do [ -f "$f" ] || continue; echo; echo "### $(basename "$f" .log)"; echo '```'
    grep -E "identity guard|FIRST DIVERGENT|pass config|near-tie \(|GENUINE \(|^SPLIT|^RESULT|^FAIL|Traceback|Error" "$f" | head -40; grep -E "^FAIL|Traceback" "$f" >/dev/null || tail -1 "$f" | grep -v RESULT; echo '```'; done
  echo; echo "## M1 guard side effect (base vs guarded binary)"
  for f in "$OUT"/guard_*.log "$OUT"/narrow_*.log; do [ -f "$f" ] || continue; echo '```'; grep -E "^GUARD_AB|FAIL|Traceback" "$f"; tail -1 "$f"; echo '```'; done
  echo; echo "## P1 layout invariance"
  for f in "$OUT"/p1_*.log; do [ -f "$f" ] || continue; echo; echo "### $(basename "$f" .log)"; echo '```'
    grep -E "^LAYOUT|^RESULT|^FAIL|Traceback" "$f"; echo "-- non-exact cases:"; grep -E "^INFO .*(near-tie|GENUINE|numeric)" "$f" | head -20; echo '```'; done
  for f in "$OUT"/b1_*.log; do [ -f "$f" ] || continue; echo; echo "## B1 $(basename "$f" .log)"; echo '```'; grep -E "^B1|depth 0:|adaptive drafts:|prompt lookup|^FAIL|Traceback" "$f"; echo '```'; done
  [ -f "$OUT/defaults.log" ] && { echo; echo "## Default narrow passes: start checks"; echo '```'; cat "$OUT/defaults.log"; echo '```'; }
  echo; echo "## Xid"; echo '```'; xid; echo '```'
} > "$S"
log "done: $S"
