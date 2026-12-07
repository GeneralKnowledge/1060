#!/bin/bash
# Tonight's laptop queue as ONE bundle (~85-100 min, GPU to itself, no sudo, no downloads): one checkout, one build,
# one set of CPU self-tests, then each part with its own log, status and time limit (a failed or hung part does not
# stop the next). Ends with one summary. Writes night_runs/<time>/{run.log,<part>.log,SUMMARY.txt}.
#   scale     run_scale.sh: 8 and 16 agents (agent table + GEMM decode), ids vs alone, speed, VRAM   (~20-25 min)
#   27b       run_serve27.sh STAGES="ref serve serve2": 27B in server mode                            (~10 min)
#   tune      run_tune.sh SKIP_TEST=1 SKIP_Q2=1 PHASES=Q M_LONG=8000: Q4 MTP confirmation             (~12-15 min)
#   stage1    run_multi.sh step 5 only: serve.py --agents 4 vs the default server                      (~20-25 min)
#             (its step 2, multi_bench at 4 agents, is the same as scale's step 2, so it is skipped here)
#   autotune  run_autotune.sh QUICK=1 EXTRA="--max-ctx 65536 --fill 65536" (fit check fills the whole context),
#             then autotune_verify.py: selected = 65536, filled, saved profile = this run, serve.py uses it  (~25-30 min)
# More parts (PARTS="probe profile autotune paged mtp27" = the 2026-12-07 follow-up bundle):
#   probe     agent_split_probe.py: agent vs default greedy splits on the table prompts, near-tie or genuine   (~6 min)
#   profile   prefill_profile.py: TTFT 2K-30K + per-kernel prefill pass profile at each depth (ours-nd1)       (~8 min)
#             (override with PREP_ENV="VAR=value ...")
#   paged     run_paged.sh: paged K/V for agents (BONSAI_AGENT_PAGED=1)                                   (~12-18 min)
#   mtp27     run_mtp27.sh: 27B with MTP drafts (graft GGUF), output in ~/k5/out/<UTC>/                    (~15 min)
# Second follow-up bundle (PARTS="attv matvec27"):
#   attv      run_tune.sh SKIP_BENCH=1 PHASES=AV A_ONLY=staged: tune_test (BONSAI_PF_ATT=3 kernel bit-identical to the
#             tiled one, timed 0-60K) + ids vs defaults + interleaved TTFT A/B at 2K/16K/30K                (~35-40 min)
#   modes     autotune.py agents stage only (no knob tuning, profile written under the run dir, the live profile is
#             untouched): agent counts 1,2,3,4,8,16 + join test -> single / throughput / interactive modes  (~15-20 min)
#   join      run_join.sh: 16 agents, joins under load, prefill chunk 16-128 each/fifo + fused (multi-agent thread) (~15-20 min)
#   fuse      run_fuse.sh: fused prefill+decode passes (BONSAI_AGENT_FUSE=1) (multi-agent thread)         (~10-15 min)
#   httpsplit http_split_check.py: serve.py plain vs --agents 4 (with/without ckpt + prefix cache) vs --agents 1, fresh
#             and repeated requests: where the HTTP-level agent text differences come from                    (~8 min)
#   cksplit   ck_split_probe.py: plain server checkpoint pass boundaries vs none, near-tie or genuine at the split (~5 min)
#   widesplit wide_split_probe.py: 8/16-agent id differences vs alone, near-tie or genuine (forced-token decode pass at
#             width 1 vs width N); a later "modes" part then lets 8/16 agents count                         (~10 min)
#   modeslive autotune.py --modes-only: agent stage + modes of the laptop's live profile (8/16 accepted, user 08:15Z; + paged K/V configs 16x16K, 16x8K, 8x32K) (~30 min)
#   poolpress pool_pressure.py: paged K/V pool under correlated demand (16x16K, 16x8K, 8x32K paged, 8x8704 contiguous:
#             all agents growing at once, two hogs vs short turns; TTFT tails, waits, fairness, free blocks) (~30-35 min)
#   srf       pool_pressure.py S1+S2: BONSAI_AGENT_SRF=2048 (short joiners first) vs oldest first, 8x32K paged / 8x8704 (~35-40 min)
#   fusesplit wide_split_probe.py at widths 2,3,4 (256 tokens): default (fused joins) vs BONSAI_AGENT_FUSE=0 control (~15 min)
#   serve     run_serve.sh ENGINE_ONLY=1: serve_check engine ids vs bonsai_pascal + fp32 arbiter (~25 min)
#   ppcompare run_ppcompare.sh: fork llama-bench pp512 at depth 4K vs our 16-token prefill pass (PROF split) (~10 min)
#   agentpf   join_bench 16x4K cold/burst: agent PF kernels 2/2 (dump ids) vs new 4/3 (--ref-ids exact) (~10 min)
#   prof      run_prof.sh: agent engine profile (BONSAI_AGENT_PROFILE), where a pass's time goes, 1-16 agents (multi-agent)
#   prefix    run_prefix.sh: shared system prompt in flight (BONSAI_AGENT_FOLLOW=1) (multi-agent thread)
#   (PARTS="httpsplit join prof prefix fuse paged modes attv matvec27" = the full second bundle; MODES_AGENT_ENV="BONSAI_AGENT_CHUNK=64,..." for modes)
#   matvec27  run_matvec27.sh: 27B ternary mat-vec k_ptq1d_* (BONSAI_PTQ1_DYN=1) bench + serve checks, ~/k6/out (~12 min)
# Env: PARTS ("scale 27b tune stage1 autotune"), MODEL / MTP (9B files, passed on), MODEL27 (27B GGUF).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PARTS=${PARTS:-"scale 27b tune stage1 autotune"}
OUT="$HERE/night_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_night.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) parts: $PARTS out $OUT"
nvidia-smi --query-gpu=name,driver_version,memory.used,power.limit,temperature.gpu --format=csv,noheader
export NIGHT=1   # the part scripts skip their own builds and self-tests

echo; echo "===== [$(ts)] build (once)"
CF="-O2 -Wall -Wno-unused-function"
B=0; for p in bonsai_serve bonsai_pascal q2_bench q8_bench tune_test; do gcc $CF -o "$HERE/$p" "$HERE/$p.c" -lm || { echo "build $p FAILED"; B=1; }; done
[ $B = 0 ] || { echo "RESULT: FAIL (build)"; exit 1; }
echo; echo "===== [$(ts)] CPU self-tests (once)"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null; ST=0
bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest serve.py: /' || ST=1
AGENTS=4 PORT=8318 bash "$HERE/serve_selftest/run.sh" | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest serve.py --agents 4: /' || ST=1
python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 | grep RESULT | sed 's/^/selftest multi_bench: /' || ST=1
SPLIT_OUT=$(FAKE_SPLIT=1 python3 "$HERE/multi_bench.py" --model "$T/tiny.gguf" --engine "python3 $HERE/serve_selftest/fake_agents.py" --gen 64 --skip-stock 2>&1)
echo "$SPLIT_OUT" | grep -q "RESULT: FAIL" && echo "selftest multi_bench: deliberate split detected (as expected)" || { echo "selftest multi_bench: split NOT detected"; ST=1; }
python3 "$HERE/scale_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 40 --engine "python3 $HERE/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest scale_bench: /' || ST=1
rm -rf "$T"
[ $ST = 0 ] || { echo "RESULT: FAIL (self-test)"; exit 1; }

SUM=()
part() {   # part <name> <minutes> <command...>
  local name=$1 lim=$2; shift 2
  local t0=$(date +%s) log="$OUT/$name.log"
  echo; echo "===== [$(ts)] part $name (limit $lim min): $*"
  ( cd "$HERE" && timeout --kill-after=60 $((lim * 60)) "$@" ) > "$log" 2>&1
  local rc=$? res
  res=$(grep -E "^RESULT" "$log" | tail -1)
  local st; if [ $rc = 124 ] || [ $rc = 137 ]; then st=TIMEOUT; elif [ $rc = 0 ]; then st=PASS; else st="FAIL(exit $rc)"; fi
  local line="$name: $st in $(( ($(date +%s) - t0) / 60 )) min; ${res:-no RESULT line}; log $log"
  echo "$line"; SUM+=("$line")
  # leave no engine behind for the next part
  pkill -x bonsai_serve 2>/dev/null; pkill -x bonsai_pascal 2>/dev/null; sleep 3
}
for p in $PARTS; do
  case $p in
    scale)    part scale 40 bash ./run_scale.sh ;;
    27b)      part 27b 25 env -u MODEL STAGES="ref serve serve2" ${MODEL27:+MODEL="$MODEL27"} bash ./run_serve27.sh ;;
    tune)     part tune 30 env SKIP_TEST=1 SKIP_Q2=1 PHASES=Q M_LONG=8000 bash ./run_tune.sh ;;
    stage1)   part stage1 40 env FROM_STEP=3 SKIP_CAPACITY=1 SKIP_WIDTH=1 bash ./run_multi.sh ;;
    autotune) part autotune 50 bash -c 'QUICK=1 EXTRA="--max-ctx 65536 --fill 65536" ./run_autotune.sh; d=$(ls -td autotune_runs/*/ | head -1);
                 echo "== verify the 65536 context: selected, filled, saved, used by serve.py ($d)";
                 python3 ./autotune_verify.py --run "$d" --want 65536 --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" \
                     --mtp "${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}"' ;;
    probe)    part probe 20 python3 ./agent_split_probe.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" ;;
    profile)  part profile 25 python3 ./prefill_profile.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" \
                 --mtp "${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}" ;;
    paged)    part paged 30 bash ./run_paged.sh ;;
    mtp27)    part mtp27 30 env -u MODEL ${MODEL27:+MODEL="$MODEL27"} bash ./run_mtp27.sh ;;
    attv)     part attv 50 env ${ATTV_ENV:-SKIP_BENCH=1 PHASES=AV A_ONLY=staged LONG=16000,30000} bash ./run_tune.sh ;;
    modeslive) part modeslive 60 env QUICK=1 EXTRA="--modes-only" bash ./run_autotune.sh ;;   # rewrites the LIVE profile's modes
    sharedctx) part sharedctx 45 python3 ./shared_ctx_bench.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" ${SHAREDCTX_ARGS:-} ;;   # 64K shared context / 16 agents (shared_ctx_bench.py, ~25-35 min)
    poolpress) part poolpress 50 python3 ./pool_pressure.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" ;;
    srf)      part srf 60 python3 ./pool_pressure.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" --scenarios s1,s2 \
                --configs "8:32768:paged,8:32768:paged:BONSAI_AGENT_SRF=2048,8:8704:contiguous,8:8704:contiguous:BONSAI_AGENT_SRF=2048" ;;
    fusesplit) M="${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}"   # 2-4 agents: fused join passes (decoders on the GEMM) vs fusion off
              part fusesplit 30 bash -c "python3 ./wide_split_probe.py --model '$M' --widths 2,3,4 --gen 256; echo '== control: BONSAI_AGENT_FUSE=0'; BONSAI_AGENT_FUSE=0 python3 ./wide_split_probe.py --model '$M' --widths 2,3,4 --gen 256" ;;
    serve)    part serve 45 env ENGINE_ONLY=1 ARBITER=${ARBITER:-0} bash ./run_serve.sh ;;   # serve_check engine ids (fp32 arbiter: CPU, ~5-10 min per split, off unless ARBITER=1)
    ppcompare) part ppcompare 20 bash ./run_ppcompare.sh ;;
    agentpf)  M="${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}"   # agent mode PF_DELTA 4 / PF_ATT 3 (jwfxb5 5dd2010) vs 2/2: ids + cold TTFT
              part agentpf 30 env BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0 bash -c "echo '== v2/v2 reference'; BONSAI_PF_DELTA=2 BONSAI_PF_ATT=2 python3 ./join_bench.py --model '$M' --agents 16 --ctx 4096 --scenarios cold,burst --configs 'chunk 16 each,fused + 150ms' --dump-ids /tmp/jv2.json && echo '== new defaults (4/3) vs reference' && python3 ./join_bench.py --model '$M' --agents 16 --ctx 4096 --scenarios cold,burst --configs 'chunk 16 each,fused + 150ms' --ref-ids /tmp/jv2.json" ;;
    widesplit) part widesplit 25 python3 ./wide_split_probe.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" ;;
    modes)    # 8/16 agents count when this run's widesplit part found near-ties only
              SOK=; grep -q "^RESULT: PASS" "$OUT/widesplit.log" 2>/dev/null && SOK="--agent-split-ok $(grep -o '^SPLIT SUMMARY [0-9]*' "$OUT/widesplit.log" | awk '{print $3}' | paste -sd,)"
              part modes 40 env BONSAI_PROFILE_DIR="$OUT/profiles" QUICK=1 EXTRA="--knobs NONE --no-fit --ctx 32768 --no-depth --no-confirm ${MODES_AGENT_ENV:+--agent-env $MODES_AGENT_ENV} $SOK" bash ./run_autotune.sh ;;
    httpsplit) part httpsplit 20 python3 ./http_split_check.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" ;;
    cksplit)  part cksplit 15 python3 ./ck_split_probe.py --model "${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}" ;;
    join)     part join 30 bash ./run_join.sh ;;
    fuse)     part fuse 25 bash ./run_fuse.sh ;;
    prof)     part prof 35 bash ./run_prof.sh ;;
    prefix)   part prefix 35 bash ./run_prefix.sh ;;
    matvec27) part matvec27 25 env -u MODEL ${MODEL27:+MODEL="$MODEL27"} bash ./run_matvec27.sh ;;
    *) echo "unknown part $p"; SUM+=("$p: unknown part") ;;
  esac
done

xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
{
  echo "== night bundle $(git -C "$HERE" rev-parse --short HEAD), $(( ($(date +%s) - START) / 60 )) min"
  for l in "${SUM[@]}"; do echo "$l"; done
  echo "Xid since start: $(xid | wc -l)"; xid
  echo; echo "-- scale";    grep -E "^(RESULT|INFO|PASS|FAIL)|tok/s|ADMISSION|VRAM|crossover" "$OUT/scale.log" 2>/dev/null | tail -40
  echo; echo "-- 27b";      grep -E "RESULT|exact|near-tie|genuine|tok/s|TTFT|peak VRAM|FAIL|max_ctx auto" "$OUT/27b.log" 2>/dev/null | tail -25
  echo; echo "-- tune";     grep -E "^RESULT|STAGE|exact|ACCEPT|1\.[0-9]+x|0\.[0-9]+x|FAIL" "$OUT/tune.log" 2>/dev/null | tail -20
  echo; echo "-- stage1";   grep -E "^(RESULT|PASS|FAIL|INFO)|tok/s" "$OUT/stage1.log" 2>/dev/null | tail -30
  echo; echo "-- autotune"; grep -E "RESULT|->|profile|ctx|tok/s|NEW KNOB|^CHECK" "$OUT/autotune.log" 2>/dev/null | tail -30
  echo; echo "-- probe";    grep -E "^(INFO|SPLIT|RESULT|FAIL)|template" "$OUT/probe.log" 2>/dev/null | tail -20
  echo; echo "-- profile";  grep -E "^(INFO|PROFILE|RESULT|FAIL|WARN)" "$OUT/profile.log" 2>/dev/null | tail -45
  echo; echo "-- attv";     grep -E "^RESULT|STAGE|V-staged|exact|near-tie|genuine|attention V staged|FAIL|SUMMARY" "$OUT/attv.log" 2>/dev/null | tail -45
  echo; echo "-- modeslive"; grep -E "^  paged [0-9]+ agents" "$OUT/modeslive.log" 2>/dev/null; sed -n '/^## Throughput mode/,$p' "$OUT/modeslive.log" 2>/dev/null | head -40; grep -E "^RESULT|profile updated" "$OUT/modeslive.log" 2>/dev/null
  echo; echo "-- poolpress (shared K/V pool under correlated demand)"; grep -E "^  (env|does not)|^    \{|pool free blocks|^\|" "$OUT/poolpress.log" 2>/dev/null | head -60; grep -E "^RESULT" "$OUT/poolpress.log" 2>/dev/null
  echo; echo "-- srf (short prompts first vs oldest first, S2 hog)"; grep -E "^  (env|does not)|^    \{|^\|" "$OUT/srf.log" 2>/dev/null | head -30; grep -E "^RESULT" "$OUT/srf.log" 2>/dev/null
  echo; echo "-- fusesplit (2-4 agents: default fused joins, then control FUSE=0)"; grep -E "^(SPLIT|RESULT|== control)" "$OUT/fusesplit.log" 2>/dev/null | head -40
  echo; echo "-- serve (ENGINE_ONLY: engine id checks + fp32 arbiter)"; d2=$(ls -td "$HERE"/serve_runs/*-engine/ 2>/dev/null | head -1); [ -n "$d2" ] && cat "$d2/SUMMARY.txt" 2>/dev/null | head -60
  echo; echo "-- ppcompare (fork pp512 vs our 16-token pass at ~4K)"; grep -vE "^\s*$" "$OUT/ppcompare.log" 2>/dev/null | tail -60
  echo; echo "-- agentpf (-> multi-agent thread)"; grep -E "^==|CHECK|RESULT" "$OUT/agentpf.log" 2>/dev/null; tail -160 "$OUT/agentpf.log" 2>/dev/null
  echo; echo "-- modes";    sed -n '/^## Throughput mode/,$p' "$OUT/modes.log" 2>/dev/null | head -40; grep -E "^RESULT" "$OUT/modes.log" 2>/dev/null
  echo; echo "-- httpsplit"; grep -E "^(INFO|SPLIT|RESULT|FAIL)" "$OUT/httpsplit.log" 2>/dev/null
  echo; echo "-- widesplit"; grep -E "^(INFO|SPLIT|RESULT|FAIL)" "$OUT/widesplit.log" 2>/dev/null | tail -30
  echo; echo "-- cksplit"; grep -E "^(INFO|SPLIT|RESULT|FAIL)" "$OUT/cksplit.log" 2>/dev/null
  echo; echo "-- join (tail 40 -> multi-agent thread)"; tail -40 "$OUT/join.log" 2>/dev/null
  echo; echo "-- prof (tail 40 -> multi-agent thread)"; tail -40 "$OUT/prof.log" 2>/dev/null
  echo; echo "-- prefix (tail 40 -> multi-agent thread)"; tail -40 "$OUT/prefix.log" 2>/dev/null
  echo; echo "-- fuse (tail 40 -> multi-agent thread)"; tail -40 "$OUT/fuse.log" 2>/dev/null
  echo; echo "-- matvec27 (tail 80 -> 27B thread)"; tail -80 "$OUT/matvec27.log" 2>/dev/null
  echo; echo "-- paged (tail 80 -> multi-agent thread)"; tail -80 "$OUT/paged.log" 2>/dev/null
  echo; echo "-- mtp27 (tail 80 -> 27B thread)"; tail -80 "$OUT/mtp27.log" 2>/dev/null
  echo; echo "-- sharedctx (64K shared context / 16 agents -> thread 'Keep the GPU busy')"; grep -E "^(shared_ctx|engine|  \[agents\]|==|  \{|  FAILED|  .*do not start)" "$OUT/sharedctx.log" 2>/dev/null | cut -c1-900 | head -40; sed -n '/^## Shared-context summary/,$p' "$OUT/sharedctx.log" 2>/dev/null
} > "$OUT/SUMMARY.txt"
echo; cat "$OUT/SUMMARY.txt"
case "${SUM[*]}" in *FAIL*|*TIMEOUT*|*unknown*) echo "RESULT: FAIL (see parts above)";; *) echo "RESULT: PASS (all parts)";; esac

