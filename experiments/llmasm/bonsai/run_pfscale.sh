#!/bin/bash
# Experiment (tune thread, 2026-12-07, user: "is the change in output worth it?"): LOSSY coarser activation scales
# for the prefill GEMM (BONSAI_PF_SCALE=64: one int8 scale per 64 activations instead of 32, so each 64-weight block
# needs one scale step instead of two). Decode is unchanged (per 32); only prompt processing changes. ~50 min, one run:
#   1  run_tune.sh: kernel checks (tune_test: coarse prep shares scales correctly, codes within half a step; q2_bench:
#      k_q2g16w4c vs the per-32 GEMM on per-64 input, exact vs CPU, time; output error of per-64 vs per-32 quantization
#      against fp32 activations on real 9B weights), then tune_check
#        A  greedy prompt suite vs the default: exact / near-tie / genuine
#        S  TTFT A/B at 2K and 16K (3 rounds, paired medians)
#        F  fidelity: next-token logits after ~16 prompts (and 16K notes): per 64, per 64 with the per-32 GEMM, per 4096
#           (reference) against the default, with the one-token path (PREFILL=0) as the yardstick of an accepted difference
#   2  quality: GSM8K first 50 + 10 code tasks (eval_tasks.py, greedy, thinking off), default vs BONSAI_PF_SCALE=64
#      (short prompts: this mostly shows whether answers change at all; the fidelity phase covers long prompts)
# Out: pfscale_runs/<UTC>/ (run.log, tune run dir linked, eval_*.jsonl, SUMMARY.txt). Worktree: run it in ~/1060-tune.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
OUT="$HERE/pfscale_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_pfscale.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)"
STAGES=()

echo; echo "== 1. kernel checks + tune_check A / S / F"
SKIP_ATT=1 SKIP_DELTA=1 SKIP_DPF=1 NO_COLS=1 Q2_TENSORS="blk.0.attn_qkv.weight blk.0.ffn_gate.weight blk.0.ffn_down.weight blk.3.attn_q.weight" \
  PHASES=ASF A_ONLY=LOSSY LONG=16000 ROUNDS=3 F_LONG=16000 MODEL="$MODEL" MTP="$MTP" "$HERE/run_tune.sh" > "$OUT/tune.log" 2>&1
rc=$?; STAGES+=("tune:$rc")
TD=$(ls -td "$HERE"/tune_runs/*/ | head -1); ln -sfn "$TD" "$OUT/tune_run"
sed -n '/================ SUMMARY/,$p' "$OUT/tune.log"

echo; echo "== 2. quality: GSM8K 50 + code 10, default vs BONSAI_PF_SCALE=64"
LB="$OUT/lowbit"; mkdir -p "$LB"
git -C "$HERE" fetch -q origin claude/project-thread-wjkljw || echo "fetch of the eval scripts failed"
for f in eval_tasks.py run_prompts.py gsm8k-test-first50.jsonl code-tasks-v0.jsonl; do
  git -C "$HERE" show "FETCH_HEAD:experiments/lowbit/$f" > "$LB/$f" || echo "cannot get $f"; done
. "$HERE/gpu_wait.sh"; gpu_wait
for cfg in base s64; do
  if [ $cfg = s64 ]; then export BONSAI_PF_SCALE=64; else unset BONSAI_PF_SCALE; fi
  BONSAI_MODEL="$MODEL" BONSAI_MTP="$MTP" timeout 2400 python3 "$LB/eval_tasks.py" --bin "$HERE/llama_compat" --out "$OUT" --tag $cfg \
    --models "$MODEL" > "$OUT/eval_progress_$cfg.log" 2>&1
  rc=$?; STAGES+=("eval_$cfg:$rc"); echo "eval $cfg exit $rc"; grep -E '^\S+ \{' "$OUT/eval_progress_$cfg.log"
done
unset BONSAI_PF_SCALE
python3 - "$OUT" <<'EOF' | tee "$OUT/eval_compare.txt"
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
R = {}
for cfg in ("base", "s64"):
    f = d / f"eval_{cfg}.jsonl"
    R[cfg] = {r["id"]: r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
ids = [i for i in R["base"] if i in R["s64"]]
for cfg in ("base", "s64"):
    rr = [R[cfg][i] for i in ids]
    print(f"QUALITY {cfg}: maths {sum(r['ok'] for r in rr if 'want' in r)}/{sum('want' in r for r in rr)}, "
          f"code {sum(r['ok'] for r in rr if 'want' not in r)}/{sum('want' not in r for r in rr)}, cap hits {sum(r['finish'] == 'length' for r in rr)}")
same = sum(R["base"][i]["text"] == R["s64"][i]["text"] for i in ids)
flips = [(i, R["base"][i]["ok"], R["s64"][i]["ok"]) for i in ids if R["base"][i]["ok"] != R["s64"][i]["ok"]]
print(f"QUALITY identical answer texts {same}/{len(ids)}; right/wrong changed on {len(flips)}: "
      + ", ".join(f"{i} {'right->wrong' if a else 'wrong->right'}" for i, a, b in flips))
EOF

echo; echo "================ SUMMARY ($OUT)"
{ grep -E 'coarse|COARSE' "$OUT/tune.log" | sed 's/^ *//'; grep -E '^  RESULT|^RESULT' "$OUT/tune.log" | grep -E 'LOSSY|scale|FIDELITY|CORRECTNESS'; \
  cat "$OUT/eval_compare.txt"; echo "stages: ${STAGES[*]}"; grep -E '^-- stages|^RESULT: ' "$OUT/tune.log"; } | tee "$OUT/SUMMARY.txt"
