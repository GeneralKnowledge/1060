#!/bin/bash
# CPU self-test of lossy_eval.py (fid / tasks / speed / summary) against fake_lossy_engine.py, with a byte-level stub
# tokenizer instead of the GGUF one (no model needed). Needs the lowbit eval scripts (branch wjkljw) for the tasks part.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$(dirname "$HERE")"; T=$(mktemp -d)
cp "$B/kv8_eval.py" "$B/lossy_eval.py" "$T/"; cp -r "$B/kvq_corpus" "$T/"; cp "$HERE/stub_serve_tokenizer.py" "$T/serve.py"
mkdir -p "$T/lowbit"; git -C "$B" fetch -q origin claude/project-thread-wjkljw
for f in eval_tasks.py run_prompts.py gsm8k-test-first50.jsonl code-tasks-v0.jsonl; do git -C "$B" show "FETCH_HEAD:experiments/lowbit/$f" > "$T/lowbit/$f"; done
S="$HERE/fake_lossy_serve.sh"; cd "$T"; mkdir -p run
python3 lossy_eval.py fid --serve "$S" --model x --out run/fid --window 256 --plan "prose@2048:tf+greedy;code@1024:tf" \
  --configs "base:" "pf32:PFS=32" "sv64:SVS=64" "us01:UPSKIP=0.01" "us1:UPSKIP=1" --stack "stack:SVS=64,UPSKIP={T}" > run/fid.log 2>&1
python3 lossy_eval.py tasks --serve "$S" --model x --mtp fake --out run/tasks --lowbit lowbit --math-limit 5 --code-limit 2 --max-tokens 120 --deltas 0,0.5 --configs "base:" "sv64:SVS=64" > run/tasks.log 2>&1
python3 lossy_eval.py speed --serve "$S" --model x --mtp fake --out run/speed --long 1500 --tokens 50 --configs "base:" "sv64:SVS=64" > run/speed.log 2>&1
python3 lossy_eval.py summary --out run --ref base_d0
grep -q "Best passing up-row threshold: 0.01" run/fid/GATE.md && grep -q "| us1 .*FAIL" run/fid/GATE.md && echo "SELFTEST PASS ($T)"
