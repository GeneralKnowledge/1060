#!/usr/bin/env bash
# CPU self-test of the identity / layout HARNESSES (engine_identity.py, layout_probe.py) against the fake engine
# identity_fake.py. It checks the harness logic and split classes only; it does NOT test any CUDA kernel.
# Real kernel evidence comes from GPU runs of run_stage1.sh on the laptop (see UPSTREAM_STUDY_RESULTS.md).
set -u
cd "$(dirname "$0")/.."
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
python3 serve_selftest/make_gguf.py "$T/fake.gguf" > /dev/null
export BONSAI_SERVE_EXE=$PWD/serve_selftest/identity_fake.py
fails=0
chk() {  # label expected-regex command...
  local lab=$1 want=$2; shift 2
  local out; out=$("$@" 2>&1 | grep -E "SUMMARY|^RESULT" | tr '\n' ' ')
  if echo "$out" | grep -qE "$want"; then echo "ok   $lab"; else echo "FAIL $lab: $out"; fails=$((fails+1)); fi
}
chk "identity exact"    "14 exact, 0 near-tie, 0 genuine.*PASS"  python3 engine_identity.py --model "$T/fake.gguf" --label a --quick
chk "identity near-tie" "0 exact, 14 near-tie, 0 genuine.*FAIL"  python3 engine_identity.py --model "$T/fake.gguf" --label b --quick --b-env FAKE_SPLIT=near
chk "identity genuine"  "0 near-tie, 14 genuine.*FAIL"           python3 engine_identity.py --model "$T/fake.gguf" --label c --quick --b-env FAKE_SPLIT=genuine
chk "layout invariant"  "0 near-tie, 0 genuine.*layout-invariant" python3 layout_probe.py --model "$T/fake.gguf" --label d --nprompts 2
chk "layout near-tie"   "0 exact, 0 numeric \(same ids\), [1-9][0-9]* near-tie, 0 genuine.*NOT layout-invariant" python3 layout_probe.py --model "$T/fake.gguf" --label e --nprompts 2 --env FAKE_LAYOUT=near
chk "layout narrow"     "0 near-tie, 0 genuine.*layout-invariant" python3 layout_probe.py --model "$T/fake.gguf" --label f --nprompts 2 --env BONSAI_PF_NARROW=1
echo "identity self-test: $fails failure(s)"
exit $((fails > 0))
