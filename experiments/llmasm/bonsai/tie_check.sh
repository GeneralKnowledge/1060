#!/bin/bash
# Where our 9B greedy output first differs from llama.cpp's, ask the fp32 reference which of the two
# tokens it prefers. Needs mtp_base.log and mtp_llama.json from run_mtp.sh. CPU only (no GPU), ~1.5 GB
# RAM, ~5-10 min: a selftest of the batched reference on 3 tokens, then one batched pass.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
TOKS=${TOKS:-760,6511,314,9338,369}
OURS=$(grep generated: "$HERE/mtp_base.log" | sed 's/.*generated: //')
[ -n "$OURS" ] && [ -f "$HERE/mtp_llama.json" ] || { echo "run run_mtp.sh first"; exit 1; }
read -r PREFIX CANDS < <(python3 - "$TOKS" "$OURS" "$HERE/mtp_llama.json" <<'PY'
import json, sys
p = sys.argv[1].split(","); ours = sys.argv[2].split(",")
ref = [str(x["id"]) for x in json.load(open(sys.argv[3]))["completion_probabilities"]]
i = next((k for k, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
if i is None: print("SAME SAME"); sys.exit()
print(",".join(p + ours[:i]), f"{ours[i]},{ref[i]}")
PY
)
[ "$PREFIX" = SAME ] && { echo "no divergence"; exit 0; }
echo "first difference after $(( $(echo "$PREFIX" | tr ',' '\n' | wc -l) )) tokens: ours,llama = $CANDS"
cd "$HERE" && python3 ref_seq.py --selftest "$MODEL" "${TOKS%%,*},6511,314" || { echo "SELFTEST FAILED"; exit 1; }
python3 ref_seq.py "$MODEL" "$PREFIX" "$CANDS"
