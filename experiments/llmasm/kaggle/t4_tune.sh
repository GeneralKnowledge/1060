#!/bin/bash
# T4 tuning sweep for the Bonsai-9B engine: the engine's existing env knobs (defaults were tuned on the
# GTX 1060), each run interleaved with the default config, ROUNDS rounds. Reports median decode tok/s or
# prompt time per config and whether the generated ids equal the default's. Run from experiments/llmasm.
#   MODEL=<9B Q2_0 gguf>  ROUNDS (2)  NGEN (128)
set -o pipefail
B=bonsai; MODEL=${MODEL:?}; ROUNDS=${ROUNDS:-2}; NGEN=${NGEN:-128}
OUT=${OUT:-/tmp/t4_tune}; mkdir -p $OUT
SHORT=760,6511,314,9338,369
# a ~300-token prompt for prefill, tokenized with serve.py's tokenizer (checked 10/10 against llama.cpp)
LONG=$(cd $B && python3 -c '
import sys, serve
tok = serve.Tokenizer(serve.gguf_meta(sys.argv[1]))
t = ("The history of the lighthouse begins in the ancient world, where fires were lit on hilltops to guide ships "
     "into harbour. Over the centuries these beacons grew into towers of stone, and the fires gave way to oil lamps, "
     "then to mirrors and lenses that could throw a beam many miles out to sea. ") * 5
print(",".join(map(str, tok.encode(t))))' "$MODEL") || { echo "FAIL tokenizing the long prompt"; exit 1; }
echo "long prompt: $(echo $LONG | tr ',' '\n' | wc -l) tokens"
run() {  # run <name> <prompt> <ngen> <env...>
  local name=$1 toks=$2 ng=$3; shift 3
  env "$@" BONSAI_REPEAT=3 timeout 600 $B/bonsai_pascal "$MODEL" $B/bonsai_kernels.cubin "$toks" $ng 1024 2>&1 | tr '\r' '\n' >> $OUT/$name.log
  echo "rc $?" >> $OUT/$name.log
}
DEC=("base:" "add_r2:BONSAI_ADD_R=2" "add_r1:BONSAI_ADD_R=1" "prep2_0:BONSAI_PREP2=0" "prep2_4:BONSAI_PREP2=4" "prep2_16:BONSAI_PREP2=16"
     "nowfi:BONSAI_PB_VARIANT=nowfi,noconstinv" "constinv:BONSAI_PB_VARIANT=" "spin:NVP_WAIT_US=0")
PRE=("pf16:" "pf0:BONSAI_PREFILL=0" "pf8:BONSAI_PREFILL=8" "pf16_wr1:BONSAI_PF_WR=1" "pf16_wr2:BONSAI_PF_WR=2" "pf16_g0:BONSAI_PF_PREP_G=0" "pf16_r4:BONSAI_PREFILL=8 BONSAI_PF_R4=1")
rm -f $OUT/*.log
for r in $(seq 1 $ROUNDS); do
  echo "== round $r"
  for c in "${DEC[@]}"; do n=dec_${c%%:*}; e=${c#*:}; run $n $SHORT $NGEN $e; echo "  $n done"; done
  for c in "${PRE[@]}"; do n=pre_${c%%:*}; e=${c#*:}; run $n $LONG 16 $e; echo "  $n done"; done
done
python3 - $OUT <<'PY'
import glob, os, re, statistics, sys
out = sys.argv[1]
def parse(f):
    s = open(f).read()
    dec = [float(m[1]) for m in re.findall(r"run (\d+): decode \d+ tokens: [\d.]+ ms \(([\d.]+) tok/s", s) if m[0] != "1"]
    pre = [float(m[1]) for m in re.findall(r"run (\d+): prompt \d+ tokens: ([\d.]+) ms", s) if m[0] != "1"]
    ids = re.findall(r"generated: ([\d,]+)", s)
    fails = len(re.findall(r"rc [1-9]", s)) + s.count("FAIL") + s.count("DIFFER between runs")
    return dec, pre, ids, fails
rows = {os.path.basename(f)[:-4]: parse(f) for f in sorted(glob.glob(out + "/*.log"))}
print("== T4 tuning sweep (median over runs 2-3 of each launch, all rounds)")
for kind, base, key, unit in (("dec", "dec_base", 0, "tok/s decode"), ("pre", "pre_pf16", 1, "ms prompt")):
    b = rows.get(base); bv = statistics.median(b[key]) if b and b[key] else None
    for n, r in rows.items():
        if not n.startswith(kind): continue
        v = statistics.median(r[key]) if r[key] else None
        same = b and r[2] and b[2] and set(r[2]) == set(b[2][:1]) and len(set(r[2])) == 1
        rel = f"{(v / bv - 1) * 100:+.1f}%" if v and bv else "n/a"
        print(f"{n:16s} {v if v is not None else float('nan'):9.2f} {unit:13s} {rel:>7s} vs default  ids {'same' if same else 'DIFFER'}  {'FAIL x%d' % r[3] if r[3] else ''}")
PY
