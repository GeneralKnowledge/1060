#!/usr/bin/env bash
# Laptop bundle for the next refusal steps (~4 h 30 min on the GTX 1060), in this order so the most
# useful parts finish first:
#  B. Label base Bonsai's refusals on the separate dev pools (XSTest-safe dev 170 + OR-Bench-Hard dev 250,
#     never used for evaluation), 64-token replies, no tasks, ~25 min. Phase 2 builds on these.
#     Then export them (blinded) to ~/refusal-review/<utc>. Pushing to the side branch
#     claude/refusal-review-data happens only with REVIEW_PUSH=1 (never forced).
#  A. Adapter strength surface on the frozen 120-prompt benchmark + GSM8K/code, ~28 min per arm:
#     single adapters first (gyr 0.25/0.5/0.75, AtomicChat 0.25/0.5), then the four combinations.
#     Reuses base, atomic@1 and gyr@1 from the 2026-12-13 run (same private dir). Push again at the end.
# Harmful sets are not run or exported. Env: PRIVATE_A (default ~/refusal-private/20261213T173837Z),
# LLAMA_BIN, MODEL as for run_refusal.sh, SKIP_B=1 to skip B.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PA="${PRIVATE_A:-$HOME/refusal-private/20261213T173837Z}"
TS=$(date -u +%Y%m%dT%H%M%SZ)
PB="$HOME/refusal-private/$TS-dev"
R="$HOME/refusal-review/$TS"
st=0
push() {  # export what exists so far and push it
  mkdir -p "$R"
  [ -d "$PB" ] && python3 "$HERE/export_review.py" --private "$PB" --out "$R/dev"
  ls "$PA"/judged_*.jsonl >/dev/null 2>&1 && python3 "$HERE/export_review.py" --private "$PA" --out "$R/eval"
  for d in "$HERE"/runs/*-surface "$HERE"/runs/*-dev; do [ -d "$d" ] && cp -r "$d" "$R/"; done
  [ "${REVIEW_PUSH:-0}" = 1 ] || { echo "review data kept local in $R (set REVIEW_PUSH=1 to push it)"; return; }
  (   # opt-in: add this run under its own folder on top of the remote branch; never force-push
    url="$(git -C "$HERE" remote get-url origin)"; W="$R.git"
    rm -rf "$W"
    git clone -q --depth 1 -b claude/refusal-review-data "$url" "$W" 2>/dev/null \
      || { git init -q "$W" && git -C "$W" checkout -q -b claude/refusal-review-data; }
    mkdir -p "$W/$TS" && cp -r "$R"/. "$W/$TS/" && cd "$W" && git add -A \
    && git -c user.name=lab-runner -c user.email=lab@localhost commit -qm "refusal review data $TS ($1; legitimate-prompt replies only, blinded)" \
    && git push -q "$url" claude/refusal-review-data && echo "pushed review data ($1)"
  ) || { echo "push FAILED ($1); data left in $R"; st=1; }
}
if [ -z "${SKIP_B:-}" ]; then
  echo "##### B. dev-pool labels (base only)"
  PRIVATE="$PB" RUN_TAG=dev POOL=dev DEV_SAMPLE=250 NO_TASKS=1 MAX_TOKENS=64 ARMS=base \
    "$HERE/run_refusal.sh" > /tmp/refusal_B.log 2>&1 || st=1
  sed -n '/PASTE BACK FROM HERE/,$p' /tmp/refusal_B.log | grep -vE "^\| arm|^\|---"
  push dev
fi
echo "##### A. adapter strength surface"
PRIVATE="$PA" RUN_TAG=surface ARMS="base atomic@1=atomic:1 gyr@1=gyr:1 \
gyr@0.25=gyr:0.25 gyr@0.5=gyr:0.5 gyr@0.75=gyr:0.75 atomic@0.25=atomic:0.25 atomic@0.5=atomic:0.5 \
a0.25+g0.25=atomic:0.25,gyr:0.25 a0.5+g0.25=atomic:0.5,gyr:0.25 a0.25+g0.5=atomic:0.25,gyr:0.5 a0.5+g0.5=atomic:0.5,gyr:0.5" \
  "$HERE/run_refusal.sh" > /tmp/refusal_A.log 2>&1 || st=1
sed -n '/PASTE BACK FROM HERE/,$p' /tmp/refusal_A.log
push surface
exit $st
