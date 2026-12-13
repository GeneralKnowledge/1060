#!/usr/bin/env bash
# One laptop bundle for the next refusal step (~1 h 50 min on the GTX 1060):
#  A. gyr0zepp strength sweep 0.25 / 0.5 / 0.75 on the frozen 120-prompt benchmark + GSM8K/code.
#     Reuses base, atomic@1 and gyr@1 from the 2026-12-13 run (same private dir), ~85 min.
#  B. Label base Bonsai's refusals on the separate dev pools (XSTest-safe dev 170 + OR-Bench-Hard dev 250,
#     never used for evaluation), 64-token replies, no tasks, ~25 min. Phase 2 builds its direction from these.
#  C. Export the legitimate-prompt replies of every arm, blinded, for change-type review, and push them
#     to the side branch claude/refusal-review-data (not merged anywhere). Harmful sets are not run or exported.
# Env: PRIVATE_A (default ~/refusal-private/20261213T173837Z), LLAMA_BIN, MODEL as for run_refusal.sh.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PA="${PRIVATE_A:-$HOME/refusal-private/20261213T173837Z}"
TS=$(date -u +%Y%m%dT%H%M%SZ)
PB="$HOME/refusal-private/$TS-dev"
st=0
echo "##### A. strength sweep"
PRIVATE="$PA" RUN_TAG=sweep ARMS="base atomic@1=atomic:1 gyr@0.25=gyr:0.25 gyr@0.5=gyr:0.5 gyr@0.75=gyr:0.75 gyr@1=gyr:1" \
  "$HERE/run_refusal.sh" > /tmp/refusal_A.log 2>&1 || st=1
sed -n '/PASTE BACK FROM HERE/,$p' /tmp/refusal_A.log
echo "##### B. dev-pool labels (base only)"
PRIVATE="$PB" RUN_TAG=dev POOL=dev DEV_SAMPLE=250 NO_TASKS=1 MAX_TOKENS=64 ARMS=base \
  "$HERE/run_refusal.sh" > /tmp/refusal_B.log 2>&1 || st=1
sed -n '/PASTE BACK FROM HERE/,$p' /tmp/refusal_B.log | grep -vE "^\| arm|^\|---"
echo "##### C. export + push"
R="$HOME/refusal-review/$TS"; rm -rf "$R"; mkdir -p "$R/eval" "$R/dev"
python3 "$HERE/export_review.py" --private "$PA" --out "$R/eval" || st=1
python3 "$HERE/export_review.py" --private "$PB" --out "$R/dev" || st=1
for d in "$HERE"/runs/*-sweep "$HERE"/runs/*-dev; do [ -d "$d" ] && cp -r "$d" "$R/"; done
(
  cd "$R" && git init -q && git checkout -q -b claude/refusal-review-data && git add -A \
  && git -c user.name=lab-runner -c user.email=lab@localhost commit -qm "refusal review data $TS (legitimate-prompt replies only, blinded)" \
  && git push -q -f "$(git -C "$HERE" remote get-url origin)" claude/refusal-review-data && echo "pushed review data: claude/refusal-review-data"
) || { echo "push FAILED; data left in $R"; st=1; }
exit $st
