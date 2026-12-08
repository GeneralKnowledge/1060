#!/bin/bash
# Run ON THE TEST LAPTOP (seconds, no GPU): copy the summaries of the runs quoted in the showcase docs into
# showcase/repo/bench/results/raw/<run id>/, so the public repo carries the raw evidence. Only small text summaries
# are copied (SUMMARY*, TABLE.md, report.md, *.json under 200 KB), never models or full logs. $HOME is replaced by
# "~" in the copies; export.sh's privacy scan still checks everything before a release.
#
#   cd ~/1060 && git fetch -q origin claude/project-thread-jnliqg && git checkout -q --detach FETCH_HEAD   # or a worktree
#   showcase/collect_results.sh            # then: git add showcase/repo/bench/results/raw && commit + push to the branch
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DEST="$HERE/repo/bench/results/raw"; mkdir -p "$DEST"
# run id -> what it backs (docs/results.md section)
RUNS="
20261206T2357Z  1b 9B server table, fork vs ours
20261207T0219Z  2  27B table, fork vs ours
20261207T0453Z  2  27B mat-vec (17.8 tok/s default)
20261207T0611Z  2  27B start-up
20261207T0213Z  2  27B MTP
20261207T1551Z  3  agent modes (live profile)
20261207T0856Z  3  pool pressure
20261207T1014Z  3  short-joiners-first A/B
20261207T1355Z  3  FUSE=0 joins + ppcompare
20261207T1101Z  1c Qwen3.5-9B vs Bonsai-9B
"
found=0; missing=""
# one pass over $HOME for every run directory (a find per run id took ~8 min on the laptop)
INDEX=$(find "$HOME" -maxdepth 8 -type d -name '20261*' -not -path '*/.git/*' 2>/dev/null)
tilde() { local p="$1"; [ "${p#"$HOME"}" != "$p" ] && p='~'"${p#"$HOME"}"; printf '%s' "$p"; }   # literal ~, never expanded
while read -r id sec what; do
  [ -n "$id" ] || continue
  d=$(grep -m1 "/$id[^/]*\$" <<< "$INDEX")
  if [ -z "$d" ]; then missing="$missing $id"; continue; fi
  mkdir -p "$DEST/$id"
  find "$d" -maxdepth 2 -type f \( -name 'SUMMARY*' -o -name 'TABLE.md' -o -name 'report.md' -o -name 'SPEED.md' -o -name '*.json' \) -size -200k \
    -exec cp {} "$DEST/$id/" \;
  sed -i "s#$HOME#~#g" "$DEST/$id"/* 2>/dev/null
  printf 'Section %s of docs/results.md: %s\nCollected from %s\n' "$sec" "$what" "$(tilde "$d")" > "$DEST/$id/SOURCE.txt"
  found=$((found + 1)); echo "collected $id ($what): $(ls "$DEST/$id" | wc -l) files"
done <<< "$RUNS"
# summary benchmark runs (13:40Z v2 and 14:25Z QA on 2026-12-07)
for d in $(grep -E 'summ_runs/20261207T1[34][^/]*$' <<< "$INDEX"); do
  id=summ-$(basename "$d"); mkdir -p "$DEST/$id"; cp "$d"/SUMMARY*.md "$d"/SUMMARIES.md "$DEST/$id/" 2>/dev/null
  sed -i "s#$HOME#~#g" "$DEST/$id"/* 2>/dev/null; echo "collected $id"; found=$((found + 1))
done
echo "collected $found runs into $DEST"; [ -n "$missing" ] && echo "not found:$missing"
if grep -rlF "$HOME" "$DEST" >/dev/null 2>&1; then echo "PRIVACY: home path left in:"; grep -rlF "$HOME" "$DEST"; exit 1; fi
du -sh "$DEST"
