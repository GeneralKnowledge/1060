#!/bin/bash
# Does the draft-vocabulary limit (BONSAI_DRAFT_VOCAB) hold up beyond English prose? Runs run_mtp.sh on
# a code prompt, a French prompt and a Chinese prompt with the full and the 32768-id draft head (2 drafts).
# Output must stay identical either way; what can change is acceptance and speed. ~12 min.
HERE="$(cd "$(dirname "$0")" && pwd)"; FAIL=0
export CONFIGS=${CONFIGS:-"2:0 2:32768"} RUNS=${RUNS:-2} SKIP_LLAMA=1
while IFS='|' read -r name text; do
  echo "##### $name"
  LOGTAG=_$name PROMPT="$(printf '%b' "$text")" "$HERE/run_mtp.sh" > "$HERE/mtp_prompt_$name.out" 2>&1 || FAIL=1
  grep -E 'prompt \(|one-token decode|MTP ND|FAIL' "$HERE/mtp_prompt_$name.out" || { echo "no results; last lines:"; tail -4 "$HERE/mtp_prompt_$name.out"; FAIL=1; }
done <<'P'
code|def merge_sort(items):\n    """Sort a list using merge sort."""\n
french|Écris un court paragraphe sur l'histoire de la ville de Lyon.\n
chinese|请用三句话介绍一下长城的历史。\n
P
[ $FAIL = 0 ] && echo "PROMPTS OK" || { echo "PROMPTS FAILED"; exit 1; }
