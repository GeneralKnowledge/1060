#!/bin/bash
# Build the standalone showcase repo (fresh history, one commit) from pinned commits of this lab repo.
#
#   showcase/export.sh [OUT_DIR]          # default: ./showcase-out (must not exist yet)
#
# Env: NO_GIT=1      stop before `git init` (just the tree)
#      NO_CHECKS=1   skip the build / self-test / cubin checks
#      NVRTC_PY=...  a python with nvidia-cuda-nvrtc-cu12==12.6.* + nvidia-cuda-runtime-cu12==12.6.* installed:
#                    the export then rebuilds both cubins and requires them to match the committed ones byte for byte
#
# Steps: read MANIFEST -> git archive each pinned path -> lay out the new tree -> add showcase/repo/* (README,
# LICENSE, NOTICE, docs, server/, bench/) -> fix doc links -> privacy scan -> build + CPU self-tests -> git init + one
# commit. Nothing here touches a GPU, the network (except `git fetch` of a missing pinned commit) or the lab checkout.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LAB="$(git -C "$HERE" rev-parse --show-toplevel)"
OUT="${1:-$PWD/showcase-out}"
[ -e "$OUT" ] && { echo "export: $OUT exists; pick a new directory" >&2; exit 1; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
say() { echo "export: $*"; }

declare -A SHA
while read -r kind a b c rest; do
  case "$kind" in
    ref)
      if ! git -C "$LAB" cat-file -e "$c^{commit}" 2>/dev/null; then
        say "fetching $b for pinned commit $c"; git -C "$LAB" fetch -q origin "$b"
      fi
      SHA[$a]=$(git -C "$LAB" rev-parse "$c^{commit}"); say "ref $a = ${SHA[$a]:0:7} ($b)";;
    copy)
      src="$b"; dst="$c"; sha="${SHA[$a]:?unknown ref alias $a}"
      rm -rf "$TMP/x"; mkdir -p "$TMP/x"
      git -C "$LAB" archive --format=tar "$sha" -- "$src" | tar -x -C "$TMP/x"
      mkdir -p "$OUT/$(dirname "$dst")"
      if [ -d "$TMP/x/$src" ]; then
        mkdir -p "$OUT/$dst"; cp -a "$TMP/x/$src/." "$OUT/$dst/"
        for ex in $rest; do rm -rf "$OUT/$dst"/$ex; done
      else
        cp -a "$TMP/x/$src" "$OUT/$dst"
      fi;;
    ''|'#'*) ;;
    *) echo "export: bad MANIFEST line: $kind $a $b $c" >&2; exit 1;;
  esac
done < <(grep -v '^\s*#' "$HERE/MANIFEST")

# Authored files for the new repo (README, LICENSE, NOTICE, docs, server/, bench/, Makefile)
cp -a "$HERE/repo/." "$OUT/"

# Links inside the copied docs: they pointed at lab paths
sed -i -e 's#(pascal/PORTING_NOTES.md)#(porting-notes.md)#g' "$OUT/docs/gpu-generations.md"
sed -i -e 's#`\.\./pascal`#`engine/pascal`#g' -e 's#`\.\./pascal/#`engine/pascal/#g' "$OUT/docs/lab-notes/kaggle-t4.md"
{ printf '> Lab notebook from the Kaggle branch (pinned %s), copied as is. Commands in it refer to the lab repo\n' "${SHA[kaggle]:0:7}"
  printf '> layout (`experiments/llmasm/...`); in this repo the engine is `engine/` and the Turing driver layer is\n'
  printf '> `engine/turing/`. The T4 bundle tooling itself is not part of this repo.\n\n'
  cat "$OUT/docs/lab-notes/kaggle-t4.md"; } > "$TMP/k.md" && mv "$TMP/k.md" "$OUT/docs/lab-notes/kaggle-t4.md"

# Source record: which lab commits this tree came from
{ echo "This tree was exported from the lab repository on $(date -u +%F) from these commits:"; echo
  for a in "${!SHA[@]}"; do echo "- $a: ${SHA[$a]}"; done | sort; } > "$OUT/SOURCE.md"

# Privacy scan: no addresses, personal names or account names in the public tree
PAT='192\.168\.|/home/red|red@|privaterelay|jamessinclair|Reuben|Dennison|\.ts\.net|kaggle/user'
if grep -rnIE "$PAT" "$OUT" --exclude=export.sh; then echo "export: privacy scan FAILED (lines above)" >&2; exit 1; fi
say "privacy scan clean"

if [ -z "${NO_CHECKS:-}" ]; then
  ( cd "$OUT" && make -s all ) && say "C builds OK (engine/pascal, engine/bonsai, engine/turing)"
  ( cd "$OUT" && python3 -m py_compile $(find . -name '*.py' -not -path './.git/*') ) && say "python compiles OK"
  find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +
  ( cd "$OUT" && make -s selftest ) && say "server self-tests (CPU, fake engine) OK"
  if [ -n "${NVRTC_PY:-}" ]; then
    ( cd "$OUT" && make -s check-cubin PY="$NVRTC_PY" ) && say "cubins rebuilt bit for bit"
  else
    say "cubin rebuild check skipped (set NVRTC_PY)"
  fi
  ( cd "$OUT" && make -s clean )
fi

if [ -z "${NO_GIT:-}" ]; then
  git -C "$OUT" init -q -b main
  git -C "$OUT" add -A
  git -C "$OUT" commit -q -m "Initial release: no-CUDA LLM engine for the GTX 1060

Exported from the lab repository; see SOURCE.md for the commits."
  say "one commit: $(git -C "$OUT" log --oneline | head -1)"
fi
say "done: $OUT ($(du -sh "$OUT" | cut -f1), $(find "$OUT" -type f -not -path '*/.git/*' | wc -l) files)"
