#!/usr/bin/env bash
# Import your own Super Mario World (USA) ROM into stable-retro.
#   scripts/import_rom.sh <file.zip|file.sfc|file.smc>
# Unzips if needed, strips a 512-byte copier header if present, checks the
# SHA-1 stable-retro expects, then runs stable_retro.import.
set -euo pipefail
src="${1:?usage: import_rom.sh <rom or zip>}"
[ -f "$src" ] || src="$(printf '%b' "${src//%/\\x}")"   # accept URL-encoded paths (%20)
[ -f "$src" ] || { echo "not found: $1"; exit 2; }
want=6b47bb75d16514b6a476aa0c73a683a2a4c18765
venv="${MEL_VENV:-$HOME/mel-venv}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
case "$src" in
  *.zip|*.ZIP) python3 -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$src" "$work/x" ;;
  *) mkdir -p "$work/x"; cp "$src" "$work/x/" ;;
esac
rom="$(find "$work/x" -type f \( -iname '*.sfc' -o -iname '*.smc' \) | head -1)"
[ -n "$rom" ] || { echo "no .sfc/.smc inside $src"; exit 2; }
size=$(stat -c %s "$rom")
if [ $((size % 1024)) -eq 512 ]; then
  echo "stripping 512-byte copier header"
  tail -c +513 "$rom" > "$work/smw.sfc"
else
  cp "$rom" "$work/smw.sfc"
fi
have=$(sha1sum "$work/smw.sfc" | cut -d' ' -f1)
echo "SHA-1 $have"
[ "$have" = "$want" ] || { echo "does not match the expected $want (wrong revision or region)"; exit 3; }
mkdir -p "$work/import" && mv "$work/smw.sfc" "$work/import/"
[ -x "$venv/bin/python" ] || python3 -m venv "$venv"
"$venv/bin/pip" install -q stable-retro==1.0.2
"$venv/bin/python" -m stable_retro.import "$work/import"
