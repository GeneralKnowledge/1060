#!/usr/bin/env bash
# Fetch the original repository's binary files (save states and NEAT
# checkpoints) at the pinned commit and verify them against SHA-256 hashes.
# They are kept out of git because the three checkpoints are 21 MB each.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="$here/original_neat"
commit=41df8ebe92702244883354dd65cbe0227bca97d0
base="https://raw.githubusercontent.com/healthpotionstudios/MarioWorldAI-NEAT/$commit"
mkdir -p "$dest/states" "$dest/checkpoints"
while read -r sha sub name; do
  out="$dest/$sub/$name"
  if [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --quiet - 2>/dev/null; then
    continue
  fi
  echo "fetching $name"
  curl -fsSL --retry 4 -o "$out.part" "$base/$name"
  echo "$sha  $out.part" | sha256sum -c --quiet -
  mv "$out.part" "$out"
done <<'LIST'
947114213947de6745c9217eaff8686424f886993220a719a44a06381c97f915 states IggyCastleYellow.state
8579affb37aac624d69eb8b3038fe5f437035644a801e2c75caac604ea016651 states YellowSwitch.state
8803cf38c0b4b6f0af1d4cef797c8545c1c587c1d6aeb2a5b03fa39338c8bf6f states YoshiIsland1.state
4cb391835675016087d56602885855b9afca94e06f6ba1315d1e1bf59565c5d4 states YoshiIsland2Yellow.state
dd5e338ac8e73b2bcb69be19a57d292198b6419eca7316a26dc74a9997f61204 states YoshiIsland3Yellow.state
ecd5a295161a966e538fef0b4cda30f969121ab473cea52a6f3b25e0a654d146 states YoshiIsland4Yellow.state
55f58171e6ece725da95ce51f69055716f044a8b34cde0007317673d9e805186 checkpoints neat-checkpoint-260
ac947e1fa8c13b105690bbed5d27ead07022f5e61ac3bdf28fc69b7155530aa9 checkpoints neat-checkpoint-YoshiIsland1
0aeaf7a2ca0e2bcde557fde4d267eb498757ecf1a4032f6c4d156240b4645fa6 checkpoints neat-checkpoint-YoshiIsland2
LIST
echo "legacy files OK in $dest"
