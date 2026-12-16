#!/bin/bash
# Copies the contract schemas, fixtures and VERSIONS.json into an ixOS checkout's entity-core, where the Rust
# conformance tests (tests/contracts.rs) read them. Usage: ./sync_to_ixos.sh <path to ixos checkout>
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; DST="$1/examples/relay/entity/entity-core/contracts"
rm -rf "$DST"; mkdir -p "$DST"
cp -r "$D/schemas" "$D/fixtures" "$D/VERSIONS.json" "$DST/"
echo "synced to $DST (fixtures sha256 $(python3 -c "import json;print(json.load(open('$D/VERSIONS.json'))['fixtures_sha256'][:12])"))"
