#!/bin/bash
# CPU self-test of shared prefill: the real engine host code with the GPU layer stubbed. ~5 s.
# SPF_VERBOSE=1 prints the engine's own lines too.
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../../llmasm/bonsai"; T=$(mktemp -d)
sed 's#"../pascal/nvp.h"#"nvp_shim.h"#' "$B/bonsai_serve.c" > "$T/serve_shimmed.c"
gcc -O1 -g -Wall -Wno-unused-function -Wno-unused-variable -Wno-unused-but-set-variable -DNVP_REAL="\"$B/../pascal/nvp.h\"" \
    -I"$HERE" -I"$B" -I"$T" -include stdarg.h -o "$T/spf_test" "$HERE/spf_test.c" -lm || { echo "RESULT: FAIL (build)"; rm -rf "$T"; exit 1; }
"$T/spf_test" > "$T/out"; rc=$?
if [ -n "$SPF_VERBOSE" ]; then cat "$T/out"; else grep -v '^\[agents\]\|^OK [0-9]\|^A [0-9]* DONE' "$T/out"; fi
z=$(grep -c "took the 0-token prefix" "$T/out"); echo "  0-token takes (stale entry handed out): $z"; [ "$z" = 0 ] || rc=1
rm -rf "$T"; exit $rc
