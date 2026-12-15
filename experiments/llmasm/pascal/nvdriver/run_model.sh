#!/usr/bin/env bash
# Replays nvp.h's init sequence through nvdriver's offline RM model (no GPU, no kernel module).
# Cloud/CPU only: clones nvdriver at a pinned commit, appends ours_engine_test.rs to its
# channel tests in that scratch clone, and runs the two tests. Needs rustup (toolchain 1.100.0
# is fetched automatically) and ~3 GB of disk. First build ~2 min on 4 cores.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${NVDRIVER_DIR:-/tmp/nvdriver-model}
rev=${NVDRIVER_REV:-ac1dd0bbb00263890f507cda1f340e8ddedc342b}
if [ ! -d "$work/.git" ]; then
  git clone -q https://github.com/nvdriver/nvdriver.git "$work"
fi
cd "$work"
git fetch -q origin "$rev" 2>/dev/null || true
git checkout -q --force "$rev"
cat "$here/ours_engine_test.rs" >> src/nvidia/src/rmapi/channel_tests.rs
cargo test -p nv-rs-core --lib ours_engine -- --nocapture --test-threads 1 2>&1 \
  | grep -v '^warning' | sed -n '/^===/,$p'
git checkout -q -- src/nvidia/src/rmapi/channel_tests.rs
