#!/usr/bin/env bash
# Replays nvp.h's init sequence through nvdriver's offline RM model (no GPU, no kernel module).
# Cloud/CPU only. The test file is appended inside a DISPOSABLE git worktree per revision,
# so the main clone's tracked files are never modified; an EXIT trap removes the worktrees
# even if the build or tests fail.
#
# Revisions (REVS, space separated, run in order):
#   914ab2bc... = nvdriver PR #1483 head (primary base: only stack with the GP10x GR runtime)
#   ac1dd0bb... = master at the time of study (secondary compatibility target)
# Needs rustup (toolchain 1.100.0 fetched automatically), ~3 GB disk, first build ~2 min.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
clone=${NVDRIVER_DIR:-/tmp/nvdriver-model}
PR1483=914ab2bc14b02cb514c3f291d6f6574a14e0e4a3
MASTER=ac1dd0bbb00263890f507cda1f340e8ddedc342b
revs=${REVS:-${NVDRIVER_REV:-"$PR1483 $MASTER"}}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$clone-target}

if [ ! -d "$clone/.git" ]; then
  git clone -q https://github.com/nvdriver/nvdriver.git "$clone"
fi
wts=()
cleanup() {
  for wt in "${wts[@]}"; do git -C "$clone" worktree remove --force "$wt" 2>/dev/null || rm -rf "$wt"; done
  git -C "$clone" worktree prune 2>/dev/null || true
}
trap cleanup EXIT

rc=0
for rev in $revs; do
  git -C "$clone" cat-file -e "$rev^{commit}" 2>/dev/null || git -C "$clone" fetch -q origin "$rev" 2>/dev/null || git -C "$clone" fetch -q origin pull/1483/head 2>/dev/null || true
  wt=$(mktemp -d /tmp/nvd-wt.XXXXXX); rmdir "$wt"; wts+=("$wt")
  git -C "$clone" worktree add -q --detach "$wt" "$rev"
  cat "$here/ours_engine_test.rs" >> "$wt/src/nvidia/src/rmapi/channel_tests.rs"
  label=$rev; [ "$rev" = "$PR1483" ] && label="$rev (PR #1483, primary)"; [ "$rev" = "$MASTER" ] && label="$rev (master, secondary)"
  echo "######## nvdriver $label"
  ( cd "$wt" && cargo test -p nv-rs-core --lib ours_engine -- --nocapture --test-threads 1 2>&1 ) \
    | grep -v '^warning' | sed -n '/^===/,$p' || rc=1
done
exit $rc
