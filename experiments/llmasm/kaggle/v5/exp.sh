# Kaggle bundle v5: experiment runner, sourced by bundle_v5.sh (one copy per lane).
#   exp NAME TIMEOUT_S [ENV=VAL ...] -- CMD [ARG ...]
# Runs CMD in its own process group with a hard timeout and writes, under $RES/$LANE/NAME/:
#   log.txt      everything CMD prints, written as it runs (an interrupted Kaggle session still keeps it)
#   status.json  status, exit code, times, command, env, the lane's binary/cubin hashes before and after
# Status: PASS (exit 0 and a clean log: no [nvt]/[nvp] FAIL, RESULT: FAIL|PARTIAL, FAILS=n>0), FAIL (other exit codes or a stale binary), TIMEOUT (124/137 or the time limit),
#         SKIPPED (exit 77, or a missing input), INCONCLUSIVE (exit 78: ran but could not decide).
# Stale-binary guard: before every experiment the lane's cubin and runtime header must still hash to the
# values recorded in the manifest at start-up; afterwards the hashes are recorded again.
# DRY=1: no command runs; the experiment's script is syntax-checked and its status is DRY_STATUS_<NAME> (PASS).
: "${RES:?}" "${LANE:?}" "${TREE:?}"
EXP_LIST=()
hashes() { (cd "$TREE" && sha256sum pascal/nvp.h bonsai/bonsai_kernels.cubin pascal/qwen3_kernels.cubin 2>/dev/null | awk '{printf "%s %s;", substr($1,1,16), $2}'); }
GUARD_HASHES=$(hashes)
json_str() { python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; }
exp() {
  local name=$1 tmo=$2; shift 2
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  [ "$1" = -- ] && shift
  local dir=$RES/$LANE/$name; mkdir -p "$dir"
  EXP_LIST+=("$name")
  local t0=$(date +%s) rc status note=""
  echo "[$LANE $(date -u +%T)] >>> $name (limit ${tmo}s)"
  if [ "$(hashes)" != "$GUARD_HASHES" ]; then
    rc=1; status=FAIL; note="stale binary: lane hashes changed since start-up"; echo "$note" > "$dir/log.txt"
  elif [ -n "$DRY" ]; then
    ( cd "$TREE" && echo "DRY: env ${envs[*]}" && echo "DRY: cmd $*" && for a in "$@"; do case "$a" in
        *.sh) [ -f "$a" ] || { echo "DRY: missing $a"; exit 1; }; bash -n "$a" && echo "DRY: bash -n $a OK" || exit 1;;
        *.py) [ -f "$a" ] || { echo "DRY: missing $a"; exit 1; }; python3 -m py_compile "$a" && echo "DRY: py_compile $a OK" || exit 1;; esac; done ) > "$dir/log.txt" 2>&1
    rc=$?; local v=DRY_STATUS_${name//[^A-Za-z0-9_]/_}; status=${!v:-PASS}
    [ $rc = 0 ] || status=FAIL
  else
    ( cd "$TREE" && exec env "${envs[@]}" setsid timeout -k 30 "$tmo" "$@" ) > "$dir/log.txt" 2>&1 < /dev/null
    rc=$?
    case $rc in 0) status=PASS;; 124|137) status=TIMEOUT;; 77) status=SKIPPED;; 78) status=INCONCLUSIVE;; *) status=FAIL;; esac
    # exit 0 is not enough (Kaggle v8: scripts whose engine never started still exited 0): the log must not show a
    # runtime refusal, a failed / partial script result or a nonzero failure count
    if [ $status = PASS ]; then
      local bad; bad=$(grep -m3 -E '\[(nvt|nvp)\] FAIL|^RESULT: (FAIL|PARTIAL)|^FAILS=[1-9]|^LOAD CHECK: FAIL' "$dir/log.txt")
      [ -n "$bad" ] && { status=FAIL; note="exit 0 but the log shows: $(echo "$bad" | tr '\n' '|' | cut -c1-300)"; }
    fi
  fi
  local t1=$(date +%s)
  python3 - "$dir/status.json" "$name" "$LANE" "$status" "$rc" "$t0" "$t1" "$tmo" "$note" "$GUARD_HASHES" "$(hashes)" "${envs[*]}" "$*" <<'PY'
import json, sys
f, name, lane, status, rc, t0, t1, tmo, note, h0, h1, env, cmd = sys.argv[1:]
json.dump({"name": name, "lane": lane, "status": status, "exit": int(rc), "start": int(t0), "end": int(t1),
           "seconds": int(t1) - int(t0), "limit_s": int(tmo), "note": note, "hashes_before": h0, "hashes_after": h1,
           "env": env, "cmd": cmd}, open(f, "w"), indent=1)
PY
  echo "[$LANE $(date -u +%T)] <<< $name: $status (exit $rc, $((t1 - t0)) s)"
  tail -4 "$dir/log.txt" | sed "s/^/[$LANE]   /"
  return 0
}
skip() {   # skip NAME REASON
  local dir=$RES/$LANE/$1; mkdir -p "$dir"; EXP_LIST+=("$1"); echo "$2" > "$dir/log.txt"
  python3 -c 'import json,sys,time; json.dump({"name":sys.argv[2],"lane":sys.argv[3],"status":"SKIPPED","exit":77,"seconds":0,"note":sys.argv[4]},open(sys.argv[1],"w"),indent=1)' "$dir/status.json" "$1" "$LANE" "$2"
  echo "[$LANE $(date -u +%T)] --- $1: SKIPPED ($2)"
}
