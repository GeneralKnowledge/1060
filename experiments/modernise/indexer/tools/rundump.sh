#!/bin/bash
cd /tmp/m1
FULL="dense oracle:1024 oracle_g:1024 meansm:512 meansm:1024 meansm:2048 meansm:4096 meansm_g:512 meansm_g:1024 meansm_g:2048 meansm_g:4096 meansm_gs:1024 meank:2048 recent:4096"
qs() { python3 -c "import json,sys; print([i['question_start'] for i in json.load(open('prompts/prompts.json'))['items'] if i['name']==sys.argv[1]][0])" $1; }
run() { p=$1; cfgs=$2; skip=$3; out=$4; mkdir -p dump/$p
  s=$(date +%s); SKIP_DUMP=$skip SPARSE_FROM=$(qs $p) SPARSE_CFGS="$cfgs" ./dump_attn models/Ternary-Bonsai-2-9B-Q2_0.gguf prompts/$p.tok dump/$p 4 64 2> dump/$p/log3.txt
  rc=$?; [ -n "$out" ] && mv dump/$p/sparse.jsonl dump/$p/$out
  echo "$p rc=$rc $(( $(date +%s) - s )) s $(date -u +%T) ($cfgs)" >> dump/progress.txt; }
run needle4 "$FULL" "" ""
run needle1 "$FULL" 1 ""
run multihop "dense oracle_g:1024 meansm_g:512 meansm_g:1024 meansm_g:2048 meansm_g:4096 meansm_gs:1024 meank:2048 recent:4096" "" sparse_v2.jsonl
run prose "$FULL" "" ""
run code "$FULL" "" ""
echo ALLDONE2 >> dump/progress.txt
