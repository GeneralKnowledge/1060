#!/bin/bash
cd /home/user/c1c
for g in maths code stem knowledge; do
  ./llama.cpp/build/bin/llama-moestat -m models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -f text/$g.txt -c 4096 -b 512 -ub 512 -t 4 --out-stats out/$g.bin > logs/$g.log 2>&1
  echo "$g done $(date -u +%H:%M:%S)" >> logs/progress
done
echo ALLDONE >> logs/progress
