#!/bin/bash
cd /home/user/c1c; mkdir -p out2
for g in maths code; do
  ./llama.cpp/build/bin/llama-moestat -m models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -f text2/$g.txt -c 4096 -b 512 -ub 512 -t 4 --cov-layers "" --out-stats out2/$g.bin > logs/${g}2.log 2>&1
  echo "$g done $(date -u +%H:%M:%S)" >> logs/progress2
done
echo ALLDONE >> logs/progress2
