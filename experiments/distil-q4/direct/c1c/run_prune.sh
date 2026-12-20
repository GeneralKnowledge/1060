#!/bin/bash
cd /home/user/c1c; D=/home/user/1060/experiments/distil-q4/direct/c1c; S=/mnt/project-files/direct-compression/c1c_stats_iq2_32k.npz
export PYTHONPATH=/home/user/c1c/llama.cpp/gguf-py
for cfg in "G192-mass 192 maths,code,stem,knowledge mass" "G192-reap 192 maths,code,stem,knowledge reap" "G128-mass 128 maths,code,stem,knowledge mass" "CM128-mass 128 maths,code mass" "CM96-mass 96 maths,code mass" "CM64-mass 64 maths,code mass"; do
  set -- $cfg; n=$1
  python3 $D/select_experts.py $S --k $2 --domains $3 --crit $4 > kld/$n.json
  rm -rf pruned; python3 $D/prune_gguf.py models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf kld/$n.json pruned > kld/$n.prune.log 2>&1 || { echo "$n PRUNE FAIL" >> kld/progress; continue; }
  ./llama.cpp/build/bin/llama-perplexity -m pruned/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -f kld/heldout.txt -c 512 -b 512 -t 4 --kl-divergence-base kld/base.kld --kl-divergence > kld/$n.log 2>&1 || echo "$n KLD FAIL" >> kld/progress
  echo "$n $(tail -1 kld/$n.prune.log) $(date -u +%H:%M)" >> kld/progress
done
rm -rf pruned; echo ALLDONE >> kld/progress
