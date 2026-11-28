#!/usr/bin/env bash
# Round 1, experiment 4: DINOv2-Base with a ViT recipe (Hou et al., arXiv 2502.06289), 3 seeds, SLO + OCT averaged.
cd "$(dirname "$0")"
PY=${PY:-python}
for seed in 0 1 2; do
  suf="_vit"; [ "$seed" != 0 ] && suf="${suf}_s$seed"
  for inp in slo oct; do
    $PY cnn.py --input $inp --arch dinov2_b --recipe vit --lr 1e-4 --wd 0.05 --ls 0.1 --drop_path 0.1 \
       --epochs 15 --warmup 2 --llrd 0.75 --head_mult 5 --seed $seed --tag vit || echo FAILED $inp $seed
  done
  $PY prob_avg.py dinov2_b "$suf" || echo FAILED avg $seed
done
echo ALL_DONE
