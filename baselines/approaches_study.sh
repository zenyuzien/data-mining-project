#!/usr/bin/env bash
# Round 1, experiments 1-3: baseline re-run, DINOv2-Small at lr 5e-4 and 1e-4 (Hou et al., arXiv 2502.06289), 3 seeds.
cd "$(dirname "$0")"
PY=${PY:-python}
run() {  # arch tag base-suffix [extra cnn.py args]
  local arch=$1 tag=$2 base=$3; shift 3
  for seed in 0 1 2; do
    suf="$base"; [ -n "$tag" ] && suf="${suf}_$tag"; [ "$seed" != 0 ] && suf="${suf}_s$seed"
    for inp in slo oct; do
      $PY cnn.py --input $inp --arch $arch --seed $seed ${tag:+--tag $tag} "$@" || echo FAILED $inp $arch $suf
    done
    $PY prob_avg.py $arch "$suf" || echo FAILED avg $arch $suf
  done
}
run efficientnet_b0 rerun ""
run dinov2_s dino5e4 ""
run dinov2_s dino1e4 "" --lr 1e-4
echo ALL_DONE
