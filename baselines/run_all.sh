#!/usr/bin/env bash
# Baselines: ResNet-18 and EfficientNet-B0 on SLO, OCT, and fused; a failure does not stop the rest.
cd "$(dirname "$0")"
PY=${PY:-python}
for arch in resnet18 efficientnet_b0; do
  for inp in slo oct; do $PY cnn.py --input $inp --arch $arch || echo FAILED $inp $arch; done
  $PY prob_avg.py $arch || echo FAILED avg $arch
done
$PY cnn.py --input dual --arch resnet18 || echo FAILED dual resnet18
$PY make_table.py
