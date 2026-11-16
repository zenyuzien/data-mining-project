#!/usr/bin/env bash
# Runs every baseline sequentially; a failure does not stop the rest. Then builds results.md.
cd "$(dirname "$0")"
PY=${PY:-python}
$PY numeric.py lr  || echo FAILED numeric lr
$PY numeric.py xgb || echo FAILED numeric xgb
$PY numeric.py lr nomd  || echo FAILED numeric lr nomd
$PY numeric.py xgb nomd || echo FAILED numeric xgb nomd
for arch in resnet18 efficientnet_b0; do
  for inp in slo oct; do $PY cnn.py --input $inp --arch $arch || echo FAILED $inp $arch; done
  $PY prob_avg.py $arch || echo FAILED avg $arch
done
$PY cnn.py --input dual --arch resnet18 || echo FAILED dual resnet18
$PY make_table.py
