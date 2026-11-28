#!/usr/bin/env bash
# Baselines: centre-crop check (EfficientNet-B0, probability averaging), whole image vs 50% crop with/without resize.
cd "$(dirname "$0")"
PY=${PY:-python}
for rs in "" "--resize"; do
  suf=_c50; [ -n "$rs" ] && suf=_c50up
  for inp in slo oct; do $PY cnn.py --input $inp --arch efficientnet_b0 --crop 0.5 $rs || echo FAILED $inp $suf; done
  $PY prob_avg.py efficientnet_b0 $suf || echo FAILED avg $suf
done
