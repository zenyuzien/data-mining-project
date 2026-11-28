#!/usr/bin/env bash
# Data-size check on the plain baseline (EfficientNet-B0, whole image, SLO and OCT averaged): 25/50/75/100% of the training split, seeds 0-1.
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs_final
for f in 0.25 0.5 0.75 1.0; do for s in 0 1; do for m in slo oct; do
  n=ds_whole_frac${f}_${m}_s$s
  [ -f _runs/$n.json ] && continue
  timeout 4000 $PY ideas.py --view whole --input $m --train_frac $f --seed $s --name $n > logs_final/$n.log 2>&1 && echo "[ok] $n" || echo "[FAILED] $n"
done; done; done
echo ALL_DONE
