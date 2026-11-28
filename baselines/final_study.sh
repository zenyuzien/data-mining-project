#!/usr/bin/env bash
# Stricter test of the best images-only model: whole image + disc crop (two-stream), EfficientNet-B0, per modality (SLO, OCT).
# Failsafe: every run is its own process with a timeout; a failure is logged and the next run starts. Resumable.
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs_final
run() {  # run-name, then ideas.py args
  local name=$1; shift
  if [ -f "_runs/$name.json" ]; then echo "[skip] $name"; return; fi
  t0=$(date +%s)
  timeout 4000 $PY ideas.py --view two_stream --name "$name" "$@" > "logs_final/$name.log" 2>&1
  if [ -f "_runs/$name.json" ]; then echo "[ok] $name ($(( $(date +%s) - t0 ))s)"; else echo "[FAILED] $name: $(tail -n 2 logs_final/$name.log | tr '\n' ' ' | cut -c1-200)"; fi
}
# quick check that the new flags work (tiny subset, result deleted afterwards)
$PY ideas.py --view two_stream --input slo --shuffle_labels --fold 0 --name smoke_chk --smoke > logs_final/smoke_chk.log 2>&1 && echo "[smoke ok]" || { echo "[smoke FAILED]"; tail -5 logs_final/smoke_chk.log; exit 1; }
rm -f _runs/smoke_chk*
for m in slo oct; do for k in 0 1 2 3 4; do run fin_cv15_${m}_f$k --input $m --fold $k --epochs 15; done; done      # 5-fold CV, 15 epochs
for m in slo oct; do run fin_shuf_${m}_s0 --input $m --shuffle_labels --epochs 15; done                              # shuffled-label control
for f in 0.25 0.5 0.75; do for s in 0 1; do for m in slo oct; do run fin_frac${f}_${m}_s$s --input $m --train_frac $f --seed $s --epochs 15; done; done; done   # data-size test
for m in slo oct; do for k in 0 1 2 3 4; do run fin_cv30_${m}_f$k --input $m --fold $k --epochs 30; done; done      # longer training (underfitting test)
echo ALL_DONE
