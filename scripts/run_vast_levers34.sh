#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH=.

PY="${PY:-.venv/bin/python}"

run_gpu0() {
  export CUDA_VISIBLE_DEVICES=0
  $PY scripts/train_pairwise_cross_encoder.py \
    --model answerdotai/ModernBERT-base --stage1-pairs 60000 --min-style-score 0.28 \
    --stage1-epochs 1 --stage2-epochs 0 --batch-size 16 --grad-accum 2 --lr1 4e-5 \
    --save-stage1 artifacts/models/cross_modernbert_s1.pt --tag cross_modernbert

  for f in 0 1 2 3 4; do
    $PY scripts/train_pairwise_cross_encoder.py \
      --model answerdotai/ModernBERT-base --fold $f \
      --load-stage1 artifacts/models/cross_modernbert_s1.pt \
      --stage2-pairs-per-prompt 70 --stage2-epochs 4 --batch-size 16 --grad-accum 2 --lr2 2e-5 \
      --tag cross_modernbert
  done

  $PY scripts/train_pairwise_cross_encoder.py \
    --model microsoft/deberta-v3-large --grad-ckpt --stage1-pairs 45000 --min-style-score 0.28 \
    --stage1-epochs 1 --stage2-epochs 0 --batch-size 8 --grad-accum 4 --lr1 2e-5 \
    --save-stage1 artifacts/models/cross_deberta_s1.pt --tag cross_deberta

  for f in 0 1 2 3 4; do
    $PY scripts/train_pairwise_cross_encoder.py \
      --model microsoft/deberta-v3-large --grad-ckpt --fold $f \
      --load-stage1 artifacts/models/cross_deberta_s1.pt \
      --stage2-pairs-per-prompt 60 --stage2-epochs 3 --batch-size 8 --grad-accum 4 --lr2 1.2e-5 \
      --tag cross_deberta
  done
  echo "GPU0 ALL DONE"
}

run_gpu1() {
  export CUDA_VISIBLE_DEVICES=1
  for spec in \
    "spec_fable_glm3:claude-fable-5,glm-5.3,glm-5.3-flash" \
    "spec_gpt56_3:gpt-5.6-sol,gpt-5.6-luna,gpt-5.6-terra" \
    "spec_gemini_flash3:gemini-3.6-flash,gemini-3.7-flash,gemini-3.8-flash"; do
    tag="${spec%%:*}"
    classes="${spec#*:}"
    $PY scripts/train_two_stage_qlora.py \
      --model Qwen/Qwen3-4B --n-layers 24 --stage1-rows 5000 --min-style-score 0.28 \
      --stage1-epochs 1 --stage2-epochs 0 --batch-size 4 --grad-accum 4 --lr1 2e-4 \
      --focal-gamma 1.5 --subset-classes "$classes" \
      --save-stage1 "artifacts/models/${tag}_s1.pt" --tag "$tag"
    for f in 0 1 2 3 4; do
      $PY scripts/train_two_stage_qlora.py \
        --model Qwen/Qwen3-4B --n-layers 24 --fold $f \
        --load-stage1 "artifacts/models/${tag}_s1.pt" \
        --stage2-epochs 4 --batch-size 4 --grad-accum 4 --lr2 6e-5 \
        --focal-gamma 1.5 --subset-classes "$classes" --tag "$tag"
    done
  done
  echo "GPU1 ALL DONE"
}

case "${1:-all}" in
  gpu0) run_gpu0 ;;
  gpu1) run_gpu1 ;;
  all)
    run_gpu0 > gpu0_l34.log 2>&1 &
    run_gpu1 > gpu1_l34.log 2>&1 &
    wait
    ;;
esac
