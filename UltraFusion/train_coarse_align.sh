#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train_coarse_affine_align.py \
  --data_root data/UltraFusionBenchmark \
  --val_root data/UltraFusionBenchmark \
  --save_path ckpts/coarse_affine_align_v2.pt \
  --device cuda \
  --steps 50000 \
  --batch_size 16 \
  --crop_size 384 \
  --base 32 \
  --lr 5e-5 \
  --grad_clip 0.5 \
  --num_workers 32 \
  --prefetch_factor 16 \
  --save_every 5000 \
  --val_every 10000 \
  --amp \
  --amp_dtype bf16