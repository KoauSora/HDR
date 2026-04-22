#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# 按需改下面路径（本仓库 IMF 仅支持 CUDA；默认 batch_size=1）
RAFT_INIT="ckpts/raft-sintel.pth"
COARSE_CKPT="ckpts/coarse_affine_align.pt"
TRAIN_ROOT="data/MEFB"
VAL_ROOT="data/Real-HDRV-Deghosting-sRGB-Testing"
SAVE_PATH="ckpts/raft_exposure_ft.pt"

python train_raft_exposure_ft.py \
  --train_root "${TRAIN_ROOT}" \
  --val_root "${VAL_ROOT}" \
  --raft_ckpt "${RAFT_INIT}" \
  --coarse_ckpt "${COARSE_CKPT}" \
  --save_path "${SAVE_PATH}" \
  --device cuda \
  --steps 30000 \
  --batch_size 4 \
  --crop_size 512 \
  --num_workers 16 \
  --prefetch_factor 8 \
  --amp \
  --freeze_bn \
  --lr 5e-5 \
  --grad_clip 0.5 \
  --raft_iters 12 \
  --coarse_infer_size 384 \
  --save_every 1000 \
  --val_every 2000 \
  --log_every 10
