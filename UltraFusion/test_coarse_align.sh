#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# 需要改路径/权重时，只改下面几行即可
CKPT="ckpts/coarse_affine_align.pt"
# MEFB：每个场景子目录下有 ue.tif / oe.tif；合成评测会随机裁图，真实 pair 会按子目录读 UE/OE
DATA_MEFB="data/MEFB"
OUT_DIR="results/coarse_eval_mefb"
MODE="both" # synthetic | real | both

python test_coarse_affine_align.py \
  --ckpt "${CKPT}" \
  --mode "${MODE}" \
  --data_root "${DATA_MEFB}" \
  --real_root "${DATA_MEFB}" \
  --out_dir "${OUT_DIR}" \
  --batch_size 8 \
  --num_workers 8 \
  --prefetch_factor 4 \
  --crop_size 384 \
  --num_samples 500 \
  --viz_count 20 \
  --base 32 \
  --amp
