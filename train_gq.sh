#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/sam3/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" train_projection.py \
  --projection q --adapter_dim 32 --fusion_dim 128 \
  --base_rank 8 --base_alpha 16 --residual_rank 16 --residual_alpha 32.0 --lora_dropout 0 \
  --epoch 30 --img_size 1008 --batch_size 2 --val_batch_size 1 \
  --lr_decoder 0.0002 --lr_adapter 0.0002 --lr_lora 0.0001 \
  --weight_decay 0.0005 --grad_clip 0 --num_workers 8 --seed 1024 --amp "$@"
