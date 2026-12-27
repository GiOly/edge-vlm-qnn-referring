#!/usr/bin/env bash
# Optional ms-swift LoRA fine-tuning launcher (for environments with ms-swift installed).
# Explicitly controls vision tower and mlp1 aligner freezing so the config matches
# src/referring_sot/finetune_referring_lora.py (--train-mlp1 defaults to False).
# Set TRAIN_MLP1=1 to unfreeze the mlp1 projector (aligner).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${BASE_MODEL_DIR:-${ROOT}/models/original/InternVL3_5-2B}"
DATASET_PATH="${ROOT}/data/referring/ms_swift_train.jsonl"
OUTPUT_DIR="${ROOT}/output/ms_swift_internvl3_5_2b_lora"
TRAIN_MLP1="${TRAIN_MLP1:-0}"

if [[ "${TRAIN_MLP1}" == "1" || "${TRAIN_MLP1}" == "true" ]]; then
  FREEZE_ALIGNER="false"
else
  FREEZE_ALIGNER="true"
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift sft \
  --model "${MODEL_PATH}" \
  --train_type lora \
  --dataset "${DATASET_PATH}" \
  --torch_dtype bfloat16 \
  --freeze_vit true \
  --freeze_aligner "${FREEZE_ALIGNER}" \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --max_length 1024 \
  --output_dir "${OUTPUT_DIR}" \
  --logging_steps 10 \
  --save_steps 100
