#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd "${SCRIPT_DIR}/../verl" && pwd)"

: "${DATASET:?Set DATASET to an absolute Parquet path or quoted shard glob.}"
: "${SAVE_DIR:?Set SAVE_DIR to an absolute checkpoint directory.}"

unset RAY_ADDRESS
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
IFS=, read -r -a train_devices <<< "${CUDA_VISIBLE_DEVICES}"

export REWARD_REMOTE_URL="${REWARD_REMOTE_URL:-http://127.0.0.1:${REWARD_PORT:-18889}/get_reward}"
export REWARD_SCORE_MODE=qa
export CAPTION_MODEL="${CAPTION_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
export REWARD_LENGTH_TOKENIZER_PATH="${REWARD_LENGTH_TOKENIZER_PATH:-${CAPTION_MODEL}}"
export REWARD_LENGTH_WEIGHT="${REWARD_LENGTH_WEIGHT:-0.2}"

export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${SAVE_DIR}/tensorboard}"

case "${CAPRL_IMAGE_REWARD:-baseline}" in
    baseline) ;;
    grouped)
        set -- \
            reward_manager.source=importlib \
            reward_manager.module.path=pkg://recipe.video_captionrl.image_reward_manager \
            reward_manager.name=ImageQALengthRewardManager \
            "$@"
        ;;
    *)
        echo "CAPRL_IMAGE_REWARD must be baseline or grouped" >&2
        exit 2
        ;;
esac

val_args=(data.val_max_samples=8)
if [[ -n "${VAL_DATASET:-}" ]]; then
    val_args=(trainer.val_before_train=true trainer.test_freq=50)
fi

cd "${VERL_ROOT}"
exec python -m verl.trainer.main_ppo \
    --config-path="${VERL_ROOT}/recipe/video_captionrl" \
    --config-name=ppo_grpo_qwen25vl_image \
    trainer.n_gpus_per_node="${#train_devices[@]}" \
    "${val_args[@]}" \
    "$@"
